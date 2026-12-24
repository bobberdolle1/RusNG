"""Terrain building: DEM resampling plus road corridor grading.

This is where the map's sense of place comes from. Two things have to be true
simultaneously and they pull in opposite directions:

* the ground must look like the real Ivanovo Oblast, so it is driven by
  Copernicus DEM elevations; and
* roads must be *drivable*, which a 30 m DEM cannot deliver on its own, because
  a 30 m sample spacing can put a metre-high step inside a 7 m wide carriageway.

The resolution of that tension is the architecture the project uses throughout:
**a coarse world terrain with a graded, high-resolution road corridor carved
into it**. Real DEM elevations are never destroyed; where a road runs, the
terrain is re-profiled to a smooth longitudinal gradient that respects a
maximum grade, blended back into the surrounding ground over a shoulder.

Because BeamNG draws roads as decals over the terrain and the terrain *is* the
collision surface, carving the corridor is not a cosmetic step -- it is what
makes the road exist physically.

Grid convention
---------------
The terrain grid is indexed ``[row, col]`` and maps onto world metres as::

    x = origin_x + col * cell_size_m     (east)
    y = origin_y + row * cell_size_m     (north)

so **row 0 is the southern edge**, which is the convention BeamNG's ``.ter``
format uses (verified against the shipped template level: the spawn sphere at
y = 70.16 sits on the terrain height sampled at row 583, not row 441).

Each cell is sampled by transforming its own world coordinate to WGS84 and
asking the DEM for that exact point, rather than resampling a raster window.
That removes any possibility of a silent orientation or half-cell error.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from xml.sax.saxutils import escape

import numpy as np
import shapely
from numpy.lib.stride_tricks import sliding_window_view
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree
from shapely.validation import make_valid

from ivanovo2beam.beamng.materials import DEFAULT_MATERIAL_ORDER
from ivanovo2beam.beamng.ter import TerrainFile
from ivanovo2beam.vegetation.groundcover import (
    SHORT_COVER_REACH_M,
    TALL_COVER_REACH_M,
    groundcover_reach_by_layer,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from ivanovo2beam.gis.projection import RegionProjection


#: Default per-OSM-class longitudinal grade limits (rise / run).
#: Respects genuine relief while preventing steep launch ramps on highways and
#: short urban OSM segments.
DEFAULT_MAX_GRADE_BY_CLASS: dict[str, float] = {
    "motorway": 0.05,
    "motorway_link": 0.06,
    "trunk": 0.05,
    "trunk_link": 0.06,
    "primary": 0.06,
    "primary_link": 0.07,
    "secondary": 0.07,
    "secondary_link": 0.075,
    "tertiary": 0.08,
    "tertiary_link": 0.08,
    "unclassified": 0.09,
    "residential": 0.095,
    "living_street": 0.10,
    "service": 0.10,
    "track": 0.12,
    "path": 0.14,
}

#: Default maximum allowable carriageway cross-slope (rise / run) on hillside road quads.
DEFAULT_CROSS_SLOPE_LIMIT: float = 0.06

#: Default bridge approach ramp maximum grade (rise / run).
DEFAULT_BRIDGE_RAMP_GRADE: float = 0.05

#: Default road-edge verge physics policy:
#: - ``"bounded_verge"``: exact SW-quad carriageway intersection paints ``RoadVerge``
#:   strictly on boundary quads intersecting the carriageway interior (zero non-road lawn bloat).
#: - ``"hybrid_ribbon"``: on coarse grids (>= 2 m), suppresses ``RoadVerge`` on narrow-street
#:   boundary quads that are >50% visual grass and flags those corridors for exact-width
#:   ``Colmesh-1`` physical collision ribbon export.
#: - ``"off"``: legacy vertex-only carriageway painting (no ``RoadVerge``).
DEFAULT_VERGE_POLICY: str = "bounded_verge"
VALID_VERGE_POLICIES = frozenset({"bounded_verge", "hybrid_ribbon", "off"})

#: Material name bound to optional ``Colmesh-1`` physical road collision ribbons.
ROAD_COLLIDER_MATERIAL: str = "rusng_road_col_asphalt"


class DemSampler(Protocol):
    """The DEM interface the terrain builder depends on.

    :class:`ivanovo2beam.terrain.dem.DemReader` satisfies this. Depending on the
    protocol rather than the concrete class keeps the builder testable with a
    synthetic elevation model and independent of which dataset is configured.
    """

    def sample_array(self, lons: Any, lats: Any) -> NDArray[np.float64]:
        """Return bilinear elevations in metres for arrays of WGS84 points."""
        ...


@dataclass(slots=True)
class RoadCorridor:
    """A road centreline plus the shape of the ground it needs.

    Attributes:
        points: ``(n, 2)`` array of world ``(x, y)`` centreline vertices.
        half_width_m: Half the carriageway width. The surface is flat across it.
        corridor_half_width_m: Half-width of the graded corridor, including
            shoulders. Beyond this the terrain is untouched.
        priority: Junction precedence. Where corridors overlap, the higher
            priority road dominates the resulting surface elevation.
        surface_z: Optional pre-computed longitudinal profile in metres. When
            ``None`` the builder derives one from the DEM.
        grade_terrain: Set ``False`` for bridges and tunnels, which must not
            flatten the ground beneath them.
        material_key: Terrain material painted on the carriageway.
        shoulder_material_key: Terrain material painted on the shoulders.
        key: Stable identifier, used in diagnostics.
    """

    points: NDArray[np.float64]
    half_width_m: float
    corridor_half_width_m: float
    priority: int = 0
    surface_z: NDArray[np.float64] | None = None
    grade_terrain: bool = True
    material_key: str = "Asphalt"
    shoulder_material_key: str = "Grass"
    key: str = ""
    highway: str = ""
    name: str = ""
    max_grade: float | None = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"corridor points must be (n, 2), got {pts.shape}")
        if pts.shape[0] < 2:
            raise ValueError(f"a corridor needs at least 2 points, got {pts.shape[0]}")
        if self.half_width_m <= 0:
            raise ValueError(f"half_width_m must be positive, got {self.half_width_m}")
        if self.corridor_half_width_m < self.half_width_m:
            raise ValueError(
                f"corridor_half_width_m ({self.corridor_half_width_m}) must be at least "
                f"half_width_m ({self.half_width_m})"
            )
        self.points = pts
        if self.surface_z is not None:
            z = np.asarray(self.surface_z, dtype=np.float64)
            if z.shape != (pts.shape[0],):
                raise ValueError(f"surface_z must have {pts.shape[0]} entries, got {z.shape}")
            self.surface_z = z

    @property
    def length_m(self) -> float:
        """Centreline length in metres."""
        deltas = np.diff(self.points, axis=0)
        return float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())


@dataclass(slots=True)
class TerrainBuild:
    """The result of building one terrain grid.

    Attributes:
        elevations: ``(n, n)`` float64 elevations in metres above sea level.
        layers: ``(n, n)`` uint8 material indices into :attr:`materials`.
        materials: Material keys, indexed by :attr:`layers`.
        base_z: World Z corresponding to stored height 0, in metres.
        max_height: Vertical range in metres.
        origin_x: World X of the grid's minimum corner.
        origin_y: World Y of the grid's minimum corner.
        cell_size_m: Ground spacing between vertices in metres.
        graded_cells: Number of cells whose elevation a road corridor changed.
        stats: Extra diagnostics for logging and metadata.
    """

    elevations: NDArray[np.float64]
    layers: NDArray[np.uint8]
    materials: tuple[str, ...]
    base_z: float
    max_height: float
    origin_x: float
    origin_y: float
    cell_size_m: float
    graded_cells: int = 0
    stats: dict[str, Any] = field(default_factory=dict)
    satellite_image: str | None = None
    bridge_profiles: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = field(default_factory=dict)

    @property
    def grid_size(self) -> int:
        """Vertices per side."""
        return int(self.elevations.shape[0])

    @property
    def extent_m(self) -> float:
        """Ground extent of the grid in metres."""
        return (self.grid_size - 1) * self.cell_size_m

    def to_terrain_file(self) -> TerrainFile:
        """Quantise this build into a BeamNG :class:`TerrainFile`."""
        return TerrainFile.from_elevations(
            self.elevations,
            self.layers,
            self.materials,
            base_z=self.base_z,
            max_height=self.max_height,
        )


# ---------------------------------------------------------------------------
# DEM sampling onto the grid
# ---------------------------------------------------------------------------


def sample_dem_onto_grid(
    dem: DemSampler,
    projection: RegionProjection,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
    *,
    block_rows: int = 128,
) -> NDArray[np.float64]:
    """Sample a DEM onto the world grid.

    Works in row blocks so peak memory stays small while avoiding per-row
    projection and raster-window overhead on 2048+ grids.

    Args:
        dem: Elevation source.
        projection: World plane transform.
        origin_x: World X of the grid's minimum corner.
        origin_y: World Y of the grid's minimum corner.
        grid_size: Vertices per side.
        cell_size_m: Ground spacing in metres.
        block_rows: Number of rows sampled per DEM batch.

    Returns:
        ``(grid_size, grid_size)`` float64 elevations in metres, indexed
        ``[row, col]`` with row 0 at the southern edge.
    """
    x_vector = origin_x + np.arange(grid_size, dtype=np.float64) * cell_size_m
    y_vector = origin_y + np.arange(grid_size, dtype=np.float64) * cell_size_m
    out = np.empty((grid_size, grid_size), dtype=np.float64)
    step = max(1, block_rows)
    for row_start in range(0, grid_size, step):
        row_end = min(grid_size, row_start + step)
        rows = row_end - row_start
        xs = np.broadcast_to(x_vector[None, :], (rows, grid_size)).ravel()
        ys = np.broadcast_to(y_vector[row_start:row_end, None], (rows, grid_size)).ravel()
        lons, lats = projection.world_to_geo_array(xs, ys)
        samples = np.asarray(dem.sample_array(lons, lats), dtype=np.float64)
        out[row_start:row_end, :] = samples.reshape(rows, grid_size)
    return out


# ---------------------------------------------------------------------------
# Road profile derivation
# ---------------------------------------------------------------------------


def resample_polyline(
    points: NDArray[np.float64],
    step_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Resample a polyline at a near-uniform arc length.

    Args:
        points: ``(n, 2)`` vertex array.
        step_m: Target spacing between output points in metres.

    Returns:
        ``(resampled_points, source_arc_lengths)`` where the second array gives,
        for each resampled point, its arc length along the original polyline.

    Raises:
        ValueError: If ``step_m`` is not positive.
    """
    if step_m <= 0:
        raise ValueError(f"step_m must be positive, got {step_m}")
    deltas = np.diff(points, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    total = float(cumulative[-1])
    if total <= 0:
        return points[:1].copy(), np.zeros(1)

    n_steps = max(2, math.ceil(total / step_m) + 1)
    targets = np.linspace(0.0, total, n_steps)
    xs = np.interp(targets, cumulative, points[:, 0])
    ys = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack((xs, ys)), targets


def smooth_profile(z: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Smooth a longitudinal profile with a centred moving average.

    Edges are handled by shrinking the window rather than padding, so the ends
    of a road are not pulled towards an invented elevation.

    Args:
        z: Profile samples.
        window: Odd window length in samples. Values below 3 return a copy.

    Returns:
        The smoothed profile, same length as ``z``.
    """
    if window < 3 or z.size < 3:
        return z.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(z, half, mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


def infer_highway_from_priority(priority: int) -> str | None:
    """Infer an approximate OSM highway class from a corridor's ``priority``.

    Matches :data:`ivanovo2beam.config.DEFAULT_ROAD_CLASSES` priorities so
    callers that construct :class:`RoadCorridor` without an explicit ``highway``
    string still benefit from realistic per-class grade limits. Returns ``None``
    for default/unspecified priority ``<= 0``.
    """
    p = int(priority)
    if p <= 0:
        return None
    if p >= 95:
        return "motorway"
    if p >= 85:
        return "trunk"
    if p >= 75:
        return "primary"
    if p >= 65:
        return "secondary"
    if p >= 55:
        return "tertiary"
    if p >= 48:
        return "unclassified"
    if p >= 42:
        return "residential"
    if p >= 35:
        return "living_street"
    if p >= 25:
        return "service"
    if p >= 15:
        return "track"
    return "path"


def resolve_corridor_max_grade(
    corridor: RoadCorridor,
    *,
    max_grade: float = 0.12,
    max_grade_by_class: Mapping[str, float] | None = None,
    road_settings: Any | None = None,
) -> float:
    """Resolve the effective maximum longitudinal grade for ``corridor``.

    Precedence:
    1. Explicit ``corridor.max_grade`` when set.
    2. Explicit ``max_grade_by_class`` mapping (or ``road_settings.max_grade_by_class``).
    3. :data:`DEFAULT_MAX_GRADE_BY_CLASS` capped by ``max_grade`` when a highway
       class is known or inferable from ``corridor.priority > 0``.
    4. Fallback ``max_grade``.
    """
    if corridor.max_grade is not None and corridor.max_grade > 0.0:
        return float(corridor.max_grade)

    cfg_map = getattr(road_settings, "max_grade_by_class", None) if road_settings is not None else None
    explicit_map = max_grade_by_class if max_grade_by_class is not None else cfg_map
    hw = corridor.highway.strip().lower() if corridor.highway else ""
    if not hw:
        hw = infer_highway_from_priority(corridor.priority) or ""

    if explicit_map is not None and hw and hw in explicit_map:
        val = float(explicit_map[hw])
        if val > 0.0:
            return val
    if hw and hw in DEFAULT_MAX_GRADE_BY_CLASS:
        return min(float(DEFAULT_MAX_GRADE_BY_CLASS[hw]), float(max_grade))
    return float(max_grade)


def enforce_max_grade_variable(
    z: NDArray[np.float64],
    seg_ds: NDArray[np.float64],
    max_grade: float,
    *,
    pin_start: float | None = None,
    pin_end: float | None = None,
) -> NDArray[np.float64]:
    """Clamp a variable-spacing longitudinal profile so every segment obeys ``max_grade``.

    Args:
        z: ``(n,)`` elevations in metres.
        seg_ds: ``(n - 1,)`` horizontal distances between consecutive vertices.
        max_grade: Maximum absolute rise/run gradient.
        pin_start: Optional locked elevation for ``z[0]``.
        pin_end: Optional locked elevation for ``z[-1]``.

    Returns:
        A new grade-limited elevation array respecting any pinned endpoints.
    """
    if max_grade <= 0.0:
        raise ValueError(f"max_grade must be positive, got {max_grade}")
    out = np.asarray(z, dtype=np.float64).copy()
    n = out.size
    if n < 2:
        if n == 1 and pin_start is not None:
            out[0] = float(pin_start)
        elif n == 1 and pin_end is not None:
            out[0] = float(pin_end)
        return out

    ds = np.maximum(np.asarray(seg_ds, dtype=np.float64), 0.0)
    if ds.shape != (n - 1,):
        raise ValueError(f"seg_ds must have {n - 1} entries, got {ds.shape}")

    eff_g = float(max_grade)
    total_len = float(ds.sum())
    if pin_start is not None and pin_end is not None and total_len > 1e-6:
        chord_g = abs(float(pin_end) - float(pin_start)) / total_len
        if chord_g > eff_g:
            eff_g = chord_g + 1e-9

    limits = eff_g * ds

    def _fwd(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        res = arr.copy()
        for i in range(1, n):
            lim = float(limits[i - 1])
            lo = res[i - 1] - lim
            hi = res[i - 1] + lim
            if res[i] < lo:
                res[i] = lo
            elif res[i] > hi:
                res[i] = hi
        return res

    def _bwd(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        res = arr.copy()
        for i in range(n - 2, -1, -1):
            lim = float(limits[i])
            lo = res[i + 1] - lim
            hi = res[i + 1] + lim
            if res[i] < lo:
                res[i] = lo
            elif res[i] > hi:
                res[i] = hi
        return res

    if pin_start is not None and pin_end is None:
        # Preserve far-end where feasible, then propagate strictly outward from pin_start.
        out = _bwd(out)
        out[0] = float(pin_start)
        out = _fwd(out)
        out[0] = float(pin_start)
        return out

    if pin_end is not None and pin_start is None:
        out = _fwd(out)
        out[-1] = float(pin_end)
        out = _bwd(out)
        out[-1] = float(pin_end)
        return out

    if pin_start is not None and pin_end is not None:
        # Both endpoints pinned: intersect forward cone from pin_start and backward cone from pin_end.
        out[0] = float(pin_start)
        out[-1] = float(pin_end)
        cum = np.concatenate(([0.0], np.cumsum(limits)))
        tot_lim = float(cum[-1])
        z_a = float(pin_start)
        z_b = float(pin_end)
        lo_env = np.maximum(z_a - cum, z_b - (tot_lim - cum))
        hi_env = np.minimum(z_a + cum, z_b + (tot_lim - cum))
        mid_env = 0.5 * (lo_env + hi_env)
        out = np.clip(out, np.minimum(lo_env, mid_env), np.maximum(hi_env, mid_env))
        # Symmetric pass inside feasible envelope keeps both pins exact.
        fb = _bwd(_fwd(out))
        bf = _fwd(_bwd(out))
        out = 0.5 * (fb + bf)
        out[0] = z_a
        out[-1] = z_b
        return out

    # Unlocked corridor: symmetric average of forward-backward and backward-forward
    # stays strictly inside the convex Lipschitz ball without directional bias.
    fb = _bwd(_fwd(out))
    bf = _fwd(_bwd(out))
    return 0.5 * (fb + bf)


def enforce_max_grade(
    z: NDArray[np.float64],
    spacing_m: float,
    max_grade: float,
) -> NDArray[np.float64]:
    """Clamp a profile so no segment exceeds a maximum gradient.

    Runs a forward pass then a backward pass, each limiting the change between
    neighbouring samples. This is the standard earthworks construction: the
    result is the closest profile to the input that never exceeds the grade,
    and it is the reason terrain elevation is *locally* adjusted rather than
    globally destroyed.

    Args:
        z: Profile elevations in metres.
        spacing_m: Distance between consecutive samples in metres.
        max_grade: Maximum absolute gradient (rise over run).

    Returns:
        A new, grade-limited profile.

    Raises:
        ValueError: If ``spacing_m`` or ``max_grade`` are not positive.
    """
    if spacing_m <= 0:
        raise ValueError(f"spacing_m must be positive, got {spacing_m}")
    if max_grade <= 0:
        raise ValueError(f"max_grade must be positive, got {max_grade}")
    limit = max_grade * spacing_m
    out = z.astype(np.float64, copy=True)
    for i in range(1, out.size):
        out[i] = min(max(out[i], out[i - 1] - limit), out[i - 1] + limit)
    for i in range(out.size - 2, -1, -1):
        out[i] = min(max(out[i], out[i + 1] - limit), out[i + 1] + limit)
    return out


def _sample_dem_world(
    dem: DemSampler,
    projection: RegionProjection,
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sample world ``(xs, ys)`` elevations from ``dem`` and interpolate any NaN gaps."""
    if hasattr(dem, "sample_world_array"):
        raw = np.asarray(dem.sample_world_array(xs, ys), dtype=np.float64)
    else:
        lons, lats = projection.world_to_geo_array(xs, ys)
        raw = np.asarray(dem.sample_array(lons, lats), dtype=np.float64)

    if not np.all(np.isfinite(raw)):
        finite = np.isfinite(raw)
        if not finite.any():
            raise ValueError("DEM returned no finite elevations along a road centreline")
        indices = np.arange(raw.size)
        raw = np.interp(indices, indices[finite], raw[finite])
    return raw


def derive_road_profile(
    dem: DemSampler,
    projection: RegionProjection,
    points: NDArray[np.float64],
    *,
    sample_step_m: float = 5.0,
    smooth_window_m: float = 120.0,
    max_grade: float = 0.12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Derive a smooth, drivable longitudinal profile for a centreline.

    The raw DEM along a road is noisy at the road's own scale; sampling it
    directly would give the player a washboard. The profile is therefore
    resampled, smoothed over a distance comparable to a real vertical curve,
    and finally grade-limited using the exact resampled segment lengths.

    Args:
        dem: Elevation source.
        projection: World plane transform.
        points: ``(n, 2)`` centreline vertices in world metres.
        sample_step_m: Resampling spacing in metres.
        smooth_window_m: Moving-average window length in metres.
        max_grade: Maximum permitted gradient.

    Returns:
        ``(resampled_points, profile_z)``; the points correspond one-to-one with
        the returned elevations.
    """
    resampled, _ = resample_polyline(points, sample_step_m)
    raw = _sample_dem_world(dem, projection, resampled[:, 0], resampled[:, 1])

    if resampled.shape[0] < 2:
        return resampled, raw

    seg_ds = np.hypot(np.diff(resampled[:, 0]), np.diff(resampled[:, 1]))
    actual_step = float(seg_ds.mean()) if seg_ds.size and float(seg_ds.mean()) > 1e-6 else float(sample_step_m)
    window = max(3, round(smooth_window_m / actual_step))
    smoothed = smooth_profile(raw, window)
    limited = enforce_max_grade_variable(smoothed, seg_ds, max_grade)
    return resampled, limited


def chain_and_derive_road_profiles(
    dem: DemSampler,
    projection: RegionProjection,
    corridors: Sequence[RoadCorridor],
    *,
    sample_step_m: float = 5.0,
    smooth_window_m: float = 120.0,
    max_grade: float = 0.12,
    max_grade_by_class: Mapping[str, float] | None = None,
    road_settings: Any | None = None,
    collinear_dot: float = 0.70,
) -> dict[str, int]:
    """Chain-connect contiguous same-name/same-class corridors before longitudinal smoothing.

    Short 15-40 m OSM road segments smoothed independently collapse to local DEM
    means and create sawtooth staircases at every way boundary. Chaining collinear
    same-class/same-name segments into continuous polylines lets the vertical-curve
    filter span across way splits and guarantees exact Z & slope continuity at
    chained junctions, while honouring per-class ``max_grade_by_class`` limits.
    """
    targets = [
        (idx, c)
        for idx, c in enumerate(corridors)
        if c.grade_terrain and c.surface_z is None and c.points.shape[0] >= 2
    ]
    if not targets:
        return {"chains": 0, "chained_corridors": 0}

    def _end_key(pt: NDArray[np.float64]) -> tuple[int, int]:
        return (round(float(pt[0]) * 2.0), round(float(pt[1]) * 2.0))

    def _outward_unit(pts: NDArray[np.float64], at_end: bool) -> tuple[float, float]:
        # Direction pointing INTO the corridor away from the endpoint
        if at_end:
            for i in range(pts.shape[0] - 2, -1, -1):
                dx = float(pts[i, 0] - pts[-1, 0])
                dy = float(pts[i, 1] - pts[-1, 1])
                norm = math.hypot(dx, dy)
                if norm > 1e-4:
                    return (dx / norm, dy / norm)
        else:
            for i in range(1, pts.shape[0]):
                dx = float(pts[i, 0] - pts[0, 0])
                dy = float(pts[i, 1] - pts[0, 1])
                norm = math.hypot(dx, dy)
                if norm > 1e-4:
                    return (dx / norm, dy / norm)
        return (0.0, 0.0)

    def _compatible(a: RoadCorridor, b: RoadCorridor) -> bool:
        hw_a = a.highway.strip().lower() if a.highway else ""
        hw_b = b.highway.strip().lower() if b.highway else ""
        if hw_a and hw_b:
            if hw_a != hw_b:
                return False
        elif a.priority != b.priority:
            return False
        name_a = a.name.strip().lower() if a.name else ""
        name_b = b.name.strip().lower() if b.name else ""
        return not (name_a and name_b and name_a != name_b)

    # Build endpoint lookup: key -> list of (local_idx, at_end, ux, uy)
    endpoints: dict[tuple[int, int], list[tuple[int, bool, float, float]]] = {}
    for l_idx, (_orig_idx, c) in enumerate(targets):
        ks = _end_key(c.points[0])
        ke = _end_key(c.points[-1])
        if ks == ke:
            continue
        ux0, uy0 = _outward_unit(c.points, False)
        ux1, uy1 = _outward_unit(c.points, True)
        endpoints.setdefault(ks, []).append((l_idx, False, ux0, uy0))
        endpoints.setdefault(ke, []).append((l_idx, True, ux1, uy1))

    # Match best collinear pairs at each junction node so chains are disjoint simple paths.
    # link[(l_idx, at_end)] = (other_l_idx, other_at_end)
    links: dict[tuple[int, bool], tuple[int, bool]] = {}
    for arms in endpoints.values():
        if len(arms) < 2:
            continue
        candidates: list[tuple[float, int, int]] = []
        for i in range(len(arms)):
            li, _ei, uxi, uyi = arms[i]
            ci = targets[li][1]
            for j in range(i + 1, len(arms)):
                lj, _ej, uxj, uyj = arms[j]
                if li == lj:
                    continue
                cj = targets[lj][1]
                if not _compatible(ci, cj):
                    continue
                # Two arms continuing straight through a shared node point in OPPOSITE
                # directions away from the node, so dot(u_i, u_j) <= -collinear_dot.
                align = -(uxi * uxj + uyi * uyj)
                if align >= collinear_dot:
                    candidates.append((align, i, j))
        candidates.sort(key=lambda item: item[0], reverse=True)
        used_arm: set[int] = set()
        for _align, i, j in candidates:
            if i in used_arm or j in used_arm:
                continue
            li, ei, _, _ = arms[i]
            lj, ej, _, _ = arms[j]
            if (li, ei) in links or (lj, ej) in links:
                continue
            links[(li, ei)] = (lj, ej)
            links[(lj, ej)] = (li, ei)
            used_arm.add(i)
            used_arm.add(j)

    visited: set[int] = set()
    chains_built = 0
    chained_corridors = 0

    def _walk_chain(start_l: int, start_from_end: bool) -> list[tuple[int, bool]]:
        # Returns ordered list of (l_idx, reversed_flag)
        chain: list[tuple[int, bool]] = []
        cur = start_l
        enter_at_end = start_from_end
        while cur not in visited:
            visited.add(cur)
            rev = enter_at_end  # entering at end means we traverse end -> start
            chain.append((cur, rev))
            exit_at_end = not enter_at_end
            nxt = links.get((cur, exit_at_end))
            if nxt is None:
                break
            cur, enter_at_end = nxt
        return chain

    all_chains: list[list[tuple[int, bool]]] = []
    # First walk open chains starting from terminal endpoints (degree <= 1 in link graph)
    for l_idx in range(len(targets)):
        if l_idx in visited:
            continue
        has_start_link = (l_idx, False) in links
        has_end_link = (l_idx, True) in links
        if not has_start_link:
            all_chains.append(_walk_chain(l_idx, False))
        elif not has_end_link:
            all_chains.append(_walk_chain(l_idx, True))
    # Then walk any remaining closed loops
    for l_idx in range(len(targets)):
        if l_idx not in visited:
            all_chains.append(_walk_chain(l_idx, False))

    for chain in all_chains:
        chains_built += 1
        if len(chain) == 1:
            l_idx, _ = chain[0]
            c = targets[l_idx][1]
            c_grade = resolve_corridor_max_grade(
                c,
                max_grade=max_grade,
                max_grade_by_class=max_grade_by_class,
                road_settings=road_settings,
            )
            pts, prof = derive_road_profile(
                dem,
                projection,
                c.points,
                sample_step_m=sample_step_m,
                smooth_window_m=smooth_window_m,
                max_grade=c_grade,
            )
            c.points = pts
            c.surface_z = prof
            continue

        chained_corridors += len(chain)
        # Resample each constituent corridor individually so every original junction vertex is preserved
        piece_pts: list[NDArray[np.float64]] = []
        piece_slices: list[tuple[int, int, bool]] = []
        chain_grades: list[float] = []
        concat_chunks: list[NDArray[np.float64]] = []
        cursor = 0
        for pos, (l_idx, rev) in enumerate(chain):
            c = targets[l_idx][1]
            chain_grades.append(
                resolve_corridor_max_grade(
                    c,
                    max_grade=max_grade,
                    max_grade_by_class=max_grade_by_class,
                    road_settings=road_settings,
                )
            )
            pts_res, _ = resample_polyline(c.points, sample_step_m)
            ordered = pts_res[::-1].copy() if rev else pts_res
            piece_pts.append(ordered)
            if pos == 0:
                start_i = 0
                concat_chunks.append(ordered)
                cursor = ordered.shape[0]
            else:
                # Share the junction point with the previous piece
                start_i = cursor - 1
                if ordered.shape[0] > 1:
                    concat_chunks.append(ordered[1:])
                    cursor += ordered.shape[0] - 1
            piece_slices.append((start_i, cursor, rev))

        chain_pts = np.vstack(concat_chunks)
        deltas = np.diff(chain_pts, axis=0)
        chain_ds = np.hypot(deltas[:, 0], deltas[:, 1])
        chain_s = np.concatenate(([0.0], np.cumsum(chain_ds)))
        total_s = float(chain_s[-1])
        eff_chain_grade = min(chain_grades)

        if total_s <= 1e-6 or chain_pts.shape[0] < 2:
            raw_z = _sample_dem_world(dem, projection, chain_pts[:, 0], chain_pts[:, 1])
            chain_z = raw_z
        else:
            # Smooth on a uniform arc-length grid across the full chain so short 15 m ways
            # inherit the same metric vertical-curve filter as long ways.
            n_u = max(2, math.ceil(total_s / sample_step_m) + 1)
            u_s = np.linspace(0.0, total_s, n_u)
            u_x = np.interp(u_s, chain_s, chain_pts[:, 0])
            u_y = np.interp(u_s, chain_s, chain_pts[:, 1])
            raw_u = _sample_dem_world(dem, projection, u_x, u_y)
            u_step = total_s / (n_u - 1)
            win = max(3, round(smooth_window_m / max(1e-3, u_step)))
            smooth_u = smooth_profile(raw_u, win)
            lim_u = enforce_max_grade_variable(smooth_u, np.diff(u_s), eff_chain_grade)
            chain_z = np.interp(chain_s, u_s, lim_u)
            chain_z = enforce_max_grade_variable(chain_z, chain_ds, eff_chain_grade)

        for (l_idx, _), (s_lo, s_hi, rev) in zip(chain, piece_slices, strict=True):
            c = targets[l_idx][1]
            sub_pts = chain_pts[s_lo:s_hi].copy()
            sub_z = chain_z[s_lo:s_hi].copy()
            if rev:
                sub_pts = sub_pts[::-1].copy()
                sub_z = sub_z[::-1].copy()
            c.points = sub_pts
            c.surface_z = sub_z

    return {"chains": chains_built, "chained_corridors": chained_corridors}


# ---------------------------------------------------------------------------
# Corridor grading
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, value: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hermite smoothstep, clamped to ``[0, 1]``."""
    if edge1 <= edge0:
        return np.where(np.asarray(value, dtype=np.float64) > edge0, 1.0, 0.0)
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pin_junction_profiles(
    corridors: Sequence[RoadCorridor],
    *,
    ramp_m: float = 40.0,
    through_cos: float = -0.7,
    fork_cos: float = 0.7,
) -> int:
    """Pin shared road intersection endpoints to a unified grade-consistent Z.

    When two opposing arms form a through road (``dot <= through_cos``), the
    through road retains its elevation and side arms bend smoothly into it over
    ``ramp_m``. Otherwise meeting arms converge on a priority-weighted consensus
    elevation. Bridgehead ramp abutment ends (``ramp_*``) stay locked.

    Adapted from MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    active = [c for c in corridors if c.grade_terrain and c.surface_z is not None and c.points.shape[0] >= 2]
    if len(active) < 2:
        return 0

    def _key(pt: NDArray[np.float64]) -> tuple[int, int]:
        return (round(float(pt[0]) * 2.0), round(float(pt[1]) * 2.0))

    def _cum_len(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        return np.concatenate(([0.0], np.cumsum(d)))

    def _outward_dir(pts: NDArray[np.float64], cum: NDArray[np.float64], at_end: bool) -> tuple[float, float]:
        n_pts = pts.shape[0]
        i0 = n_pts - 1 if at_end else 0
        step = -1 if at_end else 1
        i = i0
        while 0 <= i + step < n_pts and abs(float(cum[i] - cum[i0])) < 10.0:
            i += step
        dx = float(pts[i, 0] - pts[i0, 0])
        dy = float(pts[i, 1] - pts[i0, 1])
        norm = math.hypot(dx, dy)
        return (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 0.0)

    cums = [_cum_len(c.points) for c in active]
    arms_by_key: dict[tuple[int, int], list[tuple[int, bool, float, float]]] = {}
    for idx, c in enumerate(active):
        k_start = _key(c.points[0])
        k_end = _key(c.points[-1])
        if k_start == k_end:
            continue
        dx0, dy0 = _outward_dir(c.points, cums[idx], False)
        dx1, dy1 = _outward_dir(c.points, cums[idx], True)
        arms_by_key.setdefault(k_start, []).append((idx, False, dx0, dy0))
        arms_by_key.setdefault(k_end, []).append((idx, True, dx1, dy1))

    pinned = 0
    for arms in arms_by_key.values():
        if len(arms) < 2:
            continue

        # Identify opposing through-road arms if 3+ arms meet
        through_indices: set[int] = set()
        if len(arms) >= 3:
            for a in range(len(arms)):
                for b in range(a + 1, len(arms)):
                    dot = arms[a][2] * arms[b][2] + arms[a][3] * arms[b][3]
                    if dot <= through_cos:
                        through_indices.add(a)
                        through_indices.add(b)

        ref_pool = [arms[i] for i in through_indices] if through_indices and len(through_indices) < len(arms) else arms

        w_sum = 0.0
        z_sum = 0.0
        for c_idx, at_end, _, _ in ref_pool:
            c = active[c_idx]
            assert c.surface_z is not None
            w = 1.0 + max(0, c.priority) / 50.0
            z_end = float(c.surface_z[-1] if at_end else c.surface_z[0])
            w_sum += w
            z_sum += w * z_end
        if w_sum <= 0.0:
            continue
        consensus_z = z_sum / w_sum

        for c_idx, at_end, _dx, _dy in arms:
            c = active[c_idx]
            assert c.surface_z is not None
            # Keep bridge-facing portal end of bridgehead ramps pinned to deck_z
            if c.key.startswith("ramp_start_") and at_end:
                continue
            if c.key.startswith("ramp_end_") and not at_end:
                continue

            cum = cums[c_idx]
            total_len = float(cum[-1])
            eff_ramp = min(ramp_m, total_len * 0.5)
            if eff_ramp <= 1e-3:
                continue

            z_arr = c.surface_z
            n_pts = z_arr.size
            if at_end:
                delta = consensus_z - float(z_arr[-1])
                if abs(delta) < 1e-4:
                    continue
                for i in range(n_pts - 1, -1, -1):
                    f = 1.0 - (total_len - float(cum[i])) / eff_ramp
                    if f <= 0.0:
                        break
                    z_arr[i] += delta * f
            else:
                delta = consensus_z - float(z_arr[0])
                if abs(delta) < 1e-4:
                    continue
                for i in range(n_pts):
                    f = 1.0 - float(cum[i]) / eff_ramp
                    if f <= 0.0:
                        break
                    z_arr[i] += delta * f
            pinned += 1

    # Phase 2: Pin mid-way T-junction stems where a corridor's endpoint lands on
    # another corridor's interior (rather than sharing an endpoint). Two passes let
    # chained side-street junctions propagate cleanly.
    geoms = [LineString(c.points[:, :2]) for c in active]
    tree = STRtree(geoms)
    mates_by_key: dict[tuple[int, int], set[int]] = {
        k: {item[0] for item in items} for k, items in arms_by_key.items()
    }
    t_snap_m = 2.5

    for _pass in range(2):
        pass_pinned = 0
        for c_idx, c in enumerate(active):
            assert c.surface_z is not None
            pts_c = c.points
            cum = cums[c_idx]
            total_len = float(cum[-1])
            eff_ramp = min(ramp_m, total_len * 0.85)
            if eff_ramp <= 1e-3:
                continue

            for at_end in (False, True):
                if c.key.startswith("ramp_start_") and at_end:
                    continue
                if c.key.startswith("ramp_end_") and not at_end:
                    continue

                px = float(pts_c[-1, 0] if at_end else pts_c[0, 0])
                py = float(pts_c[-1, 1] if at_end else pts_c[0, 1])
                k_pt = _key(pts_c[-1] if at_end else pts_c[0])
                mates = mates_by_key.get(k_pt, set())
                is_dangling = len(arms_by_key.get(k_pt, ())) <= 1

                best_choice: tuple[int, float, float] | None = None
                for cand in tree.query(Point(px, py).buffer(t_snap_m)):
                    o_idx = int(cand)
                    if o_idx == c_idx or o_idx in mates:
                        continue
                    other = active[o_idx]
                    assert other.surface_z is not None
                    if not is_dangling and other.priority <= c.priority:
                        continue

                    opts = other.points
                    p0 = opts[:-1]
                    p1 = opts[1:]
                    seg = p1 - p0
                    l2 = seg[:, 0] ** 2 + seg[:, 1] ** 2
                    safe_l2 = np.where(l2 > 1e-9, l2, 1.0)
                    t = np.clip(((px - p0[:, 0]) * seg[:, 0] + (py - p0[:, 1]) * seg[:, 1]) / safe_l2, 0.0, 1.0)
                    t = np.where(l2 > 1e-9, t, 0.0)
                    dx = p0[:, 0] + t * seg[:, 0] - px
                    dy = p0[:, 1] + t * seg[:, 1] - py
                    d2 = dx * dx + dy * dy
                    j = int(np.argmin(d2))
                    dist = math.sqrt(float(d2[j]))
                    if dist > t_snap_m:
                        continue

                    target_z = float(other.surface_z[j] + t[j] * (other.surface_z[j + 1] - other.surface_z[j]))
                    score = (int(other.priority), -dist)
                    if best_choice is None or score > (best_choice[0], best_choice[1]):
                        best_choice = (int(other.priority), -dist, target_z)

                if best_choice is None:
                    continue

                target_z = best_choice[2]
                z_arr = c.surface_z
                n_pts = z_arr.size
                if at_end:
                    delta = target_z - float(z_arr[-1])
                    if abs(delta) < 1e-4:
                        continue
                    for i in range(n_pts - 1, -1, -1):
                        d = total_len - float(cum[i])
                        if d >= eff_ramp:
                            break
                        w = 0.5 * (1.0 + math.cos(math.pi * d / eff_ramp))
                        z_arr[i] += delta * w
                else:
                    delta = target_z - float(z_arr[0])
                    if abs(delta) < 1e-4:
                        continue
                    for i in range(n_pts):
                        d = float(cum[i])
                        if d >= eff_ramp:
                            break
                        w = 0.5 * (1.0 + math.cos(math.pi * d / eff_ramp))
                        z_arr[i] += delta * w
                pinned += 1
                pass_pinned += 1

        if pass_pinned == 0:
            break

    return pinned


def relax_network_grades(
    corridors: Sequence[RoadCorridor],
    *,
    max_grade: float = 0.12,
    max_grade_by_class: Mapping[str, float] | None = None,
    road_settings: Any | None = None,
    pinned_keys: Mapping[tuple[int, int], float] | None = None,
    max_iterations: int = 24,
    tol: float = 1e-4,
    through_cos: float = -0.7,
    t_snap_m: float = 2.5,
) -> dict[str, Any]:
    """Iteratively relax longitudinal grades across a connected road network.

    Re-runs variable-spacing grade clamping (:func:`enforce_max_grade_variable`)
    across all active ground corridors while keeping shared junction endpoints
    and mid-way T-junction stems unified, and propagating hard-pinned elevations
    (such as bridge deck portals in ``pinned_keys``) outward along connected
    approaches so junction pinning and bridge decks never create 15-25% ramps.
    """
    active = [c for c in corridors if c.grade_terrain and c.surface_z is not None and c.points.shape[0] >= 2]
    if not active:
        return {
            "iterations": 0,
            "max_grade_before": 0.0,
            "max_grade_after": 0.0,
            "clamped_corridors": 0,
        }

    def _pt_key(pt: NDArray[np.float64]) -> tuple[int, int]:
        return (round(float(pt[0]) * 2.0), round(float(pt[1]) * 2.0))

    def _seg_ds(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        d = np.diff(pts[:, :2], axis=0)
        return np.hypot(d[:, 0], d[:, 1])

    def _outward_dir(pts: NDArray[np.float64], cum: NDArray[np.float64], at_end: bool) -> tuple[float, float]:
        n_pts = pts.shape[0]
        i0 = n_pts - 1 if at_end else 0
        step = -1 if at_end else 1
        i = i0
        while 0 <= i + step < n_pts and abs(float(cum[i] - cum[i0])) < 10.0:
            i += step
        dx = float(pts[i, 0] - pts[i0, 0])
        dy = float(pts[i, 1] - pts[i0, 1])
        norm = math.hypot(dx, dy)
        return (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 0.0)

    def _network_max_grade(items: Sequence[RoadCorridor], ds_list: list[NDArray[np.float64]]) -> float:
        peak = 0.0
        for c, ds in zip(items, ds_list, strict=True):
            assert c.surface_z is not None
            valid = ds > 1e-4
            if valid.any():
                g = float(np.max(np.abs(np.diff(c.surface_z)[valid]) / ds[valid]))
                if g > peak:
                    peak = g
        return peak

    ds_list = [_seg_ds(c.points) for c in active]
    cums = [np.concatenate(([0.0], np.cumsum(ds))) for ds in ds_list]
    limits = [
        resolve_corridor_max_grade(
            c,
            max_grade=max_grade,
            max_grade_by_class=max_grade_by_class,
            road_settings=road_settings,
        )
        for c in active
    ]
    pins: dict[tuple[int, int], float] = dict(pinned_keys) if pinned_keys else {}

    # Preserve bridge-facing portal ends of bridgehead ramps automatically
    for c in active:
        assert c.surface_z is not None
        if c.key.startswith("ramp_start_"):
            pins.setdefault(_pt_key(c.points[-1]), float(c.surface_z[-1]))
        elif c.key.startswith("ramp_end_"):
            pins.setdefault(_pt_key(c.points[0]), float(c.surface_z[0]))

    max_before = _network_max_grade(active, ds_list)

    # Index shared endpoint junctions
    arms_by_key: dict[tuple[int, int], list[tuple[int, bool, float, float]]] = {}
    end_keys: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for idx, c in enumerate(active):
        ks = _pt_key(c.points[0])
        ke = _pt_key(c.points[-1])
        end_keys.append((ks, ke))
        if ks == ke:
            continue
        dx0, dy0 = _outward_dir(c.points, cums[idx], False)
        dx1, dy1 = _outward_dir(c.points, cums[idx], True)
        arms_by_key.setdefault(ks, []).append((idx, False, dx0, dy0))
        arms_by_key.setdefault(ke, []).append((idx, True, dx1, dy1))

    # Precompute through-road reference pools at each multi-arm junction
    junction_pools: list[tuple[tuple[int, int], list[tuple[int, bool, float, float]], list[tuple[int, bool, float, float]]]] = []
    for k, arms in arms_by_key.items():
        if len(arms) < 2:
            continue
        through_indices: set[int] = set()
        if len(arms) >= 3:
            for a in range(len(arms)):
                for b in range(a + 1, len(arms)):
                    dot = arms[a][2] * arms[b][2] + arms[a][3] * arms[b][3]
                    if dot <= through_cos:
                        through_indices.add(a)
                        through_indices.add(b)
        ref_pool = [arms[i] for i in through_indices] if through_indices and len(through_indices) < len(arms) else arms
        junction_pools.append((k, arms, ref_pool))

    # Precompute mid-way T-junction stem bindings (endpoint -> (host_idx, seg_j, frac_t))
    t_links: list[tuple[int, bool, int, int, float]] = []
    if len(active) >= 2:
        geoms = [LineString(c.points[:, :2]) for c in active]
        tree = STRtree(geoms)
        mates_by_key: dict[tuple[int, int], set[int]] = {
            k: {item[0] for item in items} for k, items in arms_by_key.items()
        }
        for c_idx, c in enumerate(active):
            pts_c = c.points
            for at_end in (False, True):
                k_pt = end_keys[c_idx][1 if at_end else 0]
                if k_pt in pins:
                    continue
                mates = mates_by_key.get(k_pt, set())
                is_dangling = len(arms_by_key.get(k_pt, ())) <= 1
                px = float(pts_c[-1, 0] if at_end else pts_c[0, 0])
                py = float(pts_c[-1, 1] if at_end else pts_c[0, 1])
                best_t: tuple[int, float, int, int, float] | None = None
                for cand in tree.query(Point(px, py).buffer(t_snap_m)):
                    o_idx = int(cand)
                    if o_idx == c_idx or o_idx in mates:
                        continue
                    other = active[o_idx]
                    if not is_dangling and other.priority <= c.priority:
                        continue
                    opts = other.points
                    p0 = opts[:-1, :2]
                    p1 = opts[1:, :2]
                    seg = p1 - p0
                    l2 = seg[:, 0] ** 2 + seg[:, 1] ** 2
                    safe_l2 = np.where(l2 > 1e-9, l2, 1.0)
                    proj_t = np.clip(
                        ((px - p0[:, 0]) * seg[:, 0] + (py - p0[:, 1]) * seg[:, 1]) / safe_l2,
                        0.0,
                        1.0,
                    )
                    proj_t = np.where(l2 > 1e-9, proj_t, 0.0)
                    dx = p0[:, 0] + proj_t * seg[:, 0] - px
                    dy = p0[:, 1] + proj_t * seg[:, 1] - py
                    d2 = dx * dx + dy * dy
                    j = int(np.argmin(d2))
                    dist = math.sqrt(float(d2[j]))
                    if dist > t_snap_m:
                        continue
                    score = (int(other.priority), -dist)
                    if best_t is None or score > (best_t[0], best_t[1]):
                        best_t = (int(other.priority), -dist, o_idx, j, float(proj_t[j]))
                if best_t is not None:
                    t_links.append((c_idx, at_end, best_t[2], best_t[3], best_t[4]))

    clamped_set: set[int] = set()
    iterations = 0
    for it in range(1, max(1, int(max_iterations)) + 1):
        iterations = it
        max_delta = 0.0

        # 1. Sync shared junction endpoints (pinned keys stay exact; side arms meeting
        #    a through road pin to the through road's elevation so grade propagates outward fast).
        junc_pin_by_end: dict[tuple[int, bool], float] = {}
        for k, arms, ref_pool in junction_pools:
            is_through_junction = len(ref_pool) < len(arms)
            ref_arm_set = {(ci, ae) for ci, ae, _, _ in ref_pool}
            if k in pins:
                target_z = pins[k]
            else:
                w_sum = 0.0
                z_sum = 0.0
                for c_idx, at_end, _, _ in ref_pool:
                    c = active[c_idx]
                    assert c.surface_z is not None
                    w = 1.0 + max(0, c.priority) / 50.0
                    z_end = float(c.surface_z[-1] if at_end else c.surface_z[0])
                    w_sum += w
                    z_sum += w * z_end
                if w_sum <= 0.0:
                    continue
                target_z = z_sum / w_sum

            for c_idx, at_end, _, _ in arms:
                c = active[c_idx]
                assert c.surface_z is not None
                idx_end = -1 if at_end else 0
                diff = abs(float(c.surface_z[idx_end]) - target_z)
                if diff > max_delta:
                    max_delta = diff
                c.surface_z[idx_end] = target_z
                if is_through_junction and (c_idx, at_end) not in ref_arm_set:
                    junc_pin_by_end[(c_idx, at_end)] = target_z

        # 2. Sync mid-way T-junction stems to their host through-road interior Z
        t_pin_by_end: dict[tuple[int, bool], float] = {}
        for c_idx, at_end, host_idx, seg_j, frac_t in t_links:
            host = active[host_idx]
            c = active[c_idx]
            assert host.surface_z is not None and c.surface_z is not None
            tz = float(host.surface_z[seg_j] + frac_t * (host.surface_z[seg_j + 1] - host.surface_z[seg_j]))
            idx_end = -1 if at_end else 0
            diff = abs(float(c.surface_z[idx_end]) - tz)
            if diff > max_delta:
                max_delta = diff
            c.surface_z[idx_end] = tz
            t_pin_by_end[(c_idx, at_end)] = tz

        # 3. Enforce per-corridor variable-spacing max_grade, preserving hard pins
        #    (and T-junction / through-road side-arm attachment points) while letting
        #    unlocked junctions relax outward cleanly.
        max_excess = 0.0
        for idx, c in enumerate(active):
            assert c.surface_z is not None
            ds = ds_list[idx]
            g_lim = limits[idx]
            ks, ke = end_keys[idx]
            p_start = pins.get(ks, junc_pin_by_end.get((idx, False), t_pin_by_end.get((idx, False))))
            p_end = pins.get(ke, junc_pin_by_end.get((idx, True), t_pin_by_end.get((idx, True))))

            valid = ds > 1e-4
            cur_max_g = float(np.max(np.abs(np.diff(c.surface_z)[valid]) / ds[valid])) if valid.any() else 0.0
            if cur_max_g > g_lim + 1e-5:
                clamped_set.add(idx)
            old_z = c.surface_z
            new_z = enforce_max_grade_variable(
                old_z,
                ds,
                g_lim,
                pin_start=p_start,
                pin_end=p_end,
            )
            step_delta = float(np.max(np.abs(new_z - old_z)))
            if step_delta > max_delta:
                max_delta = step_delta
            c.surface_z = new_z
            if valid.any():
                post_g = float(np.max(np.abs(np.diff(new_z)[valid]) / ds[valid]))
                if post_g - g_lim > max_excess:
                    max_excess = post_g - g_lim

        if max_delta <= tol and max_excess <= 1e-4:
            break

    # Final exact re-sync of pinned endpoints so deck-to-terrain seams stay at 0.0 cm
    for k, arms, _ in junction_pools:
        if k in pins:
            tz = pins[k]
            for c_idx, at_end, _, _ in arms:
                c = active[c_idx]
                assert c.surface_z is not None
                c.surface_z[-1 if at_end else 0] = tz

    max_after = _network_max_grade(active, ds_list)
    return {
        "iterations": iterations,
        "max_grade_before": round(max_before, 5),
        "max_grade_after": round(max_after, 5),
        "clamped_corridors": len(clamped_set),
    }


def _quad_segment_min_distance(
    x_lo: NDArray[np.float64],
    x_hi: NDArray[np.float64],
    y_lo: NDArray[np.float64],
    y_hi: NDArray[np.float64],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    corner_dist: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact minimum Euclidean distance from axis-aligned quads ``[x_lo, x_hi] x [y_lo, y_hi]`` to segment AB.

    Uses Liang-Barsky slab clipping for exact segment-box intersection plus the
    exact convex minimum over the 4 quad corners and 2 segment endpoints.
    """
    dx = x1 - x0
    dy = y1 - y0

    if abs(dx) > 1e-12:
        inv_dx = 1.0 / dx
        tx0 = (x_lo - x0) * inv_dx
        tx1 = (x_hi - x0) * inv_dx
        t_xmin = np.minimum(tx0, tx1)
        t_xmax = np.maximum(tx0, tx1)
    else:
        in_x = (x0 >= x_lo) & (x0 <= x_hi)
        t_xmin = np.where(in_x, -np.inf, np.inf)
        t_xmax = np.where(in_x, np.inf, -np.inf)

    if abs(dy) > 1e-12:
        inv_dy = 1.0 / dy
        ty0 = (y_lo - y0) * inv_dy
        ty1 = (y_hi - y0) * inv_dy
        t_ymin = np.minimum(ty0, ty1)
        t_ymax = np.maximum(ty0, ty1)
    else:
        in_y = (y0 >= y_lo) & (y0 <= y_hi)
        t_ymin = np.where(in_y, -np.inf, np.inf)
        t_ymax = np.where(in_y, np.inf, -np.inf)

    t_enter = np.maximum(0.0, np.maximum(t_xmin, t_ymin))
    t_exit = np.minimum(1.0, np.minimum(t_xmax, t_ymax))
    seg_hits_box = t_enter <= t_exit

    min_corner = np.minimum(
        np.minimum(corner_dist[:-1, :-1], corner_dist[:-1, 1:]),
        np.minimum(corner_dist[1:, :-1], corner_dist[1:, 1:]),
    )

    dx_a = np.maximum(0.0, np.maximum(x_lo - x0, x0 - x_hi))
    dy_a = np.maximum(0.0, np.maximum(y_lo - y0, y0 - y_hi))
    d_a = np.hypot(dx_a, dy_a)

    dx_b = np.maximum(0.0, np.maximum(x_lo - x1, x1 - x_hi))
    dy_b = np.maximum(0.0, np.maximum(y_lo - y1, y1 - y_hi))
    d_b = np.hypot(dx_b, dy_b)

    return np.where(seg_hits_box, 0.0, np.minimum(min_corner, np.minimum(d_a, d_b)))


_SUBCELL_OFFSETS_4X4: tuple[tuple[float, float], ...] = tuple(
    ((cx + 0.5) * 0.25, (cy + 0.5) * 0.25) for cy in range(4) for cx in range(4)
)


def _update_boundary_submasks(
    submasks: dict[tuple[int, int], int],
    rows: NDArray[np.intp],
    cols: NDArray[np.intp],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    seg_len_sq: float,
    half_width: float,
) -> None:
    """Update exact 4x4 sub-cell carriageway coverage bitmasks for sparse boundary quads."""
    if rows.size == 0:
        return
    bx = origin_x + cols.astype(np.float64) * cell_size_m
    by = origin_y + rows.astype(np.float64) * cell_size_m
    hw_sq = half_width * half_width
    bits = np.zeros(rows.size, dtype=np.int32)
    for bit_i, (ox, oy) in enumerate(_SUBCELL_OFFSETS_4X4):
        sx = bx + ox * cell_size_m
        sy = by + oy * cell_size_m
        t = np.clip(((sx - x0) * dx + (sy - y0) * dy) / seg_len_sq, 0.0, 1.0)
        ddx = sx - (x0 + t * dx)
        ddy = sy - (y0 + t * dy)
        hit = (ddx * ddx + ddy * ddy) <= hw_sq
        bits |= np.where(hit, 1 << bit_i, 0)
    for r_i, c_i, b_val in zip(rows.tolist(), cols.tolist(), bits.tolist(), strict=True):
        if b_val:
            key = (r_i, c_i)
            submasks[key] = submasks.get(key, 0) | b_val


def _segment_grid_distances(
    x_corners: NDArray[np.float64],
    y_corners: NDArray[np.float64],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    seg_len_sq: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return SW distance, clamped station fraction and exact quad distance."""
    dx, dy = x1 - x0, y1 - y0
    cx, cy = x_corners[None, :], y_corners[:, None]
    t = np.clip(((cx - x0) * dx + (cy - y0) * dy) / seg_len_sq, 0.0, 1.0)
    dist = np.hypot(cx - (x0 + t * dx), cy - (y0 + t * dy))
    quad_dist = _quad_segment_min_distance(
        cx[:, :-1], cx[:, 1:], cy[:-1, :], cy[1:, :], x0, y0, x1, y1, dist
    )
    return dist[:-1, :-1], t[:-1, :-1], quad_dist


def _paved_cover_radius(corridor: RoadCorridor) -> float:
    """Outer paved/feathered edge, including a small allowance for spline transitions."""
    from ivanovo2beam.roads.build import _MAJOR_EDGE_HIGHWAYS, edge_blend_overlap

    half = corridor.half_width_m
    # Narrow streets and single-lane divided roads have no separate edge decal.
    if (
        half <= 2.75
        or corridor.material_key == "Concrete"
        or corridor.highway in {"service", "living_street", "pedestrian", "footway", "cycleway", "steps"}
    ):
        return half + 0.65
    width = 2.5 if corridor.highway in _MAJOR_EDGE_HIGHWAYS else 2.0
    return half + width - edge_blend_overlap(width)


def _mark_cover_quads(
    mask: NDArray[np.uint8],
    quad_dist: NDArray[np.float64],
    radius: float,
) -> None:
    # 0 = free, 1 = only tall clumps can reach the road, 2 = all types.
    np.maximum(mask, quad_dist <= radius + TALL_COVER_REACH_M, out=mask)
    mask[quad_dist <= radius + SHORT_COVER_REACH_M] = 2


def _paint_cover_quads(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    mask: NDArray[np.uint8],
) -> int:
    """Exclude plants at all four blend vertices, without extending road physics."""
    threshold = np.full(256, 3, dtype=np.uint8)
    for name, reach in groundcover_reach_by_layer(tuple(material_index)).items():
        threshold[material_index[name]] = 2 if reach == SHORT_COVER_REACH_M else 1

    # SW is sufficient for tyre physics, not for blended terrain sampling.
    # Work in strips: avoid multiple 64 MiB temporaries on the 8192² map.
    count = 0
    for start in range(0, layers.shape[0], 128):
        tile = layers[start : start + 128]
        end = start + len(tile)
        corners = np.empty_like(tile)
        if not start:
            corners[0] = mask[0]
        first = max(1, start)
        np.maximum(mask[first:end], mask[first - 1 : end - 1], out=corners[first - start :])
        np.maximum(corners[:, 1:], corners[:, :-1], out=corners[:, 1:])
        paint = corners >= threshold[tile]
        count += int(np.count_nonzero(paint))
        tile[paint] = material_index["RoadsideTurf"]
    return count


def suppress_road_groundcover(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    corridors: Sequence[RoadCorridor],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
) -> int:
    """Apply the paved-road plant mask to an existing layer grid without regrading.

    Accepts ungraded road centrelines, including bridgehead ramps, with no Z profile.
    Returns the number of vegetation-bearing vertices changed to RoadsideTurf.
    """
    if "RoadsideTurf" not in material_index or not corridors:
        return 0
    rows, cols = layers.shape
    mask = np.zeros_like(layers)
    xs = origin_x + np.arange(cols + 1, dtype=np.float64) * cell_size_m
    ys = origin_y + np.arange(rows + 1, dtype=np.float64) * cell_size_m
    for corridor in corridors:
        if not corridor.grade_terrain or corridor.material_key not in {"Asphalt", "Asphalt_worn", "Concrete"}:
            continue
        radius = _paved_cover_radius(corridor)
        pad = radius + TALL_COVER_REACH_M
        for a, b in zip(corridor.points[:-1], corridor.points[1:], strict=True):
            x0, y0 = float(a[0]), float(a[1])
            x1, y1 = float(b[0]), float(b[1])
            seg_len_sq = (x1 - x0) ** 2 + (y1 - y0) ** 2
            if seg_len_sq == 0:
                continue
            c0 = max(0, math.ceil((min(x0, x1) - pad - origin_x) / cell_size_m) - 1)
            c1 = min(cols, math.floor((max(x0, x1) + pad - origin_x) / cell_size_m) + 1)
            r0 = max(0, math.ceil((min(y0, y1) - pad - origin_y) / cell_size_m) - 1)
            r1 = min(rows, math.floor((max(y0, y1) + pad - origin_y) / cell_size_m) + 1)
            if c1 <= c0 or r1 <= r0:
                continue
            _, _, quad_dist = _segment_grid_distances(
                xs[c0 : c1 + 1], ys[r0 : r1 + 1], x0, y0, x1, y1, seg_len_sq
            )
            _mark_cover_quads(mask[r0:r1, c0:c1], quad_dist, radius)
    return _paint_cover_quads(layers, material_index, mask)


def grade_corridors(
    elevations: NDArray[np.float64],
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    corridors: Sequence[RoadCorridor],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    min_blend_skirt_m: float = 0.0,
    verge_policy: str = DEFAULT_VERGE_POLICY,
    cross_slope_limit: float | None = DEFAULT_CROSS_SLOPE_LIMIT,
    ribbon_max_half_width_m: float = 4.0,
    verge_max_grass_fraction: float = 0.50,
) -> tuple[int, dict[str, Any]]:
    """Carve graded road corridors into an elevation grid, in place.

    Uses winner-takes-stronger priority claim resolution (with near-tie averaging
    at equal-class intersections), a 2 m seam blur pass, exact BeamNG SW-corner
    quad-vs-carriageway intersection for strictly bounded ``RoadVerge`` physics
    on carriageway-edge quads (zero uncontrolled lawn-to-asphalt bloat), and
    configurable carriageway cross-slope limiting.

    Winner-takes-stronger priority resolution and 2 m seam blur adapted from
    MapNG (https://github.com/nikkiluzader/mapng), MIT License.
    """
    policy = (verge_policy or DEFAULT_VERGE_POLICY).strip().lower()
    if policy not in VALID_VERGE_POLICIES:
        raise ValueError(f"verge_policy {verge_policy!r} must be one of {sorted(VALID_VERGE_POLICIES)}")

    n = elevations.shape[0]
    influence = np.zeros((n, n), dtype=np.float32)
    best_claim = np.zeros((n, n), dtype=np.float32)
    tie_z_sum = np.zeros((n, n), dtype=np.float32)
    tie_w_sum = np.zeros((n, n), dtype=np.float32)
    seam_mask = np.zeros((n, n), dtype=bool)
    carriageway_mask = np.zeros((n, n), dtype=bool)
    cw_quad_mask = np.zeros((n, n), dtype=bool)
    road_verge_mask = np.zeros((n, n), dtype=bool)
    verge_narrow_only_mask = np.zeros((n, n), dtype=bool) if (policy == "hybrid_ribbon" and cell_size_m >= 2.0) else None
    verge_wide_mask = np.zeros((n, n), dtype=bool) if (policy == "hybrid_ribbon" and cell_size_m >= 2.0) else None
    shoulder_mask = np.zeros((n, n), dtype=bool)
    owner_material = np.zeros((n, n), dtype=np.uint8)
    owner_shoulder = np.zeros((n, n), dtype=np.uint8)
    boundary_submasks: dict[tuple[int, int], int] = {}
    ribbon_corridor_keys: list[str] = []
    per_material: dict[str, int] = {}

    idx_road_verge = material_index.get("RoadVerge")
    cover_quads = np.zeros_like(layers) if "RoadsideTurf" in material_index else None
    tie_tol = np.float32(0.05)
    graded = 0
    for corridor in corridors:
        if not corridor.grade_terrain or corridor.surface_z is None:
            continue
        pts = corridor.points
        z = corridor.surface_z
        half_width = corridor.half_width_m
        corridor_half = corridor.corridor_half_width_m
        blend_half = (
            max(corridor_half, half_width + float(min_blend_skirt_m))
            if (min_blend_skirt_m > 0.0 and corridor_half > half_width)
            else corridor_half
        )
        priority_weight = 1.0 + max(0, corridor.priority) / 100.0

        material_idx = material_index.get(corridor.material_key, 0)
        is_paved_surface = corridor.material_key in {"Asphalt", "Asphalt_worn", "Concrete"}
        eff_shoulder_key = (
            "Grass"
            if (is_paved_surface and corridor.shoulder_material_key in {"Gravel", "Dirt", ""})
            else corridor.shoulder_material_key
        )
        shoulder_idx = material_index.get(eff_shoulder_key, material_idx)
        if cell_size_m <= 1.5:
            paint_inset = min(0.22, 0.22 * cell_size_m) if (is_paved_surface and half_width >= 2.0) else 0.0
            cw_radius = max(0.5, half_width - paint_inset)
            eff_flat_floor = (
                min(blend_half, half_width + 1.0)
                if (is_paved_surface and blend_half > half_width)
                else half_width
            )
        else:
            # On >= 2.0 m grids (e.g. 2.0 m, 4.0 m), keep visual Asphalt carriageway paint
            # inside max(half_width_m, 0.52 * cell_size_m) so diagonal 4 m asphalt triangles
            # never poke outside curbs into lawns, while exact SW-corner quad intersection
            # handles boundary quads via strictly bounded RoadVerge (or hybrid_ribbon).
            core_floor = min(blend_half, 0.52 * cell_size_m) if is_paved_surface else half_width
            cw_radius = max(half_width, core_floor) if corridor_half > half_width else half_width
            eff_flat_floor = (
                min(blend_half, max(half_width + 1.0, cw_radius))
                if (is_paved_surface and blend_half > half_width)
                else max(half_width, cw_radius)
            )
        is_narrow_ribbon_candidate = (
            policy == "hybrid_ribbon"
            and cell_size_m >= 2.0
            and is_paved_surface
            and half_width <= float(ribbon_max_half_width_m)
        )
        if is_narrow_ribbon_candidate:
            ribbon_corridor_keys.append(corridor.key or f"road_{id(corridor)}")
        touched = 0
        query_pad = max(blend_half, half_width + cell_size_m)
        cover_radius = _paved_cover_radius(corridor) if is_paved_surface and cover_quads is not None else 0.0
        if cover_radius:
            query_pad = max(query_pad, cover_radius + TALL_COVER_REACH_M)

        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            z0, z1 = float(z[i]), float(z[i + 1])
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 0:
                continue

            col_lo = max(0, math.floor((min(x0, x1) - query_pad - origin_x) / cell_size_m))
            col_hi = min(n - 1, math.ceil((max(x0, x1) + query_pad - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min(y0, y1) - query_pad - origin_y) / cell_size_m))
            row_hi = min(n - 1, math.ceil((max(y0, y1) + query_pad - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue

            # Evaluate vertex distances on (ny+1, nx+1) corner grid so we obtain both
            # exact SW vertex distances and exact 4-corner distances for every quad Q(r, c).
            x_corners = origin_x + np.arange(col_lo, col_hi + 2, dtype=np.float64) * cell_size_m
            y_corners = origin_y + np.arange(row_lo, row_hi + 2, dtype=np.float64) * cell_size_m
            dist, t, quad_dist = _segment_grid_distances(
                x_corners, y_corners, x0, y0, x1, y1, seg_len_sq
            )
            if cover_radius and cover_quads is not None:
                _mark_cover_quads(
                    cover_quads[row_lo : row_hi + 1, col_lo : col_hi + 1], quad_dist, cover_radius
                )
            inside = dist <= blend_half
            # Positive-area interior intersection of BeamNG SW-corner quad Q(r, c)
            # with the exact carriageway footprint dist(p, AB) < half_width.
            quad_hits_cw = quad_dist < (half_width - 1e-4)
            if not inside.any() and not quad_hits_cw.any():
                continue

            if quad_hits_cw.any():
                cw_quad_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= quad_hits_cw

            if inside.any():
                if blend_half <= eff_flat_floor:
                    alpha = np.where(dist <= eff_flat_floor, 1.0, 0.0)
                else:
                    flat_half = (
                        min(blend_half, max(eff_flat_floor, 0.72 * cell_size_m))
                        if cell_size_m <= 4.0
                        else eff_flat_floor
                    )
                    if blend_half <= flat_half:
                        alpha = np.where(dist <= flat_half, 1.0, 0.0)
                    else:
                        frac = np.clip((dist - flat_half) / (blend_half - flat_half), 0.0, 1.0)
                        alpha = 0.5 * (1.0 + np.cos(math.pi * frac))
                road_z = (z0 + t * (z1 - z0)).astype(np.float32)

                win_inf = influence[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_claim = best_claim[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_tz = tie_z_sum[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_tw = tie_w_sum[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_seam = seam_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_cw = carriageway_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_sh_mask = shoulder_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_mat = owner_material[row_lo : row_hi + 1, col_lo : col_hi + 1]
                win_sh = owner_shoulder[row_lo : row_hi + 1, col_lo : col_hi + 1]

                seg_alpha = np.where(inside, alpha, 0.0).astype(np.float32)
                # Flat carriageway cells strictly outweigh another corridor's off-road
                # hillside skirt so a high-priority road's 15 m skirt cannot pull down or
                # create a cliff across an intersecting side road's carriageway.
                seg_claim = np.where(
                    seg_alpha >= np.float32(0.999),
                    np.float32(2.0) + np.float32(priority_weight),
                    seg_alpha * np.float32(priority_weight),
                ).astype(np.float32)

                # Flag seams where two strong road claims disagree vertically by > 2 cm
                has_prev = win_tw > 0.0
                prev_z = np.where(has_prev, win_tz / np.where(has_prev, win_tw, 1.0), road_z)
                win_seam |= (win_claim >= 0.5) & (seg_claim >= 0.5) & (np.abs(road_z - prev_z) > 0.02)

                np.maximum(win_inf, seg_alpha, out=win_inf)

                wins = inside & (seg_claim > win_claim + tie_tol)
                ties = inside & (~wins) & (seg_claim + tie_tol >= win_claim)

                if wins.any():
                    win_claim[wins] = seg_claim[wins]
                    win_tz[wins] = seg_claim[wins] * road_z[wins]
                    win_tw[wins] = seg_claim[wins]
                    win_mat[wins & ~win_cw] = material_idx
                    win_sh[wins] = shoulder_idx

                if ties.any():
                    win_tz[ties] += seg_claim[ties] * road_z[ties]
                    win_tw[ties] += seg_claim[ties]
                    win_claim[ties] = np.maximum(win_claim[ties], seg_claim[ties])

                # Keep core visual Asphalt strictly inside cw_radius so diagonal 4 m
                # triangles never poke outside curbs into flanking lawns. Exclude vertices
                # sitting exactly on an outer +X/+Y grid boundary whose SW-corner quad lies
                # completely outside the carriageway.
                in_cw = (dist <= cw_radius) & (quad_hits_cw | (dist < cw_radius - 1e-4))
                if in_cw.any():
                    win_cw[in_cw] = True
                    cw_owner = in_cw & (seg_claim >= win_claim - np.float32(1e-5))
                    win_mat[cw_owner] = material_idx

                # Let paved roads meet Grass/Meadow/UrbanTurf cleanly without high-contrast 4 m Gravel
                # zipper teeth; only explicit unpaved gravel/dirt shoulder roads paint Gravel/Dirt.
                if eff_shoulder_key in {"Grass", "UrbanTurf"}:
                    sh_pad = max(2.4, cell_size_m * 1.15)
                    sh_reach = min(corridor_half, max(cw_radius + max(1.5, cell_size_m * 0.5), half_width + sh_pad))
                else:
                    sh_pad = max(0.8, cell_size_m * 0.6)
                    sh_reach = min(corridor_half, max(cw_radius + max(1.0, cell_size_m * 0.4), half_width + sh_pad))
                in_sh_paint = (dist > cw_radius) & (dist <= sh_reach)
                if in_sh_paint.any():
                    sh_owner = in_sh_paint & (seg_claim >= win_claim - np.float32(1e-5))
                    win_sh[sh_owner] = shoulder_idx
                    win_sh_mask[in_sh_paint] = True

                touched += int(inside.sum())
            else:
                in_cw = np.zeros_like(quad_hits_cw, dtype=bool)

            # Strictly bounded RoadVerge: ONLY boundary quads whose interior intersects
            # the paved carriageway and whose SW corner is outside core cw_radius.
            if is_paved_surface and policy != "off" and quad_hits_cw.any():
                boundary_q = quad_hits_cw & ~in_cw
                if boundary_q.any():
                    road_verge_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= boundary_q
                    if verge_narrow_only_mask is not None and verge_wide_mask is not None:
                        if is_narrow_ribbon_candidate:
                            verge_narrow_only_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= boundary_q
                        else:
                            verge_wide_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= boundary_q
                    br_local, bc_local = np.where(boundary_q)
                    _update_boundary_submasks(
                        boundary_submasks,
                        br_local + row_lo,
                        bc_local + col_lo,
                        origin_x=origin_x,
                        origin_y=origin_y,
                        cell_size_m=cell_size_m,
                        x0=x0,
                        y0=y0,
                        dx=dx,
                        dy=dy,
                        seg_len_sq=seg_len_sq,
                        half_width=half_width,
                    )

        graded += touched
        per_material[corridor.key or f"road_{id(corridor)}"] = touched

    road_verge_cells = 0
    roadside_turf_cells = 0
    carriageway_cells = 0
    road_verge_grass_bleed_area_m2 = 0.0
    road_verge_grass_bleed_pct = 0.0
    max_cross_slope_measured = 0.0

    blended = influence > 0
    if blended.any():
        inf_b = influence[blended].astype(np.float64)
        w_b = tie_w_sum[blended].astype(np.float64)
        surface_z = tie_z_sum[blended].astype(np.float64) / np.where(w_b > 0.0, w_b, 1.0)
        elevations[blended] = elevations[blended] * (1.0 - inf_b) + surface_z * inf_b

        # 2 m seam blur pass over junction transitions within 4.0 m height delta
        if seam_mask.any():
            blur_r = max(1, round(2.0 / cell_size_m))
            blur_band = _morph_mask(seam_mask, blur_r, erode=False) & blended
            if blur_band.any():
                br, bc = np.where(blur_band)
                z_base = elevations[br, bc]
                is_flat_top = influence[br, bc] >= np.float32(1.0 - 1e-6)
                acc = z_base.copy()
                cnt = np.ones_like(z_base)
                for dr in range(-blur_r, blur_r + 1):
                    for dc in range(-blur_r, blur_r + 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr = np.clip(br + dr, 0, n - 1)
                        nc = np.clip(bc + dc, 0, n - 1)
                        nz = elevations[nr, nc]
                        # Never let low-influence hillside skirt cells pull flat carriageway cells upward.
                        strong_nbr = np.where(is_flat_top, influence[nr, nc] >= np.float32(0.85), True)
                        ok = blended[nr, nc] & strong_nbr & (np.abs(nz - z_base) <= 4.0)
                        acc = np.where(ok, acc + nz, acc)
                        cnt = np.where(ok, cnt + 1.0, cnt)
                elevations[br, bc] = acc / cnt

        # Enforce realistic cross-slope limit on all 4 corners of carriageway-intersecting quads
        # so steep hillside skirts never tilt a road quad enough to throw vehicles sideways.
        if cross_slope_limit is not None and cross_slope_limit > 0.0 and cw_quad_mask.any():
            # Exact 4 corners of every quad Q(r, c): (r, c), (r, c+1), (r+1, c), (r+1, c+1)
            cw_corners = cw_quad_mask.copy()
            cw_corners[1:, :] |= cw_quad_mask[:-1, :]
            cw_corners[:, 1:] |= cw_quad_mask[:, :-1]
            cw_corners[1:, 1:] |= cw_quad_mask[:-1, :-1]

            clamp_targets = cw_corners & blended & (influence < np.float32(1.0 - 1e-6)) & ~seam_mask
            if clamp_targets.any():
                cr, cc = np.where(clamp_targets)
                w_c = tie_w_sum[cr, cc].astype(np.float64)
                rz_c = tie_z_sum[cr, cc].astype(np.float64) / np.where(w_c > 0.0, w_c, 1.0)
                max_dz = float(cross_slope_limit) * 0.95 * float(cell_size_m)
                elevations[cr, cc] = np.clip(elevations[cr, cc], rz_c - max_dz, rz_c + max_dz)

        # Paint carriageway inside cw_radius, strictly bounded RoadVerge on outer
        # carriageway-intersecting boundary quads, and shoulders outside both.
        carriageway = carriageway_mask & (influence >= np.float32(1.0 - 1e-6))
        carriageway_cells = int(carriageway.sum())
        layers[carriageway] = owner_material[carriageway]

        road_verge = road_verge_mask & ~carriageway
        if policy == "hybrid_ribbon" and verge_narrow_only_mask is not None and verge_wide_mask is not None:
            narrow_only = road_verge & verge_narrow_only_mask & ~verge_wide_mask
            if narrow_only.any():
                nr, nc = np.where(narrow_only)
                for r_i, c_i in zip(nr.tolist(), nc.tolist(), strict=True):
                    cov = bin(boundary_submasks.get((r_i, c_i), 0)).count("1") / 16.0
                    if (1.0 - cov) > float(verge_max_grass_fraction):
                        road_verge[r_i, c_i] = False

        if road_verge.any() and policy != "off" and idx_road_verge is not None:
            road_verge_cells = int(road_verge.sum())
            layers[road_verge] = idx_road_verge
            # Compute exact visual grass bleed area inside painted RoadVerge quads
            vr, vc = np.where(road_verge)
            cell_area = float(cell_size_m * cell_size_m)
            bleed_m2 = 0.0
            for r_i, c_i in zip(vr.tolist(), vc.tolist(), strict=True):
                cov = bin(boundary_submasks.get((r_i, c_i), 0)).count("1") / 16.0
                bleed_m2 += max(0.0, 1.0 - cov) * cell_area
            road_verge_grass_bleed_area_m2 = bleed_m2
            total_verge_area = road_verge_cells * cell_area
            road_verge_grass_bleed_pct = (100.0 * bleed_m2 / total_verge_area) if total_verge_area > 0.0 else 0.0
        else:
            road_verge = np.zeros((n, n), dtype=bool)

        shoulder = shoulder_mask & blended & ~carriageway & ~road_verge
        idx_grass = material_index.get("Grass")
        idx_urban = material_index.get("UrbanTurf")
        turf_keep_ids = [
            material_index[k]
            for k in ("Grass", "Meadow", "DryGrass", "UrbanTurf")
            if k in material_index
        ]
        soft_shoulder_ids = [i for i in (idx_grass, idx_urban) if i is not None]
        if soft_shoulder_ids and turf_keep_ids:
            preserve_turf = np.isin(owner_shoulder, soft_shoulder_ids) & np.isin(layers, turf_keep_ids)
            paint_sh = shoulder & ~preserve_turf
            layers[paint_sh] = owner_shoulder[paint_sh]
        else:
            layers[shoulder] = owner_shoulder[shoulder]

        # Relax artificial steep steps in road shoulders/skirts (never altering flat top
        # or cross-slope-clamped carriageway quad corners) on steep hillsides.
        if cell_size_m <= 4.0:
            cw_protected = carriageway.copy()
            if cw_quad_mask.any():
                cw_protected |= cw_quad_mask
                cw_protected[1:, :] |= cw_quad_mask[:-1, :]
                cw_protected[:, 1:] |= cw_quad_mask[:, :-1]
                cw_protected[1:, 1:] |= cw_quad_mask[:-1, :-1]
            skirt = blended & (influence < np.float32(1.0 - 1e-6)) & ~cw_protected
            if skirt.any():
                max_step = 0.45 * cell_size_m
                sr, sc = np.where(skirt)
                for _ in range(6):
                    cur = elevations[sr, sc]
                    nbr_sum = np.zeros_like(cur)
                    nbr_cnt = np.zeros_like(cur)
                    max_diff = np.zeros_like(cur)
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr = np.clip(sr + dr, 0, n - 1)
                        nc = np.clip(sc + dc, 0, n - 1)
                        nz = elevations[nr, nc]
                        nbr_sum += nz
                        nbr_cnt += 1.0
                        max_diff = np.maximum(max_diff, np.abs(nz - cur))
                    steep_idx = max_diff > max_step
                    if not steep_idx.any():
                        break
                    elevations[sr[steep_idx], sc[steep_idx]] = (
                        0.35 * cur[steep_idx] + 0.65 * (nbr_sum[steep_idx] / nbr_cnt[steep_idx])
                    )

        # Measure residual transverse cross-slope (deviation from road longitudinal profile)
        # across carriageway quad corners for diagnostics.
        if cw_quad_mask.any():
            q_r, q_c = np.where(cw_quad_mask[:-1, :-1])
            if q_r.size > 0:
                valid_w = (
                    (tie_w_sum[q_r, q_c] > 0.0)
                    & (tie_w_sum[q_r, q_c + 1] > 0.0)
                    & (tie_w_sum[q_r + 1, q_c] > 0.0)
                    & (tie_w_sum[q_r + 1, q_c + 1] > 0.0)
                )
                if valid_w.any():
                    qr = q_r[valid_w]
                    qc = q_c[valid_w]
                    d00 = elevations[qr, qc] - (tie_z_sum[qr, qc] / tie_w_sum[qr, qc])
                    d01 = elevations[qr, qc + 1] - (tie_z_sum[qr, qc + 1] / tie_w_sum[qr, qc + 1])
                    d10 = elevations[qr + 1, qc] - (tie_z_sum[qr + 1, qc] / tie_w_sum[qr + 1, qc])
                    d11 = elevations[qr + 1, qc + 1] - (tie_z_sum[qr + 1, qc + 1] / tie_w_sum[qr + 1, qc + 1])
                    max_edge_delta = np.maximum(
                        np.maximum(np.abs(d01 - d00), np.abs(d11 - d10)),
                        np.maximum(np.abs(d10 - d00), np.abs(d11 - d01)),
                    )
                    max_cross_slope_measured = float(np.max(max_edge_delta) / float(cell_size_m))

    if cover_quads is not None:
        roadside_turf_cells = _paint_cover_quads(layers, material_index, cover_quads)

    stats = {
        "corridors": len([c for c in corridors if c.grade_terrain and c.surface_z is not None]),
        "graded_cells": graded,
        "cells_touched": int(blended.sum()),
        "carriageway_cells": carriageway_cells,
        "road_verge_cells": road_verge_cells,
        "roadside_turf_cells": roadside_turf_cells,
        "road_verge_area_m2": round(road_verge_cells * float(cell_size_m * cell_size_m), 2),
        "road_verge_grass_bleed_area_m2": round(road_verge_grass_bleed_area_m2, 2),
        "road_verge_grass_bleed_pct": round(road_verge_grass_bleed_pct, 2),
        "road_verge_max_bleed_m": round(float(cell_size_m) if road_verge_cells > 0 else 0.0, 3),
        "verge_policy": policy,
        "max_cross_slope": round(max_cross_slope_measured, 5),
        "collision_ribbon_corridor_keys": ribbon_corridor_keys,
        "per_corridor": per_material,
    }
    return graded, stats


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _fill_dem_gaps(
    elevations: NDArray[np.float64],
    invalid: NDArray[np.bool_],
    *,
    max_passes: int = 16,
) -> tuple[int, float]:
    """Fill non-finite DEM cells from their valid neighbours.

    A nearest-neighbour search over every gap cell is quadratic and, on a
    4096 x 4096 grid where the DEM only partially covers the area, asks for
    terabytes. Instead the gaps are grown inwards: each pass replaces every
    unfilled cell that has a filled neighbour with the mean of those neighbours.
    That is linear in the number of cells per pass, and a boundary sliver of
    missing data closes in a single pass.

    When a hole is too large to close within ``max_passes``, whatever remains is
    set to the mean of the valid data and the count is returned so the caller can
    warn.

    Args:
        elevations: ``(n, n)`` elevation grid, modified in place.
        invalid: ``(n, n)`` boolean mask of cells to fill.
        max_passes: Maximum dilation passes.

    Returns:
        ``(cells_filled, remaining_after_passes)``.
    """
    if not invalid.any():
        return (0, 0.0)

    filled = elevations.copy()
    remaining = invalid.copy()
    total_filled = 0

    for _ in range(max_passes):
        if not remaining.any():
            break
        valid = ~remaining
        # Pad by one so every real cell has four in-grid neighbours.
        value = np.pad(filled, 1, mode="edge")
        known = np.pad(valid, 1, mode="constant", constant_values=False)

        acc = np.zeros_like(filled)
        count = np.zeros(filled.shape, dtype=np.int32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            shifted_value = value[1 + dy : 1 + dy + filled.shape[0], 1 + dx : 1 + dx + filled.shape[1]]
            shifted_known = known[1 + dy : 1 + dy + filled.shape[0], 1 + dx : 1 + dx + filled.shape[1]]
            acc += np.where(shifted_known, shifted_value, 0.0)
            count += shifted_known

        newly = remaining & (count > 0)
        if not newly.any():
            break
        filled[newly] = acc[newly] / count[newly]
        remaining &= ~newly
        total_filled += int(newly.sum())

    leftover = int(remaining.sum())
    if leftover:
        valid_values = elevations[~invalid]
        fallback = float(np.mean(valid_values)) if valid_values.size else 0.0
        filled[remaining] = fallback

    elevations[invalid] = filled[invalid]
    return (total_filled, float(leftover))


# ---------------------------------------------------------------------------
# Hydrology carving and landcover painting
# ---------------------------------------------------------------------------


def _morph_mask(mask: NDArray[np.bool_], radius: int, *, erode: bool) -> NDArray[np.bool_]:
    """Separably erode or dilate a 2D boolean mask by ``radius`` cells."""
    if radius <= 0 or mask.shape[0] == 0 or mask.shape[1] == 0:
        return mask.copy()
    width = 2 * radius + 1
    pad_x = np.pad(mask, ((0, 0), (radius, radius)), mode="constant", constant_values=False)
    view_x = sliding_window_view(pad_x, width, axis=1)
    row_pass = view_x.all(axis=-1) if erode else view_x.any(axis=-1)
    pad_y = np.pad(row_pass, ((radius, radius), (0, 0)), mode="constant", constant_values=False)
    view_y = sliding_window_view(pad_y, width, axis=0)
    return view_y.all(axis=-1) if erode else view_y.any(axis=-1)


def _normalize_polygonal(geom: Any) -> Any | None:
    """Extract polygonal parts from a shapely geometry after validation/clipping."""
    if geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        return shapely.unary_union(polys)
    return None


def build_road_keep_mask(
    corridors: Sequence[RoadCorridor],
    *,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
    road_clearance_m: float = 8.0,
) -> NDArray[np.bool_]:
    """Rasterize a keep-out mask protecting ground roads and bridgehead ramps.

    Ground roads stay protected within ``half_width_m + road_clearance_m`` (8 m),
    while bridgehead ramps (``ramp_*``) protect their carriageway + 1.5 m shoulder
    so riverbank carving does not wash out bridge abutments.
    """
    keep = np.zeros((grid_size, grid_size), dtype=bool)
    all_x = origin_x + np.arange(grid_size, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(grid_size, dtype=np.float64) * cell_size_m

    for corridor in corridors:
        if not corridor.grade_terrain:
            continue
        is_ramp = corridor.key.startswith("ramp_")
        pad = float(corridor.half_width_m) + (1.5 if is_ramp else float(road_clearance_m))
        pts = corridor.points
        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 0.0:
                continue
            col_lo = max(0, math.floor((min(x0, x1) - pad - origin_x) / cell_size_m))
            col_hi = min(grid_size - 1, math.ceil((max(x0, x1) + pad - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min(y0, y1) - pad - origin_y) / cell_size_m))
            row_hi = min(grid_size - 1, math.ceil((max(y0, y1) + pad - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            gx = all_x[col_lo : col_hi + 1][None, :]
            gy = all_y[row_lo : row_hi + 1][:, None]
            t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / seg_len_sq, 0.0, 1.0)
            dist = np.hypot(gx - (x0 + t * dx), gy - (y0 + t * dy))
            keep[row_lo : row_hi + 1, col_lo : col_hi + 1] |= dist <= pad
    return keep


def _box_blur_float(arr: NDArray[np.float64], radius: int, *, passes: int = 2) -> NDArray[np.float64]:
    """Fast separable box blur using cumulative sums (edge-replicated)."""
    if radius <= 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.astype(np.float64, copy=True)
    out = arr.astype(np.float64, copy=True)
    w = 2 * radius + 1
    for _ in range(max(1, passes)):
        # Horizontal pass
        p_h = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        cs_h = np.empty((out.shape[0], p_h.shape[1] + 1), dtype=np.float64)
        cs_h[:, 0] = 0.0
        np.cumsum(p_h, axis=1, out=cs_h[:, 1:])
        out = (cs_h[:, w:] - cs_h[:, :-w]) / float(w)
        # Vertical pass
        p_v = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        cs_v = np.empty((p_v.shape[0] + 1, out.shape[1]), dtype=np.float64)
        cs_v[0, :] = 0.0
        np.cumsum(p_v, axis=0, out=cs_v[1:, :])
        out = (cs_v[w:, :] - cs_v[:-w, :]) / float(w)
    return out


def _deterministic_hash_noise(
    rows: NDArray[np.intp] | int,
    cols: NDArray[np.intp] | int,
    *,
    seed: int = 1337,
) -> NDArray[np.float64]:
    """Return deterministic pseudo-random values in ``[0, 1)`` for integer grid coords."""
    r = np.asarray(rows, dtype=np.uint64)
    c = np.asarray(cols, dtype=np.uint64)
    h = r * np.uint64(374761393) + c * np.uint64(668265263) + np.uint64(seed * 1442695041)
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def _fbm_noise_grid(
    n: int,
    cell_size_m: float,
    origin_x: float,
    origin_y: float,
    *,
    seed: int = 42,
    octaves_m: tuple[tuple[float, float], ...] = ((96.0, 0.45), (32.0, 0.30), (10.0, 0.17), (3.5, 0.08)),
) -> NDArray[np.float64]:
    """Generate world-anchored multi-scale 2D smooth value noise in ``[0, 1]``."""
    all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m
    total = np.zeros((n, n), dtype=np.float64)
    w_sum = 0.0

    for idx, (scale_m, weight) in enumerate(octaves_m):
        fx = all_x / scale_m
        fy = all_y / scale_m
        ix0 = np.floor(fx).astype(np.int64)
        iy0 = np.floor(fy).astype(np.int64)
        tx = fx - ix0
        ty = fy - iy0
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)

        x0 = ix0[None, :]
        x1 = x0 + 1
        y0 = iy0[:, None]
        y1 = y0 + 1
        s = seed + idx * 97
        v00 = _deterministic_hash_noise(y0, x0, seed=s)
        v01 = _deterministic_hash_noise(y0, x1, seed=s)
        v10 = _deterministic_hash_noise(y1, x0, seed=s)
        v11 = _deterministic_hash_noise(y1, x1, seed=s)
        oct_val = (
            v00 * (1.0 - sx[None, :]) * (1.0 - sy[:, None])
            + v01 * sx[None, :] * (1.0 - sy[:, None])
            + v10 * (1.0 - sx[None, :]) * sy[:, None]
            + v11 * sx[None, :] * sy[:, None]
        )
        total += weight * oct_val
        w_sum += weight

    return np.clip(total / max(1e-9, w_sum), 0.0, 1.0)


def _catmull_rom_subdivide(
    pts: NDArray[np.float64],
    zw: NDArray[np.float64],
    *,
    max_step_m: float = 6.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Subdivide a river polyline along a smooth Catmull-Rom spline matching BeamNG ``River``."""
    n_pts = pts.shape[0]
    if n_pts < 3 or max_step_m <= 0.0:
        return pts, zw

    out_pts: list[NDArray[np.float64]] = []
    out_z: list[float] = []
    for i in range(n_pts - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n_pts - 1, i + 2)]
        z1 = float(zw[i])
        z2 = float(zw[i + 1])
        seg_len = float(math.hypot(float(p2[0] - p1[0]), float(p2[1] - p1[1])))
        steps = max(1, math.ceil(seg_len / max_step_m))
        for k in range(steps):
            t = k / steps
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out_pts.append(pt)
            out_z.append(z1 + t * (z2 - z1))
    out_pts.append(pts[-1])
    out_z.append(float(zw[-1]))
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_z, dtype=np.float64)


def _reanchor_water_to_terrain(
    elevations: NDArray[np.float64],
    water_network: Any,
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    road_keep_mask: NDArray[np.bool_] | None = None,
) -> int:
    """Lower raised river/pond water levels after forest canopy stripping.

    Because ``extract_water`` runs against raw Copernicus DEM (which includes +10..15 m
    tree canopy height in forested corridors), waterways inside forests can sit metres
    above the canopy-stripped ground. Clamping raised nodes against the post-canopy
    terrain keeps ``carve_water`` and BeamNG scene objects aligned with the ground.
    """
    n = elevations.shape[0]
    adjusted = 0

    def _sample(wx: float, wy: float) -> float | None:
        c = round((wx - origin_x) / cell_size_m)
        r = round((wy - origin_y) / cell_size_m)
        if 0 <= r < n and 0 <= c < n:
            if road_keep_mask is not None and road_keep_mask[r, c]:
                return None
            return float(elevations[r, c])
        return None

    for river in getattr(water_network, "rivers", ()):
        pts = river.points
        zw = river.z_water
        if pts.shape[0] < 2:
            continue
        hw = max(3.0, float(river.width_m) * 0.5 + 2.0)
        deltas = np.diff(pts, axis=0)
        lens = np.hypot(deltas[:, 0], deltas[:, 1])
        safe = np.where(lens < 1e-6, 1.0, lens)
        seg_t = deltas / safe[:, None]
        tang = np.zeros_like(pts)
        tang[0] = seg_t[0]
        tang[-1] = seg_t[-1]
        if pts.shape[0] > 2:
            mid = seg_t[:-1] + seg_t[1:]
            ml = np.hypot(mid[:, 0], mid[:, 1])
            tang[1:-1] = np.where(ml[:, None] > 1e-6, mid / np.maximum(ml[:, None], 1e-9), seg_t[:-1])

        ground_caps = np.full(pts.shape[0], np.inf, dtype=np.float64)
        for i in range(pts.shape[0]):
            px, py = float(pts[i, 0]), float(pts[i, 1])
            nx, ny = -float(tang[i, 1]), float(tang[i, 0])
            samples: list[float] = []
            for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
                val = _sample(px + nx * (frac * hw), py + ny * (frac * hw))
                if val is not None:
                    samples.append(val)
            if samples:
                ground_caps[i] = min(samples)

        changed = False
        for i in range(pts.shape[0]):
            if np.isfinite(ground_caps[i]) and zw[i] > ground_caps[i]:
                zw[i] = ground_caps[i]
                changed = True
                adjusted += 1
        if changed:
            for i in range(1, zw.size):
                zw[i] = min(zw[i - 1], zw[i])

    for body in getattr(water_network, "water_bodies", ()):
        outer = body.outer_ring
        if len(outer) < 3:
            continue
        min_x, min_y, max_x, max_y = body.bounds
        col_lo = max(0, math.floor((min_x - origin_x) / cell_size_m))
        col_hi = min(n - 1, math.ceil((max_x - origin_x) / cell_size_m))
        row_lo = max(0, math.floor((min_y - origin_y) / cell_size_m))
        row_hi = min(n - 1, math.ceil((max_y - origin_y) / cell_size_m))
        if col_hi < col_lo or row_hi < row_lo:
            continue
        poly = Polygon(outer, holes=[h for h in body.inner_rings if len(h) >= 4])
        if not poly.is_valid:
            poly = _normalize_polygonal(make_valid(poly))
            if poly is None:
                continue
        step = max(1, round(max(col_hi - col_lo, row_hi - row_lo) / 16))
        rs = np.arange(row_lo, row_hi + 1, step)
        cs = np.arange(col_lo, col_hi + 1, step)
        gx, gy = np.meshgrid(origin_x + cs * cell_size_m, origin_y + rs * cell_size_m)
        inside = shapely.contains_xy(poly, gx.ravel(), gy.ravel()).reshape(rs.size, cs.size)
        if inside.any():
            vals = elevations[np.ix_(rs, cs)][inside]
            if vals.size:
                target_z = float(np.percentile(vals, 25))
                if body.z_water > target_z + 0.75:
                    body.z_water = target_z
                    adjusted += 1

    return adjusted


def carve_water(
    elevations: NDArray[np.float64],
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    water_network: Any,
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    bank_transition_m: float = 8.0,
    road_keep_mask: NDArray[np.bool_] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Carve water channels, rivers, lakes, and basins into the terrain.

    Couples the river channel bed strictly inside the ``River`` ribbon width so
    water sheets never float above dry troughs, slopes banks gently outward to
    prevent vertical mud cliffs, anti-aliases shorelines, and paints subtle
    noise-dithered wet-bank materials. Preserves island rings inside water bodies.

    Args:
        elevations: (n, n) elevation grid, modified in place.
        layers: (n, n) material index grid, modified in place.
        material_index: Mapping of material keys to uint8 indices.
        water_network: WaterNetwork containing rivers and water_bodies.
        origin_x: World X of minimum corner.
        origin_y: World Y of minimum corner.
        cell_size_m: Ground spacing in metres.
        bank_transition_m: Bank slope transition width in metres (6-12m).

    Returns:
        (touched_cells_count, stats_dict).
    """
    n = elevations.shape[0]
    idx_pebbles = material_index.get("Pebbles")
    idx_sand = material_index.get("Sand")
    idx_riverbank_soil = material_index.get("RiverbankSoil")

    bw = max(6.0, min(12.0, float(bank_transition_m)))
    max_outer_reach = max(bw, 22.0)
    touched_mask = np.zeros((n, n), dtype=bool)
    all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m
    terrain_max_x = origin_x + (n - 1) * cell_size_m
    terrain_max_y = origin_y + (n - 1) * cell_size_m
    clip_pad = max_outer_reach + cell_size_m
    clip_min_x = origin_x - clip_pad
    clip_min_y = origin_y - clip_pad
    clip_max_x = terrain_max_x + clip_pad
    clip_max_y = terrain_max_y + clip_pad
    shore_pad_cells = math.ceil(bw / cell_size_m) + 1
    outer_pad_cells = math.ceil(max_outer_reach / cell_size_m) + 1

    # Smooth road protection weight (1.0 on keep mask, tapering smoothly to 0 over ~5 m)
    # so road embankments next to water never form 5 m vertical cliffs.
    road_protect: NDArray[np.float64] | None = None
    if road_keep_mask is not None and road_keep_mask.any():
        keep_f = road_keep_mask.astype(np.float64)
        blur_r = round(4.0 / cell_size_m) if cell_size_m <= 4.0 else 0
        if blur_r > 0:
            dil_f = _morph_mask(road_keep_mask, 1, erode=False).astype(np.float64)
            road_protect = np.maximum(keep_f, _box_blur_float(dil_f, blur_r, passes=3))
        else:
            road_protect = keep_f

    # 1. Carve linear river channels along Catmull-Rom curve matching BeamNG River
    rivers = getattr(water_network, "rivers", ())
    for river in rivers:
        raw_pts = river.points
        raw_zw = river.z_water
        if raw_pts.shape[0] < 2:
            continue
        pts, zw = _catmull_rom_subdivide(raw_pts, raw_zw, max_step_m=max(4.0, cell_size_m * 4.0))
        depth_m = float(river.depth_m)
        hw = float(river.width_m) / 2.0
        # Waterline sits slightly inside hw so the BeamNG River ribbon overlaps rising banks cleanly
        shore_hw = max(0.8, hw - 0.8) if hw >= 3.0 else hw * 0.85
        total_reach = shore_hw + max_outer_reach

        r_min_x, r_min_y = float(pts[:, 0].min()) - total_reach, float(pts[:, 1].min()) - total_reach
        r_max_x, r_max_y = float(pts[:, 0].max()) + total_reach, float(pts[:, 1].max()) + total_reach
        r_col_lo = max(0, math.floor((r_min_x - origin_x) / cell_size_m))
        r_col_hi = min(n - 1, math.ceil((r_max_x - origin_x) / cell_size_m))
        r_row_lo = max(0, math.floor((r_min_y - origin_y) / cell_size_m))
        r_row_hi = min(n - 1, math.ceil((r_max_y - origin_y) / cell_size_m))
        if r_col_hi < r_col_lo or r_row_hi < r_row_lo:
            continue

        r_ny = r_row_hi - r_row_lo + 1
        r_nx = r_col_hi - r_col_lo + 1
        best_dist = np.full((r_ny, r_nx), np.inf, dtype=np.float64)
        best_zw = np.zeros((r_ny, r_nx), dtype=np.float64)

        for i in range(pts.shape[0] - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            z0, z1 = zw[i], zw[i + 1]
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 0:
                continue

            col_lo = max(r_col_lo, math.floor((min(x0, x1) - total_reach - origin_x) / cell_size_m))
            col_hi = min(r_col_hi, math.ceil((max(x0, x1) + total_reach - origin_x) / cell_size_m))
            row_lo = max(r_row_lo, math.floor((min(y0, y1) - total_reach - origin_y) / cell_size_m))
            row_hi = min(r_row_hi, math.ceil((max(y0, y1) + total_reach - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue

            grid_x = all_x[col_lo : col_hi + 1][None, :]
            grid_y = all_y[row_lo : row_hi + 1][:, None]

            rel_x = grid_x - x0
            rel_y = grid_y - y0
            t = np.clip((rel_x * dx + rel_y * dy) / seg_len_sq, 0.0, 1.0)
            dist = np.hypot(grid_x - (x0 + t * dx), grid_y - (y0 + t * dy))
            water_z = z0 + t * (z1 - z0)

            sy0, sy1 = row_lo - r_row_lo, row_hi - r_row_lo + 1
            sx0, sx1 = col_lo - r_col_lo, col_hi - r_col_lo + 1
            sub_best = best_dist[sy0:sy1, sx0:sx1]
            better = (dist <= total_reach) & (dist < sub_best)
            if better.any():
                sub_best[better] = dist[better]
                best_zw[sy0:sy1, sx0:sx1][better] = water_z[better]

        inside_channel = best_dist <= shore_hw
        in_bank = (best_dist > shore_hw) & (best_dist <= total_reach)
        if not (inside_channel.any() or in_bank.any()):
            continue

        sub_keep = (
            road_keep_mask[r_row_lo : r_row_hi + 1, r_col_lo : r_col_hi + 1]
            if road_keep_mask is not None
            else None
        )
        sub_prot = (
            road_protect[r_row_lo : r_row_hi + 1, r_col_lo : r_col_hi + 1]
            if road_protect is not None
            else None
        )
        chan_mask = inside_channel & (~sub_keep) if sub_keep is not None else inside_channel
        bank_mask = in_bank & (~sub_keep) if sub_keep is not None else in_bank
        if not (chan_mask.any() or bank_mask.any()):
            continue

        sub_elev = elevations[r_row_lo : r_row_hi + 1, r_col_lo : r_col_hi + 1]
        sub_layers = layers[r_row_lo : r_row_hi + 1, r_col_lo : r_col_hi + 1]
        sub_touched = touched_mask[r_row_lo : r_row_hi + 1, r_col_lo : r_col_hi + 1]

        # Deterministic spatial noise for organic wet-bank dithering
        r_idx = np.arange(r_row_lo, r_row_hi + 1, dtype=np.intp)[:, None]
        c_idx = np.arange(r_col_lo, r_col_hi + 1, dtype=np.intp)[None, :]
        bank_noise = _deterministic_hash_noise(r_idx, c_idx, seed=701)

        if chan_mask.any():
            u = best_dist[chan_mask] / shore_hw
            # Smooth U-shaped channel rising from (z_water - depth) at centerline to (z_water + 0.05) at shore_hw
            rise = 0.5 * (1.0 - np.cos(math.pi * u))
            target_chan = (best_zw[chan_mask] - depth_m) + (depth_m + 0.05) * rise
            cur_chan = sub_elev[chan_mask]
            new_chan = np.minimum(cur_chan, target_chan)
            if sub_prot is not None:
                p_c = sub_prot[chan_mask]
                new_chan = cur_chan * p_c + new_chan * (1.0 - p_c)
            sub_elev[chan_mask] = new_chan
            sub_touched[chan_mask] = True

            # Submerged bed -> Pebbles; outer wet rim (<= 0.8m inside shore) -> subtle Sand/RiverbankSoil
            rim_w = min(shore_hw * 0.3, max(0.7, cell_size_m * 0.6))
            deep_bed = best_dist[chan_mask] <= max(0.3, shore_hw - rim_w)
            if idx_pebbles is not None and idx_sand is not None:
                rim_mat = np.where(bank_noise[chan_mask] < 0.65, idx_sand, idx_pebbles)
                sub_layers[chan_mask] = np.where(deep_bed, idx_pebbles, rim_mat)
            elif idx_pebbles is not None:
                sub_layers[chan_mask] = np.where(deep_bed, idx_pebbles, sub_layers[chan_mask])

        if bank_mask.any():
            dist_from_shore = best_dist[bank_mask] - shore_hw
            cur_bank = sub_elev[bank_mask]
            shore_z = best_zw[bank_mask] + 0.05
            drop = np.maximum(0.0, cur_bank - shore_z)
            # Gentle bank slope <= ~30%: widen transition adaptively for tall bluffs
            eff_bw = np.clip(np.maximum(bw, drop / 0.30), bw, max_outer_reach)
            frac = np.clip(dist_from_shore / eff_bw, 0.0, 1.0)
            smooth = 0.5 * (1.0 - np.cos(math.pi * frac))
            target_bank = shore_z + smooth * (cur_bank - shore_z)
            new_bank = np.minimum(cur_bank, target_bank)
            if sub_prot is not None:
                p_b = sub_prot[bank_mask]
                new_bank = cur_bank * p_b + new_bank * (1.0 - p_b)
            sub_elev[bank_mask] = new_bank
            sub_touched[bank_mask] = True

            # Narrow damp shoreline -> Sand; narrow bank -> dithered RiverbankSoil.
            # Keep mud/soil bands compact on coarse 4 m grids and narrow streams.
            sand_out_w = min(1.2, max(0.75, cell_size_m * 0.45))
            soil_out_w = max(2.8, sand_out_w + max(1.8, cell_size_m * 0.9))
            if hw <= 3.0:
                soil_out_w = min(soil_out_w, max(2.2, cell_size_m * 0.85))
            in_sand = dist_from_shore <= sand_out_w
            in_soil = (dist_from_shore > sand_out_w) & (dist_from_shore <= soil_out_w)
            soil_prob = np.clip(1.0 - (dist_from_shore - sand_out_w) / max(0.5, soil_out_w - sand_out_w), 0.0, 1.0)
            paint_soil = in_soil & (bank_noise[bank_mask] < (0.35 + 0.65 * soil_prob))
            cur_l = sub_layers[bank_mask]
            if idx_sand is not None:
                cur_l = np.where(in_sand, idx_sand, cur_l)
            if idx_riverbank_soil is not None:
                cur_l = np.where(paint_soil, idx_riverbank_soil, cur_l)
            sub_layers[bank_mask] = cur_l

    # 2. Carve standing water bodies (lakes, reservoirs, ponds)
    bodies = getattr(water_network, "water_bodies", ())
    for body in bodies:
        outer = body.outer_ring
        if len(outer) < 4:
            continue
        inners = [h for h in body.inner_rings if len(h) >= 4]
        z_water = float(body.z_water)
        depth_m = float(body.depth_m)

        poly = Polygon(outer, holes=inners)
        if not poly.is_valid:
            poly = _normalize_polygonal(make_valid(poly))
            if poly is None:
                continue

        # Clip to terrain bounds (+ bank transition) so off-map water bodies
        # do not evaluate millions of interior/exterior cells.
        poly = _normalize_polygonal(shapely.clip_by_rect(poly, clip_min_x, clip_min_y, clip_max_x, clip_max_y))
        if poly is None:
            continue

        min_x, min_y, max_x, max_y = poly.bounds
        col_lo = max(0, math.floor((min_x - max_outer_reach - origin_x) / cell_size_m))
        col_hi = min(n - 1, math.ceil((max_x + max_outer_reach - origin_x) / cell_size_m))
        row_lo = max(0, math.floor((min_y - max_outer_reach - origin_y) / cell_size_m))
        row_hi = min(n - 1, math.ceil((max_y + max_outer_reach - origin_y) / cell_size_m))
        if col_hi < col_lo or row_hi < row_lo:
            continue

        ny = row_hi - row_lo + 1
        nx = col_hi - col_lo + 1
        grid_x = np.broadcast_to(all_x[col_lo : col_hi + 1][None, :], (ny, nx))
        grid_y = np.broadcast_to(all_y[row_lo : row_hi + 1][:, None], (ny, nx))

        # Vectorized containment: True for lake basin, False for islands (holes)
        inside_raw = shapely.contains_xy(poly, grid_x.ravel(), grid_y.ravel()).reshape(ny, nx)
        sub_keep = (
            road_keep_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]
            if road_keep_mask is not None
            else None
        )
        sub_prot = (
            road_protect[row_lo : row_hi + 1, col_lo : col_hi + 1]
            if road_protect is not None
            else None
        )
        inside = inside_raw & (~sub_keep) if sub_keep is not None else inside_raw
        if not inside.any():
            continue

        sub_elev = elevations[row_lo : row_hi + 1, col_lo : col_hi + 1]
        sub_layers = layers[row_lo : row_hi + 1, col_lo : col_hi + 1]
        sub_touched = touched_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]

        r_idx = np.arange(row_lo, row_hi + 1, dtype=np.intp)[:, None]
        c_idx = np.arange(col_lo, col_hi + 1, dtype=np.intp)[None, :]
        pond_noise = _deterministic_hash_noise(r_idx, c_idx, seed=709)

        # Erode/dilate so shapely.distance runs ONLY on the shoreline bands.
        deep_interior = _morph_mask(inside, shore_pad_cells, erode=True)
        if deep_interior.any():
            cur_d = sub_elev[deep_interior]
            new_d = np.minimum(cur_d, z_water - depth_m)
            if sub_prot is not None:
                p_d = sub_prot[deep_interior]
                new_d = cur_d * p_d + new_d * (1.0 - p_d)
            sub_elev[deep_interior] = new_d
            if idx_pebbles is not None:
                sub_layers[deep_interior] = idx_pebbles
            sub_touched[deep_interior] = True

        boundary = shapely.boundary(poly)
        shore_band = inside & ~deep_interior
        if shore_band.any():
            pts_shore = shapely.points(grid_x[shore_band], grid_y[shore_band])
            dist_to_shore = shapely.distance(boundary, pts_shore)
            band_rows, band_cols = np.where(shore_band)

            deep_mask = dist_to_shore >= bw
            if deep_mask.any():
                dr = band_rows[deep_mask]
                dc = band_cols[deep_mask]
                cur_dm = sub_elev[dr, dc]
                new_dm = np.minimum(cur_dm, z_water - depth_m)
                if sub_prot is not None:
                    p_dm = sub_prot[dr, dc]
                    new_dm = cur_dm * p_dm + new_dm * (1.0 - p_dm)
                sub_elev[dr, dc] = new_dm
                if idx_pebbles is not None:
                    sub_layers[dr, dc] = idx_pebbles
                sub_touched[dr, dc] = True

            shallow_mask = ~deep_mask
            if shallow_mask.any():
                sr = band_rows[shallow_mask]
                sc = band_cols[shallow_mask]
                t = dist_to_shore[shallow_mask] / bw
                smooth = t * t * (3.0 - 2.0 * t)
                # Depress at least 0.15m at shoreline so WaterBlock wave ripples never expose dry teeth
                shore_lip = min(0.15, depth_m * 0.25)
                bed_z = z_water - shore_lip - max(0.0, depth_m - shore_lip) * smooth
                cur_sm = sub_elev[sr, sc]
                new_sm = np.minimum(cur_sm, bed_z)
                if sub_prot is not None:
                    p_sm = sub_prot[sr, sc]
                    new_sm = cur_sm * p_sm + new_sm * (1.0 - p_sm)
                sub_elev[sr, sc] = new_sm
                sub_touched[sr, sc] = True

                pebbles_sub = dist_to_shore[shallow_mask] >= 1.2
                sand_sub = ~pebbles_sub
                if idx_pebbles is not None:
                    sub_layers[sr[pebbles_sub], sc[pebbles_sub]] = idx_pebbles
                if idx_sand is not None:
                    sub_layers[sr[sand_sub], sc[sand_sub]] = idx_sand

        # Smoothly slope outside shoreline up to surrounding terrain (eliminates vertical mud cliffs!)
        # and paint a subtle narrow dithered riverbank rim.
        outside_band = (~inside_raw) & _morph_mask(inside_raw, outer_pad_cells, erode=False)
        if sub_keep is not None:
            outside_band &= ~sub_keep
        if outside_band.any():
            pts_outside = shapely.points(grid_x[outside_band], grid_y[outside_band])
            dist_out = shapely.distance(boundary, pts_outside)
            out_rows, out_cols = np.where(outside_band)
            cur_out = sub_elev[out_rows, out_cols]
            shore_lip = min(0.15, depth_m * 0.25)
            shore_z = z_water - shore_lip
            drop = np.maximum(0.0, cur_out - shore_z)
            eff_bw = np.clip(np.maximum(bw, drop / 0.30), bw, max_outer_reach)
            slope_hit = dist_out <= eff_bw
            if slope_hit.any():
                hr = out_rows[slope_hit]
                hc = out_cols[slope_hit]
                frac = np.clip(dist_out[slope_hit] / eff_bw[slope_hit], 0.0, 1.0)
                smooth = 0.5 * (1.0 - np.cos(math.pi * frac))
                target_out = shore_z + smooth * (cur_out[slope_hit] - shore_z)
                new_out = np.minimum(cur_out[slope_hit], target_out)
                if sub_prot is not None:
                    p_o = sub_prot[hr, hc]
                    new_out = cur_out[slope_hit] * p_o + new_out * (1.0 - p_o)
                sub_elev[hr, hc] = new_out
                sub_touched[hr, hc] = True

            # Narrow wet rim: <=0.5m Sand, 0.5..2.4m dithered RiverbankSoil
            rim_sand = dist_out <= 0.5
            rim_soil = (dist_out > 0.5) & (dist_out <= 2.4)
            if idx_sand is not None and rim_sand.any():
                sub_layers[out_rows[rim_sand], out_cols[rim_sand]] = idx_sand
            if idx_riverbank_soil is not None and rim_soil.any():
                s_prob = np.clip(1.0 - (dist_out[rim_soil] - 0.5) / 1.9, 0.0, 1.0)
                keep_soil = pond_noise[out_rows[rim_soil], out_cols[rim_soil]] < (0.3 + 0.7 * s_prob)
                sr_o = out_rows[rim_soil][keep_soil]
                sc_o = out_cols[rim_soil][keep_soil]
                sub_layers[sr_o, sc_o] = idx_riverbank_soil
                sub_touched[sr_o, sc_o] = True

    touched_count = int(touched_mask.sum())
    stats = {
        "carved_cells": touched_count,
        "rivers_carved": len(rivers),
        "water_bodies_carved": len(bodies),
    }
    return touched_count, stats


def _rasterize_bridge_under_mask(
    bridge_spans: Sequence[tuple[NDArray[np.float64], float]],
    *,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
    end_margin_m: float = 4.0,
) -> NDArray[np.bool_]:
    """Return boolean mask of cells beneath interior bridge spans (excluding abutments)."""
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    all_x = origin_x + np.arange(grid_size, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(grid_size, dtype=np.float64) * cell_size_m

    for pts, half_w in bridge_spans:
        if pts.shape[0] < 2:
            continue
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        if total_len <= 2.0 * end_margin_m:
            continue
        pad = float(half_w) + 1.5
        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 0.0:
                continue
            col_lo = max(0, math.floor((min(x0, x1) - pad - origin_x) / cell_size_m))
            col_hi = min(grid_size - 1, math.ceil((max(x0, x1) + pad - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min(y0, y1) - pad - origin_y) / cell_size_m))
            row_hi = min(grid_size - 1, math.ceil((max(y0, y1) + pad - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            gx = all_x[col_lo : col_hi + 1][None, :]
            gy = all_y[row_lo : row_hi + 1][:, None]
            t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / seg_len_sq, 0.0, 1.0)
            dist = np.hypot(gx - (x0 + t * dx), gy - (y0 + t * dy))
            arc_s = float(cum[i]) + t * float(seg_lens[i])
            inside = (dist <= pad) & (arc_s >= end_margin_m) & (arc_s <= total_len - end_margin_m)
            mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside
    return mask


def carve_water_under_decks(
    elevations: NDArray[np.float64],
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    water_network: Any,
    bridge_spans: Sequence[tuple[NDArray[np.float64], float]],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    road_keep_mask: NDArray[np.bool_] | None = None,
    hidden_bed_m: float = 1.5,
    hidden_slope_m: float = 2.0,
) -> int:
    """Clear DEM bridge dams under bridge spans where rivers or lakes pass.

    Adapted from MapNG ``carveWaterUnderDecks`` (MIT License).
    """
    if not bridge_spans or water_network is None:
        return 0
    n = elevations.shape[0]
    under_mask = _rasterize_bridge_under_mask(
        bridge_spans,
        origin_x=origin_x,
        origin_y=origin_y,
        grid_size=n,
        cell_size_m=cell_size_m,
    )
    if road_keep_mask is not None:
        under_mask &= ~road_keep_mask
    if not under_mask.any():
        return 0

    idx_pebbles = material_index.get("Pebbles")
    all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m
    carved = 0

    for river in getattr(water_network, "rivers", ()):
        pts = river.points
        zw = river.z_water
        hw = float(river.width_m) * 0.5
        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            z0, z1 = float(zw[i]), float(zw[i + 1])
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 0.0:
                continue
            col_lo = max(0, math.floor((min(x0, x1) - hw - origin_x) / cell_size_m))
            col_hi = min(n - 1, math.ceil((max(x0, x1) + hw - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min(y0, y1) - hw - origin_y) / cell_size_m))
            row_hi = min(n - 1, math.ceil((max(y0, y1) + hw - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            sub_under = under_mask[row_lo : row_hi + 1, col_lo : col_hi + 1]
            if not sub_under.any():
                continue
            gx = all_x[col_lo : col_hi + 1][None, :]
            gy = all_y[row_lo : row_hi + 1][:, None]
            t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / seg_len_sq, 0.0, 1.0)
            dist = np.hypot(gx - (x0 + t * dx), gy - (y0 + t * dy))
            hit = sub_under & (dist <= hw)
            if not hit.any():
                continue
            surface = z0 + t * (z1 - z0)
            target = surface - hidden_bed_m * np.minimum(1.0, (hw - dist) / max(0.5, hidden_slope_m) + 0.2)
            sub_elev = elevations[row_lo : row_hi + 1, col_lo : col_hi + 1]
            lower = hit & (sub_elev > target)
            if lower.any():
                sub_elev[lower] = target[lower]
                if idx_pebbles is not None:
                    layers[row_lo : row_hi + 1, col_lo : col_hi + 1][lower] = idx_pebbles
                carved += int(lower.sum())

    return carved


def level_under_decks(
    elevations: NDArray[np.float64],
    bridge_spans: Sequence[tuple[NDArray[np.float64], float]],
    water_network: Any | None = None,
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    road_keep_mask: NDArray[np.bool_] | None = None,
    end_margin_m: float = 6.0,
) -> int:
    """Lower residual DEM ridges under bridge spans between lower banks on both sides.

    Adapted from MapNG ``levelUnderDecks`` (MIT License).
    """
    if not bridge_spans:
        return 0
    n = elevations.shape[0]
    step_d = max(0.7, cell_size_m * 0.7)
    lowered = 0

    def _at(wx: float, wy: float) -> tuple[int, int, float] | None:
        c = round((wx - origin_x) / cell_size_m)
        r = round((wy - origin_y) / cell_size_m)
        if 0 <= r < n and 0 <= c < n:
            return (r, c, float(elevations[r, c]))
        return None

    # Pre-check if water is nearby when water_network is supplied
    rivers = getattr(water_network, "rivers", ()) if water_network is not None else ()

    def _near_water(wx: float, wy: float) -> bool:
        if water_network is None:
            return True
        for rv in rivers:
            rpts = rv.points
            hw = float(rv.width_m) * 0.5 + 8.0
            if (
                wx < float(rpts[:, 0].min()) - hw
                or wx > float(rpts[:, 0].max()) + hw
                or wy < float(rpts[:, 1].min()) - hw
                or wy > float(rpts[:, 1].max()) + hw
            ):
                continue
            for j in range(rpts.shape[0] - 1):
                ax, ay = float(rpts[j, 0]), float(rpts[j, 1])
                bx, by = float(rpts[j + 1, 0]), float(rpts[j + 1, 1])
                dx, dy = bx - ax, by - ay
                l2 = dx * dx + dy * dy
                t = 0.0 if l2 <= 1e-9 else max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / l2))
                if math.hypot(ax + dx * t - wx, ay + dy * t - wy) <= hw:
                    return True
        return False

    for pts, half_w in bridge_spans:
        if pts.shape[0] < 2:
            continue
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        h = float(half_w) + 0.4
        for i in range(pts.shape[0] - 1):
            seg_len = float(seg_lens[i])
            if seg_len < 1e-6:
                continue
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            ux, uy = float(diffs[i, 0]) / seg_len, float(diffs[i, 1]) / seg_len
            nx, ny = -uy, ux
            d = 0.0
            while d < seg_len:
                sd = float(cum[i]) + d
                if end_margin_m <= sd <= total_len - end_margin_m:
                    cx, cy = ax + ux * d, ay + uy * d
                    best_l: tuple[float, float] | None = None
                    best_r: tuple[float, float] | None = None
                    off = h + 1.0
                    while off <= h + 5.0 + 1e-6:
                        ql = _at(cx + nx * off, cy + ny * off)
                        if ql is not None and (best_l is None or ql[2] < best_l[0]):
                            best_l = (ql[2], off)
                        qr = _at(cx - nx * off, cy - ny * off)
                        if qr is not None and (best_r is None or qr[2] < best_r[0]):
                            best_r = (qr[2], off)
                        off += step_d
                    if best_l is not None and best_r is not None:
                        wet_l = _near_water(cx + nx * best_l[1], cy + ny * best_l[1])
                        wet_r = _near_water(cx - nx * best_r[1], cy - ny * best_r[1])
                        if wet_l or wet_r:
                            o = -(h + 2.0)
                            while o <= h + 2.0 + 1e-6:
                                q = _at(cx + nx * o, cy + ny * o)
                                if q is not None and (road_keep_mask is None or not road_keep_mask[q[0], q[1]]):
                                    frac = max(0.0, min(1.0, (o + best_r[1]) / max(1e-6, best_l[1] + best_r[1])))
                                    target = best_r[0] + (best_l[0] - best_r[0]) * frac
                                    if target < elevations[q[0], q[1]] - 0.05:
                                        elevations[q[0], q[1]] = target
                                        lowered += 1
                                o += step_d
                d += step_d
    return lowered


def _to_shapely_polygon(shape: Any) -> Any | None:
    """Convert a Shapely polygon, ``VegetationArea``, ``(outer, holes)`` tuple, or ring to a valid Shapely geometry."""
    if isinstance(shape, Polygon) or getattr(shape, "geom_type", None) == "MultiPolygon":
        poly: Any = shape
    elif hasattr(shape, "to_polygon"):
        poly = shape.to_polygon()
    elif isinstance(shape, tuple) and len(shape) == 2:
        outer, holes = shape
        outer_arr = np.asarray(outer, dtype=np.float64)
        if outer_arr.ndim != 2 or outer_arr.shape[0] < 3:
            return None
        hole_arrs = [np.asarray(h, dtype=np.float64) for h in (holes or ()) if len(h) >= 3]
        poly = Polygon(outer_arr, holes=hole_arrs)
    else:
        pts = np.asarray(shape, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 3:
            return None
        poly = Polygon(pts)

    if not poly.is_valid:
        poly = make_valid(poly)
        if poly.is_empty:
            return None
    return poly


def strip_forest_canopy(
    elevations: NDArray[np.float64],
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    forest_polygons: Sequence[Any],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    fallback_canopy_m: float = 12.0,
    canopy_height_m: float | None = None,
) -> tuple[int, dict[str, Any]]:
    """Rasterize forest mask, measure canopy jump across boundary, and subtract canopy height.

    Central Russian forests (birch, pine, spruce) add 10-15m of elevation in DSMs
    such as Copernicus DEM. Stripping this canopy height (clipped to 0-15m) inside
    woods before road grading prevents roads cut through forests from sitting in
    artificial 20m trenches.

    Args:
        elevations: (n, n) elevation grid, modified in place.
        layers: (n, n) material index grid, modified in place.
        material_index: Material key to index dictionary.
        forest_polygons: Sequence of forest polygons (coordinates or shapely Polygons).
        origin_x: World X of minimum corner.
        origin_y: World Y of minimum corner.
        cell_size_m: Ground spacing in metres.
        fallback_canopy_m: Default canopy height if boundary jump cannot be measured.

    Returns:
        (forest_cell_count, stats_dict).
    """
    n = elevations.shape[0]
    forest_mask = np.zeros((n, n), dtype=bool)
    all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m

    for shape in forest_polygons:
        poly = _to_shapely_polygon(shape)
        if poly is None:
            continue

        min_x, min_y, max_x, max_y = poly.bounds
        col_lo = max(0, math.floor((min_x - origin_x) / cell_size_m))
        col_hi = min(n - 1, math.ceil((max_x - origin_x) / cell_size_m))
        row_lo = max(0, math.floor((min_y - origin_y) / cell_size_m))
        row_hi = min(n - 1, math.ceil((max_y - origin_y) / cell_size_m))
        if col_hi < col_lo or row_hi < row_lo:
            continue

        ny = row_hi - row_lo + 1
        nx = col_hi - col_lo + 1
        grid_x = np.broadcast_to(all_x[col_lo : col_hi + 1][None, :], (ny, nx))
        grid_y = np.broadcast_to(all_y[row_lo : row_hi + 1][:, None], (ny, nx))

        inside = shapely.contains_xy(poly, grid_x.ravel(), grid_y.ravel()).reshape(ny, nx)
        forest_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside

    if not forest_mask.any():
        return 0, {"forest_cells": 0, "canopy_height_m": 0.0}

    # Morphological boundary detection: 1-cell inside vs 1-cell outside
    pad = np.pad(forest_mask, 1, mode="edge")
    has_outside_neighbor = (
        ~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:]
    )
    inside_edge = forest_mask & has_outside_neighbor

    has_inside_neighbor = (
        pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    )
    outside_edge = (~forest_mask) & has_inside_neighbor

    if canopy_height_m is not None:
        jump = float(canopy_height_m)
    elif inside_edge.any() and outside_edge.any():
        z_in = elevations[inside_edge]
        z_out = elevations[outside_edge]
        jump = float(np.mean(z_in) - np.mean(z_out))
    else:
        jump = fallback_canopy_m

    canopy_height = float(np.clip(jump, 0.0, 15.0))
    if canopy_height > 0.0:
        blur_r = round(3.5 / cell_size_m) if cell_size_m <= 4.0 else 0
        if blur_r > 0:
            # Smoothly feather canopy subtraction across the forest boundary (~7-8m)
            # and relax any residual DSM step inside the transition band so neither
            # smooth 30m DEM ramps nor sharp canopy boundaries create cliffs.
            canopy_weight = _box_blur_float(forest_mask.astype(np.float64), blur_r, passes=2)
            elevations -= canopy_height * canopy_weight
            edge_blend = np.clip(4.0 * canopy_weight * (1.0 - canopy_weight), 0.0, 1.0)
            if edge_blend.any():
                smoothed = _box_blur_float(elevations, blur_r, passes=2)
                elevations[:] = elevations * (1.0 - edge_blend) + smoothed * edge_blend
        else:
            elevations[forest_mask] -= canopy_height

    idx_forest_floor = material_index.get("ForestFloor")
    if idx_forest_floor is not None:
        if cell_size_m <= 4.0:
            mat_r = max(2, round(6.5 / cell_size_m))
            forest_weight = _box_blur_float(forest_mask.astype(np.float64), mat_r, passes=2)
            noise = _fbm_noise_grid(
                n,
                cell_size_m,
                origin_x,
                origin_y,
                seed=313,
                octaves_m=((64.0, 0.45), (22.0, 0.35), (max(5.0, 2.2 * cell_size_m), 0.20)),
            )
            # Deep forest cores stay ForestFloor; edges and small sparse tree clumps dither naturally
            paint_ff = forest_mask & ((forest_weight >= 0.84) | (forest_weight > (0.28 + 0.54 * noise)))
            layers[paint_ff] = idx_forest_floor
        else:
            layers[forest_mask] = idx_forest_floor

    forest_cells = int(forest_mask.sum())
    stats = {
        "forest_cells": forest_cells,
        "canopy_height_m": canopy_height,
    }
    return forest_cells, stats


def paint_landcover(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    polygons_by_material: dict[str, Sequence[Any]],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    natural_variation: bool = False,
) -> int:
    """Paint landcover polygons onto the terrain layer map.

    When ``natural_variation=True``, softens hard polygon boundaries with
    multi-scale noise dithering, breaks up monotonous ``Field`` blocks and open
    ``Grass`` meadows with ``Meadow`` / ``DryGrass`` patches, and avoids painting
    harsh brown ``ForestFloor`` slabs under tiny sparse tree clumps.

    Args:
        layers: (n, n) material index grid, modified in place.
        material_index: Mapping of material keys to layer indices.
        polygons_by_material: Mapping of material key to list of polygon shapes/rings.
        origin_x: World X of minimum corner.
        origin_y: World Y of minimum corner.
        cell_size_m: Ground spacing in metres.
        natural_variation: Enable organic noise-dithered edges and biome breakup.

    Returns:
        Total cells painted.
    """
    total_painted = 0
    n = layers.shape[0]
    all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m

    noise_macro: NDArray[np.float64] | None = None
    noise_detail: NDArray[np.float64] | None = None
    if natural_variation:
        noise_macro = _fbm_noise_grid(
            n,
            cell_size_m,
            origin_x,
            origin_y,
            seed=101,
            octaves_m=((120.0, 0.45), (44.0, 0.35), (max(14.0, 3.0 * cell_size_m), 0.20)),
        )
        noise_detail = _fbm_noise_grid(
            n,
            cell_size_m,
            origin_x,
            origin_y,
            seed=202,
            octaves_m=((36.0, 0.45), (14.0, 0.35), (max(3.5, 2.2 * cell_size_m), 0.20)),
        )

    hardscape_aliases = {"Concrete", "Parking", "Plaza", "Commercial", "Retail", "Industrial"}
    for mat_key, poly_list in polygons_by_material.items():
        is_hardscape = mat_key in hardscape_aliases
        mat_idx = material_index.get("Concrete" if is_hardscape else mat_key)
        if mat_idx is None:
            continue
        mask = np.zeros((n, n), dtype=bool)
        footprint_mask = np.zeros((n, n), dtype=bool)
        zone_mask = np.zeros((n, n), dtype=bool)
        for shape in poly_list:
            poly = _to_shapely_polygon(shape)
            if poly is None:
                continue
            min_x, min_y, max_x, max_y = poly.bounds
            col_lo = max(0, math.floor((min_x - origin_x) / cell_size_m))
            col_hi = min(n - 1, math.ceil((max_x - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min_y - origin_y) / cell_size_m))
            row_hi = min(n - 1, math.ceil((max_y - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            ny = row_hi - row_lo + 1
            nx = col_hi - col_lo + 1
            gx = np.broadcast_to(all_x[col_lo : col_hi + 1][None, :], (ny, nx))
            gy = np.broadcast_to(all_y[row_lo : row_hi + 1][:, None], (ny, nx))
            inside = shapely.contains_xy(poly, gx.ravel(), gy.ravel()).reshape(ny, nx)
            mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside
            if is_hardscape:
                if poly.area <= 25_000.0:
                    footprint_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside
                else:
                    zone_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside

        if not mask.any():
            continue

        if not natural_variation or cell_size_m > 4.0:
            layers[mask] = mat_idx
            total_painted += int(mask.sum())
            continue

        assert noise_macro is not None and noise_detail is not None
        if is_hardscape:
            # On fine grids (<= 2.0 m), buffer building-sized footprints (<= 25,000 m^2)
            # by ~10 m for courtyard/parking aprons. On coarse > 2.0 m grids (e.g. 4.0 m),
            # skip outward 10 m concrete/asphalt_worn dilation so jagged 4 m checkerboard
            # triangles never protrude into green urban courtyards (3D urban_dressing renders
            # exact aprons/drives cleanly above UrbanTurf).
            if cell_size_m <= 2.0:
                apron_r = max(1, round(10.0 / cell_size_m))
                apron_mask = (
                    _morph_mask(footprint_mask, apron_r, erode=False)
                    if footprint_mask.any()
                    else np.zeros((n, n), dtype=bool)
                )
            else:
                apron_mask = footprint_mask
            hardscape_mask = zone_mask | apron_mask
            idx_worn = material_index.get("Asphalt_worn", mat_idx)
            idx_asphalt = material_index.get("Asphalt", idx_worn)
            chosen_hs = np.full((n, n), mat_idx, dtype=np.uint8)
            apron_only = hardscape_mask & ~footprint_mask
            if apron_only.any():
                chosen_hs = np.where(apron_only & (noise_detail < 0.45), idx_worn, chosen_hs)
                chosen_hs = np.where(apron_only & (noise_detail >= 0.80), idx_asphalt, chosen_hs)
            if footprint_mask.any() and cell_size_m <= 2.0:
                chosen_hs = np.where(footprint_mask & (noise_detail >= 0.78), idx_worn, chosen_hs)
            layers[hardscape_mask] = chosen_hs[hardscape_mask]
            total_painted += int(hardscape_mask.sum())
            continue

        assert noise_macro is not None and noise_detail is not None
        feather_r = max(2, round(6.5 / cell_size_m))
        weight = _box_blur_float(mask.astype(np.float64), feather_r, passes=2)

        if mat_key == "ForestFloor":
            # Keep ForestFloor as natural mossy woodland humus pockets inside forest interiors
            # so large woods never render as stark dark-brown mud slabs; dither edges smoothly.
            paint_region = _morph_mask(mask, feather_r, erode=False) & (weight > (0.25 + 0.50 * noise_detail))
            idx_grass = material_index.get("Grass")
            idx_meadow = material_index.get("Meadow")
            chosen_ff = np.full((n, n), mat_idx, dtype=np.uint8)
            glade_val = noise_macro * 0.60 + noise_detail * 0.40
            if idx_grass is not None:
                grass_glade = (glade_val > 0.38) | (weight < 0.60)
                chosen_ff = np.where(grass_glade, idx_grass, chosen_ff)
            if idx_meadow is not None:
                meadow_glade = (glade_val > 0.64) & (noise_detail > 0.48)
                chosen_ff = np.where(meadow_glade, idx_meadow, chosen_ff)
            apply_ff = mask & paint_region
            layers[apply_ff] = chosen_ff[apply_ff]
            if idx_grass is not None:
                clear_edge = mask & ~apply_ff & (layers == mat_idx)
                layers[clear_edge] = idx_grass
            total_painted += int(apply_ff.sum())
        elif mat_key == "UrbanTurf":
            dilated = _morph_mask(mask, feather_r, erode=False)
            paint = dilated & (weight > (0.20 + 0.60 * noise_detail))
            idx_dry = material_index.get("DryGrass")
            chosen_ut = np.full((n, n), mat_idx, dtype=np.uint8)
            if idx_dry is not None:
                worn = noise_detail < 0.14
                chosen_ut = np.where(worn, idx_dry, chosen_ut)
            layers[paint] = chosen_ut[paint]
            total_painted += int(paint.sum())
        elif mat_key == "Field":
            # Organic dithered field borders + stubble/DryGrass/Meadow breakup inside large fields
            dilated = _morph_mask(mask, feather_r, erode=False)
            paint = dilated & (weight > (0.18 + 0.62 * noise_detail))
            idx_dry = material_index.get("DryGrass")
            idx_meadow = material_index.get("Meadow")
            chosen = np.full((n, n), mat_idx, dtype=np.uint8)
            if idx_dry is not None:
                dry_patch = (noise_macro * 0.65 + noise_detail * 0.35) < 0.48
                chosen = np.where(dry_patch, idx_dry, chosen)
            if idx_meadow is not None:
                meadow_patch = (noise_macro > 0.62) & (noise_detail > 0.44)
                chosen = np.where(meadow_patch, idx_meadow, chosen)
            layers[paint] = chosen[paint]
            total_painted += int(paint.sum())
        else:
            # Grass or other soft cover: feather boundary smoothly
            dilated = _morph_mask(mask, feather_r, erode=False)
            paint = dilated & (weight > (0.20 + 0.60 * noise_detail))
            layers[paint] = mat_idx
            total_painted += int(paint.sum())

    if natural_variation and cell_size_m <= 8.0:
        assert noise_macro is not None and noise_detail is not None
        idx_grass = material_index.get("Grass", 0)
        idx_meadow = material_index.get("Meadow")
        idx_dry = material_index.get("DryGrass")
        open_grass = layers == idx_grass
        if open_grass.any() and (idx_meadow is not None or idx_dry is not None):
            blend_val = noise_macro * 0.65 + noise_detail * 0.35
            if idx_meadow is not None:
                meadow_mask = open_grass & (blend_val > 0.54) & (blend_val <= 0.74)
                layers[meadow_mask] = idx_meadow
                total_painted += int(meadow_mask.sum())
            if idx_dry is not None:
                dry_mask = open_grass & (blend_val > 0.74)
                layers[dry_mask] = idx_dry
                total_painted += int(dry_mask.sum())

    return total_painted


class _GridOverlayDem:
    """DemSampler backed by the prepared terrain grid with DEM fallback outside."""

    def __init__(
        self,
        elevations: NDArray[np.float64],
        projection: RegionProjection,
        origin_x: float,
        origin_y: float,
        cell_size_m: float,
        fallback_dem: DemSampler,
    ) -> None:
        self._elevations = elevations
        self._projection = projection
        self._origin_x = origin_x
        self._origin_y = origin_y
        self._cell_size_m = cell_size_m
        self._fallback = fallback_dem

    def sample_world_array(self, xs: Any, ys: Any) -> NDArray[np.float64]:
        xs_arr = np.asarray(xs, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        shape = xs_arr.shape
        flat_x = xs_arr.ravel()
        flat_y = ys_arr.ravel()
        n = self._elevations.shape[0]
        fc = (flat_x - self._origin_x) / self._cell_size_m
        fr = (flat_y - self._origin_y) / self._cell_size_m
        in_grid = (fc >= 0.0) & (fc <= n - 1) & (fr >= 0.0) & (fr <= n - 1)

        out = np.empty(flat_x.shape, dtype=np.float64)
        if in_grid.any():
            fc_in = fc[in_grid]
            fr_in = fr[in_grid]
            c0 = np.floor(fc_in).astype(np.intp)
            r0 = np.floor(fr_in).astype(np.intp)
            c0 = np.minimum(c0, n - 2)
            r0 = np.minimum(r0, n - 2)
            dc = fc_in - c0
            dr = fr_in - r0
            z00 = self._elevations[r0, c0]
            z01 = self._elevations[r0, c0 + 1]
            z10 = self._elevations[r0 + 1, c0]
            z11 = self._elevations[r0 + 1, c0 + 1]
            out[in_grid] = (
                z00 * (1.0 - dc) * (1.0 - dr)
                + z01 * dc * (1.0 - dr)
                + z10 * (1.0 - dc) * dr
                + z11 * dc * dr
            )
        outside = ~in_grid
        if outside.any():
            out_lons, out_lats = self._projection.world_to_geo_array(flat_x[outside], flat_y[outside])
            out[outside] = np.asarray(
                self._fallback.sample_array(out_lons, out_lats),
                dtype=np.float64,
            )
        return out.reshape(shape)

    def sample_array(self, lons: Any, lats: Any) -> NDArray[np.float64]:
        lons_arr = np.asarray(lons, dtype=np.float64)
        lats_arr = np.asarray(lats, dtype=np.float64)
        xs, ys = self._projection.geo_to_world_array(lons_arr.ravel(), lats_arr.ravel())
        return self.sample_world_array(xs, ys).reshape(lons_arr.shape)


def _corridor_proximity_mask(
    corridors: Sequence[RoadCorridor],
    *,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
    radius_m: float,
) -> NDArray[np.bool_]:
    """Return a fast coarse-upsampled mask of cells within ``radius_m`` of any graded corridor."""
    if grid_size <= 0 or not corridors or radius_m <= 0.0:
        return np.zeros((grid_size, grid_size), dtype=bool)
    coarse_m = max(cell_size_m, min(32.0, max(8.0, radius_m / 8.0)))
    stride = max(1, round(coarse_m / cell_size_m))
    c_cell = stride * cell_size_m
    c_n = math.ceil(grid_size / stride)
    coarse = np.zeros((c_n, c_n), dtype=bool)

    step_m = max(1.0, c_cell * 0.5)
    for corridor in corridors:
        if not corridor.grade_terrain or corridor.points.shape[0] < 2:
            continue
        pts = corridor.points
        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, math.ceil(seg_len / step_m))
            ts = np.linspace(0.0, 1.0, steps + 1)
            xs = x0 + ts * (x1 - x0)
            ys = y0 + ts * (y1 - y0)
            cc = np.rint((xs - origin_x) / c_cell).astype(np.intp)
            cr = np.rint((ys - origin_y) / c_cell).astype(np.intp)
            valid = (cr >= 0) & (cr < c_n) & (cc >= 0) & (cc < c_n)
            if valid.any():
                coarse[cr[valid], cc[valid]] = True

    if not coarse.any():
        return np.zeros((grid_size, grid_size), dtype=bool)
    dil_r = max(1, math.ceil(radius_m / c_cell))
    dilated = _morph_mask(coarse, dil_r, erode=False)
    if stride == 1:
        return dilated[:grid_size, :grid_size]
    return np.repeat(np.repeat(dilated, stride, axis=0), stride, axis=1)[:grid_size, :grid_size]


def _dense_urban_corridor_mask(
    corridors: Sequence[RoadCorridor],
    *,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
) -> NDArray[np.bool_]:
    """Identify dense urban street clusters on a 16 m coarse grid."""
    if grid_size <= 0 or not corridors:
        return np.zeros((grid_size, grid_size), dtype=bool)
    u_cell = max(cell_size_m, 16.0)
    stride = max(1, round(u_cell / cell_size_m))
    c_cell = stride * cell_size_m
    c_n = math.ceil(grid_size / stride)
    road_hits = np.zeros((c_n, c_n), dtype=np.float64)

    step_m = max(1.0, c_cell * 0.5)
    for corridor in corridors:
        if (
            not corridor.grade_terrain
            or corridor.material_key not in {"Asphalt", "Asphalt_worn", "Concrete"}
            or corridor.points.shape[0] < 2
        ):
            continue
        pts = corridor.points
        touched_cells: set[tuple[int, int]] = set()
        for i in range(pts.shape[0] - 1):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, math.ceil(seg_len / step_m))
            ts = np.linspace(0.0, 1.0, steps + 1)
            xs = x0 + ts * (x1 - x0)
            ys = y0 + ts * (y1 - y0)
            cc = np.rint((xs - origin_x) / c_cell).astype(np.intp)
            cr = np.rint((ys - origin_y) / c_cell).astype(np.intp)
            valid = (cr >= 0) & (cr < c_n) & (cc >= 0) & (cc < c_n)
            for r_i, c_i in zip(cr[valid].tolist(), cc[valid].tolist(), strict=True):
                touched_cells.add((r_i, c_i))
        for r_i, c_i in touched_cells:
            road_hits[r_i, c_i] += 1.0

    if not np.any(road_hits):
        return np.zeros((grid_size, grid_size), dtype=bool)
    density = _box_blur_float(road_hits, radius=4, passes=1)
    dense_coarse = _morph_mask(density >= 0.25, radius=2, erode=False)
    if stride == 1:
        return dense_coarse[:grid_size, :grid_size]
    return np.repeat(np.repeat(dense_coarse, stride, axis=0), stride, axis=1)[:grid_size, :grid_size]


def _apply_urban_grounding(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    *,
    corridors: Sequence[RoadCorridor],
    urban_polygons: Sequence[Any] | None,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
) -> int:
    """Replace raw pasture grass around buildings and dense urban streets with trimmed urban turf."""
    idx_urban = material_index.get("UrbanTurf")
    if idx_urban is None or cell_size_m > 8.0:
        return 0
    n = layers.shape[0]
    urban_mask = np.zeros((n, n), dtype=bool)
    poly_edge_mask = np.zeros((n, n), dtype=bool)

    hardscape_mask = np.zeros((n, n), dtype=bool)
    for hs_key in ("Concrete", "Asphalt_worn", "Asphalt"):
        hs_idx = material_index.get(hs_key)
        if hs_idx is not None:
            hardscape_mask |= layers == hs_idx
    if hardscape_mask.any():
        urban_r = max(1, round(24.0 / cell_size_m))
        urban_mask |= _morph_mask(hardscape_mask, urban_r, erode=False)

    if urban_polygons:
        all_x = origin_x + np.arange(n, dtype=np.float64) * cell_size_m
        all_y = origin_y + np.arange(n, dtype=np.float64) * cell_size_m
        poly_mask = np.zeros((n, n), dtype=bool)
        for shape in urban_polygons:
            poly = _to_shapely_polygon(shape)
            if poly is None:
                continue
            min_x, min_y, max_x, max_y = poly.bounds
            col_lo = max(0, math.floor((min_x - origin_x) / cell_size_m))
            col_hi = min(n - 1, math.ceil((max_x - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min_y - origin_y) / cell_size_m))
            row_hi = min(n - 1, math.ceil((max_y - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            ny = row_hi - row_lo + 1
            nx = col_hi - col_lo + 1
            gx = np.broadcast_to(all_x[col_lo : col_hi + 1][None, :], (ny, nx))
            gy = np.broadcast_to(all_y[row_lo : row_hi + 1][:, None], (ny, nx))
            inside = shapely.contains_xy(poly, gx.ravel(), gy.ravel()).reshape(ny, nx)
            poly_mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside
        if poly_mask.any():
            urban_r = max(1, round(16.0 / cell_size_m))
            urban_mask |= _morph_mask(poly_mask, urban_r, erode=False)
            poly_edge_mask |= _morph_mask(poly_mask, max(1, round(6.0 / cell_size_m)), erode=False)

    if corridors:
        urban_mask |= _dense_urban_corridor_mask(
            corridors,
            origin_x=origin_x,
            origin_y=origin_y,
            grid_size=n,
            cell_size_m=cell_size_m,
        )

    if not urban_mask.any():
        return 0

    pasture_ids = [
        material_index[k]
        for k in ("Grass", "Meadow", "DryGrass")
        if k in material_index
    ]
    if not pasture_ids:
        return 0
    replaceable = urban_mask & np.isin(layers, pasture_ids)
    if not replaceable.any():
        return 0

    chosen = np.full((n, n), idx_urban, dtype=np.uint8)
    idx_dirt = material_index.get("Dirt")
    if idx_dirt is not None and poly_edge_mask.any():
        noise_detail = _fbm_noise_grid(
            n,
            cell_size_m,
            origin_x,
            origin_y,
            seed=503,
            octaves_m=((32.0, 0.45), (12.0, 0.35), (max(3.5, 2.0 * cell_size_m), 0.20)),
        )
        near_hardscape = (
            _morph_mask(hardscape_mask, max(1, round(3.0 / cell_size_m)), erode=False)
            if hardscape_mask.any()
            else np.zeros((n, n), dtype=bool)
        )
        courtyard_soil = poly_edge_mask & ~near_hardscape & (noise_detail < 0.06)
        chosen = np.where(courtyard_soil, idx_dirt, chosen)

    layers[replaceable] = chosen[replaceable]
    return int(replaceable.sum())


def stamp_urban_hardscape_layers(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    concrete_polygons: Sequence[Any] = (),
    asphalt_polygons: Sequence[Any] = (),
) -> int:
    """Stamp emitted urban sidewalks/plazas and aprons/driveways onto terrain layers.

    Existing ``Asphalt`` carriageway cells are never overwritten.
    - On fine grids (``cell_size_m < 2.0``, e.g. ``1.0 m``): ``concrete_polygons``
      are padded by ``max(0.35, 0.35 * cell_size_m)`` so sidewalk edges suppress
      adjacent grass/GroundCover bleed, and ``asphalt_polygons`` stamp ``Asphalt_worn``.
    - On coarse grids (``cell_size_m >= 2.0``, e.g. ``4.0 m``): narrow strips such
      as sidewalks and courtyard drives (``area < 400 m^2`` or eroded to empty at
      ``-0.55 * cell_size_m``) are NOT painted with high-contrast ``Concrete`` or
      ``Asphalt_worn`` (which would protrude as jagged 4 m sawtooth triangles outside
      the 3D ``urban_dressing`` meshes); instead groundcover under these strips
      is masked with ``RoadsideTurf`` while only deeply interior cells of large
      paved plazas/lots (``area >= 400 m^2`` eroded inward by ``0.55 * cell_size_m``)
      receive ``Concrete`` / ``Asphalt_worn``.
    """
    if layers.ndim != 2 or layers.size == 0 or cell_size_m <= 0:
        return 0

    idx_concrete = material_index.get("Concrete")
    idx_asphalt_worn = material_index.get("Asphalt_worn", material_index.get("Asphalt"))
    idx_asphalt = material_index.get("Asphalt")
    idx_road_verge = material_index.get("RoadVerge")
    idx_roadside = material_index.get("RoadsideTurf")
    if idx_concrete is None and idx_asphalt_worn is None and idx_roadside is None:
        return 0

    ny, nx = layers.shape
    all_x = origin_x + np.arange(nx, dtype=np.float64) * cell_size_m
    all_y = origin_y + np.arange(ny, dtype=np.float64) * cell_size_m
    carriageway_mask = np.zeros((ny, nx), dtype=bool)
    if idx_asphalt is not None:
        carriageway_mask |= layers == idx_asphalt
    if idx_road_verge is not None:
        carriageway_mask |= layers == idx_road_verge

    def _rasterize_polys(
        polys: Sequence[Any],
        buffer_m: float,
        *,
        min_area_m2: float = 0.0,
    ) -> NDArray[np.bool_]:
        mask = np.zeros((ny, nx), dtype=bool)
        for shape in polys:
            if shape is None or (hasattr(shape, "is_empty") and shape.is_empty):
                continue
            if getattr(shape, "geom_type", None) == "GeometryCollection":
                sub_polys = [
                    g for g in getattr(shape, "geoms", ())
                    if getattr(g, "geom_type", None) in {"Polygon", "MultiPolygon"} and not g.is_empty
                ]
                if not sub_polys:
                    continue
                poly: Any = shapely.unary_union(sub_polys)
            else:
                poly = _to_shapely_polygon(shape)
            if poly is None or poly.is_empty:
                continue
            if min_area_m2 > 0.0 and float(poly.area) < min_area_m2:
                continue
            if buffer_m != 0.0:
                poly = poly.buffer(buffer_m)
                if poly.is_empty:
                    continue
            min_x, min_y, max_x, max_y = poly.bounds
            col_lo = max(0, math.floor((min_x - origin_x) / cell_size_m))
            col_hi = min(nx - 1, math.ceil((max_x - origin_x) / cell_size_m))
            row_lo = max(0, math.floor((min_y - origin_y) / cell_size_m))
            row_hi = min(ny - 1, math.ceil((max_y - origin_y) / cell_size_m))
            if col_hi < col_lo or row_hi < row_lo:
                continue
            sub_ny = row_hi - row_lo + 1
            sub_nx = col_hi - col_lo + 1
            gx = np.broadcast_to(all_x[col_lo : col_hi + 1][None, :], (sub_ny, sub_nx))
            gy = np.broadcast_to(all_y[row_lo : row_hi + 1][:, None], (sub_ny, sub_nx))
            inside = shapely.contains_xy(poly, gx.ravel(), gy.ravel()).reshape(sub_ny, sub_nx)
            mask[row_lo : row_hi + 1, col_lo : col_hi + 1] |= inside
        return mask

    stamped = np.zeros((ny, nx), dtype=bool)
    if idx_roadside is not None and (asphalt_polygons or concrete_polygons):
        # A driveway or sidewalk can run entirely between terrain vertices.
        # Cover the full blend support, not just vertices under the mesh.
        all_polys = [*asphalt_polygons, *concrete_polygons]
        reach = groundcover_reach_by_layer(tuple(material_index))
        for margin in (SHORT_COVER_REACH_M, TALL_COVER_REACH_M):
            ids = [material_index[key] for key, dist in reach.items() if dist == margin]
            if not ids:
                continue
            targets = np.isin(layers, ids)
            if targets.any():
                targets &= _rasterize_polys(all_polys, math.sqrt(2.0) * cell_size_m + margin)
                layers[targets] = idx_roadside
                stamped |= targets

    if float(cell_size_m) >= 2.0:
        # Coarse grid: prevent 4 m sawtooth Concrete/Asphalt_worn/Gravel triangles
        # protruding outside 3D sidewalks and courtyard drives into green lawns.
        inset_m = -0.55 * float(cell_size_m)
        min_plaza_area_m2 = 400.0
        if asphalt_polygons and idx_asphalt_worn is not None:
            asphalt_interior = (
                _rasterize_polys(asphalt_polygons, inset_m, min_area_m2=min_plaza_area_m2)
                & ~carriageway_mask
            )
            if asphalt_interior.any():
                layers[asphalt_interior] = idx_asphalt_worn
                stamped |= asphalt_interior

        if concrete_polygons and idx_concrete is not None:
            concrete_interior = (
                _rasterize_polys(concrete_polygons, inset_m, min_area_m2=min_plaza_area_m2)
                & ~carriageway_mask
            )
            if concrete_interior.any():
                layers[concrete_interior] = idx_concrete
                stamped |= concrete_interior

        return int(stamped.sum())

    if asphalt_polygons and idx_asphalt_worn is not None:
        asphalt_mask = _rasterize_polys(asphalt_polygons, 0.0) & ~carriageway_mask
        if asphalt_mask.any():
            layers[asphalt_mask] = idx_asphalt_worn
            stamped |= asphalt_mask

    if concrete_polygons and idx_concrete is not None:
        pad_m = max(0.35, 0.35 * float(cell_size_m))
        concrete_mask = _rasterize_polys(concrete_polygons, pad_m) & ~carriageway_mask
        if concrete_mask.any():
            layers[concrete_mask] = idx_concrete
            stamped |= concrete_mask

    return int(stamped.sum())


_HARDSCAPE_BUILDING_TAGS = frozenset({
    "commercial",
    "retail",
    "industrial",
    "school",
    "civic",
    "hospital",
    "apartments",
    "public",
    "warehouse",
    "manufacture",
})


_RELIGIOUS_BUILDING_TAGS = frozenset({
    "church",
    "cathedral",
    "chapel",
    "monastery",
    "mosque",
    "synagogue",
    "place_of_worship",
})

_AZS_BUILDING_TAGS = frozenset({
    "fuel",
    "service",
    "gas",
})


def _extract_building_polygon(item: Any) -> Polygon | None:
    """Best-effort Shapely Polygon from a BuildingFootprint or raw ring."""
    shape = getattr(item, "polygon", None)
    if shape is None:
        shape = getattr(item, "ring", None)
    if shape is None:
        shape = item
    poly = _to_shapely_polygon(shape)
    if poly is None or poly.is_empty:
        return None
    return poly


def _is_religious_building_item(item: Any) -> bool:
    """Return True if ``item`` represents a church, cathedral, chapel, or place of worship."""
    for attr in ("archetype", "building_tag", "klass"):
        val = str(getattr(item, attr, "") or "").strip().lower()
        if val in _RELIGIOUS_BUILDING_TAGS:
            return True
    tags = getattr(item, "tags", None) or {}
    if isinstance(tags, dict):
        if str(tags.get("building", "")).strip().lower() in _RELIGIOUS_BUILDING_TAGS:
            return True
        if str(tags.get("amenity", "")).strip().lower() == "place_of_worship":
            return True
    return False


def _is_azs_building_item(item: Any) -> bool:
    """Return True if ``item`` represents an AZS fuel station canopy/kiosk."""
    for attr in ("archetype", "building_tag", "klass"):
        val = str(getattr(item, attr, "") or "").strip().lower()
        if val in _AZS_BUILDING_TAGS:
            return True
    tags = getattr(item, "tags", None) or {}
    if isinstance(tags, dict):
        if str(tags.get("amenity", "")).strip().lower() == "fuel":
            return True
        if str(tags.get("shop", "")).strip().lower() == "gas":
            return True
    return False


def _collect_hardscape_building_polygons(
    building_footprints: Sequence[Any],
    *,
    apron_buffer_m: float = 2.2,
    min_building_area_m2: float = 16.0,
) -> list[Any]:
    """Extract buffered hardscape apron polygons for urban/suburban buildings.

    Covers ALL building footprints (including untagged ``building=yes`` houses
    and ``levels=1`` buildings previously skipped by ``levels >= 3``), excluding
    only tiny sheds/outbuildings smaller than ``min_building_area_m2``.
    """
    out: list[Any] = []
    for item in building_footprints:
        # BuildingFootprint is a NamedTuple; check object attributes BEFORE isinstance(..., tuple)
        if not hasattr(item, "polygon") and not hasattr(item, "ring"):
            if isinstance(item, (Polygon, np.ndarray, list, tuple)):
                poly = _to_shapely_polygon(item)
                if poly is not None and not poly.is_empty and float(poly.area) >= min_building_area_m2:
                    out.append(poly.buffer(apron_buffer_m) if apron_buffer_m > 0.0 else poly)
                continue
        if _is_religious_building_item(item) or _is_azs_building_item(item):
            continue
        btag = str(getattr(item, "building_tag", "") or getattr(item, "klass", "") or "").strip().lower()
        tags = getattr(item, "tags", None) or {}
        tag_b = str(tags.get("building", "")).strip().lower() if isinstance(tags, dict) else ""
        if btag == "shed" or tag_b == "shed":
            poly = _extract_building_polygon(item)
            if poly is None or float(poly.area) < min_building_area_m2:
                continue
        poly = _extract_building_polygon(item)
        if poly is None or float(poly.area) < min_building_area_m2:
            continue
        buffered = poly.buffer(apron_buffer_m) if apron_buffer_m > 0.0 else poly
        if not buffered.is_empty:
            out.append(buffered)
    return out


_PREOBRAZHENSKY_CATHEDRAL = 123304196
_CATHEDRAL_APRON_M = 4.0


def restore_church_lawn(
    layers: NDArray[np.uint8],
    material_index: dict[str, int],
    building: Any,
    *,
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    churchyard: Any = None,
    corridors: Sequence[RoadCorridor] = (),
) -> int:
    """Restore lawn between the cathedral apron and the mapped religious parcel boundary.

    Apply after generic landcover's extra 10 m hardscape dilation. When reworking
    an already graded layer grid, pass its corridors to protect existing roads.
    """
    poly = _extract_building_polygon(building)
    lawn = material_index.get("UrbanTurf", material_index.get("Grass"))
    if poly is None or lawn is None:
        return 0
    parcel = _to_shapely_polygon(churchyard) if churchyard is not None else poly.buffer(15.0)
    if parcel is None or parcel.is_empty:
        return 0
    x0, y0, x1, y1 = parcel.bounds
    c0 = max(0, math.floor((x0 - origin_x) / cell_size_m))
    r0 = max(0, math.floor((y0 - origin_y) / cell_size_m))
    c1 = min(layers.shape[1], math.ceil((x1 - origin_x) / cell_size_m) + 1)
    r1 = min(layers.shape[0], math.ceil((y1 - origin_y) / cell_size_m) + 1)
    if c1 <= c0 or r1 <= r0:
        return 0
    xs = origin_x + np.arange(c0, c1, dtype=np.float64) * cell_size_m
    ys = origin_y + np.arange(r0, r1, dtype=np.float64) * cell_size_m
    zone = layers[r0:r1, c0:c1]
    hardscape = [material_index[k] for k in ("Concrete", "UrbanPlaza", "Asphalt", "Asphalt_worn") if k in material_index]
    restore = np.isin(zone, hardscape) & shapely.contains_xy(parcel, xs[None, :], ys[:, None])
    restore &= ~shapely.intersects_xy(poly.buffer(_CATHEDRAL_APRON_M), xs[None, :], ys[:, None])
    if corridors:
        nearby = [
            c for c in corridors
            if c.grade_terrain
            and c.points[:, 0].max() + c.half_width_m + cell_size_m >= x0
            and c.points[:, 0].min() - c.half_width_m - cell_size_m <= x1
            and c.points[:, 1].max() + c.half_width_m + cell_size_m >= y0
            and c.points[:, 1].min() - c.half_width_m - cell_size_m <= y1
        ]
        if nearby:
            road = build_road_keep_mask(
                nearby,
                origin_x=float(xs[0]),
                origin_y=float(ys[0]),
                grid_size=max(zone.shape),
                cell_size_m=cell_size_m,
                road_clearance_m=cell_size_m,
            )
            restore &= ~road[: len(ys), : len(xs)]
    zone[restore] = lawn
    return int(np.count_nonzero(restore))


def _collect_church_plaza_polygons(
    building_footprints: Sequence[Any],
    *,
    plaza_buffer_m: float = 15.0,
) -> list[Any]:
    """Return ``+plaza_buffer_m`` tiled plaza polygons around religious buildings."""
    out: list[Any] = []
    for item in building_footprints:
        if not _is_religious_building_item(item):
            continue
        poly = _extract_building_polygon(item)
        if poly is not None:
            radius = _CATHEDRAL_APRON_M if getattr(item, "osm_id", None) == _PREOBRAZHENSKY_CATHEDRAL else plaza_buffer_m
            buffered = poly.buffer(radius) if radius > 0.0 else poly
            if not buffered.is_empty:
                out.append(buffered)
    return out


def _collect_azs_apron_polygons(
    building_footprints: Sequence[Any],
    *,
    apron_buffer_m: float = 12.0,
) -> list[Any]:
    """Return continuous ``+apron_buffer_m`` asphalt access aprons around AZS sites."""
    out: list[Any] = []
    for item in building_footprints:
        if not _is_azs_building_item(item):
            continue
        poly = _extract_building_polygon(item)
        if poly is not None:
            buffered = poly.buffer(apron_buffer_m) if apron_buffer_m > 0.0 else poly
            if not buffered.is_empty:
                out.append(buffered)
    return out


def _collect_building_road_connectors(
    building_footprints: Sequence[Any],
    road_corridors: Sequence[Any],
    *,
    max_dist_m: float = 14.0,
    half_width_m: float = 1.6,
) -> list[Any]:
    """Connect building frontages to the nearest road/sidewalk corridor within ``max_dist_m``."""
    if not building_footprints or not road_corridors:
        return []
    from shapely.geometry import LineString as _LineString
    from shapely.ops import nearest_points as _nearest_points

    road_lines: list[Any] = []
    for rd in road_corridors:
        pts = getattr(rd, "points", None)
        if pts is None or len(pts) < 2:
            continue
        line = _LineString([(float(p[0]), float(p[1])) for p in pts])
        if not line.is_empty and line.length > 0.5:
            road_lines.append(line)
    if not road_lines:
        return []

    out: list[Any] = []
    for item in building_footprints:
        poly = _extract_building_polygon(item)
        if poly is None or float(poly.area) < 16.0:
            continue
        best_line: Any = None
        best_dist = max_dist_m + 1e-6
        px0, py0, px1, py1 = poly.bounds
        for line in road_lines:
            lx0, ly0, lx1, ly1 = line.bounds
            if lx1 < px0 - max_dist_m or lx0 > px1 + max_dist_m or ly1 < py0 - max_dist_m or ly0 > py1 + max_dist_m:
                continue
            d = float(poly.distance(line))
            if d < best_dist:
                best_dist = d
                best_line = line
        if best_line is None or best_dist <= 0.25 or best_dist > max_dist_m:
            continue
        p_b, p_r = _nearest_points(poly, best_line)
        strip = _LineString([(float(p_b.x), float(p_b.y)), (float(p_r.x), float(p_r.y))]).buffer(
            half_width_m, cap_style="flat"
        )
        if not strip.is_empty:
            out.append(strip)
    return out


def _cosine_taper_corridor_at_s(
    corridor: RoadCorridor,
    s_cross: float,
    target_z: float,
    *,
    max_grade: float,
    min_len_m: float,
    max_len_m: float,
) -> float:
    """Smoothly taper ``corridor.surface_z`` to ``target_z`` at station ``s_cross``."""
    pts = corridor.points
    sz = corridor.surface_z
    if sz is None or pts.shape[0] < 2:
        return 0.0
    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    cur_z = float(np.interp(s_cross, cum, sz))
    dz = target_z - cur_z
    if abs(dz) <= 0.05:
        return 0.0
    half_len = min(max_len_m, max(min_len_m, (math.pi * 0.5) * abs(dz) / max(0.01, max_grade)))
    dist = np.abs(cum - s_cross)
    mask = dist < half_len
    if not np.any(mask):
        return 0.0
    w = 0.5 * (1.0 + np.cos(math.pi * (dist[mask] / half_len)))
    new_sz = sz.copy()
    new_sz[mask] = sz[mask] + dz * w
    corridor.surface_z = new_sz  # type: ignore[misc]
    return abs(dz)


def _equalize_rail_road_crossings(corridors: list[RoadCorridor]) -> dict[str, int | float]:
    """Smoothly equalize at-grade railway/road crossings without steep road humps.

    Biases consensus crossing Z toward the road elevation (``0.70 * z_road + 0.30 * z_rail``)
    and cosine-tapers both corridors so road grade stays ``<= 5%`` and rail grade ``<= 2.5%``.
    """
    rails = [
        c for c in corridors
        if c.grade_terrain and c.surface_z is not None and c.points.shape[0] >= 2 and c.key.startswith("railway_")
    ]
    roads = [
        c for c in corridors
        if c.grade_terrain and c.surface_z is not None and c.points.shape[0] >= 2
        and not c.key.startswith("railway_") and not c.key.startswith("ramp_")
    ]
    if not rails or not roads:
        return {"crossings": 0, "max_delta_m": 0.0}

    crossings = 0
    max_delta = 0.0
    road_bboxes = [
        (float(r.points[:, 0].min()), float(r.points[:, 1].min()), float(r.points[:, 0].max()), float(r.points[:, 1].max()))
        for r in roads
    ]
    for rw in rails:
        rp = rw.points
        rx0, ry0 = float(rp[:, 0].min()), float(rp[:, 1].min())
        rx1, ry1 = float(rp[:, 0].max()), float(rp[:, 1].max())
        r_cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(rp, axis=0).T))))
        for rd, (dx0, dy0, dx1, dy1) in zip(roads, road_bboxes, strict=True):
            if rx1 < dx0 or dx1 < rx0 or ry1 < dy0 or dy1 < ry0:
                continue
            dp = rd.points
            d_cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(dp, axis=0).T))))
            # Find first geometric segment intersection
            hit: tuple[float, float] | None = None
            for i in range(rp.shape[0] - 1):
                ax, ay = float(rp[i, 0]), float(rp[i, 1])
                bx, by = float(rp[i + 1, 0]), float(rp[i + 1, 1])
                abx, aby = bx - ax, by - ay
                smin_x, smax_x = (ax, bx) if ax <= bx else (bx, ax)
                smin_y, smax_y = (ay, by) if ay <= by else (by, ay)
                for j in range(dp.shape[0] - 1):
                    cx, cy = float(dp[j, 0]), float(dp[j, 1])
                    ex, ey = float(dp[j + 1, 0]), float(dp[j + 1, 1])
                    if smax_x < min(cx, ex) or max(cx, ex) < smin_x or smax_y < min(cy, ey) or max(cy, ey) < smin_y:
                        continue
                    cdx, cdy = ex - cx, ey - cy
                    denom = abx * cdy - aby * cdx
                    if abs(denom) < 1e-9:
                        continue
                    t = ((cx - ax) * cdy - (cy - ay) * cdx) / denom
                    u = ((cx - ax) * aby - (cy - ay) * abx) / denom
                    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                        s_rail = float(r_cum[i] + t * (r_cum[i + 1] - r_cum[i]))
                        s_road = float(d_cum[j] + u * (d_cum[j + 1] - d_cum[j]))
                        hit = (s_rail, s_road)
                        break
                if hit is not None:
                    break
            if hit is None or rw.surface_z is None or rd.surface_z is None:
                continue
            s_rail, s_road = hit
            z_rail = float(np.interp(s_rail, r_cum, rw.surface_z))
            z_road = float(np.interp(s_road, d_cum, rd.surface_z))
            dz_gap = abs(z_rail - z_road)
            if dz_gap <= 0.12:
                continue
            # Bias strongly toward road elevation so rails never sink beneath the road
            # and embankments never yank roads skyward.
            z_cross = 0.85 * z_road + 0.15 * z_rail
            _cosine_taper_corridor_at_s(rd, s_road, z_cross, max_grade=0.05, min_len_m=45.0, max_len_m=160.0)
            _cosine_taper_corridor_at_s(rw, s_rail, z_cross, max_grade=0.025, min_len_m=60.0, max_len_m=180.0)
            crossings += 1
            max_delta = max(max_delta, dz_gap)
    return {"crossings": crossings, "max_delta_m": round(max_delta, 3)}


def build_terrain(
    dem: DemSampler,
    projection: RegionProjection,
    *,
    origin_x: float,
    origin_y: float,
    grid_size: int,
    cell_size_m: float,
    corridors: Sequence[RoadCorridor] = (),
    material_order: Sequence[str] = DEFAULT_MATERIAL_ORDER,
    ground_margin_m: float = 5.0,
    max_height_m: float | None = None,
    sample_step_m: float | None = None,
    smooth_window_m: float = 120.0,
    max_grade: float = 0.12,
    max_grade_by_class: Mapping[str, float] | None = None,
    cross_slope_limit: float | None = None,
    bridge_ramp_grade: float | None = None,
    verge_policy: str | None = None,
    chain_same_class_ways: bool = True,
    progress: Any = None,
    water_network: Any | None = None,
    forest_polygons: Sequence[Any] | None = None,
    landcover_polygons: dict[str, Sequence[Any]] | None = None,
    satellite_tex: str | None = None,
    canopy_height_m: float | None = None,
    carve_water_fn: Any | None = None,
    paint_landcover_fn: Any | None = None,
    bridge_roads: Sequence[Any] | None = None,
    road_settings: Any | None = None,
    urban_polygons: Sequence[Any] | None = None,
    building_footprints: Sequence[Any] | None = None,
) -> TerrainBuild:
    """Build a complete terrain grid from a DEM plus optional road corridors.

    Args:
        dem: Elevation source.
        projection: World plane transform.
        origin_x: World X of the grid's minimum corner.
        origin_y: World Y of the grid's minimum corner.
        grid_size: Vertices per side.
        cell_size_m: Ground spacing in metres.
        corridors: Roads whose ground should be graded. Corridors without a
            ``surface_z`` get one derived from the DEM.
        material_order: Material keys in layer-map index order. Index 0 is the
            background fill.
        ground_margin_m: Headroom above and below the elevation range.
        max_height_m: Fixed vertical range, or ``None`` to derive it.
        sample_step_m: Road profile resampling spacing.
        smooth_window_m: Road profile smoothing window.
        max_grade: Maximum road gradient.
        progress: Optional callable ``progress(fraction, message)``.
        water_network: Extracted WaterNetwork for channel and basin carving.
        forest_polygons: Sequence of forest polygons for canopy stripping before grading.
        landcover_polygons: Mapping of material keys to polygon lists.
        satellite_tex: Optional path to satellite imagery / orthophoto base texture.
        canopy_height_m: Fixed canopy height override in metres.
        carve_water_fn: Optional custom water carving callable.
        paint_landcover_fn: Optional custom landcover painting callable.

    Returns:
        The completed :class:`TerrainBuild`.

    Raises:
        ValueError: If the grid geometry is invalid or the DEM has no data.
    """
    from ivanovo2beam.beamng.ter import MAX_SIZE, MIN_SIZE

    if not (MIN_SIZE <= grid_size <= MAX_SIZE) or grid_size & (grid_size - 1):
        raise ValueError(f"grid_size {grid_size} must be a power of two in [{MIN_SIZE}, {MAX_SIZE}]")
    if cell_size_m <= 0:
        raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")

    def report(fraction: float, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    materials = tuple(material_order)
    material_index = {key: i for i, key in enumerate(materials)}

    report(0.05, f"sampling DEM onto a {grid_size}x{grid_size} grid")
    elevations = sample_dem_onto_grid(dem, projection, origin_x, origin_y, grid_size, cell_size_m)
    invalid = ~np.isfinite(elevations)
    if invalid.all():
        raise ValueError("DEM returned no finite elevations over the terrain extent")
    gap_cells = int(invalid.sum())
    leftover = 0.0
    if gap_cells:
        report(0.35, f"filling {gap_cells} DEM gaps")
        _, leftover = _fill_dem_gaps(elevations, invalid)
        if leftover:
            report(0.36, f"{leftover:.0f} cells had no valid neighbour; used the mean elevation")

    grid_extent = (grid_size - 1) * cell_size_m
    stats: dict[str, Any] = {
        "grid_size": grid_size,
        "cell_size_m": cell_size_m,
        "extent_m": grid_extent,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "dem_min_m": float(elevations.min()),
        "dem_max_m": float(elevations.max()),
        "dem_gap_cells": gap_cells,
        "dem_gap_cells_unfilled": int(leftover),
    }

    layers = np.zeros((grid_size, grid_size), dtype=np.uint8)

    # 1. Forest canopy stripping filter (BEFORE road grading!)
    if forest_polygons:
        report(0.38, f"stripping canopy from {len(forest_polygons)} forest polygons")
        forest_cells, forest_stats = strip_forest_canopy(
            elevations,
            layers,
            material_index,
            forest_polygons,
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size_m=cell_size_m,
            fallback_canopy_m=canopy_height_m if canopy_height_m is not None else 12.0,
            canopy_height_m=canopy_height_m,
        )
        stats["forest_cells"] = forest_cells
        stats.update(forest_stats)

    # 2. Landcover material painting + Russian summer meadow variation
    effective_landcover = dict(landcover_polygons) if landcover_polygons else {}
    churchyards = effective_landcover.pop("Churchyard", ())
    if building_footprints:
        extra_hs = _collect_hardscape_building_polygons(building_footprints)
        if extra_hs:
            hs_key = "UrbanHardscape" if "UrbanHardscape" in material_index else "Concrete"
            effective_landcover[hs_key] = list(effective_landcover.get(hs_key, ())) + extra_hs
        church_plazas = _collect_church_plaza_polygons(building_footprints, plaza_buffer_m=15.0)
        if church_plazas:
            plaza_key = "UrbanPlaza" if "UrbanPlaza" in material_index else "Concrete"
            effective_landcover[plaza_key] = list(effective_landcover.get(plaza_key, ())) + church_plazas
        azs_aprons = _collect_azs_apron_polygons(building_footprints, apron_buffer_m=12.0)
        if azs_aprons:
            azs_key = "Asphalt_worn" if "Asphalt_worn" in material_index else "Asphalt"
            effective_landcover[azs_key] = list(effective_landcover.get(azs_key, ())) + azs_aprons
        if corridors:
            connectors = _collect_building_road_connectors(building_footprints, corridors, max_dist_m=14.0)
            if connectors:
                hs_key = "UrbanHardscape" if "UrbanHardscape" in material_index else "Concrete"
                effective_landcover[hs_key] = list(effective_landcover.get(hs_key, ())) + connectors

    if effective_landcover or paint_landcover_fn is not None:
        report(0.39, "painting landcover polygons")
        if paint_landcover_fn is not None:
            paint_landcover_fn(
                layers,
                material_index,
                origin_x=origin_x,
                origin_y=origin_y,
                cell_size_m=cell_size_m,
            )
        elif effective_landcover:
            paint_landcover(
                layers,
                material_index,
                effective_landcover,
                origin_x=origin_x,
                origin_y=origin_y,
                cell_size_m=cell_size_m,
                natural_variation=True,
            )
    elif cell_size_m <= 8.0 and ("Meadow" in material_index or "DryGrass" in material_index):
        paint_landcover(
            layers,
            material_index,
            {},
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size_m=cell_size_m,
            natural_variation=True,
        )

    # Suppress ForestFloor on remote un-forested hills far beyond corridor tree budgets
    # so empty hillsides remain natural mossy grassland instead of bald brown mud blobs.
    if corridors and cell_size_m <= 4.0 and "ForestFloor" in material_index:
        idx_ff = material_index["ForestFloor"]
        ff_cells = layers == idx_ff
        if ff_cells.any():
            near_roads = _corridor_proximity_mask(
                corridors,
                origin_x=origin_x,
                origin_y=origin_y,
                grid_size=grid_size,
                cell_size_m=cell_size_m,
                radius_m=260.0,
            )
            remote_ff = ff_cells & ~near_roads
            if remote_ff.any():
                idx_grass = material_index.get("Grass", 0)
                idx_meadow = material_index.get("Meadow")
                if idx_meadow is not None:
                    hill_noise = _fbm_noise_grid(
                        grid_size,
                        cell_size_m,
                        origin_x,
                        origin_y,
                        seed=409,
                        octaves_m=((96.0, 0.55), (32.0, 0.45)),
                    )
                    layers[remote_ff] = np.where(hill_noise[remote_ff] > 0.52, idx_meadow, idx_grass)
                else:
                    layers[remote_ff] = idx_grass

    # Replace raw country pasture around buildings and dense urban street blocks with trimmed urban turf.
    urban_painted = _apply_urban_grounding(
        layers,
        material_index,
        corridors=corridors,
        urban_polygons=urban_polygons,
        origin_x=origin_x,
        origin_y=origin_y,
        cell_size_m=cell_size_m,
    )
    if urban_painted:
        stats["urban_turf_cells"] = urban_painted
    if building_footprints:
        for building in building_footprints:
            if getattr(building, "osm_id", None) != _PREOBRAZHENSKY_CATHEDRAL:
                continue
            footprint = _extract_building_polygon(building)
            if footprint is None:
                continue
            site = footprint.representative_point()
            churchyard = next(
                (p for ring in churchyards if (p := _to_shapely_polygon(ring)) is not None and p.contains(site)),
                None,
            )
            stats["church_lawn_cells"] = restore_church_lawn(
                layers, material_index, building,
                origin_x=origin_x, origin_y=origin_y, cell_size_m=cell_size_m, churchyard=churchyard,
            )


    # Re-anchor raised water elevations after canopy stripping so forest streams/ponds
    # align with the stripped ground rather than floating at canopy-top DEM heights.
    if water_network is not None:
        reanchored = _reanchor_water_to_terrain(
            elevations,
            water_network,
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size_m=cell_size_m,
        )
        if reanchored:
            stats["water_reanchored_nodes"] = reanchored

    # 3. Road corridor grading + coupled bridge deck & ramp profiles
    graded_cells = 0
    prepared: list[RoadCorridor] = []
    bridge_profiles: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    bridge_spans: list[tuple[NDArray[np.float64], float]] = []

    # Resolve optional road-physics settings from explicit kwargs or road_settings attrs
    eff_grade_by_class = (
        max_grade_by_class
        if max_grade_by_class is not None
        else getattr(road_settings, "max_grade_by_class", None)
    )
    eff_cross_slope = (
        cross_slope_limit
        if cross_slope_limit is not None
        else getattr(road_settings, "cross_slope_limit", DEFAULT_CROSS_SLOPE_LIMIT)
    )
    eff_bridge_ramp_grade = (
        float(bridge_ramp_grade)
        if bridge_ramp_grade is not None
        else float(getattr(road_settings, "bridge_ramp_grade", DEFAULT_BRIDGE_RAMP_GRADE))
    )
    eff_verge_policy = str(
        verge_policy
        if verge_policy is not None
        else getattr(road_settings, "verge_policy", DEFAULT_VERGE_POLICY)
    )

    profile_dem: DemSampler = _GridOverlayDem(
        elevations,
        projection,
        origin_x,
        origin_y,
        cell_size_m,
        dem,
    )
    if corridors:
        report(0.40, f"deriving profiles for {len(corridors)} road corridors")
        effective_sample_step = sample_step_m if sample_step_m is not None else max(8.0, cell_size_m)
        if chain_same_class_ways:
            chain_stats = chain_and_derive_road_profiles(
                profile_dem,
                projection,
                corridors,
                sample_step_m=effective_sample_step,
                smooth_window_m=smooth_window_m,
                max_grade=max_grade,
                max_grade_by_class=eff_grade_by_class,
                road_settings=road_settings,
            )
            stats["chained_way_chains"] = chain_stats["chains"]
            stats["chained_way_corridors"] = chain_stats["chained_corridors"]
        for i, corridor in enumerate(corridors):
            if corridor.surface_z is None and corridor.grade_terrain:
                c_grade = resolve_corridor_max_grade(
                    corridor,
                    max_grade=max_grade,
                    max_grade_by_class=eff_grade_by_class,
                    road_settings=road_settings,
                )
                points, profile = derive_road_profile(
                    profile_dem,
                    projection,
                    corridor.points,
                    sample_step_m=effective_sample_step,
                    smooth_window_m=smooth_window_m,
                    max_grade=c_grade,
                )
                corridor.points = points
                corridor.surface_z = profile
            elif not corridor.grade_terrain and corridor.key.startswith("way"):
                bridge_spans.append((corridor.points, corridor.half_width_m))
            prepared.append(corridor)
            if i % 50 == 0:
                report(0.40 + 0.25 * (i / max(1, len(corridors))), f"profiling road {i + 1}")

        pinned_count = pin_junction_profiles(prepared)
        stats["pinned_junctions"] = pinned_count
        post_junc_relax = relax_network_grades(
            prepared,
            max_grade=max_grade,
            max_grade_by_class=eff_grade_by_class,
            road_settings=road_settings,
        )
        stats["post_junction_grade_relax"] = post_junc_relax

    bridge_portal_pins: dict[tuple[int, int], float] = {}
    if bridge_roads:
        from ivanovo2beam.config import RoadSettings
        from ivanovo2beam.roads.bridges import (
            create_bridgehead_ramps,
            solve_coupled_bridge_profile,
            trim_bridge_portal_clearance,
        )

        r_settings = road_settings if road_settings is not None else RoadSettings()
        # Index ground-road endpoint elevations so bridge portals match smoothed approach grades
        ground_end_z: dict[tuple[int, int], tuple[float, int]] = {}
        for c in prepared:
            if not c.grade_terrain or c.surface_z is None:
                continue
            for pt_xy, z_val in ((c.points[0], float(c.surface_z[0])), (c.points[-1], float(c.surface_z[-1]))):
                k = (round(float(pt_xy[0]) * 2.0), round(float(pt_xy[1]) * 2.0))
                prev = ground_end_z.get(k)
                if prev is None or c.priority > prev[1]:
                    ground_end_z[k] = (z_val, c.priority)

        def _fallback_surface_and_slope(
            wx: float,
            wy: float,
            fwd_dx: float = 0.0,
            fwd_dy: float = 0.0,
        ) -> tuple[float | None, float | None]:
            """Match graded carriageway height and directional slope near ``(wx, wy)``."""
            best_score: tuple[int, float] | None = None
            best_z: float | None = None
            best_slope: float | None = None
            fwd_norm = math.hypot(fwd_dx, fwd_dy)
            fux = fwd_dx / fwd_norm if fwd_norm > 1e-6 else 0.0
            fuy = fwd_dy / fwd_norm if fwd_norm > 1e-6 else 0.0
            for c in prepared:
                if not c.grade_terrain or c.surface_z is None or c.points.shape[0] < 2:
                    continue
                pts_c = c.points
                margin = float(c.half_width_m) + 3.0
                if (
                    wx < float(pts_c[:, 0].min()) - margin
                    or wx > float(pts_c[:, 0].max()) + margin
                    or wy < float(pts_c[:, 1].min()) - margin
                    or wy > float(pts_c[:, 1].max()) + margin
                ):
                    continue
                p0 = pts_c[:-1]
                p1 = pts_c[1:]
                seg = p1 - p0
                l2 = seg[:, 0] ** 2 + seg[:, 1] ** 2
                safe_l2 = np.where(l2 > 1e-9, l2, 1.0)
                t = np.clip(((wx - p0[:, 0]) * seg[:, 0] + (wy - p0[:, 1]) * seg[:, 1]) / safe_l2, 0.0, 1.0)
                t = np.where(l2 > 1e-9, t, 0.0)
                dx = p0[:, 0] + t * seg[:, 0] - wx
                dy = p0[:, 1] + t * seg[:, 1] - wy
                d2 = dx * dx + dy * dy
                idx_seg = int(np.argmin(d2))
                dist = math.sqrt(float(d2[idx_seg]))
                if dist <= margin:
                    score = (-int(c.priority), dist)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_z = float(
                            c.surface_z[idx_seg] + t[idx_seg] * (c.surface_z[idx_seg + 1] - c.surface_z[idx_seg])
                        )
                        seg_len = math.sqrt(float(l2[idx_seg]))
                        if seg_len > 1e-6 and fwd_norm > 1e-6:
                            sx = float(seg[idx_seg, 0]) / seg_len
                            sy = float(seg[idx_seg, 1]) / seg_len
                            seg_slope = float(c.surface_z[idx_seg + 1] - c.surface_z[idx_seg]) / seg_len
                            align = sx * fux + sy * fuy
                            best_slope = seg_slope * (1.0 if align >= 0.0 else -1.0) if abs(align) >= 0.5 else None
                        else:
                            best_slope = None
            return best_z, best_slope

        def _fallback_surface_z(wx: float, wy: float) -> float | None:
            return _fallback_surface_and_slope(wx, wy)[0]

        def _dem_world(wx: float, wy: float) -> float:
            return float(profile_dem.sample_world_array(np.array([wx]), np.array([wy]))[0])  # type: ignore[attr-defined]

        def _blend_approach_end(
            pt_key: tuple[int, int],
            target_z: float,
            ramp_len_m: float = 70.0,
            ramp_grade: float = eff_bridge_ramp_grade,
        ) -> float | None:
            """Smoothly blend any ground road corridor ending at ``pt_key`` to ``target_z`` (across short links)."""
            # Adapt cosine ramp length to vertical lift so peak cosine slope (pi/2)*dz/L <= ramp_grade
            init_dz = 0.0
            for c in prepared:
                if not c.grade_terrain or c.surface_z is None or c.points.shape[0] < 2:
                    continue
                k_s0 = (round(float(c.points[0, 0]) * 2.0), round(float(c.points[0, 1]) * 2.0))
                k_e0 = (round(float(c.points[-1, 0]) * 2.0), round(float(c.points[-1, 1]) * 2.0))
                if k_s0 == pt_key:
                    init_dz = max(init_dz, abs(target_z - float(c.surface_z[0])))
                if k_e0 == pt_key:
                    init_dz = max(init_dz, abs(target_z - float(c.surface_z[-1])))
            eff_ramp_len = min(
                220.0,
                max(float(ramp_len_m), (math.pi * 0.5) * init_dz / max(0.02, float(ramp_grade))),
            )

            matched_far_z: float | None = None
            visited: set[tuple[int, tuple[int, int]]] = set()
            queue: list[tuple[tuple[int, int], float, float]] = [(pt_key, target_z, 0.0)]
            while queue:
                cur_key, cur_target_z, dist_used = queue.pop(0)
                rem_len = eff_ramp_len - dist_used
                if rem_len <= 1e-3:
                    continue
                for c_idx, c in enumerate(prepared):
                    if not c.grade_terrain or c.surface_z is None or c.points.shape[0] < 2:
                        continue
                    k_s = (round(float(c.points[0, 0]) * 2.0), round(float(c.points[0, 1]) * 2.0))
                    k_e = (round(float(c.points[-1, 0]) * 2.0), round(float(c.points[-1, 1]) * 2.0))
                    if k_s != cur_key and k_e != cur_key:
                        continue
                    if (c_idx, cur_key) in visited:
                        continue
                    visited.add((c_idx, cur_key))
                    diffs_c = np.diff(c.points, axis=0)
                    cum_c = np.concatenate(([0.0], np.cumsum(np.hypot(diffs_c[:, 0], diffs_c[:, 1]))))
                    tot_c = float(cum_c[-1])
                    if tot_c <= 1e-3:
                        continue
                    if k_s == cur_key:
                        delta = cur_target_z - float(c.surface_z[0])
                        if abs(delta) > 1e-4:
                            for idx_p in range(c.surface_z.size):
                                d_p = dist_used + float(cum_c[idx_p])
                                if d_p >= eff_ramp_len:
                                    break
                                w = 0.5 * (1.0 + math.cos(math.pi * d_p / eff_ramp_len))
                                c.surface_z[idx_p] += delta * w
                        if tot_c >= rem_len:
                            matched_far_z = float(np.interp(rem_len, cum_c, c.surface_z))
                        elif k_e != cur_key:
                            queue.append((k_e, float(c.surface_z[-1]), dist_used + tot_c))
                    if k_e == cur_key:
                        delta = cur_target_z - float(c.surface_z[-1])
                        if abs(delta) > 1e-4:
                            for idx_p in range(c.surface_z.size - 1, -1, -1):
                                d_p = dist_used + (tot_c - float(cum_c[idx_p]))
                                if d_p >= eff_ramp_len:
                                    break
                                w = 0.5 * (1.0 + math.cos(math.pi * d_p / eff_ramp_len))
                                c.surface_z[idx_p] += delta * w
                        if tot_c >= rem_len:
                            matched_far_z = float(np.interp(tot_c - rem_len, cum_c, c.surface_z))
                        elif k_s != cur_key:
                            queue.append((k_s, float(c.surface_z[0]), dist_used + tot_c))
            return matched_far_z

        def _sibling_bridge_portal_z(wx: float, wy: float, own_id: int) -> float | None:
            best_d = 15.0
            best_z: float | None = None
            for ob_id, (ob_pts, ob_z) in bridge_profiles.items():
                if ob_id == own_id or len(ob_pts) < 2:
                    continue
                for end_i in (0, -1):
                    d = math.hypot(float(ob_pts[end_i, 0]) - wx, float(ob_pts[end_i, 1]) - wy)
                    if d < best_d:
                        best_d = d
                        best_z = float(ob_z[end_i])
            return best_z

        ground_corridors_for_trim = [
            c for c in prepared if c.grade_terrain and not c.key.startswith("ramp_")
        ]
        for br in bridge_roads:
            if not getattr(br, "bridge", False) or br.points.shape[0] < 2:
                continue
            trim_res = trim_bridge_portal_clearance(
                br,
                ground_corridors_for_trim,
                ground_sampler=_dem_world,
            )
            br_eff = trim_res.road
            k0 = (round(float(br_eff.points[0, 0]) * 2.0), round(float(br_eff.points[0, 1]) * 2.0))
            k1 = (round(float(br_eff.points[-1, 0]) * 2.0), round(float(br_eff.points[-1, 1]) * 2.0))
            if trim_res.start_trimmed_m > 0.0 and trim_res.start_crossing_z is not None:
                ez0: float | None = trim_res.start_crossing_z
            else:
                ez0 = (
                    ground_end_z[k0][0]
                    if k0 in ground_end_z
                    else _fallback_surface_z(float(br_eff.points[0, 0]), float(br_eff.points[0, 1]))
                )
            if trim_res.end_trimmed_m > 0.0 and trim_res.end_crossing_z is not None:
                ez1: float | None = trim_res.end_crossing_z
            else:
                ez1 = (
                    ground_end_z[k1][0]
                    if k1 in ground_end_z
                    else _fallback_surface_z(float(br_eff.points[-1, 0]), float(br_eff.points[-1, 1]))
                )
            sib0 = _sibling_bridge_portal_z(float(br_eff.points[0, 0]), float(br_eff.points[0, 1]), br.osm_id)
            sib1 = _sibling_bridge_portal_z(float(br_eff.points[-1, 0]), float(br_eff.points[-1, 1]), br.osm_id)
            if sib0 is not None and (ez0 is None or abs(sib0 - ez0) <= 1.0):
                ez0 = sib0
            if sib1 is not None and (ez1 is None or abs(sib1 - ez1) <= 1.0):
                ez1 = sib1
            b_pts, b_z = solve_coupled_bridge_profile(
                br_eff,
                ground_sampler=_dem_world,
                water_network=water_network,
                approach_end_z=(ez0, ez1),
            )
            bridge_profiles[br.osm_id] = (b_pts, b_z)
            bridge_spans.append((b_pts, float(br.half_width_m) + 0.6))
            bridge_portal_pins[k0] = float(b_z[0])
            bridge_portal_pins[k1] = float(b_z[-1])
            far_z0 = (
                trim_res.start_crossing_z
                if trim_res.start_trimmed_m > 0.0
                else _blend_approach_end(k0, float(b_z[0]), ramp_grade=eff_bridge_ramp_grade)
            )
            far_z1 = (
                trim_res.end_crossing_z
                if trim_res.end_trimmed_m > 0.0
                else _blend_approach_end(k1, float(b_z[-1]), ramp_grade=eff_bridge_ramp_grade)
            )
            from dataclasses import replace as _dc_replace

            br_solved = _dc_replace(br_eff, points=b_pts)
            # When a bridge portal already matches its graded approach road within 0.25 m,
            # emit a compact 14 m abutment apron aligned with the road's grade instead of an
            # 80 m straight-line ramp that could drift off curved approaches and sag-dent roads.
            coupled0 = ez0 is not None and abs(float(b_z[0]) - float(ez0)) <= 0.25
            coupled1 = ez1 is not None and abs(float(b_z[-1]) - float(ez1)) <= 0.25
            if trim_res.start_trimmed_m > 0.0:
                len0: float | None = min(max(4.0, trim_res.start_trimmed_m), 10.0)
                prio0: int | None = (
                    min(int(br.priority), int(trim_res.start_crossing_priority) - 5)
                    if trim_res.start_crossing_priority is not None
                    else int(br.priority)
                )
            else:
                len0 = 14.0 if coupled0 else None
                prio0 = int(br.priority) if coupled0 else None
            if trim_res.end_trimmed_m > 0.0:
                len1: float | None = min(max(4.0, trim_res.end_trimmed_m), 10.0)
                prio1: int | None = (
                    min(int(br.priority), int(trim_res.end_crossing_priority) - 5)
                    if trim_res.end_crossing_priority is not None
                    else int(br.priority)
                )
            else:
                len1 = 14.0 if coupled1 else None
                prio1 = int(br.priority) if coupled1 else None
            slope0: float | None = None
            slope1: float | None = None

            if b_pts.shape[0] >= 2:
                v0x, v0y = float(b_pts[1, 0] - b_pts[0, 0]), float(b_pts[1, 1] - b_pts[0, 1])
                v0l = math.hypot(v0x, v0y)
                if v0l > 1e-6:
                    probe_len0 = len0 if len0 is not None else 70.0
                    fx0 = float(b_pts[0, 0]) - (v0x / v0l) * probe_len0
                    fy0 = float(b_pts[0, 1]) - (v0y / v0l) * probe_len0
                    fz_road0, s_road0 = _fallback_surface_and_slope(fx0, fy0, v0x, v0y)
                    if fz_road0 is not None and (coupled0 or far_z0 is None):
                        far_z0 = fz_road0
                    slope0 = s_road0

                v1x, v1y = float(b_pts[-1, 0] - b_pts[-2, 0]), float(b_pts[-1, 1] - b_pts[-2, 1])
                v1l = math.hypot(v1x, v1y)
                if v1l > 1e-6:
                    probe_len1 = len1 if len1 is not None else 70.0
                    fx1 = float(b_pts[-1, 0]) + (v1x / v1l) * probe_len1
                    fy1 = float(b_pts[-1, 1]) + (v1y / v1l) * probe_len1
                    fz_road1, s_road1 = _fallback_surface_and_slope(fx1, fy1, v1x, v1y)
                    if fz_road1 is not None and (coupled1 or far_z1 is None):
                        far_z1 = fz_road1
                    slope1 = s_road1

            prepared.extend(
                create_bridgehead_ramps(
                    br_solved,
                    r_settings,
                    b_z,
                    ground_sampler=_dem_world,
                    bridge_ramp_grade=eff_bridge_ramp_grade,
                    far_z_override=(far_z0, far_z1),
                    far_slope_override=(slope0, slope1),
                    ramp_lengths=(len0, len1),
                    priority_override=(prio0, prio1),
                )
            )

        # Re-pin junctions AND iteratively relax network grades outward from locked
        # bridgehead portals so approaches and side streets never form launch ramps.
        pin_junction_profiles(prepared)
        post_bridge_relax = relax_network_grades(
            prepared,
            max_grade=max_grade,
            max_grade_by_class=eff_grade_by_class,
            road_settings=road_settings,
            pinned_keys=bridge_portal_pins,
        )
        stats["post_bridge_grade_relax"] = post_bridge_relax

    if prepared:
        stats["rail_road_crossings"] = _equalize_rail_road_crossings(prepared)
        report(0.65, "carving road corridors into the terrain")
        idx_urban = material_index.get("UrbanTurf")
        idx_grass = material_index.get("Grass")
        urban_zone_before = (
            _morph_mask(layers == idx_urban, max(1, round(8.0 / cell_size_m)), erode=False)
            if (idx_urban is not None and (layers == idx_urban).any() and cell_size_m <= 8.0)
            else None
        )
        graded_cells, grade_stats = grade_corridors(
            elevations,
            layers,
            material_index,
            prepared,
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size_m=cell_size_m,
            min_blend_skirt_m=15.0,
            verge_policy=eff_verge_policy,
            cross_slope_limit=eff_cross_slope,
        )
        # Keep paved urban road shoulders on short UrbanTurf instead of tall rural Grass
        # where grade_corridors repainted shoulders inside already-grounded urban blocks.
        if urban_zone_before is not None and idx_urban is not None and idx_grass is not None:
            urban_grass_shoulders = urban_zone_before & (layers == idx_grass)
            if urban_grass_shoulders.any():
                layers[urban_grass_shoulders] = idx_urban
        stats.update(grade_stats)
        stats["road_corridors"] = len(prepared)

    # 4. Water channel and basin carving (8 m clear of ground roads; clear dams under bridges)
    if water_network is not None or carve_water_fn is not None:
        report(0.75, "carving water channels and basins")
        if carve_water_fn is not None:
            carve_water_fn(
                elevations,
                layers,
                material_index,
                origin_x=origin_x,
                origin_y=origin_y,
                cell_size_m=cell_size_m,
            )
        elif water_network is not None:
            road_keep_mask = (
                build_road_keep_mask(
                    prepared,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    grid_size=grid_size,
                    cell_size_m=cell_size_m,
                    road_clearance_m=8.0,
                )
                if prepared
                else None
            )
            water_cells, water_stats = carve_water(
                elevations,
                layers,
                material_index,
                water_network,
                origin_x=origin_x,
                origin_y=origin_y,
                cell_size_m=cell_size_m,
                road_keep_mask=road_keep_mask,
            )
            if bridge_spans:
                deck_carved = carve_water_under_decks(
                    elevations,
                    layers,
                    material_index,
                    water_network,
                    bridge_spans,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    cell_size_m=cell_size_m,
                    road_keep_mask=road_keep_mask,
                )
                dam_lowered = level_under_decks(
                    elevations,
                    bridge_spans,
                    water_network,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    cell_size_m=cell_size_m,
                    road_keep_mask=road_keep_mask,
                )
                water_stats["under_deck_carved"] = deck_carved
                water_stats["under_deck_leveled"] = dam_lowered
            stats["water_cells"] = water_cells
            stats.update(water_stats)

    # Clear GroundCover-spawning grass/meadow beneath bridge decks so tall
    # billboards never poke through bridge abutments or deck edges.
    if bridge_spans:
        idx_under = material_index.get("Gravel", material_index.get("Pebbles"))
        if idx_under is not None:
            under_bridge = _rasterize_bridge_under_mask(
                bridge_spans,
                origin_x=origin_x,
                origin_y=origin_y,
                grid_size=grid_size,
                cell_size_m=cell_size_m,
                end_margin_m=0.5,
            )
            grass_like = np.zeros((grid_size, grid_size), dtype=bool)
            for gk in ("Grass", "Meadow", "DryGrass", "Field", "ForestFloor", "UrbanTurf"):
                gi = material_index.get(gk)
                if gi is not None:
                    grass_like |= layers == gi
            layers[under_bridge & grass_like] = idx_under

    report(0.80, "choosing the vertical range")
    if max_height_m is not None:
        base_z = float(np.floor(elevations.min())) - ground_margin_m
        max_height = float(max_height_m)
    else:
        base_z, max_height = TerrainFile.fit_vertical_range(elevations, margin_m=ground_margin_m)

    stats["base_z"] = base_z
    stats["max_height"] = max_height
    stats["vertical_step_m"] = max_height / 65536.0
    stats["materials"] = list(materials)
    stats["layer_histogram"] = {key: int((layers == idx).sum()) for idx, key in enumerate(materials)}
    if satellite_tex:
        stats["satellite_tex"] = satellite_tex

    report(0.95, "terrain ready")
    return TerrainBuild(
        elevations=elevations,
        layers=layers,
        materials=materials,
        base_z=base_z,
        max_height=max_height,
        origin_x=float(origin_x),
        origin_y=float(origin_y),
        cell_size_m=float(cell_size_m),
        graded_cells=graded_cells,
        stats=stats,
        satellite_image=satellite_tex,
        bridge_profiles=bridge_profiles,
    )


# ---------------------------------------------------------------------------
# Optional coarse-grid physical collision road ribbon meshes (Colmesh-1)
# ---------------------------------------------------------------------------


def sample_terrain_bilinear(
    terrain_build: TerrainBuild,
    xs: NDArray[np.float64] | Sequence[float],
    ys: NDArray[np.float64] | Sequence[float],
) -> NDArray[np.float64]:
    """Sample elevations from ``terrain_build`` using BeamNG's exact quad bilinear layout."""
    elev = terrain_build.elevations
    n = elev.shape[0]
    h = float(terrain_build.cell_size_m)
    fx = np.clip((np.asarray(xs, dtype=np.float64) - float(terrain_build.origin_x)) / h, 0.0, n - 1.0 - 1e-9)
    fy = np.clip((np.asarray(ys, dtype=np.float64) - float(terrain_build.origin_y)) / h, 0.0, n - 1.0 - 1e-9)
    c0 = np.floor(fx).astype(np.intp)
    r0 = np.floor(fy).astype(np.intp)
    c1 = np.minimum(c0 + 1, n - 1)
    r1 = np.minimum(r0 + 1, n - 1)
    tx = fx - c0
    ty = fy - r0
    z00 = elev[r0, c0]
    z01 = elev[r0, c1]
    z10 = elev[r1, c0]
    z11 = elev[r1, c1]
    return (
        z00 * (1.0 - tx) * (1.0 - ty)
        + z01 * tx * (1.0 - ty)
        + z10 * (1.0 - tx) * ty
        + z11 * tx * ty
    )


def select_collision_ribbon_corridors(
    corridors: Sequence[RoadCorridor],
    *,
    cell_size_m: float,
    max_half_width_m: float = 4.0,
) -> list[RoadCorridor]:
    """Select narrow paved ground corridors that benefit from exact-width collision ribbons on coarse grids."""
    if float(cell_size_m) < 2.0:
        return []
    return [
        c
        for c in corridors
        if c.grade_terrain
        and c.material_key in {"Asphalt", "Asphalt_worn", "Concrete"}
        and c.half_width_m <= float(max_half_width_m)
        and c.points.shape[0] >= 2
    ]


def build_road_collision_ribbon_mesh(
    corridors: Sequence[RoadCorridor],
    terrain_build: TerrainBuild,
    *,
    step_m: float = 2.0,
    z_offset_m: float = 0.005,
    skirt_depth_m: float = 0.12,
    simplify_tol_m: float = 0.20,
) -> dict[str, Any]:
    """Build exact-width invisible ``ASPHALT`` collision ribbon geometry hugging ``terrain_build``.

    Produces localized welded positions, deduplicated normals, and triangle indices
    suitable for Torque3D ``Colmesh-1`` export so narrow/diagonal urban streets on
    coarse (>= 2 m) grids get crisp carriageway-edge ``ASPHALT`` tyre physics with
    minimal vertex/file overhead.
    """
    from shapely.geometry import LineString

    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    normal_index: dict[tuple[float, float, float], int] = {}
    triangles: list[tuple[int, int, int]] = []
    triangle_normals: list[tuple[int, int, int]] = []

    def _norm_id(nrm: tuple[float, float, float]) -> int:
        key = (round(nrm[0], 2), round(nrm[1], 2), round(nrm[2], 2))
        idx = normal_index.get(key)
        if idx is None:
            idx = len(normals)
            normal_index[key] = idx
            normals.append(key)
        return idx

    top_ni = _norm_id((0.0, 0.0, 1.0))

    def _add_pos(v: tuple[float, float, float]) -> int:
        idx = len(positions)
        positions.append(v)
        return idx

    def _add_indexed_quad(i0: int, i1: int, i2: int, i3: int, ni: int) -> None:
        triangles.append((i0, i1, i2))
        triangle_normals.append((ni, ni, ni))
        triangles.append((i0, i2, i3))
        triangle_normals.append((ni, ni, ni))

    eff_step = max(0.5, float(step_m))
    if terrain_build.cell_size_m >= 4.0:
        eff_step = max(eff_step, float(terrain_build.cell_size_m))

    for corridor in corridors:
        if not corridor.grade_terrain or corridor.points.shape[0] < 2:
            continue
        raw_pts = corridor.points
        if simplify_tol_m > 0.0 and raw_pts.shape[0] > 2:
            simp = LineString(raw_pts[:, :2]).simplify(float(simplify_tol_m), preserve_topology=False)
            if simp.geom_type == "LineString" and len(simp.coords) >= 2:
                raw_pts = np.asarray(simp.coords, dtype=np.float64)
        # Preserve original vertices with adaptive resampling only on long spans
        pts, _ = resample_polyline(raw_pts, eff_step)
        n_pts = pts.shape[0]
        if n_pts < 2:
            continue
        diffs = np.diff(pts, axis=0)
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        safe_l = np.where(lens > 1e-6, lens, 1.0)
        tangents = diffs / safe_l[:, None]
        nrms_2d = np.zeros((n_pts, 2), dtype=np.float64)
        nrms_2d[0] = [-tangents[0, 1], tangents[0, 0]]
        nrms_2d[-1] = [-tangents[-1, 1], tangents[-1, 0]]
        if n_pts > 2:
            mid_t = (tangents[:-1] + tangents[1:]) * 0.5
            mid_l = np.hypot(mid_t[:, 0], mid_t[:, 1])
            bad = mid_l < 1e-6
            if np.any(bad):
                mid_t[bad] = tangents[:-1][bad]
                mid_l = np.hypot(mid_t[:, 0], mid_t[:, 1])
                mid_l = np.where(mid_l < 1e-6, 1.0, mid_l)
            mid_t /= mid_l[:, None]
            nrms_2d[1:-1] = np.column_stack((-mid_t[:, 1], mid_t[:, 0]))

        hw = float(corridor.half_width_m)
        lx = pts[:, 0] - hw * nrms_2d[:, 0]
        ly = pts[:, 1] - hw * nrms_2d[:, 1]
        rx = pts[:, 0] + hw * nrms_2d[:, 0]
        ry = pts[:, 1] + hw * nrms_2d[:, 1]
        zl = sample_terrain_bilinear(terrain_build, lx, ly) + float(z_offset_m)
        zr = sample_terrain_bilinear(terrain_build, rx, ry) + float(z_offset_m)

        # Collapse collinear intermediate stations where XY direction & Z slope stay linear
        keep_idx = [0]
        for i in range(1, n_pts - 1):
            p = keep_idx[-1]
            # Check XY lateral deviation + Z deviation against chord (p -> i+1)
            dx = float(pts[i + 1, 0] - pts[p, 0])
            dy = float(pts[i + 1, 1] - pts[p, 1])
            dlen = math.hypot(dx, dy)
            if dlen < 1e-6 or dlen > 24.0:
                keep_idx.append(i)
                continue
            t = ((pts[i, 0] - pts[p, 0]) * dx + (pts[i, 1] - pts[p, 1]) * dy) / (dlen * dlen)
            t = max(0.0, min(1.0, t))
            ex = abs(float(pts[i, 0] - (pts[p, 0] + t * dx)))
            ey = abs(float(pts[i, 1] - (pts[p, 1] + t * dy)))
            if ex > 0.15 or ey > 0.15:
                keep_idx.append(i)
                continue
            ezl = abs(float(zl[i] - (zl[p] + t * (zl[i + 1] - zl[p]))))
            ezr = abs(float(zr[i] - (zr[p] + t * (zr[i + 1] - zr[p]))))
            if ezl > 0.03 or ezr > 0.03:
                keep_idx.append(i)
        keep_idx.append(n_pts - 1)

        # Weld shared left/right (and optional skirt) vertices along the ribbon
        l_ids = [_add_pos((float(lx[i]), float(ly[i]), float(zl[i]))) for i in keep_idx]
        r_ids = [_add_pos((float(rx[i]), float(ry[i]), float(zr[i]))) for i in keep_idx]
        has_skirt = skirt_depth_m > 0.0
        if has_skirt:
            sd = float(skirt_depth_m)
            lb_ids = [_add_pos((float(lx[i]), float(ly[i]), float(zl[i]) - sd)) for i in keep_idx]
            rb_ids = [_add_pos((float(rx[i]), float(ry[i]), float(zr[i]) - sd)) for i in keep_idx]

        for k in range(len(keep_idx) - 1):
            # Top driving deck (+Z)
            _add_indexed_quad(l_ids[k], l_ids[k + 1], r_ids[k + 1], r_ids[k], top_ni)
            if has_skirt:
                idx_i = keep_idx[k]
                nx_i, ny_i = float(nrms_2d[idx_i, 0]), float(nrms_2d[idx_i, 1])
                ni_l = _norm_id((-nx_i, -ny_i, 0.0))
                ni_r = _norm_id((nx_i, ny_i, 0.0))
                _add_indexed_quad(lb_ids[k], lb_ids[k + 1], l_ids[k + 1], l_ids[k], ni_l)
                _add_indexed_quad(r_ids[k], r_ids[k + 1], rb_ids[k + 1], rb_ids[k], ni_r)

    if not positions:
        return {"positions": [], "normals": [], "triangles": [], "triangle_normals": [], "origin": (0.0, 0.0, 0.0)}

    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    origin = (
        round(0.5 * (min(xs) + max(xs)), 2),
        round(0.5 * (min(ys) + max(ys)), 2),
        round(min(zs), 2),
    )
    local_pos = [(p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]) for p in positions]
    return {
        "positions": local_pos,
        "normals": normals,
        "triangles": triangles,
        "triangle_normals": triangle_normals,
        "origin": origin,
    }


def _fmt_compact_floats(values: list[float], decimals: int = 2) -> str:
    fmt = f"{{:.{decimals}f}}"
    return " ".join(fmt.format(v).rstrip("0").rstrip(".") or "0" for v in values)


def _export_collision_ribbon_dae(path: Path, mesh: dict[str, Any], shape_name: str) -> int:
    """Write a BeamNG Torque3D ``Colmesh-1`` COLLADA 1.4.1 file for road collision ribbons."""
    path.parent.mkdir(parents=True, exist_ok=True)
    positions: list[tuple[float, float, float]] = mesh["positions"]
    normals: list[tuple[float, float, float]] = mesh["normals"]
    triangles: list[tuple[int, int, int]] = mesh["triangles"]
    tri_normals: list[tuple[int, int, int]] | None = mesh.get("triangle_normals")
    safe_name = escape(shape_name)
    mat_id = escape(ROAD_COLLIDER_MATERIAL)

    pos_str = _fmt_compact_floats([c for p in positions for c in p], decimals=2)
    nrm_str = _fmt_compact_floats([c for n in normals for c in n], decimals=2)
    if tri_normals is not None and len(tri_normals) == len(triangles):
        idx_str = " ".join(
            f"{a} {na} {b} {nb} {c} {nc}"
            for (a, b, c), (na, nb, nc) in zip(triangles, tri_normals, strict=True)
        )
    else:
        idx_str = " ".join(f"{a} {a} {b} {b} {c} {c}" for a, b, c in triangles)

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor>
      <author>ivanovo2beam</author>
      <authoring_tool>ivanovo2beam road collision ribbon generator</authoring_tool>
    </contributor>
    <created>2026-01-01T00:00:00Z</created>
    <modified>2026-01-01T00:00:00Z</modified>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_effects>
    <effect id="{safe_name}-{mat_id}-effect">
      <profile_COMMON>
        <technique sid="common">
          <lambert>
            <diffuse><color>0.2 0.2 0.2 0</color></diffuse>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="{mat_id}" name="{mat_id}">
      <instance_effect url="#{safe_name}-{mat_id}-effect"/>
    </material>
  </library_materials>
  <library_geometries>
    <geometry id="{safe_name}-mesh" name="{safe_name}">
      <mesh>
        <source id="{safe_name}-positions">
          <float_array id="{safe_name}-positions-array" count="{len(positions) * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-positions-array" count="{len(positions)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="{safe_name}-normals">
          <float_array id="{safe_name}-normals-array" count="{len(normals) * 3}">{nrm_str}</float_array>
          <technique_common>
            <accessor source="#{safe_name}-normals-array" count="{len(normals)}" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{safe_name}-vertices">
          <input semantic="POSITION" source="#{safe_name}-positions"/>
        </vertices>
        <triangles material="{mat_id}" count="{len(triangles)}">
          <input semantic="VERTEX" source="#{safe_name}-vertices" offset="0"/>
          <input semantic="NORMAL" source="#{safe_name}-normals" offset="1"/>
          <p>{idx_str}</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="base00" name="base00" type="NODE">
        <node id="start01" name="start01" type="NODE">
          <node id="nulldetail4" name="nulldetail4" type="NODE"/>
          <node id="Colmesh-1" name="Colmesh-1" type="NODE">
            <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
            <instance_geometry url="#{safe_name}-mesh" name="{safe_name}">
              <bind_material>
                <technique_common>
                  <instance_material symbol="{mat_id}" target="#{mat_id}"/>
                </technique_common>
              </bind_material>
            </instance_geometry>
          </node>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    data = xml.encode("utf-8")
    path.write_bytes(data)
    return len(data)


def export_road_collision_ribbons(
    corridors: Sequence[RoadCorridor],
    terrain_build: TerrainBuild,
    level_id: str,
    level_dir: Path,
    *,
    chunk_size_m: float = 2500.0,
    max_half_width_m: float = 4.0,
    step_m: float = 2.0,
    z_offset_m: float = 0.005,
    parent: str = "road_colliders",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Export chunked invisible ``Colmesh-1`` ``ASPHALT`` collision ribbons for narrow roads on coarse grids.

    Writes ``levels/<id>/art/shapes/road_colliders/main.materials.json`` and
    chunked ``road_col_<cx>_<cy>.dae`` files, returning BeamNG ``TSStatic``
    scene objects (``collisionType="Collision Mesh"``, ``decalType="None"``).
    """
    from ivanovo2beam.beamng.level import stable_uuid

    selected = select_collision_ribbon_corridors(
        corridors,
        cell_size_m=terrain_build.cell_size_m,
        max_half_width_m=max_half_width_m,
    )
    if not selected:
        return [], {"chunks": 0, "corridors": 0, "triangles": 0}

    out_dir = Path(level_dir) / "art" / "shapes" / "road_colliders"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Invisible ASPHALT collider material (renders nothing; DecalRoad stays visible)
    mat_doc = {
        ROAD_COLLIDER_MATERIAL: {
            "name": ROAD_COLLIDER_MATERIAL,
            "mapTo": ROAD_COLLIDER_MATERIAL,
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", ROAD_COLLIDER_MATERIAL),
            "groundType": "ASPHALT",
            "translucent": True,
            "castShadows": False,
            "Stages": [
                {
                    "baseColorFactor": [0.2, 0.2, 0.2, 0.0],
                    "opacityFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
                {},
                {},
                {},
            ],
            "version": 1.5,
        }
    }
    (out_dir / "main.materials.json").write_text(json.dumps(mat_doc, indent=2), encoding="utf-8")

    # Group corridors into spatial chunks by midpoint
    chunks: dict[tuple[int, int], list[RoadCorridor]] = {}
    c_size = max(50.0, float(chunk_size_m))
    for c in selected:
        mx = float(c.points[:, 0].mean())
        my = float(c.points[:, 1].mean())
        key = (math.floor(mx / c_size), math.floor(my / c_size))
        chunks.setdefault(key, []).append(c)

    objects: list[dict[str, Any]] = []
    total_tris = 0
    for (cx, cy), chunk_corridors in sorted(chunks.items()):
        mesh = build_road_collision_ribbon_mesh(
            chunk_corridors,
            terrain_build,
            step_m=step_m,
            z_offset_m=z_offset_m,
        )
        if not mesh["triangles"]:
            continue
        tag = f"road_col_{cx}_{cy}".replace("-", "m")
        dae_path = out_dir / f"{tag}.dae"
        _export_collision_ribbon_dae(dae_path, mesh, tag)
        ox, oy, oz = mesh["origin"]
        total_tris += len(mesh["triangles"])
        objects.append(
            {
                "class": "TSStatic",
                "name": tag,
                "persistentId": stable_uuid(level_id, "TSStatic", tag),
                "__parent": parent,
                "position": [float(ox), float(oy), float(oz)],
                "shapeName": f"/levels/{level_id}/art/shapes/road_colliders/{tag}.dae",
                "scale": [1.0, 1.0, 1.0],
                "collisionType": "Collision Mesh",
                "decalType": "None",
                "renderNormals": 0.0,
            }
        )

    return objects, {
        "chunks": len(objects),
        "corridors": len(selected),
        "triangles": total_tris,
    }
