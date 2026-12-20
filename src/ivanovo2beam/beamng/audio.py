"""BeamNG.drive 0.41 spatial audio exporter for RusNG levels.

Emits native, verified BeamNG 0.41 dynamic audio artifacts directly matching
``snowy_mountain.zip`` and ``west_coast_usa.zip`` schemas:

1. ``dynamicAudioEmitters/forestData.audioSFX.json`` (JSONL):
   - Line 1: ``{"type": "meta", "version": 1, "mainEvent": ..., ...}``
   - Subsequent lines: ``{"type": "shape", "shape": "/levels/...", ...}``
2. ``dynamicAudioEmitters/ribbonData.audioSFX.json`` (JSONL):
   - One JSON object per river/water/road ribbon using BeamNG's native key
     spelling ``"persistantId"`` and ``"nodes": [{"x", "y", "z", "depth"}, ...]``.
3. ``main/MissionGroup/Audio/items.level.json`` (JSONL):
   - Distance-culled, deduplicated ``SFXEmitter`` scene objects for ambient
     industrial, power-plant, water, forest, urban, rail, or church-bell zones.

All built-in FMOD event references are strictly limited to events verified
inside BeamNG.drive ``0.41.0.0.332972`` stock level zips. Zones whose semantic
kind has no native 0.41 FMOD bank (e.g. ``church_bell``, ``rail``, ``urban``)
are cleanly skipped unless the caller provides a verified
``custom_track_overrides`` entry or sets ``allow_unverified_tracks=True``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.beamng.level import stable_uuid

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

#: Schema version for RusNG spatial audio exports.
AUDIO_SCHEMA_VERSION: int = 1

#: Verified wind events present in BeamNG.drive 0.41 stock level zips.
VERIFIED_WIND_EVENTS: frozenset[str] = frozenset(
    {
        "event:>Ambient>Wind>Wind_ConiferousDeciduous_01",
        "event:>Ambient>Wind>Wind_ConiferousDeciduous_02",
        "event:>Ambient>Wind>Wind_Desert_01",
        "event:>Ambient>Wind>Wind_Desert_02",
        "event:>Ambient>Wind>Wind_Mediterranean_01",
        "event:>Ambient>Wind>Wind_Mediterranean_02",
        "event:>Ambient>Wind>Wind_Tropical",
    }
)

#: Verified roomtone events present in BeamNG.drive 0.41 stock level zips.
VERIFIED_ROOMTONE_EVENTS: frozenset[str] = frozenset(
    {
        "event:>Ambient>Roomtones>Roomtone_ConiferousDeciduous_01",
        "event:>Ambient>Roomtones>Roomtone_ConiferousDeciduous_02",
        "event:>Ambient>Roomtones>Roomtone_Desert_01",
        "event:>Ambient>Roomtones>Roomtone_Desert_02",
        "event:>Ambient>Roomtones>Roomtone_Mediterranean_01",
        "event:>Ambient>Roomtones>Roomtone_Mediterranean_02",
        "event:>Ambient>Roomtones>Roomtone_Tropical",
    }
)

#: Verified ribbon events present in BeamNG.drive 0.41 stock level zips.
VERIFIED_RIBBON_EVENTS: frozenset[str] = frozenset(
    {
        "event:>Ambient>Rivers>front",
        "event:>Ambient>Water>River",
        "event:>Ambient>Water>River_Copy",
        "event:>Ambient>Water>Waterfall",
    }
)

#: Verified SFXEmitter tracks present in BeamNG.drive 0.41 stock level zips.
VERIFIED_AMBIENT_TRACKS: frozenset[str] = frozenset(
    {
        "event:>Ambient>Maps>West Coast>Power Plant_2",
        "event:>Ambient>Maps>West Coast>Pump Jack_Engine",
        "event:>Ambient>Maps>West Coast>Pump Jack_Squeak",
        "event:>Ambient>Maps>West Coast>Refinery_Tower_Engines",
        "event:>Ambient>Maps>West Coast>Refinery_Tower_Large",
        "event:>Ambient>Maps>West Coast>Refinery_Tower_Small",
        "event:>Ambient>Water>River",
        "event:>Ambient>Water>Waterfall",
        "snapshot:>Reverb_ATT_Forest",
    }
    | VERIFIED_WIND_EVENTS
    | VERIFIED_ROOMTONE_EVENTS
)

#: Default mapping from RusNG ambient zone kinds to verified BeamNG 0.41 events.
#: Kinds set to ``None`` have no dedicated native 0.41 FMOD bank and are skipped
#: unless supplied via ``AudioConfig.custom_track_overrides``.
DEFAULT_ZONE_TRACKS: dict[str, str | None] = {
    "industrial": "event:>Ambient>Maps>West Coast>Refinery_Tower_Large",
    "industrial_engine": "event:>Ambient>Maps>West Coast>Refinery_Tower_Engines",
    "power_plant": "event:>Ambient>Maps>West Coast>Power Plant_2",
    "substation": "event:>Ambient>Maps>West Coast>Power Plant_2",
    "pump": "event:>Ambient>Maps>West Coast>Pump Jack_Engine",
    "water": "event:>Ambient>Water>River",
    "river": "event:>Ambient>Water>River",
    "waterfall": "event:>Ambient>Water>Waterfall",
    "forest": "event:>Ambient>Wind>Wind_ConiferousDeciduous_01",
    "urban": None,
    "rail": None,
    "church_bell": None,
    "road": None,
}

#: Default mapping from ribbon kind to verified BeamNG 0.41 FMOD event.
DEFAULT_RIBBON_EVENTS: dict[str, str | None] = {
    "river": "event:>Ambient>Water>River",
    "waterfall": "event:>Ambient>Water>Waterfall",
    "stream": "event:>Ambient>Rivers>front",
    "road": None,
    "arterial": None,
}

DEFAULT_MAIN_WIND_EVENT: str = "event:>Ambient>Wind>Wind_ConiferousDeciduous_01"
DEFAULT_ROOMTONE_EVENT: str = "event:>Ambient>Roomtones>Roomtone_ConiferousDeciduous_01"


@dataclass(frozen=True, slots=True)
class ForestShapeEntry:
    """One forest/foliage shape classification row for ``forestData.audioSFX.json``."""

    shape: str
    include: bool = True
    class_sel: int = 2
    class_ovr: int = 1


@dataclass(frozen=True, slots=True)
class RibbonSpec:
    """One polyline ribbon emitter for ``ribbonData.audioSFX.json``."""

    name: str
    nodes: Sequence[tuple[float, float, float] | tuple[float, float, float, float]]
    kind: str = "river"
    speed: float = 1.0
    depth: float = 10.0
    is_ambient: bool = False
    is_up_ribbon: bool = True
    is_top_active: bool = True
    is_quad_and_volume: bool = False
    event_name: str | None = None
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class AudioZoneSpec:
    """One candidate ambient zone that may emit a BeamNG ``SFXEmitter``."""

    name: str
    kind: str
    position: tuple[float, float, float]
    max_distance: float = 120.0
    reference_distance: float = 10.0
    track: str | None = None
    is_3d: bool = True
    is_looping: bool = False
    fade_in_time: float = 0.0
    fade_out_time: float = 0.0
    priority: int = 0


@dataclass(slots=True)
class AudioConfig:
    """Configuration toggles and culling parameters for spatial audio export."""

    enabled: bool = True
    forest_enabled: bool = True
    ribbons_enabled: bool = True
    emitters_enabled: bool = True
    main_wind_event: str = DEFAULT_MAIN_WIND_EVENT
    roomtone_enabled: bool = True
    roomtone_event: str = DEFAULT_ROOMTONE_EVENT
    roomtone_z: float = 0.0
    node_vis_draw_radius: float = 2000.0
    node_vis_sphere_radius: float = 1.5
    show_nodes: int = 0
    selected_row: int = 0
    max_emitters: int = 64
    min_emitter_spacing_m: float = 40.0
    emitter_cull_center: tuple[float, float] | None = None
    emitter_cull_radius_m: float | None = None
    parent_group: str = "Audio"
    custom_track_overrides: dict[str, str] = field(default_factory=dict)
    allow_unverified_tracks: bool = False


@dataclass(slots=True)
class AudioExportResult:
    """Summary of artifacts produced by :func:`export_spatial_audio`."""

    forest_path: Path | None = None
    ribbon_path: Path | None = None
    emitters_path: Path | None = None
    forest_shape_count: int = 0
    ribbon_count: int = 0
    emitter_count: int = 0
    skipped_zones: list[dict[str, str]] = field(default_factory=list)
    skipped_ribbons: list[dict[str, str]] = field(default_factory=list)
    files_written: list[Path] = field(default_factory=list)


def _is_local_audio_asset(track: str) -> bool:
    lower = track.lower()
    return (lower.startswith("/") or lower.startswith("levels/") or lower.startswith("art/")) and (
        lower.endswith(".ogg") or lower.endswith(".wav")
    )


def _is_valid_track(track: str, *, allow_unverified: bool) -> bool:
    if not track:
        return False
    if allow_unverified:
        return True
    return track in VERIFIED_AMBIENT_TRACKS or _is_local_audio_asset(track)


def _is_valid_ribbon_event(event_name: str, *, allow_unverified: bool) -> bool:
    if not event_name:
        return False
    if allow_unverified:
        return True
    return event_name in VERIFIED_RIBBON_EVENTS or _is_local_audio_asset(event_name)


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n" for rec in records)
    path.write_text(text, encoding="utf-8")


def _distance_xy(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def build_forest_audio_sfx_lines(
    forest_shapes: Sequence[ForestShapeEntry],
    config: AudioConfig | None = None,
) -> list[dict[str, Any]]:
    """Build JSONL records matching BeamNG 0.41 ``forestData.audioSFX.json``."""
    cfg = config or AudioConfig()
    main_event = cfg.main_wind_event
    if not cfg.allow_unverified_tracks and main_event not in VERIFIED_WIND_EVENTS:
        raise ValueError(f"Unverified BeamNG 0.41 wind event: {main_event!r}")
    roomtone_event = cfg.roomtone_event
    if cfg.roomtone_enabled and not cfg.allow_unverified_tracks and roomtone_event not in VERIFIED_ROOMTONE_EVENTS:
        raise ValueError(f"Unverified BeamNG 0.41 roomtone event: {roomtone_event!r}")

    meta: dict[str, Any] = {
        "type": "meta",
        "version": AUDIO_SCHEMA_VERSION,
        "mainEvent": main_event,
        "nodeVisDrawRadius": float(cfg.node_vis_draw_radius),
        "nodeVisSphereRadius": float(cfg.node_vis_sphere_radius),
        "showNodes": int(cfg.show_nodes),
        "selectedRow": int(cfg.selected_row),
        "roomtoneEnabled": 1 if cfg.roomtone_enabled else 0,
        "roomtoneEvent": roomtone_event,
        "roomtoneZ": float(cfg.roomtone_z),
    }

    lines: list[dict[str, Any]] = [meta]
    seen_shapes: set[str] = set()
    for entry in sorted(forest_shapes, key=lambda e: e.shape):
        if not entry.shape or entry.shape in seen_shapes:
            continue
        seen_shapes.add(entry.shape)
        lines.append(
            {
                "type": "shape",
                "shape": entry.shape,
                "include": 1 if entry.include else 0,
                "classSel": int(entry.class_sel),
                "classOvr": int(entry.class_ovr),
            }
        )
    return lines


def build_ribbon_audio_sfx_records(
    ribbons: Sequence[RibbonSpec],
    config: AudioConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build JSONL records matching BeamNG 0.41 ``ribbonData.audioSFX.json``.

    Note: BeamNG 0.41 uses the exact key spelling ``"persistantId"`` in
    ``ribbonData.audioSFX.json``.
    """
    cfg = config or AudioConfig()
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for ribbon in ribbons:
        if len(ribbon.nodes) < 2:
            skipped.append({"name": ribbon.name, "reason": "fewer_than_2_nodes"})
            continue

        resolved_event = (
            ribbon.event_name
            or cfg.custom_track_overrides.get(ribbon.kind)
            or DEFAULT_RIBBON_EVENTS.get(ribbon.kind)
        )
        if not resolved_event:
            skipped.append({"name": ribbon.name, "reason": f"no_verified_event_for_kind:{ribbon.kind}"})
            continue
        if not _is_valid_ribbon_event(resolved_event, allow_unverified=cfg.allow_unverified_tracks):
            skipped.append({"name": ribbon.name, "reason": f"unverified_event:{resolved_event}"})
            continue

        nodes_out: list[dict[str, float]] = []
        for node in ribbon.nodes:
            if len(node) == 4:
                x, y, z, depth = node
            else:
                x, y, z = node
                depth = ribbon.depth
            nodes_out.append(
                {
                    "x": round(float(x), 4),
                    "y": round(float(y), 4),
                    "z": round(float(z), 4),
                    "depth": round(float(depth), 4),
                }
            )

        records.append(
            {
                "persistantId": stable_uuid(f"rusng:ribbon:{ribbon.kind}:{ribbon.name}"),
                "name": ribbon.name,
                "isEnabled": 1 if ribbon.enabled else 0,
                "isAmbient": 1 if ribbon.is_ambient else 0,
                "isUpRibbon": 1 if ribbon.is_up_ribbon else 0,
                "isTopActive": 1 if ribbon.is_top_active else 0,
                "isQuadAndVolume": 1 if ribbon.is_quad_and_volume else 0,
                "speed": float(ribbon.speed),
                "eventNameA": resolved_event,
                "eventNameF": resolved_event,
                "eventNameB": resolved_event,
                "eventNameR": resolved_event,
                "eventNameL": resolved_event,
                "nodes": nodes_out,
            }
        )

    return records, skipped


def build_sfx_emitters(
    zones: Sequence[AudioZoneSpec],
    config: AudioConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build distance-culled, deduplicated BeamNG 0.41 ``SFXEmitter`` objects."""
    cfg = config or AudioConfig()
    emitters: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    candidates: list[tuple[AudioZoneSpec, str, float]] = []
    for zone in zones:
        resolved_track = (
            zone.track
            or cfg.custom_track_overrides.get(zone.kind)
            or DEFAULT_ZONE_TRACKS.get(zone.kind)
        )
        if not resolved_track:
            skipped.append({"name": zone.name, "reason": f"no_verified_track_for_kind:{zone.kind}"})
            continue
        if not _is_valid_track(resolved_track, allow_unverified=cfg.allow_unverified_tracks):
            skipped.append({"name": zone.name, "reason": f"unverified_track:{resolved_track}"})
            continue

        dist = 0.0
        if cfg.emitter_cull_center is not None:
            dist = _distance_xy((zone.position[0], zone.position[1]), cfg.emitter_cull_center)
            if cfg.emitter_cull_radius_m is not None and dist > cfg.emitter_cull_radius_m:
                skipped.append({"name": zone.name, "reason": "outside_cull_radius"})
                continue

        candidates.append((zone, resolved_track, dist))

    # Deterministic ordering: higher priority first, then nearer to cull center, then name.
    candidates.sort(key=lambda item: (-item[0].priority, item[2], item[0].name))

    accepted_positions: list[tuple[str, tuple[float, float]]] = []
    for zone, track, _dist in candidates:
        if len(emitters) >= cfg.max_emitters:
            skipped.append({"name": zone.name, "reason": "max_emitters_reached"})
            continue

        xy = (float(zone.position[0]), float(zone.position[1]))
        too_close = False
        if cfg.min_emitter_spacing_m > 0:
            for prev_track, prev_xy in accepted_positions:
                if prev_track == track and _distance_xy(xy, prev_xy) < cfg.min_emitter_spacing_m:
                    too_close = True
                    break
        if too_close:
            skipped.append({"name": zone.name, "reason": "spacing_dedup"})
            continue

        max_d = max(0.01, float(zone.max_distance))
        ref_d = max(0.0, min(float(zone.reference_distance), max_d))
        obj: dict[str, Any] = {
            "name": zone.name,
            "class": "SFXEmitter",
            "persistentId": stable_uuid(f"rusng:sfxemitter:{zone.kind}:{zone.name}"),
            "__parent": cfg.parent_group,
            "position": [round(float(zone.position[0]), 4), round(float(zone.position[1]), 4), round(float(zone.position[2]), 4)],
            "fadeInTime": float(zone.fade_in_time),
            "fadeOutTime": float(zone.fade_out_time),
            "isLooping": bool(zone.is_looping),
            "maxDistance": max_d,
            "referenceDistance": ref_d,
            "scale": [max_d, max_d, max_d],
            "track": track,
            "useTrackDescriptionOnly": True,
        }
        if not zone.is_3d:
            obj["is3D"] = False
        emitters.append(obj)
        accepted_positions.append((track, xy))

    return emitters, skipped


def export_spatial_audio(
    level_dir: str | Path,
    *,
    forest_shapes: Sequence[ForestShapeEntry] = (),
    ribbons: Sequence[RibbonSpec] = (),
    zones: Sequence[AudioZoneSpec] = (),
    config: AudioConfig | None = None,
) -> AudioExportResult:
    """Export all enabled BeamNG 0.41 spatial audio files into ``level_dir``."""
    cfg = config or AudioConfig()
    result = AudioExportResult()
    if not cfg.enabled:
        return result

    out_dir = Path(level_dir)
    dyn_dir = out_dir / "dynamicAudioEmitters"

    if cfg.forest_enabled:
        forest_lines = build_forest_audio_sfx_lines(forest_shapes, cfg)
        forest_path = dyn_dir / "forestData.audioSFX.json"
        _write_jsonl(forest_path, forest_lines)
        result.forest_path = forest_path
        result.forest_shape_count = max(0, len(forest_lines) - 1)
        result.files_written.append(forest_path)

    if cfg.ribbons_enabled:
        ribbon_records, skipped_ribbons = build_ribbon_audio_sfx_records(ribbons, cfg)
        ribbon_path = dyn_dir / "ribbonData.audioSFX.json"
        _write_jsonl(ribbon_path, ribbon_records)
        result.ribbon_path = ribbon_path
        result.ribbon_count = len(ribbon_records)
        result.skipped_ribbons = skipped_ribbons
        result.files_written.append(ribbon_path)

    if cfg.emitters_enabled:
        emitters, skipped_zones = build_sfx_emitters(zones, cfg)
        result.skipped_zones = skipped_zones
        if emitters:
            emitters_path = out_dir / "main" / "MissionGroup" / cfg.parent_group / "items.level.json"
            _write_jsonl(emitters_path, emitters)
            result.emitters_path = emitters_path
            result.emitter_count = len(emitters)
            result.files_written.append(emitters_path)

    return result
