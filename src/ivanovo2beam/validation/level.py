"""Structural validation of a built BeamNG level.

Checks run in increasing order of cost: file presence, then JSON validity, then
cross-file consistency, then (optionally) resolution of every asset path against
a real BeamNG installation.

The most valuable check is the ``.ter`` versus ``.terrain.json`` comparison. A
descriptor whose ``size`` or material list disagrees with the binary terrain is
exactly the kind of error that produces a level that loads to a black screen,
and it costs nothing to detect.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.beamng.ter import HOLE, TerrainFormatError, read_ter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from ivanovo2beam.config import ProjectConfig

MAX_DECAL_ROAD_BBOX_SPAN_M = 1800.0
MIN_DECAL_ROAD_NODE_DIST_M = 0.05
MIN_OVER_OBJECTS_ARC_LEN_M = 4.0

#: Files every generated level must contain. Collected from a shipped level.
REQUIRED_FILES: tuple[str, ...] = (
    "info.json",
    "main/items.level.json",
    "main/MissionGroup/items.level.json",
    "art/terrains/main.materials.json",
    "theTerrain.ter",
    "theTerrain.terrain.json",
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One validation check.

    Attributes:
        name: Short identifier.
        ok: Whether it passed.
        detail: Human-readable explanation.
        severity: ``"error"`` blocks loading; ``"warning"`` is informational.
    """

    name: str
    ok: bool
    detail: str
    severity: str = "error"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        mark = "OK  " if self.ok else ("WARN" if self.severity == "warning" else "FAIL")
        return f"[{mark}] {self.name}: {self.detail}"


@dataclass(slots=True)
class ValidationReport:
    """The outcome of validating a level.

    Attributes:
        level_dir: Directory validated.
        checks: Every check performed.
    """

    level_dir: Path
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def errors(self) -> list[CheckResult]:
        """Failed checks that block loading."""
        return [c for c in self.checks if not c.ok and c.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        """Failed checks that do not block loading."""
        return [c for c in self.checks if not c.ok and c.severity == "warning"]

    @property
    def ok(self) -> bool:
        """Whether the level passed every blocking check."""
        return not self.errors

    def add(self, name: str, ok: bool, detail: str, severity: str = "error") -> None:
        """Record a check result."""
        self.checks.append(CheckResult(name=name, ok=ok, detail=detail, severity=severity))

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary."""
        return {
            "level_dir": str(self.level_dir),
            "ok": self.ok,
            "passed": sum(1 for c in self.checks if c.ok),
            "errors": [{"name": c.name, "detail": c.detail} for c in self.errors],
            "warnings": [{"name": c.name, "detail": c.detail} for c in self.warnings],
            "checks": [
                {"name": c.name, "ok": c.ok, "severity": c.severity, "detail": c.detail} for c in self.checks
            ],
        }

    def describe(self) -> str:
        """Return a multi-line human-readable report."""
        lines = [f"validating {self.level_dir}"]
        lines.extend(str(c) for c in self.checks)
        lines.append(
            f"{sum(1 for c in self.checks if c.ok)} passed, "
            f"{len(self.errors)} failed, {len(self.warnings)} warnings"
        )
        return "\n".join(lines)


def _check_required_files(report: ValidationReport) -> None:
    """Every required file must exist and be non-empty.

    An empty ``items.level.json`` is legal — it describes a group with no
    children — so emptiness is only flagged for files that must carry content.
    """
    for relative in REQUIRED_FILES:
        path = report.level_dir / relative
        if not path.is_file():
            report.add("required_file", False, f"missing {relative}")
        elif path.stat().st_size == 0 and relative != "main/items.level.json":
            report.add("required_file", False, f"{relative} is empty")


def _check_scene_tree(report: ValidationReport) -> None:
    """Parse every items.level.json and check parent references resolve."""
    main = report.level_dir / "main"
    if not main.is_dir():
        report.add("scene_tree", False, "main/ directory is missing")
        return

    known_groups: set[str] = set()
    objects: list[tuple[Path, dict]] = []
    files = sorted(main.rglob("items.level.json"))
    if not files:
        report.add("scene_tree", False, "no items.level.json files found")
        return

    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            report.add("scene_tree", False, f"cannot read {path.name}: {exc}")
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                report.add("scene_tree", False, f"{path.name}:{lineno} invalid JSON: {exc}")
                continue
            if not isinstance(obj, dict) or "class" not in obj:
                report.add("scene_tree", False, f"{path.name}:{lineno} has no 'class'")
                continue
            if obj.get("class") == "SimGroup" and "name" in obj:
                known_groups.add(str(obj["name"]))
            objects.append((path, obj))

    root = report.level_dir / "main" / "items.level.json"
    if root.is_file() and root.read_text(encoding="utf-8").strip():
        try:
            first = json.loads(root.read_text(encoding="utf-8").splitlines()[0])
            known_groups.add(str(first.get("name", "MissionGroup")))
        except (json.JSONDecodeError, IndexError):
            report.add("scene_tree", False, "main/items.level.json is not a valid root object")

    dangling = {
        str(obj.get("__parent"))
        for _, obj in objects
        if obj.get("__parent") and str(obj["__parent"]) not in known_groups
    }
    report.add(
        "scene_tree",
        not dangling,
        f"{len(objects)} objects in {len(files)} files, {len(known_groups)} groups"
        + (f", dangling parents: {sorted(dangling)}" if dangling else ""),
    )

    level_prefix = f"/levels/{report.level_dir.name}/"
    local_shapes = {
        str(obj["shapeName"])
        for _, obj in objects
        if obj.get("class") == "TSStatic"
        and isinstance(obj.get("shapeName"), str)
        and str(obj["shapeName"]).startswith(level_prefix)
    }
    if local_shapes:
        missing_shapes = sorted(
            shape
            for shape in local_shapes
            if not (report.level_dir / shape.removeprefix(level_prefix)).is_file()
            or (report.level_dir / shape.removeprefix(level_prefix)).stat().st_size == 0
        )
        report.add(
            "local_shapes",
            not missing_shapes,
            f"{len(local_shapes)} local shape meshes, {len(missing_shapes)} missing"
            + (f": {missing_shapes[:5]}" if missing_shapes else ""),
        )


def _collect_scene_objects(level_dir: Path) -> list[dict[str, Any]]:
    """Read all valid object dictionaries from ``main/**/items.level.json``."""
    main = level_dir / "main"
    if not main.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(main.rglob("items.level.json")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "class" in obj:
                out.append(obj)
    return out


def _bridge_deck_aabbs(
    level_dir: Path,
    objects: Sequence[dict[str, Any]],
    *,
    pad_m: float = 2.5,
) -> list[tuple[float, float, float, float]]:
    """Extract world XY bounding boxes for ``Visible Mesh`` bridge deck ``TSStatic``s."""
    level_prefix = f"/levels/{level_dir.name}/"
    boxes: list[tuple[float, float, float, float]] = []
    for obj in objects:
        if obj.get("class") != "TSStatic":
            continue
        if obj.get("decalType") != "Visible Mesh":
            continue
        shape_name = obj.get("shapeName")
        pos = obj.get("position")
        if not isinstance(shape_name, str) or not isinstance(pos, list) or len(pos) < 2:
            continue
        if not shape_name.startswith(level_prefix):
            continue
        dae_path = level_dir / shape_name.removeprefix(level_prefix)
        if not dae_path.is_file():
            continue
        try:
            root = ET.fromstring(dae_path.read_text(encoding="utf-8"))
        except (ET.ParseError, OSError):
            continue
        xs: list[float] = []
        ys: list[float] = []
        px, py = float(pos[0]), float(pos[1])
        for fa in root.iter():
            if fa.tag.endswith("float_array") and "positions" in fa.attrib.get("id", "") and fa.text:
                vals = [float(v) for v in fa.text.split()]
                for i in range(0, len(vals) - 2, 3):
                    xs.append(px + vals[i])
                    ys.append(py + vals[i + 1])
        if xs and ys:
            boxes.append((min(xs) - pad_m, min(ys) - pad_m, max(xs) + pad_m, max(ys) + pad_m))
    return boxes


def lint_decal_roads(
    objects: Sequence[dict[str, Any]],
    *,
    level_dir: Path | None = None,
) -> list[str]:
    """Lint ``DecalRoad`` objects for degenerate nodes, oversized bbox, and bad ``overObjects``.

    Catches:
    - Fewer than 2 nodes, invalid node tuples, non-finite coordinates, or non-positive widths.
    - Consecutive node XY separation ``< 0.05 m``.
    - Axis-aligned bounding-box span ``> 1800 m``.
    - Degenerate ``overObjects=True`` placement (``improvedSpline != False``, ``< 3`` nodes
      or ``< 4 m`` bridge stub, or nodes falling outside ``Visible Mesh`` bridge deck bounds).
    """
    problems: list[str] = []
    deck_boxes: list[tuple[float, float, float, float]] | None = None

    for obj in objects:
        if obj.get("class") != "DecalRoad":
            continue
        name = str(obj.get("name") or obj.get("persistentId") or "<unnamed>")
        raw_nodes = obj.get("nodes")
        if not isinstance(raw_nodes, list) or len(raw_nodes) < 2:
            n_count = len(raw_nodes) if isinstance(raw_nodes, list) else 0
            problems.append(f"{name}: <2 nodes ({n_count})")
            continue

        parsed: list[tuple[float, float, float, float]] = []
        bad_node = False
        for node in raw_nodes:
            if not isinstance(node, (list, tuple)) or len(node) < 4:
                bad_node = True
                break
            x, y, z, w = float(node[0]), float(node[1]), float(node[2]), float(node[3])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)) or w <= 0.0:
                bad_node = True
                break
            parsed.append((x, y, z, w))
        if bad_node:
            problems.append(f"{name}: non-finite coordinate or non-positive width")
            continue

        xs = [n[0] for n in parsed]
        ys = [n[1] for n in parsed]
        zs = [n[2] for n in parsed]
        span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
        if span > MAX_DECAL_ROAD_BBOX_SPAN_M:
            problems.append(f"{name}: bbox span {span:.1f}m > {MAX_DECAL_ROAD_BBOX_SPAN_M:.0f}m")

        seg_dists = [
            math.hypot(parsed[i + 1][0] - parsed[i][0], parsed[i + 1][1] - parsed[i][1])
            for i in range(len(parsed) - 1)
        ]
        min_d = min(seg_dists)
        if min_d < MIN_DECAL_ROAD_NODE_DIST_M:
            problems.append(f"{name}: consecutive node dist {min_d:.4f}m < {MIN_DECAL_ROAD_NODE_DIST_M:.2f}m")

        if bool(obj.get("overObjects")):
            if obj.get("improvedSpline", True) is not False:
                problems.append(f"{name}: overObjects=True requires improvedSpline=False")
            is_stencil = any(tok in name for tok in ("_arrow_", "_bus_a_", "gost_sl_", "gost_cw_"))
            is_short_stencil = any(tok in name for tok in ("_arrow_", "_bus_a_"))
            arc_len = sum(seg_dists)
            if len(parsed) < 3 and not is_short_stencil:
                problems.append(f"{name}: degenerate overObjects=True with {len(parsed)} nodes (<3)")
            elif not is_stencil and arc_len < MIN_OVER_OBJECTS_ARC_LEN_M:
                problems.append(
                    f"{name}: degenerate overObjects=True stub ({arc_len:.2f}m < {MIN_OVER_OBJECTS_ARC_LEN_M:.1f}m)"
                )

            if level_dir is not None:
                if deck_boxes is None:
                    deck_boxes = _bridge_deck_aabbs(level_dir, objects)
                if not deck_boxes:
                    problems.append(f"{name}: overObjects=True without any Visible Mesh bridge deck")
                elif not all(
                    any(bx0 <= n[0] <= bx1 and by0 <= n[1] <= by1 for bx0, by0, bx1, by1 in deck_boxes)
                    for n in parsed
                ):
                    problems.append(f"{name}: overObjects=True extends outside bridge deck footprint")

    return problems


def _check_decal_roads(report: ValidationReport) -> None:
    """Validate geometry and ``overObjects`` placement of all ``DecalRoad``s."""
    objects = _collect_scene_objects(report.level_dir)
    decal_count = sum(1 for o in objects if o.get("class") == "DecalRoad")
    problems = lint_decal_roads(objects, level_dir=report.level_dir)
    report.add(
        "decal_road_geometry",
        not problems,
        f"{decal_count} DecalRoads checked, {len(problems)} issues"
        + (f": {'; '.join(problems[:5])}" if problems else ""),
    )


def _check_terrain(report: ValidationReport) -> None:
    """The .ter must parse, and must agree with its .terrain.json."""
    ter_path = report.level_dir / "theTerrain.ter"
    meta_path = report.level_dir / "theTerrain.terrain.json"
    if not ter_path.is_file() or not meta_path.is_file():
        return

    try:
        terrain = read_ter(ter_path)
    except (TerrainFormatError, OSError) as exc:
        report.add("terrain_binary", False, f".ter is unreadable: {exc}")
        return

    trailer = 4 + sum(1 + len(m.encode()) for m in terrain.materials)
    expected_bytes = 5 + 3 * terrain.size * terrain.size + trailer
    report.add(
        "terrain_binary",
        ter_path.stat().st_size == expected_bytes,
        f"{terrain.size}x{terrain.size}, {len(terrain.materials)} materials, "
        f"{ter_path.stat().st_size:,} bytes (expected {expected_bytes:,})",
    )

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        report.add("terrain_json", False, f".terrain.json is unreadable: {exc}")
        return

    problems: list[str] = []
    if meta.get("size") != terrain.size:
        problems.append(f"size {meta.get('size')} != {terrain.size}")
    if meta.get("heightMapSize") != terrain.size**2:
        problems.append(f"heightMapSize {meta.get('heightMapSize')} != {terrain.size**2}")
    if meta.get("layerMapSize") != terrain.size**2:
        problems.append(f"layerMapSize {meta.get('layerMapSize')} != {terrain.size**2}")
    if list(meta.get("materials", [])) != list(terrain.materials):
        problems.append("materials list differs from the .ter")
    if meta.get("version") != terrain.version:
        problems.append(f"version {meta.get('version')} != {terrain.version}")
    report.add(
        "terrain_json",
        not problems,
        "descriptor matches the binary terrain" if not problems else "; ".join(problems),
    )

    # Material indices must stay inside the declared list (excluding HOLE=255).
    non_hole = terrain.layers[terrain.layers != HOLE]
    top_non_hole = int(non_hole.max()) if non_hole.size else 0
    has_holes = bool((terrain.layers == HOLE).any()) if terrain.layers.size else False
    valid_layers = non_hole.size == 0 or top_non_hole < len(terrain.materials)
    detail = f"highest layer index {top_non_hole}, {len(terrain.materials)} materials declared"
    if has_holes:
        detail += f" (contains HOLE={HOLE})"
    report.add("terrain_layers", valid_layers, detail)


def _collect_texture_paths(obj: object, out: set[str]) -> None:
    """Recursively collect BeamNG texture asset paths (``/...png`` or ``.dds``)."""
    if isinstance(obj, str):
        if obj.startswith("/") and obj.lower().endswith((".png", ".dds")):
            out.add(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_texture_paths(value, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_texture_paths(item, out)


def _discover_extra_material_files(level_dir: Path) -> list[Path]:
    """Return existing road, forest, and shape material files in ``level_dir``."""
    files: list[Path] = []
    for rel in ("art/road/main.materials.json", "art/forest/main.materials.json"):
        candidate = level_dir / rel
        if candidate.is_file():
            files.append(candidate)
    shapes_dir = level_dir / "art" / "shapes"
    if shapes_dir.is_dir():
        files.extend(sorted(shapes_dir.rglob("main.materials.json")))
    return files


def _check_materials(report: ValidationReport, install: Path | None) -> None:
    """Material definitions must parse, and resolve if an install is given."""
    path = report.level_dir / "art" / "terrains" / "main.materials.json"
    if not path.is_file():
        return
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        report.add("materials_json", False, f"unreadable: {exc}")
        return

    materials = {k: v for k, v in doc.items() if isinstance(v, dict) and v.get("class") == "TerrainMaterial"}
    sets = {
        k: v for k, v in doc.items() if isinstance(v, dict) and v.get("class") == "TerrainMaterialTextureSet"
    }
    report.add(
        "materials_json",
        bool(materials) and bool(sets),
        f"{len(materials)} terrain materials, {len(sets)} texture sets",
    )

    paths: set[str] = set()
    for material in materials.values():
        _collect_texture_paths(material, paths)

    extra_files = _discover_extra_material_files(report.level_dir)
    if extra_files:
        extra_problems: list[str] = []
        extra_entries = 0
        for extra_path in extra_files:
            rel = extra_path.relative_to(report.level_dir).as_posix()
            try:
                extra_doc = json.loads(extra_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                extra_problems.append(f"{rel}: unreadable ({exc})")
                continue
            if not isinstance(extra_doc, dict) or not extra_doc:
                extra_problems.append(f"{rel}: must be a non-empty JSON object")
                continue
            seen_pids: dict[str, str] = {}
            for key, entry in extra_doc.items():
                if not isinstance(entry, dict) or not entry.get("class"):
                    extra_problems.append(f"{rel}:{key} missing 'class'")
                    continue
                extra_entries += 1
                pid = entry.get("persistentId")
                if isinstance(pid, str) and pid:
                    if pid in seen_pids:
                        extra_problems.append(
                            f"{rel}:{key} duplicates persistentId {pid} of {seen_pids[pid]}"
                        )
                    else:
                        seen_pids[pid] = key
                _collect_texture_paths(entry, paths)
        report.add(
            "extra_materials_json",
            not extra_problems,
            f"{len(extra_files)} material files, {extra_entries} entries"
            + (f": {'; '.join(extra_problems[:3])}" if extra_problems else ""),
        )

    if install is None or not paths:
        return

    index = _asset_index(install)
    if not index:
        report.add("asset_paths", True, "no asset zips found; skipped", severity="warning")
        return
    missing: list[str] = []
    level_prefix = f"/levels/{report.level_dir.name}/"
    for p in sorted(paths):
        if p.startswith(level_prefix):
            rel = p[len(level_prefix) :]
            if not (report.level_dir / rel).is_file():
                missing.append(p)
        elif p.lstrip("/") not in index:
            missing.append(p)
    report.add(
        "asset_paths",
        not missing,
        f"{len(paths)} referenced textures, {len(missing)} missing" + (f": {missing[:5]}" if missing else ""),
    )


def _asset_index(install: Path) -> set[str]:
    """Index the entries of every asset zip in a BeamNG installation."""
    root = install / "content" / "assets"
    if not root.is_dir():
        return set()
    index: set[str] = set()
    for archive in root.rglob("*.zip"):
        try:
            with zipfile.ZipFile(archive) as z:
                index.update(z.namelist())
        except (zipfile.BadZipFile, OSError):
            continue
    return index


def _check_scale(report: ValidationReport, config: ProjectConfig) -> None:
    """The configured projection must be metric to well under a metre per km."""
    bbox = config.bbox
    probe = config.projection.measure_scale_error_over(bbox, samples=5)
    report.add(
        "scale_accuracy",
        probe.error_metres_per_100km < 20.0,
        f"worst case {probe.error_metres_per_100km:.2f} m of error per 100 km driven",
        severity="warning",
    )


def validate_level(
    level_dir: Path,
    config: ProjectConfig | None = None,
    *,
    beamng_install: str | Path | None = None,
) -> ValidationReport:
    """Validate a built level directory.

    Args:
        level_dir: Directory holding ``info.json`` and ``main/``.
        config: Project configuration, used for the scale check.
        beamng_install: Path to a BeamNG installation, enabling asset checks.

    Returns:
        A :class:`ValidationReport`. It is returned rather than raised so a
        caller can print every problem at once.
    """
    report = ValidationReport(level_dir=level_dir)
    if not level_dir.is_dir():
        report.add("level_dir", False, f"{level_dir} does not exist")
        return report

    install = Path(beamng_install) if beamng_install else None
    _check_required_files(report)
    _check_scene_tree(report)
    _check_decal_roads(report)
    _check_terrain(report)
    _check_materials(report, install)
    if config is not None:
        _check_scale(report, config)
    return report
