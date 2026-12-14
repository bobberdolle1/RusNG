"""Provenance tracking, SHA-256 verification, and redistribution license gate.

Legal Hygiene Invariant
-----------------------
External assets such as X-Plane ``UUBI_Ivanovo`` or City Car Driving meshes
carry ``license: proprietary_local_only`` (or unknown/non-commercial licenses).
This module enforces fail-closed redistribution gating:

- Only explicit open/permissive licenses (``cc0``, ``cc-by-4.0``, ``mit``,
  ``apache-2.0``, ``bsd-3-clause``, etc.) pass ``redistributable=True``.
- Any ``proprietary_local_only`` or unrecognised license marks the entire
  build ``"redistributable": false`` in ``attribution.json`` and raises
  :class:`RedistributionGateError` if ``--require-redistributable-assets`` packaging is asked.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ivanovo2beam.assets.texture_cook import sha256_file

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

REDISTRIBUTABLE_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "public_domain",
        "synthetic_cc0",
    }
)

NON_REDISTRIBUTABLE_LICENSES: frozenset[str] = frozenset(
    {
        "proprietary_local_only",
        "all_rights_reserved",
        "cc-by-nc",
        "cc-by-nc-3.0",
        "cc-by-nc-4.0",
        "cc-by-nc-sa-4.0",
        "non_commercial",
        "unknown",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class AssetIntegrityError(ValueError):
    """Raised when an external asset fails its declared SHA-256 check."""


class RedistributionGateError(PermissionError):
    """Raised when distributable packaging is requested with local-only assets."""


def external_asset_inventory(level_dir: Path) -> list[dict[str, str]]:
    """Record the exact files under art/shapes/external, with no machine-specific paths."""
    root = level_dir
    for component in ("art", "shapes", "external"):
        root = root / component
        if root.is_symlink():
            raise RedistributionGateError("external asset files must not be symlinks")

    inventory = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink():
            raise RedistributionGateError("external asset files must not be symlinks")
        if path.is_file():
            inventory.append({"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)})
    return inventory


def check_packaged_asset_provenance(level_dir: Path, level_id: str) -> None:
    """Check the built level's external-asset gate, not overall release readiness."""
    path = level_dir / "attribution.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RedistributionGateError(
            "missing or unreadable level attribution.json; rebuild the level"
        ) from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("generator") != "ivanovo2beam"
        or manifest.get("schema_version") != "1.0"
        or manifest.get("level_id") != level_id
    ):
        raise RedistributionGateError("invalid or mismatched level attribution.json; rebuild the level")
    if manifest.get("redistributable") is not True:
        raise RedistributionGateError("external asset redistribution is blocked or unverified")
    try:
        inventory = external_asset_inventory(level_dir)
    except RedistributionGateError:
        raise
    except OSError as exc:
        raise RedistributionGateError("cannot read the built external asset files") from exc
    if manifest.get("external_asset_files") != inventory:
        raise RedistributionGateError(
            "external asset inventory is missing or differs from the build; rebuild the level"
        )
    records = manifest.get("external_assets")
    if not isinstance(records, list) or (not records and inventory):
        raise RedistributionGateError("external asset provenance records are missing; rebuild the level")
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("id"), str)
            or not record["id"]
            or record.get("redistributable") is not True
            or not isinstance(record.get("license"), str)
            or not is_license_redistributable(record["license"])
            or not isinstance(record.get("actual_sha256"), str)
            or not _HEX64_RE.fullmatch(record["actual_sha256"])
        ):
            raise RedistributionGateError(
                "an external asset has incomplete provenance or a non-redistributable license"
            )


def normalize_license(license_str: str | None) -> str:
    """Normalize a license identifier to lowercase kebab/snake form."""
    return (license_str or "unknown").strip().lower()


def is_license_redistributable(license_str: str | None) -> bool:
    """Return True only for explicitly vetted redistributable licenses."""
    return normalize_license(license_str) in REDISTRIBUTABLE_LICENSES


def verify_source_sha256(path: Path, declared_sha256: str | None) -> tuple[str, bool | None]:
    """Compute ``path``'s SHA-256 and validate against ``declared_sha256`` if pinned.

    Returns ``(actual_sha256, verified)`` where ``verified`` is ``None`` when
    no 64-hex digest was declared, or ``True`` on match. Raises
    :class:`AssetIntegrityError` on mismatch.
    """
    actual = sha256_file(path)
    decl = (declared_sha256 or "").strip().lower()
    if not decl or decl in {"...", "auto", "none", "skip"}:
        return actual, None
    if not _HEX64_RE.fullmatch(decl):
        raise AssetIntegrityError(f"{path}: invalid declared sha256 {declared_sha256!r}")
    if actual != decl:
        raise AssetIntegrityError(
            f"{path}: SHA-256 mismatch (expected {decl}, actual {actual})"
        )
    return actual, True


@dataclass(slots=True)
class AssetProvenanceRecord:
    """Provenance & licensing record for one external asset used in a build."""

    id: str
    source_path: str
    format: str
    license: str
    redistributable: bool
    actual_sha256: str
    declared_sha256: str = ""
    sha256_verified: bool | None = None
    author: str = ""
    source_uri: str = ""
    placements: int = 0
    textures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LicenseGateReport:
    """Result of evaluating all external asset licenses against the gate."""

    redistributable: bool
    blocked_asset_ids: tuple[str, ...]
    warnings: tuple[str, ...]
    records: tuple[AssetProvenanceRecord, ...]


def evaluate_license_gate(
    records: Sequence[AssetProvenanceRecord],
    *,
    require_redistributable: bool = False,
) -> LicenseGateReport:
    """Check whether all external assets are safe to redistribute."""
    blocked = [r.id for r in records if not r.redistributable]
    warnings: list[str] = []
    if blocked:
        msg = (
            f"Build includes non-redistributable external asset(s) {blocked}; "
            "stamped redistributable=false (local play only)."
        )
        warnings.append(msg)
        if require_redistributable:
            raise RedistributionGateError(msg)
    return LicenseGateReport(
        redistributable=(len(blocked) == 0),
        blocked_asset_ids=tuple(blocked),
        warnings=tuple(warnings),
        records=tuple(records),
    )


def augment_attribution_manifest(
    attribution_manifest: dict[str, Any],
    records: Sequence[AssetProvenanceRecord],
    *,
    require_redistributable: bool = False,
) -> LicenseGateReport:
    """Attach external asset provenance & ``redistributable`` flag to ``attribution.json``."""
    report = evaluate_license_gate(records, require_redistributable=require_redistributable)
    attribution_manifest["redistributable"] = report.redistributable
    attribution_manifest["external_assets"] = [r.to_dict() for r in records]

    if records:
        sources = list(attribution_manifest.get("sources") or [])
        sources = [s for s in sources if s.get("id") != "external_assets"]
        sources.append(
            {
                "id": "external_assets",
                "name": "External 3D Assets",
                "redistributable": report.redistributable,
                "blocked_asset_ids": list(report.blocked_asset_ids),
                "assets": [r.to_dict() for r in records],
            }
        )
        attribution_manifest["sources"] = sources

        notice = str(attribution_manifest.get("summary_notice") or "").strip()
        if not report.redistributable:
            gate_line = (
                "- LOCAL PLAY ONLY (redistributable=false): includes "
                f"proprietary/non-redistributable assets ({', '.join(report.blocked_asset_ids)})."
            )
            if gate_line not in notice:
                attribution_manifest["summary_notice"] = (
                    f"{notice}\n{gate_line}".strip()
                )
    return report
