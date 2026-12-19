"""Persistent geographic overrides subsystem for RusNG (``ivanovo2beam.overrides``)."""

from __future__ import annotations

from ivanovo2beam.overrides.store import (
    ALLOWED_SOURCES,
    OVERRIDE_SCHEMA_VERSION,
    PROHIBITED_SCRAPE_SOURCES,
    REDISTRIBUTABLE_OVERRIDE_LICENSES,
    VALID_ACTIONS,
    VALID_TARGET_KINDS,
    OverrideEntry,
    OverrideStore,
    ProhibitedOverrideSourceError,
    apply_building_overrides,
    apply_road_overrides,
    guard_override_source,
)

__all__ = [
    "ALLOWED_SOURCES",
    "OVERRIDE_SCHEMA_VERSION",
    "PROHIBITED_SCRAPE_SOURCES",
    "REDISTRIBUTABLE_OVERRIDE_LICENSES",
    "VALID_ACTIONS",
    "VALID_TARGET_KINDS",
    "OverrideEntry",
    "OverrideStore",
    "ProhibitedOverrideSourceError",
    "apply_building_overrides",
    "apply_road_overrides",
    "guard_override_source",
]
