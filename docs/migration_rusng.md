# Migration Plan: `ivanovo2beam` → `rusng` Internal Package

**Status:** Stage 1 Active (Public Brand Migrated to **RusNG**, Internal Package & Compatibility Preserved)  
**Rollback Checkpoint:** Git tag `pre-rusng-458e4e7` (commit `458e4e7`)

---

## Why a Two-Stage Migration

Performing a mechanical rename of `src/ivanovo2beam/`, every Python import across ~40 modules and 30 test suites, YAML config IDs, `.cache/` keys, and shipped BeamNG level folders (`ivanovo_shuya_v2`, `ivanovo_golden_sector`) in the middle of feature development creates unnecessary churn and breaks:

- Existing `build/levels/<id>` outputs and BeamNG user-dir cleanup targets (`scripts/cleanup_beamng_levels.py`);
- `.cache/` paths and QA benchmark scripts (`scripts/qa_scaling_experiment.py`, `scripts/qa_arch_benchmark.py`);
- External imports and tests referencing `ivanovo2beam.*` and `python -m ivanovo2beam`.

Accordingly, the migration is split into two safe, backwards-compatible stages.

---

## Stage 1 (Completed Now)

- **Repository & Public Identity:** Renamed GitHub repository and documentation brand to **RusNG — Russian World Generator**, with Ivanovo Oblast established as the first regional profile (`ivanovo_shuya_v2` and `ivanovo_golden_sector` preserved as level identifiers).
- **Minimal Visual Identity:** Added original vector brand assets [`docs/assets/rusng_logo.svg`](assets/rusng_logo.svg) and [`docs/assets/rusng_banner.svg`](assets/rusng_banner.svg).
- **Dual CLI Entry Point:** Added `rusng` console script alias in `pyproject.toml` alongside the preserved `ivanovo2beam` entry point.
- **Level Picker Metadata:** Updated user-facing BeamNG level selector titles and `authors` metadata in `src/ivanovo2beam/beamng/level.py` (`RusNG: ...`) while preserving level folder IDs (`ivanovo_shuya_v2`, `ivanovo_golden_sector`).

---

## Stage 2 (Planned Future Major Refactor / Phase 8 `WorldIR`)

Execute Stage 2 as a dedicated, zero-feature-mixing refactor once Phase 7/8 introduces multi-region presets (`configs/regions/<name>.yaml`) and cross-sim `WorldIR`:

1. Move `src/ivanovo2beam/` → `src/rusng/` and `python -m rusng` as canonical package root.
2. Provide a lightweight deprecation shim package `src/ivanovo2beam/` forwarding imports (`sys.modules` / re-exports) and `warnings.warn(..., DeprecationWarning)` for at least one minor release cycle.
3. Introduce regional schema (`region.profile: ivanovo_oblast` vs custom regions) without hardcoding `ivanovo_` prefixes in cache keys or `BeamNG` exporter material/texture set names (`rusng_<level_id>TerrainMaterialTextureSet` behind a feature/version gate).
4. Keep existing level IDs (`ivanovo_shuya_v2`, `ivanovo_golden_sector`) or add explicit `legacy_ids` aliases in `LEVEL_METADATA` and `cleanup_beamng_levels.py` so user saves and benchmarks remain traceable.
5. Verify full offline test suite (`pytest -m "not network"`), `rusng validate`, and live D3D12 smoke test before removing the `ivanovo2beam` shim.
