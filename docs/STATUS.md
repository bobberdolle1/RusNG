# RusNG Project Status — Regional Profile #1: Ivanovo Oblast (`ivanovo_shuya_v2` & `ivanovo_golden_sector`)

**Project:** **RusNG — Russian World Generator** (`ivanovo2beam` compatibility package; rollback checkpoint `pre-rusng-458e4e7`)  
**Date:** 2026-12-02  
**Baseline:** `ivanovo_golden_sector` (`configs/golden_sector.yaml` — Kokhma SE / Р152 `24К-260` Uvod River Crossing, `4096×4096 @ 1.0 m`)  
**Corridor V2:** `ivanovo_shuya_v2` (`configs/ivanovo_shuya_v2.yaml` — Ivanovo–Kokhma–Shuya Р152, `8192×8192 @ 4.0 m = 32.764 × 32.764 km`)  
**Scaling Experiments:** `ivanovo_dual_terrain_exp` (P2 Dual-Block), `ivanovo_single_8192_2m` (P0), `ivanovo_hybrid_corridor` (P1)  
**Status:** **Russian Architecture V1 + Asset Pipeline Verified on `1920×1080 Borderless, Overall: Ultra` (D3D12 + DLSS, `93f4635`)** (`2560×1440`: **`NOT_TESTED`** due to `1920×1080` physical monitor cap)

---

## Verification & Quality Gates

| Check | Result | Notes |
|---|---|---|
| Offline test suite (`pytest tests/ -m "not network"`) | **All passed (exit 0)** | Covers projection, `.ter`, roads, bridge markings, props (`Colmesh-1`), building grammar/materials/fences, `ExternalAssetIR`/UUBI+CC0 fixtures, water, terrain, and `qa_arch_benchmark` |
| **Golden Sector V2 Arch V1 (`ivanovo_golden_sector`, `93f4635`)** | **Verified (`9/9` validate, `0` errors)** | **`136.55 FPS`** avg (`95.57%` of `b8025a2` `142.88`) / **`118.96 FPS`** 1% low (up from `105.77`), `158.89 FPS` Zone 1 (`0` spin hitches), `2,237.6 MiB` DXGI VRAM, `50.84 MB` static collision, `1.992 km` @ `95.56 km/h` **`damageSum = 0`** |
| **Russian Architecture V1 33 km Corridor (`ivanovo_shuya_v2`, `93f4635`)** | **Verified (`76.94%` coverage, `118–136%` FPS)** | **`31,985 / 41,591`** buildings (`28.85% -> 76.94%`), `586` `750 m` chunks (`7.86M` visual tris, `max_batches/chunk = 19`), **`125.81–138.82 FPS`** (`118–136%` vs `b8025a2`), **`151.0–160.8 FPS`** spins (`0` hitches), **`4,270 MiB`** DXGI VRAM, `way493492348` **`damage_sum = 0`**, `road_asphalt_2lane` `DecalRoad` errors **`19 -> 0`** |
| Corridor Stabilization Checkpoint (`b8025a2`, `7985014`) | **Preserved Read-Only** | [`stabilization_after.json`](benchmarks/stabilization_after.json) & [`golden_sector_v2_regression.json`](benchmarks/golden_sector_v2_regression.json) retained intact (`99.72–111.16 FPS`, `59.646 km` `5/5` round-trip) |
| P0 Single Terrain (`ivanovo_single_8192_2m`, `8192@2m`) | **9/9 passed, live verified** | `105.50 FPS` avg / `89.64 FPS` 1% low (`4,930 MiB` VRAM), `6.37 km` `etk800` drive with `damageSum = 0` |
| P1 Hybrid (`ivanovo_hybrid_corridor`, `4096@4m + 1m DAE`) | **14/14 passed, live verified** | `97.82 FPS` avg / `78.66 FPS` 1% low (`5,021–5,162 MiB` VRAM); loses `GroundCover` and shows baked seams |
| P2 Dual-`TerrainBlock` (`ivanovo_dual_terrain_exp`) | **Empirically engine-limited** | `0.000 m` seam ΔZ offline; live BeamNG 0.40 binds `castRayStatic`, `core_terrain`, `GroundCover`, and `DecalRoad`s to block 0 ([`p2_multiblock_experiment.md`](p2_multiblock_experiment.md)) |

---

## Russian Architecture V1 (`93f4635`) vs Stabilization Checkpoint (`b8025a2`)

Measured on **AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 31.6 GB RAM**, **BeamNG.drive 0.40.6.0 D3D12**, `1920×1080 Borderless, Overall: Ultra`, DLSS ([`arch_v1_comparison.json`](benchmarks/arch_v1_comparison.json), [`ivanovo_shuya_v2_zones_after.json`](benchmarks/ivanovo_shuya_v2_zones_after.json)):

| Metric | Stabilization Checkpoint (`b8025a2`, `12k` boxes) | Russian Architecture V1 (`93f4635`, `32k` + PBR + fences) | Delta / Target |
|---|---|---|---|
| Building coverage (`ivanovo_shuya_v2`) | `12,000 / 41,591` (`28.85%`, `457` chunks) | **`31,985 / 41,591` (`76.94%`, `586` chunks)** | **`+166.5%` buildings** |
| Building DAE / tris / batches | `32.74 MiB` / `277,998` tris / `15` mats | `623.45 MiB` / `7.86M` vis / `759k` col / `max 19` batches/chunk | `0` bindless errors (`<= 24` budget) |
| Cold load (`world_ready_s`) | `64.18 s` | `95.03 s` | `+30.85 s` (`0` errors) |
| **Urban Ivanovo** (avg / 1% low) | `99.72 / 80.04 FPS` | **`135.98 / 99.73 FPS`** (`dtReal p99=10.14 ms`) | **`136.36%`** (`>= 85%`) |
| **Urban Shuya** (avg / 1% low) | `111.16 / 88.18 FPS` | **`138.82 / 104.79 FPS`** (`dtReal p99=10.23 ms`) | **`124.88%`** (`>= 85%`) |
| **Rural Р152** (avg / 1% low) | `106.53 / 87.62 FPS` | **`125.81 / 103.14 FPS`** (`dtReal p99=10.38 ms`) | **`118.10%`** (`>= 85%`) |
| **720° Camera-Spin (Urban / Forest)** | `166.40` / `159.99 FPS` (`0` hitches) | **`160.75` / `151.00 FPS`** (`max 8.60–8.73 ms`, **`0` hitches**) | **`0` hitches `> 33 ms`** |
| **4 Visual Test Zones (After vs Before `b8025a2`)** | Z1 `185.45` / Z2 `208.23` / Z3 `208.41` / Z4 `187.15 FPS` | Z1 **`183.55`** (`99.0%`) / Z2 **`194.23`** (`93.3%`) / Z3 **`189.25`** (`90.8%`) / Z4 **`186.24`** (`99.5%`) | All `0` spin hitches (`168.7–193.2 FPS`) |
| DXGI VRAM peak (`arch_v1_comparison.json`) | `3,840.1 MiB` | **`4,270.0 MiB`** (`3,939–4,241 MiB` across zones) | **`<= 8,192 MiB`** |
| Static / Physics collision (`beamng.log`) | `166.66 MB` (`4.10M` tris) / `140.78 MB` | **`192.06 MB` (`4.68M` tris) / `160.73 MB`** | Only `+15%` for `2.7×` buildings + fences |
| **`way493492348` `(3910.96, -3875.09)` sag** | `damageSum = 3,927,660` (`rt_1`), `9,130,660` (`rt_5`) | **`damageSum = 0`** across `rt_1` & `way493492348` crossing | **Fixed** |
| **`road_asphalt_2lane` (`way488516208`) errors** | `19` `SceneStaticDecalRoadManager` errors | **`0`** `road_asphalt_2lane` errors (`16` residual on bridge markings `m_line_white*`) | `-19 -> 0` base road errors |

> [!NOTE]
> Follow-up bridge-marking fix applied after `93f4635` in `src/ivanovo2beam/roads/build.py` sets `improvedSpline = False` and `breakAngle = 0.5` on `road.bridge` child markings (`_mark_*`/`_line_*`) to address the remaining `16` bridge-marking packing warnings (verified via offline unit tests; live corridor rebuild/re-test deferred due to session quota limit). Also note: during `93f4635` round-trip (`60.976 km` total, `rt_1..rt_4` reached, `rt_5` stopped 30 m short of target radius), opt-in `ai.driveInLane('on')` caused an `84.47 km/h` right-edge scrape (`2,334,111`) at `(18170.75, -14331.42)` on `oneWay=True` split `way55544193` (subsequently kept opt-in until Phase 6 lane topology).

---

## Live Benchmark Comparison (V2 Regression, P0, P1, Stabilized P2 Corridor vs MapNG)

| Metric | Golden Sector V2 (`golden_sector_v2_regression.json`, `7985014`) | P0 Single `8192@2m` Warm (`p0_single_8192_2m.json`) | P1 Hybrid `4m+1m` Warm (`p1_hybrid_corridor.json`) | **Stabilized P2 Corridor `8192@4m` (`stabilization_after.json`, `7985014`)** | `mapng_golden_sector` (`a5ed648`) |
|---|---|---|---|---|---|
| World extent | `4.095 × 4.095 km` | `16.382 × 16.382 km` | `16.380 × 16.380 km` | **`32.764 × 32.764 km`** | `4.096 × 4.096 km` |
| Cold / Warm load | `35.81 s` wall (`29.28 s` `world_ready_s`) cold | `27.72 s` warm (`37.08 s` cold) | `33.05 s` warm (`52.98 s` cold) | **`64.30 s` wall (`64.18 s` `world_ready_s`) cold** | `37.7 s` warm / `75.6 s` cold |
| Average FPS | **`142.88 FPS`** | `105.50 FPS` | `97.82 FPS` | **`99.72–111.16` (urban) / `106.53` (rural) / `113.19` (round-trip)** | `47.27 FPS` |
| 1% low FPS (`$fps::p99`) | **`105.77 FPS`** | `89.64 FPS` | `78.66 FPS` | **`80.04–88.18` (urban) / `87.62` (rural) / `91.67` (round-trip)** | `35.58 FPS` |
| GPU VRAM peak (`nvidia-smi`) | `4,700.0 MiB` (`4,653.8` avg) | `4,930.0 MiB` | `5,021.0 MiB` (`5,162` cold) | `5,283–5,694 MiB` (`6,128` round-trip peak) | `8,893 MiB` |
| Process RAM (`WorkingSet` / `Private`) | `3,923.9 / 7,099.8 MiB` | `5,562.6 / 9,209.4 MiB` | `4,888.7 / 8,409.5 MiB` | `6,655.9–6,818.8 / 10,485.2–10,995.6 MiB` | — |
| Static / Physics collision | `49.90 MB` / `41.94 MB` | `160.54 MB` / `134.66 MB` | `224.53 MB` / `189.13 MB` | **`166.66 MB` / `140.78 MB`** | — |
| Mod ZIP / `.ter` size | `35.88 MiB` / `48.00 MiB` | — / `192.00 MiB` | — / `48.00 MiB` (+`155.1` DAE) | **`160.26 MiB` / `192.00 MiB`** | — |
| `2560×1440` physical display | **`NOT_TESTED`** | **`NOT_TESTED`** | **`NOT_TESTED`** | **`NOT_TESTED`** | — |

---

## Reproduction & Level Cleanup Commands

```powershell
# 1. Build, validate, and package Golden Sector V2 (4 km regression baseline)
.\.venv\Scripts\python.exe -m ivanovo2beam -c configs/golden_sector.yaml build
.\.venv\Scripts\python.exe -m ivanovo2beam -c configs/golden_sector.yaml validate --beamng "F:\SteamLibrary\steamapps\common\BeamNG.drive"
.\.venv\Scripts\python.exe -m ivanovo2beam -c configs/golden_sector.yaml package

# 2. Build, validate, and package stabilized 33 km Corridor V2 (ivanovo_shuya_v2)
.\.venv\Scripts\python.exe -m ivanovo2beam -c configs/ivanovo_shuya_v2.yaml build
.\.venv\Scripts\python.exe -m ivanovo2beam -c configs/ivanovo_shuya_v2.yaml validate --beamng "F:\SteamLibrary\steamapps\common\BeamNG.drive"

# 3. Clean obsolete/duplicate builds from BeamNG user dir (preserves ivanovo_golden_sector & ivanovo_shuya_v2)
C:\Users\kiril\AppData\Local\Programs\Python\Python313\python.exe scripts/cleanup_beamng_levels.py --dry-run
C:\Users\kiril\AppData\Local\Programs\Python\Python313\python.exe scripts/cleanup_beamng_levels.py --stop-beamng

# 4. Live D3D12 stabilization & continuous round-trip QA (via desktop Host Bridge)
C:\Users\kiril\AppData\Local\Programs\Python\Python313\python.exe scripts/beamng_host_bridge.py install --level ivanovo_shuya_v2
C:\Users\kiril\AppData\Local\Programs\Python\Python313\python.exe scripts/qa_scaling_experiment.py --level ivanovo_shuya_v2 --mode stabilization --roundtrip --out docs/benchmarks/stabilization_after.json
```

---

## Roadmap & Research Links

- **Long-Term 8-Phase Roadmap & Urban Environment Spec:** [`docs/ROADMAP.md`](ROADMAP.md) — covers Phase 2 Russian procedural architecture (`наличники`, `хрущёвки`/`брежневки`, red-brick factories), Phase 3 full Russian PDD/GOST roads, Phase 4 infrastructure + dedicated **Procedural Urban Environment Subsystem**, Phase 5 street/settlement/POI markers, Phase 6 realistic AI traffic, Phase 7 seamless `220 × 145 km` Oblast scaling, and Phase 8 Assetto Corsa export & generalized Russian World Generator.
- **External Asset Reuse & Geo-Pinned Replacement Spec:** [`docs/research/asset_reuse.md`](research/asset_reuse.md) — license-isolated `assets_external/` + `asset_manifest.yaml` design covering local-only `ccd2beam` and `UUBI_Ivanovo` (`UUBI` airport) asset catalogs and multi-sim `ExternalAssetIR`.
- **Remaining Follow-Up Items:** (1) Re-run live `ivanovo_shuya_v2` D3D12 verification to confirm `improvedSpline=False` on bridge markings eliminates the remaining `16` `SceneStaticDecalRoadManager` warnings; (2) Investigate `way55544193` right-edge geometry (`(18170.75, -14331.42)`) for future Phase 6 lane-keeping AI; (3) Re-test on native `2560×1440` hardware to resolve `NOT_TESTED`.
