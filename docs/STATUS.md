# RusNG Project Status — Regional Profile #1: Ivanovo Oblast (`ivanovo_shuya_v2` & `ivanovo_golden_sector`)

**Project:** **RusNG — Russian World Generator** (`ivanovo2beam` compatibility package; rollback checkpoint `pre-rusng-458e4e7`)  
**Date:** 2026-12-13  
**Baseline:** `ivanovo_golden_sector` (`configs/golden_sector.yaml` — Kokhma SE / Р152 `24К-260` Uvod River Crossing, `4096×4096 @ 1.0 m`)  
**Corridor V2:** `ivanovo_shuya_v2` (`configs/ivanovo_shuya_v2.yaml` — Ivanovo–Kokhma–Shuya Р152, `8192×8192 @ 4.0 m = 32.764 × 32.764 km`)  
**Scaling Experiments:** `ivanovo_dual_terrain_exp` (P2 Dual-Block), `ivanovo_single_8192_2m` (P0), `ivanovo_hybrid_corridor` (P1)  
**Status:** **Urban Corridor Fabric, Hardscape Masking & Conflict-Free N-Phase Signals Live-Verified (`5e4026e` `ivanovo_shuya_v2` & `393d494` `ivanovo_golden_sector`, `1920×1080 Ultra DLSS`)** (`2560×1440`: **`NOT_TESTED`** due to `1920×1080` physical monitor cap)

---

## Verification & Quality Gates

| Check | Result | Notes |
|---|---|---|
| Offline test suite (`pytest -m "not network"`) | **All passed (exit 0)** | Both offline suites verified on `5e4026e`: `.venv` (`test_assets`, `test_config`, `test_build_offline`, `test_qa_road_system`, `test_qa_urban_corridor`) + System Python (`tests/ -m "not network" --ignore=tests/test_assets.py`) |
| **Urban Corridor Fabric & N-Phase Signals (`5e4026e` `ivanovo_shuya_v2` & `393d494` `ivanovo_golden_sector`)** | **Verified (`0/0/0` signal conflicts, `2.774 km` `damage=0.0`, 2ph/3ph/4+ph cycling)** | `signals.json` audit: `184` ctrls / `14` seqs (`{2:3, 3:4, 4:4, 5:2, 6:1}`) / `846` insts / `111` `unsupportedSchemes` / **`0` vehicle, clearance, or pedestrian conflicts** (`3,170` intervals); `s_busstop_it=0` (duplicate shelter removed); AZS kiosk/canopy UVs clean; `2.774 km` `urban_corridor_drive` (`damage_sum=0.0`, `14/15` reached, SS `105.54 FPS` / `0` hitches); `2phase` (`8`), `3phase` (`7`), `4plus_phase` (`8`) live transitions; clean-GPU `phase_b_regimes`: **`0` hitches**, SS `76.28` (`urban_ivanovo`), `92.80` (`warm`), `118.40` (`shuya`), `107.30` (`rural_p152`). Open deltas: `ai_obedience` `obeyed_red_stop=false` (`71.39 km/h` red run vs `72.37 km/h` green), `rural_p152` `nv=8,275 MiB` (`>8,192`), 3 alternate-route collision points (`8 Marta` bridge, `Zhideleva`, `Sheremetevsky N`), `393d494` `golden_sector` `fwd` `dmg=4429.85` ([`rusng_ivanovo_inventory.md`](audit/rusng_ivanovo_inventory.md)) |
| **Controlled Perf Ablation (`ed5e801`, `perf_ablation_urban_ivanovo.json`)** | **Completed (`signals_json_restored=true`)** | Same-session warm `A_warm` (`102.88 FPS` SS, `lua 6.93 ms`) vs `B_warm_recheck` (`101.40 FPS` SS, `lua 6.06 ms`) proves steady-state signals cost `+0.87 ms` Lua; cold `A_baseline` (`226.84 s`) vs `C_no_signals_json_cold` (`192.52 s`) isolates `+34.32 s` cold `runSignals()` navgraph setup |
| **Belasco Urban Stock Reference (`west_coast_usa`, `stock_reference_urban_v2.json`)** | **Captured (`52.97 s` load)** | Real Belasco City quarter (`1920×1080 Ultra DLSS`): static `170.58 FPS` (`99.52` 1% low); urban drive FE `113.53 FPS` (`83.14` 1% low, `0` hitches, `4,083.9 MiB` DXGI) & SS `98.37 FPS` (`82.44` 1% low, `0` hitches, `4,058.5 MiB` DXGI / `6,701 MiB` NV) |
| **Golden Sector V2 Arch V1 (`ivanovo_golden_sector`, `93f4635`)** | **Verified (`9/9` validate, `0` errors)** | **`136.55 FPS`** avg (`95.57%` of `b8025a2` `142.88`) / **`118.96 FPS`** 1% low (up from `105.77`), `158.89 FPS` Zone 1 (`0` spin hitches), `2,237.6 MiB` DXGI VRAM, `50.84 MB` static collision, `1.992 km` @ `95.56 km/h` **`damageSum = 0`** |
| **Road System V1 + Coherent City (`ivanovo_golden_sector`, `17c5ace`)** | **Verified (`10/10` validate, ALL gates PASS)** | `36.57 s` `world_ready_s`, **`0`** level/DecalRoad/Bounds errors, `123.54 FPS` (`p9_golden_sector`), `145.37 FPS` night (`damage_sum=0`), `two_way_drive` (`fwd` + `rev`) **`damage_sum=0`** ([`golden_sector_visual_v2_live_comparison.json`](benchmarks/golden_sector_visual_v2_live_comparison.json)) |
| **Road System V1 + Coherent City (`ivanovo_shuya_v2`, `9d9a681`)** | **Verified (`10/10` validate, `7/8` gates PASS)** | **`79,674`** `DecalRoad`s, **`31,986`** buildings, **`846`** cycling traffic lights (`4` transitions, RED→GREEN→RED visually confirmed), **`2,654`** night `SpotLight`s (`209.84 FPS` night), **`0`** level / `SceneStaticDecalRoadManager` / bridge errors (`16 -> 0`), **`0`** post-warmup hitches across all 6 P9 zones (`116.44–196.96 FPS`), Shuya **`91.41%`** (`126.90 FPS`) PASS, Р152 **`85.72%`** (`107.84 FPS`) PASS, DXGI VRAM **`5,260.4 MiB`** (`nvidia-smi` `7,981 MiB` <= `8192`), Ivanovo **`73.69%`** (`100.20 FPS` — documented delta below `85%`), `two_way_drive` **`damage_sum=0`** ([`ivanovo_shuya_v2_road_system_live_final_comparison.json`](benchmarks/ivanovo_shuya_v2_road_system_live_final_comparison.json), [`rusng_ivanovo_inventory.md`](audit/rusng_ivanovo_inventory.md)) |
| **Stock Reference Baseline (`east_coast_usa` & `west_coast_usa`)** | **Captured (`stock_reference.json`)** | Matched `1.5 m / FOV 62 / tod 0.24`: `east_coast_usa` **`113.53 FPS`** (`5,192 MiB` VRAM), `west_coast_usa` **`136.86 FPS`** (`5,787 MiB` VRAM) ([`stock_reference.json`](benchmarks/stock_reference.json)) |
| **Russian Architecture V1 33 km Corridor (`ivanovo_shuya_v2`, `93f4635`)** | **Superseded Baseline (`76.94%` coverage)** | Retained as read-only Arch V1 baseline ([`arch_v1_after.json`](benchmarks/arch_v1_after.json), `125.81–138.82 FPS`, `16` bridge-marking errors fixed in `3fb0cd2`) |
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
> Follow-up Road System V1 & Coherent City closeout (`17c5ace`..`9d9a681`) eliminated all remaining bridge-marking `SceneStaticDecalRoadManager` warnings (**`16 -> 0`**), pinned mid-way T-junctions to remove the `(8033.0, -8332.9)` cliff (`damage_sum = 0`), restored live dynamic RED→GREEN→RED traffic signal cycling (`846` instances / `3` shared sequences / `4` observed transitions), added warm night `SpotLight` illumination (`2,654` fixtures), and cut sidewalk grass poke-through. Honest remaining deltas: (1) `urban_ivanovo_fps_retention` measured **`73.69%`** (`100.20 / 135.98 FPS`, `perf_lua = 10.98 ms`) vs the `85%` target (static `p9_ivanovo_junction = 116.44 FPS`); next phase splits the 3 signal sequences into 12 staggered sequences + distance visibility; (2) BeamNG 0.40 AI signal obedience remains `controller_cycling_observed_ai_obedience_unverified_without_traffic_drive` until Phase 6 AI Traffic; (3) `2560×1440` remains `NOT_TESTED`.

---

## Road System V1 (`9d9a681`) vs Russian Architecture V1 (`93f4635`)

Measured on the same **Ryzen 5 7500F / RTX 3080 10 GB / 31.6 GB RAM** D3D12 `1920×1080 Ultra (DLSS)` profile ([`ivanovo_shuya_v2_road_system_live_final_comparison.json`](benchmarks/ivanovo_shuya_v2_road_system_live_final_comparison.json)):

| Metric | Arch V1 Baseline (`arch_v1_after.json`, `93f4635`) | Road System V1 Final (`ivanovo_shuya_v2_road_system_live_final.json`, `9d9a681`) | Gate / Verdict |
|---|---|---|---|
| `DecalRoad` count / errors | `40,607` / **`16` errors** | `79,674` (`+96%` GOST markings) / **`0` level & batch errors** | **PASS (`== 0`)** |
| Bridge marking `SceneStaticDecalRoadManager` | `16` errors | **`0`** errors | **PASS (`== 0`)** |
| `TSStatic` / Chunked props & urban | `12,593` total | `4,350` total (`634` signage, `696` pole, `758` urban chunks) | Compact spatial chunking |
| **Urban Ivanovo** (avg / 1% low) | `135.98 / 99.73 FPS` | **`100.20 / 74.65 FPS`** (`p9_ivanovo_junction` static: **`116.44 FPS`**) | **`73.69%`** — **FAIL (`>= 85%`)** |
| **Urban Shuya** (avg / 1% low) | `138.82 / 104.79 FPS` | **`126.90 / 97.32 FPS`** | **`91.41%`** — **PASS (`>= 85%`)** |
| **Rural Р152** (avg / 1% low) | `125.81 / 103.14 FPS` | **`107.84 / 87.27 FPS`** | **`85.72%`** — **PASS (`>= 85%`)** |
| **6 P9 Zones (`p9_*`)** (exact FPS) | — | **`116.44–196.96 FPS`** across all 6 zones, **`0` post-warmup hitches** | **PASS (`0` hitches)** |
| **Night Lighting (`--night-test`)** | None (`0` lights) | `2,654` `SpotLight`s: **`209.84 FPS`** avg / `175.92` 1% low (`damage_sum=0`) | **Verified live** |
| **Traffic Signals (`--signal-cycle`)** | Static red/multi-lit | `14` ctrls / `3` seqs / `846` props: **`4` transitions** (RED→GREEN→RED visual) | **Controller cycle verified** |
| **VRAM Peak (`nvidia-smi` / DXGI)** | — / `4,270.0 MiB` | **`7,981.0 MiB`** / **`5,260.4 MiB`** (below `west_coast_usa` `5,787 MiB`) | **PASS (`<= 8,192 MiB`)** |
| **Two-Way Drive (`p9_golden_sector`)** | `way55544193` AI edge scrape | `fwd` & `rev` **`damage_sum = 0`** (`min_vz = -0.449`, `max_vz = 0.566`) | **PASS (`damage = 0`)** |

See the curated gallery in [`docs/benchmarks/gallery/road_system_v1/`](benchmarks/gallery/road_system_v1/) and the complete 13-subsystem inventory in [`docs/audit/rusng_ivanovo_inventory.md`](audit/rusng_ivanovo_inventory.md).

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
- **Next Engineering Follow-Ups:** (1) Split `roads/junctions.py` traffic signal sequences into a staggered 12-sequence pool with distance culling so `urban_ivanovo_fps_retention` clears `>= 85%`; (2) Investigate `way55544193` right-edge geometry (`(18170.75, -14331.42)`) and signal compliance inside Phase 6 AI Traffic (`useCurrentLane` alternative); (3) Re-test on native `2560×1440` hardware to resolve `NOT_TESTED`.
