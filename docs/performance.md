# RusNG Performance & Runtime Budgets

This document tracks **RusNG** (*Russian World Generator*, internal package `ivanovo2beam`) runtime budgets, engine optimizations, and
measured BeamNG.drive D3D12 benchmark results.

## Measurement methodology

Live engine benchmarks are driven reproducibly by
[`scripts/benchmark_level.py`](../scripts/benchmark_level.py) and the scaling &
stabilization QA suite [`scripts/qa_scaling_experiment.py`](../scripts/qa_scaling_experiment.py)
(optionally routed through the localhost allowlisted
[`scripts/beamng_host_bridge.py`](../scripts/beamng_host_bridge.py) when running
from sandboxed terminals on Windows):

1. **Static & log audit** (no game launch): records on-disk `.ter`, mod `.zip`,
   `DecalRoad` node, `.forest4.json` item, `TSStatic`, `WaterBlock`, and `.dae`
   counts, and parses `beamng.log` for stage load times, collision memory, and
   engine errors.
2. **Live D3D12 benchmark (`--run` / `--mode`)**: launches `BeamNG.drive.x64.exe`
   with `-enablemcp` (after wiping `temp/levels/<id>` and
   `temp/art/terrainMaterialCache` for cold-load runs), evaluates static regimes
   (Urban Ivanovo, Urban Shuya, Rural Р152), a **720° fast camera-spin stress
   test** (`extensions.hook` per-frame `dtReal` hitch instrumentation), and an
   unbroken AI `etk800` round-trip drive, sampling:
   - Cold & warm load times (`worldReadyState == 1/2` and `beamng.log` total)
   - Frame pacing (`$fps::instantaneous` average, `$fps::p99` 1% low, CPU/GPU ms, `> 33 ms` / `> 50 ms` frame hitches)
   - GPU & host memory (`nvidia-smi` VRAM, `WorkingSet`, `PrivateMemory`)
   - Static & physics collision budgets from `beamng.log`
   - High-speed passability, vertical velocity (`vel.z`), `damageSum`, `castRayStatic` surface accuracy, and `navgraph` continuity

## Key pipeline optimizations

| Subsystem | Optimization | Impact |
|---|---|---|
| Terrain materials & landcover (`beamng/materials.py`, `terrain/builder.py`) | `DEFAULT_BASE_TEX_SIZE = 512` isotropic FBM base maps + 14 summer terrain PBR layers, softened `4 m` `Field`/`Meadow`/`ForestFloor` transitions, and road-mask anti-bleed rasterization | 4× lower base-map VRAM footprint and zero urban `4 m` grass-through-asphalt bleed |
| Vegetation (`vegetation/forest.py`, `vegetation/groundcover.py`) | Native `.forest4.json` instancing + 32 zero-copy `.link` stock summer species (`vegetation.max_trees`: `45k` Golden Sector / `120k` 33 km corridor) + 8 tuned distance-dissolved `GroundCover` layers | Dense multi-layer summer foliage and 3D grass with `1.01–1.11 s` forest load and `0` camera-spin hitches |
| Roads & DecalRoads (`roads/build.py`, `build.py`) | Tiered LOD, 800 m AABB splitting, `decalBias` stratification (`0.0015..0.005`), `_clip_ground_decal_roads_to_bounds`, bend taming (`min_seg` cleanup), and pruned minor `_edge_` decals | Cut `DecalRoad`s from `69,000` → `40,601` (`-41.2%`), load time `11.88 s` → `3.80 s`, and `DecalRoad` batch warnings `38` → `19` (`0` in Golden Sector) |
| Bridges (`roads/bridges.py`) | C1 Hermite coupled profiles (`DECK_STEP_M = 2.0`), split Collada geometry (`_deck` + `_structure`) with welded vertices, `0.000 m` snapped portals, and twin-bridge inner parapet suppression | Zero portal bump or inner-parapet collision across all twin/single bridges |
| Props & guardrails (`roads/props.py`) | `Colmesh-1` / `"Collision Mesh"` proxies on poles, bus stops, signs, and guardrails (eliminating `Visible Mesh Final` high-poly colliders & `"Bounds"` errors), `useInstanceRenderData` + `meshCulling`, smart residential pole thinning, and full carriageway clearance checks | Halved `road_props`/`TSStatic` (`24,743` → `12,464`), eliminated all `112` prop / `140` guardrail carriageway overlaps and `1,001` `"Bounds"` log errors |
| Buildings (`buildings/export.py`, `buildings/mesh.py`) | Terrain-bounds filtering, `12,000` selective cap on 33 km corridor, `750 m` spatial chunk batching, simplified flat-top `Colmesh-1` prism colliders, `nulldetail6` LOD, and lean `main.materials.json` | Reduced chunks (`797` → `456`), building collision tris (`-36.9%`), and `buildings/main.materials.json` size (`-98.0%`) |
| Water (`water/export.py`) | `terrain_bounds` polygon clipping before tiling + `O(nx·ny)` scanline RLE maximal-rectangle `WaterBlock` coalescing (`8..96 m` cells) | Slashed `WaterBlock` count from `9,764` → `1,859` (`-81.0%`) |

## Measured D3D12 benchmarks

Hardware: **AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 31.6 GB RAM**,
**BeamNG.drive 0.40.6.0 D3D12**, `Overall: Ultra`, `Borderless`, DLSS.

> [!NOTE]
> Physical monitor `DISPLAY1` caps at **`1920×1080 @ 144 Hz`**. True
> **`2560×1440`** output is **`NOT_TESTED`** (`resolution_warning` recorded in
> benchmark JSONs).

### City Realism V2 & Core Defect Overhaul (`75be232` `ivanovo_shuya_v2` & `1cc32c2` `ivanovo_city_slice` / `ivanovo_golden_sector`)

Measured on **Ryzen 5 7500F / RTX 3080 10 GB / 31.6 GB RAM**, **BeamNG.drive 0.40.6.0 D3D12**, `1920×1080` (`GraphicTerrainQuality=Normal`, `GraphicLightingQuality=High`, `GraphicAntialias=4`):

1. **Full 32.8 km Corridor (`ivanovo_shuya_v2`, `75be232`, `320,000` forest items, `81,227` DecalRoads, `3,854` TSStatics, `17,212` OSM fences):**
   - **12-Pose Visual Defect Audit ([`city_realism_v2_shuya_audit.json`](benchmarks/city_realism_v2_shuya_audit.json)):** Warm load `wall_load_to_ready_s = 79.45 s` (`world_ready_s = 74.40 s`), **`167.04 FPS` avg / `98.18 FPS` 1% low** (pose range `113.1–252.4 FPS`, `cpu = 5.61 ms`, `gpu = 5.77 ms`, `lua = 1.53 ms`), NVML VRAM peak `8,761.0 MiB`, `static_collision = 385.43 MB` (`9.32M` tris), `physics_memory = 319.88 MB`, **`0` `NO MATERIAL` / `core_trafficSignals` / `m_line_white` errors**, `level_error_lines = 1` / `decal_road_batch_errors = 1` (1 residual multi-slice bridge marking `way488516208_0_mark_1_2` `m_line_white_discontinue`, down from `16`).
   - **P9 Regional Zones ([`city_realism_v2_shuya_p9.json`](benchmarks/city_realism_v2_shuya_p9.json)):** `p9_r152_highway` **`191.35 FPS` exact / `167.85` 1% low / `0` hitches**, `p9_kokhma_transition` **`215.40 FPS` exact / `200.06` 1% low / `0` hitches**, `p9_shuya_historic` **`191.85 FPS` exact / `182.32` 1% low / `0` hitches** (`NVML 8,813–8,898 MiB`).
   - **2.78 km Urban Corridor Drive ([`city_realism_v2_corridor_drive.json`](benchmarks/city_realism_v2_corridor_drive.json)):** First entry `0–10 s`: **`135.27 FPS` avg / `106.73` 1% low** (`134.76` dt exact, **`0` hitches `> 33 ms`**, max `13.42 ms`, `dxgi = 7,352.1 MiB`); steady state post-`12 s`: **`142.07 FPS` avg / `92.73` 1% low** (`141.10` dt exact, `159.26` p50, `cpu = 5.88 ms`, `gpu = 5.57 ms`, `lua = 6.07 ms`, `92.5%` frames `4–8 ms`, `0` frames `> 50 ms`, `dxgi = 7,442.8 MiB` / `nv = 9,521.0 MiB`). Note: window lost desktop focus near the end of the 433 s run (`1.35%` frames at 30 FPS DWM cap), and on Leg 9 AI veered off the Uvod river bridge (`12/15` reached; Legs 1–8 & 13–15 had `0.0` damage).
   - **Phase-B Regimes ([`city_realism_v2_regimes.json`](benchmarks/city_realism_v2_regimes.json)):** Ran immediately after `corridor_drive` while BeamNG remained unfocused (`1920×1009`), capping output at **30.0 FPS DWM** (`0` frames `> 50 ms`). Underlying frame-cost counters stayed well within budget: `cpu = 8.19–10.21 ms`, `gpu = 5.53 ms`, `lua = 8.26–12.64 ms`, `dxgi_vram_peak = 7,272.9–7,490.1 MiB`, `nv = 9,258–9,420 MiB`. Unfocused FPS is reported honestly and not treated as an uncapped FPS measurement.
2. **Fast 1.0 m Downtown Ivanovo Slice (`ivanovo_city_slice`, `1cc32c2`, [`city_realism_v2_city_slice_audit.json`](benchmarks/city_realism_v2_city_slice_audit.json)):**
   - `90,000` forest items (`60.47 stems/ha` Core Ivanovo), `55.33 MB` static collision, `world_ready_s = 59.34 s`, **`level_error_lines = 0`**, **`decal_road_batch_errors = 0`**, `vram_peak = 4,730 MiB` (unfocused 30.0 FPS cap on `1cc32c2`; focused uncapped run on `062dd11` measured **`160.05 FPS` avg / `110.18` 1% low / `4,606 MiB` VRAM**). All 3 previously failing urban collision points (`ul. 8 Marta` bridge, `ul. Zhideleva`, north `Sheremetevsky Pr`) passed live with **`damage_sum = 0.0`**.
3. **Golden Sector V2 (`ivanovo_golden_sector`, `1cc32c2`, [`city_realism_v2_golden_sector_two_way.json`](benchmarks/city_realism_v2_golden_sector_two_way.json)):**
   - `140,000` forest items, `123.35 MB` static collision, `world_ready_s = 27.94 s`, **`level_error_lines = 0`**, **`decal_road_batch_errors = 0`**, `two_way_drive` (`180.85 m`, `fwd` & `rev`): **`all_reached_target = true`**, **`max_damage_sum = 0.0`** (fixing the `393d494` `4429.85` bridge-approach damage; `4,423–4,699 MiB` VRAM, unfocused 30.0 FPS DWM cap).

### Urban Corridor Ablation (`ed5e801`), Belasco Urban Stock Reference & Phase B2 (`5e4026e` / `393d494`)

Measured on **Ryzen 5 7500F / RTX 3080 10 GB / 31.6 GB RAM**, **BeamNG.drive 0.40.6.0 D3D12**, `1920×1080 Borderless, Overall: Ultra (DLSS)`:

1. **Controlled Perf Ablation along `urban_ivanovo` ([`perf_ablation_urban_ivanovo.json`](benchmarks/perf_ablation_urban_ivanovo.json)):**
   - **Cold cache (`clear_cache=True`):** `A_baseline` (`226.84 s` load, FE `5.10 FPS` / SS `28.71 FPS`, `lua 18.32 ms`) vs `C_no_signals_json_cold` (`192.52 s` load, **`-34.32 s`**, FE `5.52 FPS` / SS `57.95 FPS`, `lua 10.60 ms`).
   - **Same-session warm comparison:** `A_warm` (signals ON: FE `94.40 FPS` / `23.65` 1% low / `16` hitches, SS **`102.88 FPS`** / `75.66` 1% low / `0` hitches / `cpu 10.15 ms` / `gpu 7.83 ms` / `lua 6.93 ms` / DXGI `4,853.1 MiB`) vs `B_warm_recheck` (signals OFF: FE `111.84 FPS` / `83.91` 1% low / `0` hitches, SS **`101.40 FPS`** / `73.25` 1% low / `0` hitches / `lua 6.06 ms`).
   - **Visibility isolation (`D1..D3`):** Hiding `urban_dressing` + `road_props` + signals OFF (`D3`) lifted SS to `100.26 FPS` (`79.77` 1% low) vs `B_signals_lua_disabled` (`88.12 FPS` / `67.72` 1% low).
   - **Conclusion:** Steady-state signal overhead is **`+0.87 ms` Lua** (`102.88` vs `101.40 FPS`); the impact is cold `runSignals()` navgraph setup (`+34.32 s`) and first-entry transition hitches (`16` vs `0`). Build `5e4026e` staggers `202` controllers across `14` non-flashing sequences.
2. **True Urban Stock Reference (`west_coast_usa` Belasco City, [`stock_reference_urban_v2.json`](benchmarks/stock_reference_urban_v2.json)):**
   - `wall_load_to_ready_s = 52.97 s`; static urban shots `170.58 FPS` (`99.52` 1% low); urban drive (`13.9 m/s`) FE **`113.53 FPS`** (`83.14` 1% low, `0` hitches, `4,083.9 MiB` DXGI / `6,604.0 MiB` NV) & SS **`98.37 FPS`** (`82.44` 1% low, `0` hitches, `4,058.5 MiB` DXGI / `6,701.0 MiB` NV, `7,139.5 MiB` WS / `11,808.4 MiB` Private).
3. **Phase B2 (`5e4026e` `ivanovo_shuya_v2` & `393d494` `ivanovo_golden_sector`) Telemetry & Honest Deltas ([`urban_corridor_drive.json`](benchmarks/urban_corridor_drive.json), [`urban_corridor_phase_b_regimes.json`](benchmarks/urban_corridor_phase_b_regimes.json), [`golden_sector_two_way_phase_b.json`](benchmarks/golden_sector_two_way_phase_b.json), [`shuya_v2_two_way_phase_b.json`](benchmarks/shuya_v2_two_way_phase_b.json)):**
   - `two_way_drive` (`393d494`, `decalroad_nodes`, `178.02 m`): `all_reached_target = true` on both levels (`shuya_v2` `fwd` `103.14 FPS` / `damage=0.36`, `rev` `84.75 FPS` / `damage=0.0`; `golden_sector` `fwd` `100.69 FPS` / `damage=4429.85`, `rev` `103.33 FPS` / `damage=0.0`, `wall_load_to_ready_s = 29.11 s`).
   - `urban_corridor_drive` (`5e4026e`, `wall_load_to_ready_s = 81.92 s`): **`2.774 km`** driven across 15 legs with **`damage_sum = 0.0`** (`14/15` `reached_target = true`; leg `ul_8_marta_corner_to_ul_8_marta_turn` stopped ~1 m outside `radius_m=32.0`), FE **`102.93 FPS`** (`83.72` 1% low, `0` hitches, `5,351.0 MiB` DXGI / `9,216.0 MiB` NV), SS **`105.54 FPS`** (`74.98` 1% low, `0` hitches, `5,552.5 MiB` DXGI / `9,342.0 MiB` NV, `10,877.6 MiB` WS / `16,921.9 MiB` Private). Probing alternate Ivanovo routes uncovered 3 separate geometric collision points (`bridge_way464659359.dae` parapet on `ul. 8 Marta`, `ul. Zhideleva` eastbound `dmg=62.4M`, north Sheremetevsky Pr `dmg=394.9M`).
   - `urban_corridor_phase_b_regimes` (`5e4026e`, clean GPU): **`0` hitches** across all 4 regimes; `urban_ivanovo` FE `68.31 sampled / 71.84 dt` (`60.82` 1% low) & SS `74.63 sampled / 76.28 dt` (`55.36` 1% low, `dxgi=5,664.5`, `nv=8,011.0 MiB`); `urban_ivanovo_warm` FE `94.72 sampled / 96.73 dt` (`78.80` 1% low) & SS `89.85 sampled / 92.80 dt` (`68.15` 1% low, `nv=8,012.0 MiB`); `urban_shuya` FE `116.04 sampled / 117.48 dt` & SS `111.95 sampled / 118.40 dt` (`89.68` 1% low, `nv=8,176.0 MiB`); `rural_p152` FE `99.80 sampled / 106.75 dt` & SS `99.06 sampled / 107.30 dt` (`84.66` 1% low, `dxgi=5,869.2`, **`nv=8,275.0 MiB`** > `8,192 MiB` NVML threshold).
   - `urban_corridor_signals` (`5e4026e`): `2phase` (`8` trans), `3phase` (`7` trans), `4plus_phase` (`8` trans) verified live; AI obedience (`sig_1807255745_way392394937`, `damage_sum=0.0`): `proceeded_on_green = true` (`72.37 km/h`), `obeyed_red_stop = false` (`71.39 km/h` through red).

### 33 km Corridor (`ivanovo_shuya_v2`) Road System V1 & Coherent City (`9d9a681`) vs Arch V1 (`93f4635`)

Evaluated via [`scripts/qa_road_system.py`](../scripts/qa_road_system.py) (`--all --signal-cycle --night-test --two-way-drive --lod-check`) across 6 P9 zones, 3 stabilization regimes, night lighting, live signal cycling, and two-way driveability ([`ivanovo_shuya_v2_road_system_live_final_comparison.json`](benchmarks/ivanovo_shuya_v2_road_system_live_final_comparison.json)):

| Metric | Arch V1 (`93f4635`) | Road System V1 (`9d9a681`) | Comparison / Gate |
|---|---|---|---|
| `DecalRoad` / `TSStatic` | `40,607` / `12,593` | **`79,674`** / **`4,350`** (`634` signage + `696` pole + `758` urban chunks) | GOST markings + batched city props |
| Engine errors (`beamng.log` / `DecalRoad` / bridge) | `16` / `16` / `16` | **`0`** / **`0`** / **`0`** | **PASS (`== 0`)** |
| **Urban Ivanovo** (stabilization avg / 1% low) | `135.98 / 99.73 FPS` | **`100.20 / 74.65 FPS`** (`cpu 10.15 ms`, `perf_lua 10.98 ms`) | **`73.69%`** — **FAIL (`>= 85%`)** |
| **Urban Shuya** (stabilization avg / 1% low) | `138.82 / 104.79 FPS` | **`126.90 / 97.32 FPS`** (`perf_lua 9.41 ms`) | **`91.41%`** — **PASS (`>= 85%`)** |
| **Rural Р152** (stabilization avg / 1% low) | `125.81 / 103.14 FPS` | **`107.84 / 87.27 FPS`** (`perf_lua 6.75 ms`) | **`85.72%`** — **PASS (`>= 85%`)** |
| **6 P9 Zones (`p9_*`)** (exact / 1% low) | — | **`116.44–196.96 FPS`** (`109.57–189.05` 1% low), **`0` post-warmup hitches** | **PASS (`0` hitches)** |
| **720° Spin & Night Lighting (`--night-test`)** | `160.8` / `151.0 FPS` (`0` hitches), no lights | Spin `150.49` / `147.82 FPS` (`0` hitches); Night (`2,654` `SpotLight`s): **`209.84 / 175.92 FPS`** (`0` hitches) | **Verified live** |
| **VRAM (`nvidia-smi` / DXGI) & Collision** | — / `4,270.0 MiB` (`192.06 MB`) | **`7,981.0 MiB`** / **`5,260.4 MiB`** (`308.59 MB` collision, `256.57 MB` physics) | **PASS (`<= 8,192 MiB`)**; DXGI < stock `west_coast_usa` (`5,787 MiB`) |
| **Stock Reference (`east_coast_usa` / `west_coast_usa`)** | — | Stock: **`113.53 FPS`** (`5,192 MiB`) / **`136.86 FPS`** (`5,787 MiB`) | Matched `1080p Ultra` ref |

> [!NOTE]
> The single unpassed comparison gate is `urban_ivanovo_fps_retention` (**`73.69%`** vs `>= 85%` target). Although sustained performance remains **`100.20 FPS`** (`74.65` 1% low, `p9_ivanovo_junction` static `116.44 FPS` = `85.6%`), adding `846` `dynamic: True` signal `TSStatic`s updating through only `3` shared Lua sequences lifts `perf_lua_ms_avg` to `10.98 ms` in dense downtown Ivanovo. Next optimization pass staggers controller updates across `12` sequences with distance gating.

### 33 km Corridor (`ivanovo_shuya_v2`) Russian Architecture V1 (`93f4635`) vs Stabilization (`b8025a2`)

| Metric | Stabilization Checkpoint (`b8025a2`, `12k` boxes) | Russian Architecture V1 (`93f4635`, `32k` + PBR + fences) | Change |
|---|---|---|---|
| Building coverage / `.dae` tris | `12,000` (`28.85%`) / `277,998` tris | **`31,985` (`76.94%`) / `7.86M` vis (`759k` col)** | `+166.5%` buildings (`max 19` batches/chunk) |
| Load time (`world_ready_s`, cold) | `64.18 s` | `95.03 s` | `0` bindless errors |
| **Urban Ivanovo** (`arch_v1_comparison.json`) | `99.72 / 80.04 FPS` | **`135.98 / 99.73 FPS`** (`dtReal p99=10.14 ms`) | **`136.36%`** (`0` hitches) |
| **Urban Shuya** (`arch_v1_comparison.json`) | `111.16 / 88.18 FPS` | **`138.82 / 104.79 FPS`** (`dtReal p99=10.23 ms`) | **`124.88%`** (`0` hitches) |
| **Rural Р152** (`arch_v1_comparison.json`) | `106.53 / 87.62 FPS` | **`125.81 / 103.14 FPS`** (`dtReal p99=10.38 ms`) | **`118.10%`** (`0` hitches) |
| **4 Visual Zones** (`zones_after` vs `zones_before`) | `185.45` / `208.23` / `208.41` / `187.15 FPS` | **`183.55`** / **`194.23`** / **`189.25`** / **`186.24 FPS`** | `90.8–99.5%`, `0` spin hitches |
| DXGI VRAM peak (`arch_v1_comparison.json`) | `3,840.1 MiB` | **`4,270.0 MiB`** (`3,939–4,241 MiB` across zones) | Well within `<= 8,192 MiB` |
| Static / Physics collision (`beamng.log`) | `166.66 MB` / `140.78 MB` | **`192.06 MB`** (`4.68M` tris) / **`160.73 MB`** | Only `+15%` for `2.7×` buildings |

### 33 km Corridor (`ivanovo_shuya_v2`) Stabilization: Before (`9f0fc11`) vs Final After (`7985014`)

| Metric | Before (`stabilization_before.json`, Cold) | Final After (`stabilization_after.json`, Cold) | Change |
|---|---|---|---|
| Load time (`wall` / `world_ready_s`) | `91.38 s` / `91.33 s` | **`64.30 s` / `64.18 s`** | **`-29.6%`** |
| **Urban Ivanovo** (avg / 1% low / min) | `45.65 / 36.61 / 15.47 FPS` (`cpu 25.22 ms`) | **`99.72 / 80.04 / 59.71 FPS`** (`cpu 10.23 ms`) | **`+118.4%`** avg |
| **Urban Shuya** (avg / 1% low / min) | `47.73 / 38.82 / 5.50 FPS` (`cpu 38.75 ms`) | **`111.16 / 88.18 / 33.46 FPS`** (`cpu 9.85 ms`) | **`+132.9%`** avg |
| **Rural Р152** (avg / 1% low / min) | `50.99 / 39.13 / 34.22 FPS` (`cpu 20.97 ms`) | **`106.53 / 87.62 / 68.70 FPS`** (`cpu 9.47 ms`) | **`+108.9%`** avg |
| **720° Camera-Spin (Urban Ivanovo)** | `69.59 FPS` avg / `47.16` 1% low (`21.35 ms` max) | **`166.40 FPS`** avg / **`115.65`** 1% low (`8.73 ms` max, `0` hitches `> 33 ms`) | **`+139.1%`** |
| **720° Camera-Spin (Forest Corridor)** | `63.51 FPS` avg / `41.53` 1% low (`24.27 ms` max) | **`159.99 FPS`** avg / **`119.14`** 1% low (`8.52 ms` max, `0` hitches `> 33 ms`) | **`+151.9%`** |
| Peak VRAM (`nvidia-smi`, regimes) | `6,293.0 MiB` (`rural_p152`) | **`5,694.0 MiB`** (`6,128.0 MiB` round-trip peak) | **`-9.5%`** |
| Process RAM (`WorkingSet` / `Private`) | `7,924.0` / `12,497.7 MiB` | **`6,661.1–6,818.8`** / **`10,485.2–10,995.6 MiB`** | **`-14%` to `-16%`** |
| Static / Physics collision | `735.64 MB` (`18.01M` tris) / `618.46 MB` | **`166.66 MB`** (`4.10M` tris) / **`140.78 MB`** | **`-77.3%`** / **`-77.2%`** |
| Unbroken 5-leg round-trip (`rt_1..rt_5`) | Blocked on Leg 2 Kokhma guardrail | **`59.646 km`** (`5/5` `reached_target=true`, **`113.19 FPS`** avg / `91.67` 1% low) | **Complete** |
| `beamng.log` (`Bounds` / `DecalRoad` errors) | `0` / `38` | **`0`** / **`19`** | **`-50.0%`** |

### Golden Sector V2 (`ivanovo_golden_sector`) vs P0, P1, P2 Corridor V2 & Baselines

| Metric | Golden Sector V2 (`golden_sector_v2_regression.json`, `7985014`) | P0 Single `8192@2m` (`p0_single_8192_2m.json`) | P1 Hybrid `4m+1m` (`p1_hybrid_corridor.json`) | **Stabilized P2 Corridor `8192@4m` (`stabilization_after.json`, `7985014`)** | P2 Dual-Block (`ivanovo_dual_terrain_exp`) | `mapng_golden_sector` baseline |
|---|---|---|---|---|---|---|
| Cache state | **Cold** | Warm (`37.08 s` cold) | Warm (`52.98 s` cold) | **Cold** | Cold | Warm / Cold |
| Load time (`world_ready_s`) | `29.28 s` (`35.81 s` wall) | `27.72 s` (`37.08 s` cold) | `33.05 s` (`52.98 s` cold) | **`64.18 s`** (`64.30 s` wall) | `147.21 s` | `37.7 s` / `75.6 s` |
| Average FPS (`$fps::instantaneous`) | **`142.88 FPS`** | `105.50 FPS` | `97.82 FPS` | **`99.72–111.16` (urban) / `106.53` (rural) / `113.19` (round-trip)** | `175.96 FPS` | `47.27 FPS` |
| 1% low FPS (`$fps::p99`) | **`105.77 FPS`** | `89.64 FPS` | `78.66 FPS` | **`80.04–88.18` (urban) / `87.62` (rural) / `91.67` (round-trip)** | `140.82 FPS` | `35.58 FPS` |
| GPU VRAM peak (`nvidia-smi`) | **`4,700.0 MiB`** (`4,653.8` avg) | `4,930.0 MiB` (`4,923.0` avg) | `5,021.0 MiB` (`5,162` cold) | `5,283–5,694 MiB` (`6,128` round-trip peak) | `4,861.0 MiB` | `8,893 MiB` |
| Process RAM (`WorkingSet` / `Private`) | `3,923.9` / `7,099.8 MiB` | `5,562.6` / `9,209.4 MiB` | `4,888.7` / `8,409.5 MiB` | `6,655.9–6,818.8` / `10,485.2–10,995.6 MiB` | `94.1` / `72.3 MiB` (subset) | — |
| Static / Physics collision | `49.90 MB` / `41.94 MB` | `160.54 MB` / `134.66 MB` | `224.53 MB` / `189.13 MB` | **`166.66 MB` / `140.78 MB`** | `53.36 MB` / `44.42 MB` | — |
| Live P152 `etk800` passability | `1.986 km` (`95.5 km/h` max), `damageSum = 0`, `0` level errors | `6.37 km` (`98.04 km/h` max), `damageSum = 0` | `4.56 km`, `damage = 6,416` (Leg 1) / `0` (Leg 2) | `59.646 km` continuous 5/5 round-trip (`rt_2/3/4` `0` new damage; minor `way493492348` `10.8%` sag scrape on `rt_1/5`) | Stops at `x=8350` seam (`navgraph` `z=0` / missing raycast) | — |
| `2560×1440` physical display | **`NOT_TESTED`** | **`NOT_TESTED`** | **`NOT_TESTED`** | **`NOT_TESTED`** | **`NOT_TESTED`** | — |

### Key Takeaways

- **Stabilization impact (`ivanovo_shuya_v2`):** Replacing `Visible Mesh Final` prop/building collision with `Colmesh-1` / `"Collision Mesh"`, thinning minor residential poles, pruning redundant `_edge_` decals, and coalescing `WaterBlock`s cut static & physics collision by **`77.3%`**, doubled urban/rural FPS (**`45.7–51.0 → 99.7–111.2 FPS`**), boosted 720° camera-spin FPS to **`160.0–166.4 FPS`** with **`0` hitches `> 33 ms`**, and cleared the full **`59.646 km`** Ivanovo–Kokhma–Kitovo–Shuya–Ivanovo round-trip.
- **P0 Single `8192 × 8192` vs P1 Hybrid (`16.38 × 16.38 km`):** P0 beat P1 in avg FPS (`+7.9%`), 1% low FPS (`+14.0%`), load time, VRAM, collision memory (`-40%` tris), drive safety, native `GroundCover`, and smooth 5-channel `TerrainMaterial` blending ([`p3_scaling_study.md`](p3_scaling_study.md)).

## Level size budgets (on-disk specs)

| Config | Terrain grid | Ground spacing | World extent | `.ter` file size | Mod `.zip` |
|---|---|---|---|---|---|
| `configs/golden_sector.yaml` (`ivanovo_golden_sector`) | `4096 × 4096` | `1.0 m` | `4.095 × 4.095 km` | `48.00 MiB` (`50,331,771 B`) | `35.88 MiB` |
| `configs/experiment_dual_terrain.yaml` (`ivanovo_dual_terrain_exp`) | `2 × 2048 × 2048` | `1.0 m` | `4.094 × 2.047 km` | `2 × 12.0 MiB` | — |
| `configs/experiment_single_8192_2m.yaml` (`ivanovo_single_8192_2m`) | `8192 × 8192` | `2.0 m` | `16.382 × 16.382 km` | `192.00 MiB` (`201,326,715 B`) | — |
| `configs/experiment_hybrid_corridor.yaml` (`ivanovo_hybrid_corridor`) | `4096 × 4096` + `134` DAEs | `4.0 m` (`1.0 m` RTIN) | `16.380 × 16.380 km` | `48.00 MiB` (+`155.10 MiB` DAE) | — |
| `configs/ivanovo_shuya.yaml` (`ivanovo_shuya`) | `4096 × 4096` | `8.0 m` | `32.760 × 32.760 km` | `48.00 MiB` | — |
| `configs/ivanovo_shuya_v2.yaml` (`ivanovo_shuya_v2`) | `8192 × 8192` | `4.0 m` | `32.764 × 32.764 km` | `192.00 MiB` (`201,326,715 B`) | `160.26 MiB` |
