# RusNG Project Status — Polish Wave 1 + 2K Ultra True-SDR Trailer Verified (`ac3072d`)

**Project:** **RusNG — Russian World Generator** (`ivanovo2beam` compatibility package; rollback checkpoint `pre-rusng-458e4e7`)  
**Date:** 2026-12-22  
**Visual Iteration Lab:** `ivanovo_visual_lab` (`configs/ivanovo_visual_lab.yaml` — Downtown Ivanovo `2048×2048 @ 1.5 m = 3.07 km`)  
**Fast City Slice:** `ivanovo_city_slice` (`configs/ivanovo_city_slice.yaml` — Downtown Ivanovo `4096×4096 @ 1.0 m = 4.10 km`)  
**Corridor V2:** `ivanovo_shuya_v2` (`configs/ivanovo_shuya_v2.yaml` — Ivanovo–Kokhma–Shuya Р152, `8192×8192 @ 4.0 m = 32.76 km`)  
**Baseline:** `ivanovo_golden_sector` (`configs/golden_sector.yaml` — Kokhma SE / Р152 `24К-260` Uvod River Crossing, `4096×4096 @ 1.0 m`)  
**Status:** **Polish Wave 1 (`c51a102`, `bccc327`, `8b24da0`, `ac3072d`) + 2K Ultra True-SDR BeamNG Trailer (`RusNG_2K_Ultra_Trailer.mp4`) Live-Verified Across All 3 Maps** — **0** real level errors across `ivanovo_visual_lab`, `ivanovo_city_slice`, AND `ivanovo_shuya_v2` (`0` `DecalRoad >2048m`, `0` D3D12 VRAM OOM, `0` texture/LOD/Lua errors), **24/24** BC5 normal maps fixed game-wide, church zakomary winding fixed, `RoadsideTurf` eliminating rural Р152 grass bleed with `GRASS` groundModel, and **19,668** pooled streetlights (`4,077` in Shuya) lighting outer towns at midnight!

---

## Polish Wave 1 + 2K Ultra True-SDR Trailer (`ac3072d`, BeamNG `0.41.0.0.332972`)

- **Root Causes Fixed & Pushed (`c51a102`, `bccc327`, `9f2ab14`, `8b24da0`, `ac3072d`):**
  1. **Game-Wide BC5 Normal-Map Corruption (`beamng/textures.py`, `assets/texture_cook.py`):** `encode_bc5_dds_bytes` passed 4-ch RGBA (`stride = pw * 4`) into `ispc_texcomp.compress_blocks_bc5` (expects packed 2-ch RG `stride = pw * 2`), turning all `24/24` procedural `*_nm.normal.dds` maps into alternating `[R, 255]` vertical pinstripes. Fixed via `_to_rg_surface()`, bumped cache schema `1 → 2`, and set `DDSD_LINEARSIZE` for `DXGI_FORMAT_BC5_UNORM` (83). Eliminated vertical pinstriping across Preobrazhensky Cathedral, brick/panel buildings, roofs, and onion domes; `city_slice` VRAM dropped `7.50 GB → 6.22 GB`.
  2. **Orthodox Church Zakomary Winding (`buildings/mesh.py`):** Fixed 96–432 inverted-winding triangles per LOD0 church in `_emit_zakomara_row` (`0` inverted triangles across all 4 typologies × 3 LODs) — arches now render solid bright white outward-facing gables instead of inside-out dark cavities.
  3. **Player-Centered Dynamic Streetlight `SpotLight` Pool (`roads/props.py`, `beamng/night_lighting.py`, `build.py`):** Replaced the hard `1,600` static `SpotLight` starvation cap with `64` reusable shadowless pool `SpotLight`s (`rusng_lamp_pool_*`) + a `256 m` Lua spatial hash grid over all lit poles (including urban residential `pole_wood_lit`, crosswalks, and intersections) in `night_lighting.json`, plus fixed BeamNG 0.41 `SpotLight` `range` vs `PointLight` `radius`. `ivanovo_shuya_v2` indexes **`19,668`** streetlights (**`4,077`** in Shuya).
  4. **Zero `DecalRoad >2048m` Overflows (`roads/build.py`, `roads/markings.py`):** Root-caused both `shuya_v2` overflows on bridge `way488516208` (`overObjects=True` nodes landing `0.0001 m` on 2.0 m deck seams) + 171 ground splines with `improvedSpline=True` and segment ratios `> 5.0×`. Added seam-nudging, bridge slice cut offsets, explicit `improvedSpline=False` guards, and a final `sanitize_decal_road_object` gate.
  5. **Rural Р152 Grass Bleed Without `RoadVerge` Bloat (`beamng/materials.py`, `beamng/seasons.py`, `terrain/builder.py`, `vegetation/groundcover.py`):** Added `RoadsideTurf` (visual seamless grass, physical `groundmodel="GRASS"` — never physical asphalt! — seasonal winter `SNOW`, excluded from `GroundCover`) for `hybrid_ribbon`-suppressed carriageway boundary quads and a tight coarse-grid (`>= 2.0 m`) shoulder rim.
  6. **Build Speedup (`assets/manifest.py`):** Added a 128 m spatial-grid cache to `_nearest_road_info`, cutting `external_assets` on `ivanovo_shuya_v2` from `2,451 s` → `223 s` (`-39 min` total build time).
- **Live BeamNG `0.41.0.0.332972` 2K (`2560×1440`) Ultra + DLSS Polish Wave 1 Verification:**
  - **`ivanovo_visual_lab` (`343 s` build, `9/9 validate, 0 warnings`, deployed):** 100% complete PBF (`osm 15.2s`, all 5 CCD roles).
  - **`ivanovo_city_slice` (`540 s` build, `9/9 validate, 0 warnings`, deployed, `.scratch/polish_w1/city_qa_report.json`):** Day **`94.0 FPS`** (`p99 84.3`, `VRAM 6,217 MB`, `RAM 6.1 GB`), Traffic-8 **`87.0 FPS`** (`p99 77.2`, **`8/8`** moving @ `27–49 km/h`), Midnight `0.50` **`112.7 FPS`** (`p99 103.1`, `pooledLightTotal=909`, `pooledLightActive=26` ave / `23` residential), **`0`** texture/LOD/Lua/DecalRoad errors.
  - **`ivanovo_shuya_v2` (`5,838 s` build, `9/9 validate, 0 warnings`, deployed, `.scratch/polish_w1/shuya_qa_report.json`):** Day **`96.5 FPS`** (`p99 79.9`, `VRAM 9,521 MB`, `RAM 13.7 GB`), Traffic-8 Р152 **`63.2 FPS`** (`p99 56.3`, **`8/8`** moving @ `28–70 km/h`, `VRAM 9,578 MB`, `RAM 16.1 GB`), Shuya Midnight `0.50` **`100.2 FPS`** (`p99 93.4`, `pooledLightTotal=19,668`, `pooledLightActive=20` outer / `41` Shuya center), **`0` real level errors** (`packed_position_exceeded=0`, `out_of_video_memory=0`, `invalid_detail_levels=0`, `lua_error=0`).
- **2K Ultra True-SDR BeamNG-Style Showcase Trailer (untracked `media/`):**
  - Captured 100% offscreen via BeamNG internal true-SDR `createScreenshot2(writeJPG=true)` + deterministic `simTimeAuthority` frame stepping (`0` HDR blowout, `0` HUD clutter, `0` desktop focus stealing), synced to a `73.55 s` `124 BPM` synth-funk driving soundtrack (`48 kHz` stereo AAC).
  - Outputs: `media/RusNG_2K_Ultra_Trailer.mp4` (`2560×1440 @ 30fps`, `513.4 MB`) and `media/RusNG_2K_Ultra_Trailer_web.mp4` (`1920×1080 @ 30fps`, strict `yuv420p bt709 +faststart`, `< 35 MB`), visually verified via 16-panel contact sheet.

---

## 2K (`2560×1440`) Ultra + DLSS Scale-Out Verification (`4043a4e`, BeamNG `0.41.0.0.332972`)

- **P3 Polish Landed (`4043a4e`, `63/63` targeted pytest green):**
  - `beamng/level.py`: Removed non-standard `ScatterSky` PSSM overrides (`shadowDistance=1600`, `overDarkFactor`) after auditing 20/20 shipped BeamNG `0.41` maps — eliminated heavy shadow-map Moiré across Preobrazhensky Cathedral and map-wide sunlit geometry.
  - `urban/dressing.py`: Added `_polygon_relief_m()` so compact residential playgrounds (`<= 420 m²`, `<= 30 m`) tolerate up to `3.5 m` slope relief with dynamic concrete retaining skirts (`max(0.65, relief + 0.35)`), while oversized riverbank polygons (`> 1800 m²` / `> 60 m` / `aspect > 3.5`) remain strictly excluded.
- **Native 2K (`2560×1440`) Ultra + DLSS Quality Benchmarks (Ryzen 5 7500F / RTX 3080 10 GB / 32 GB RAM, `.scratch/scale_qa/scale_qa_report.json`):**
  - **`ivanovo_visual_lab` (`1.04 GB`, `433 s` build, `9/9 validate`):** Day **`101 FPS`** (`p99 92`, `cpu 5.1 ms`, `VRAM 5,355 MB`, `RAM 4.9 GB`), Traffic-6 **`96 FPS`** (`p99 84`, `6/6` moving), Midnight `0.50` **`126 FPS`** (`p99 110`). `beamng.log`: **`0` real level errors**.
  - **`ivanovo_city_slice` (`1.52 GB`, `671 s` build, `9/9 validate`, `147` rail tracks / `53.8 km`):** Day **`91.3 FPS`** (`p99 81.5`, `cpu 5.1 ms`, `VRAM 7,502 MB`, `RAM 6.2 GB`), Traffic-8 **`88.3 FPS`** (`p99 75.7`, `8/8` moving, `RAM 7.1 GB`), Midnight `0.50` **`111.3 FPS`** (`p99 97.0`). Rail crossing `1022724814`: **`42.9 km/h`, `damage = 0`**. `beamng.log`: `0` texture/LOD/Lua errors (2 shutdown-time CEF gauge notices).
  - **`ivanovo_shuya_v2` (`6.58 GB`, `8,164 s` build, `9/9 validate`, `31,931` buildings, `414` rail tracks / `268.9 km`):** Day **`94.0 FPS`** (`p99 79.0`, `cpu 9.5 ms`, `VRAM 9,504 / 10,240 MB`, `RAM 14.0 GB`), Traffic-8 **`54.7 FPS`** (`p99 43.0`, `8/8` moving @ `37–48 km/h`, `VRAM 9,775 MB`, `RAM 16.1 GB`), Midnight `0.50` **`119.0 FPS`** (`p99 107.0`).
- **Honest Remaining Technical Items (for Next Wave / Oblast Streaming):**
  1. `ivanovo_shuya_v2` approaches the 10 GB VRAM ceiling at 2K Ultra + Traffic-8 (`9.78 / 10.24 GB`, `11` transient D3D12 texture-allocation OOM entries on traffic-8 spawn) — confirms dynamic sector streaming is required for full Oblast scale.
  2. Split long rural `DecalRoad` polylines to `<= 1500 m` chunks to eliminate the `2` `DecalRoad packed position exceeded 2048 m local range` warnings on `shuya_v2`.
  3. Tighten GroundCover road-edge exclusion buffer on `4.0 m` coarse terrain (`shuya_v2` rural Р152 shoulder tufts) and consider dynamic player-centered streetlight `SpotLight` pooling for distant towns like Shuya beyond `max_active_lights=96`.

---

## Visual & PDD Reboot — `ivanovo_visual_lab` v3 Live QA (`cf34497`)

- **Why:** After honest live-screenshot review against 16 open-licensed real Ivanovo Wikimedia Commons reference photos, Oblast streaming (`full_oblast` prototype deleted, `7.655 GiB` freed) was paused to establish a high-bar visual & PDD benchmark slice (`configs/ivanovo_visual_lab.yaml`).
- **Delivered & pushed (`53b929d`, `6fd91a2`, `3ae9e5e`, `455dd8a`, `5364827`, `e594015`, `a3e95f5`, `f175be5`, `6cb92e9`, `cf34497`):**
  - **Issue #7 Railways Root-Cause Fixed (`roads/railways.py`):** Renamed Collada LOD nodes from `detail_lod0_200`/`detail_lod1_40` (which Torque3D strips as empty detail markers!) to `{chunk}_a200`/`_a40`, disabled `meshCulling`, lifted ballast `+0.06 m` above terrain, and leveled crossings (`+0.055 m` rubber deck / `+0.068 m` R65 rail heads with `1.2 m` beveled `Colmesh-1` ramps). All `26.2 km` of 1520 mm tracks, granite ballast, sleepers, crossing decks, striped masts, barriers & red lamps now render visibly in BeamNG `0.41` and drive over smoothly at **`40.92 km/h` (`damage = 0.0`)**.
  - **Russian Avenue PDD & Visual Authenticity (`roads/props.py`, `roads/markings.py`, `roads/signage.py`, `roads/junctions.py`, `roads/materials.py`, `beamng/materials.py`, `roads/trolleybus.py`):** Spatial `< 6 m` crosswalk deduplication; alternating `0.5 m` B/W painted curbs & `0.85 m` open-frame cast-iron pedestrian railings (Torque3D-valid `_a40` chunks); wire-hung overhead `5.19.1` spans; topology-inferred `1.18` turn arrows & `2.1`/`2.4` priority signs; `36 m`/`45 m` avenue/collector `SpotLight`s independent of empty OSM `lit` tag; darkened weathered charcoal asphalt & toned concrete PBR; bridge abutment interpolation for trolleybus wires over Sokovsky Bridge.
  - **CCD Hybrid Wiring & Carriageway Safety (`assets/manifest.py`, `build.py`):** Wired `road_prop_role` placements (`215` CCD props placed in local hybrid build: glass bus stops, brick/metal garages, kiosks, speed bumps), enforced strict carriageway clearance across ALL `osm_tag_rule` candidates (both `road_prop_role` and `osm_selector`), and kept public builds 100% CCD-free (`9/9 validate, 0 warnings`).
  - **Environment, Architecture & Grounding (`terrain/builder.py`, `beamng/level.py`, `urban/dressing.py`, `urban/courtyards.py`, `urban/fuel_facilities.py`, `vegetation/forest.py`, `vegetation/groundcover.py`, `buildings/materials.py`, `buildings/mesh.py`):** `+2.2 m` hardscape aprons for all buildings `>= 16 m²`, `+15 m` church plazas + `15 m` tree keepout, `+12 m` AZS aprons + warm-neutral night canopy lights; BeamNG 0.41 `CloudLayer` cumulus calibration (`coverage=0.84`, `exposure=1.24`); EPDM riverbank oversize/slope guard + `-0.65 m` courtyard slab grounding skirts; desaturated weathered roof palette; dedicated windowless `bld_church_plaster` + bell tower + wrought-iron fence + sparse cathedral windows.
- **Live BeamNG `0.41.0.0.332972` Results (`.scratch/visual_lab_qa_v3/qa_report.json`):**
  - `beamng.log` (`1,371` lines): **`0` real level errors** (`invalid_detail_levels=0`, `IMPORTING TEXTURE=0`, `NO TEXTURE=0`, `missing=0`, `lua_error=0`; only 1 Steam offline `|E|`).
  - **Day:** `29.94 FPS` avg (`p99=29.55`, `cpu=6.14 ms`, `gpu=7.22 ms`, `RAM=4,724 MB`, active ~30 FPS limiter).
  - **Traffic-6:** `29.91 FPS` avg (`p99=29.45`, `cpu=7.78 ms`, `gpu=8.71 ms`, `RAM=5,708 MB`); **`6/6` AI vehicles actively moving** (`61.4–75.8 km/h`).
  - **Midnight (`time=0.50`):** `30.06 FPS` avg (`p99=29.43`, `cpu=4.69 ms`, `gpu=6.54 ms`, `RAM=5,032 MB`).
  - **Rail Crossing `1022724814` Drive-Over:** **`40.92 km/h`**, **`damage = 0.0`**.
- **Honest Remaining Minor Polish Items (before scaling to `ivanovo_city_slice` & `ivanovo_shuya_v2`):**
  1. Investigate subtle shadow-map Moiré banding on `bld_church_plaster` octagon walls (`05_lab_church.png`).
  2. Relax `_is_valid_epdm_pad_polygon()` relief limit (`1.8 m -> 3.2 m`) specifically for compact courtyard playgrounds (`<= 350 m²`) so sloped residential yards keep their grounded playground pads while oversized riverbank polygons stay excluded.
  3. Capture uncapped FPS benchmark (without 30 FPS limiter).

---

## Wave 14 — Deploy Streamer Fix, Multi-Sector Night + `29,897`-Node Navgraph LIVE & Tier 4 Real Telemetry (`cb33851`)

- **Code delivered & pushed (`cb33851`, `7/7` `test_deploy_and_plates.py` green):**
  - `scripts/deploy.py`: `deploy_lua_extensions(..., include_streamer=True)` now copies level-local `rusngStreamProto.lua` alongside `rusng<Pascal>Night.lua` so stale 2-sector streamers in `UserDir/lua/ge/extensions/` cannot shadow multi-sector Oblast levels.
- **Live BeamNG `0.41.0.0.332972` Results (`.scratch/wave14_qa/`):**
  - **`rusng_oblast_corridors` (83 sectors, `checkA_corridor_w14.json`) — PASS:**
    - Deployed `rusngStreamProto.lua` (`29,269 B`) + `rusngRusngOblastCorridorsNight.lua` (`42,252 B`); both `loaded=true`.
    - `streamMode="multi_sector"`, `activeSector="sector_x0000_y0000"`, `activeRadius=1`, `managedChunks=149`, `loadingScreenTriggers=0`, `errors={}`.
    - **`navNodeCount=29,897`**, **`navEdgeCount=32,864`**, **`navSeamConnected=true`** (`navProbeCount=8`, `navgraph_reset_ms=465.39 ms`).
    - **Midnight (`time=0.50`, `w14_corridor_midnight.png`):** visually verified warm glowing windows across the entire Ivanovo skyline (`activeWindowCount=24/24`, `nightChromeApplied=true`, `emissiveIntensityNits=950`, all 8 sampled `rusngBldg_*` chunks non-zero RGB `instanceColor`). Plate visually verified: **`HGJ-7935 | 37`**.
    - Drive test reached **`66.54 km/h`** (`end_speed_kmh=67.39`); post-drive `errors={}`, `loadingScreenTriggers=0`, `map_lua_2619_count=0`.
    - Honest note: `activeLightCount=0` (roadside streetlamps in Oblast sectors emit geometry only, not dynamic `SpotLight`/`PointLight` yet).
  - **Tier 4 `ivanovo_golden_sector` (`living_windows: "room_box"` + `interactive.enabled: true`, `checkB_tier4_w14.json`) — PASS (`0` `rusng`/missing errors):**
    - `night_loaded=true`, `interactive_loaded=true`, `activeWindowCount=152/170`, `activeLightCount=9/132`, `globeCount=19`, `nightChromeApplied=true`, `emissiveIntensityNits=950`, plate **`X782BK | 37`**.
    - Day (`time=0.24`, 20 samples): avg **`29.97 FPS`**, 1% low `23.94`, CPU `5.46 ms`, GPU `7.08 ms` (`20%` util), VRAM `4,881 / 10,240 MiB`, RAM `4,867.1 MiB`.
    - Midnight (`time=0.50`, 20 samples): avg **`30.03 FPS`**, 1% low `24.11`, CPU `4.07 ms`, GPU `6.88 ms` (`30%` util), VRAM `4,851 / 10,240 MiB`, RAM `4,801.4 MiB`.
    - Honest note: FPS was capped at `30 FPS` by an active frame limiter (GPU only `20–30%` utilized); uncapped FPS needs re-testing without the 30 FPS limiter.
- **`full_oblast` `3,055`-Sector Pack:** `F:` free `57.17 GiB`, dry-run passed (`3,055` sectors, `11.934 GiB` nominal / `~18.67 GiB` stratified); resumable background build launched with `--corridor full_oblast --real-gis --fetch-dem --resume`.

---

## Wave 13 — `stream_optb_v7` `8/8` Gates PASS, Multi-Sector Corridor Fixes, `1.3.1`/`1.3.2` 3D X-Blades & Tier 4 Live Benchmarks (`8236a47`)

- **Code delivered & pushed (`129be94`, `cf76396` → `8236a47`, `79/79` targeted pytest green):**
  - `streaming/lua_streamer.py` + `scripts/qa_stream_2sector_proto.py`: `applyOriginShift` now unconditionally invokes `be:reloadStaticCollision()` (even when `chunkCollisionMethod == "immediate"`) and re-syncs `updateNavgraphWindow(state.activeNavSectors)` after anchor shift; mid-drive AI path cleanly resumes past `wx`.
  - `sectors/oblast.py` + `cli.py`: ported BeamNG 0.41 `inPos`/`outPos`/`inRadius`/`outRadius`/`inNode` link normalization into `_generate_multi_sector_lua_streamer`, added `--level-id` + auto-derived `effective_level_id` from `--emit-level-dir`, wired `rusngNight` (`950 nits`, `useInstanceRenderData`, `make_lit_tsstatic_fields`), and increased `derive_roadside_streetlamps` clearance (`half_w + 2.5 m` shoulder + all-road spatial-grid keepout `other_half_w + 1.8 m`).
  - `roads/signage.py`: authentic GOST R 52290 `1.3.1` (`1.20×0.70 m`) and `1.3.2` (`1.20×0.85 m`) 3D diagonal X-blade geometry (with lower chevron on `1.3.2`, zero white rectangle bleed) on BOTH LOD0 and LOD1.
  - `scripts/deploy.py`: fallback deploy from `build/levels/<level_id>/lua/ge/extensions/` for Oblast levels (fixes `rusngRusngOblastCorridorsNight` not loading in BeamNG).
- **Live BeamNG `0.41.0.0.332972` Results (`.scratch/wave13_qa/`):**
  - **`stream_optb_v7` (`stream_optb_v7.json`) — ALL `8/8` GATES PASS:** `crossed_seam_driving=true` (`110` samples, `3699.99 → 4068.70 m`, `ASPHALT`), **`min_z=113.92 m`** (no drop!), **`max_damage=0.0`**, `mapmgr_errors=0`, `loading_screen_triggers=0`, `rebase_settled=true` (mid-drive 2,000 m shift @ `57.55 km/h`, `velocityDelta=0.854`, `steadyWorstCommitMs=2.442 ms`), `hit_z_valid=true (0.0 m)`, `nav_seam_connected=true` (`81` nodes, `80` edges).
  - **`rusng_oblast_corridors` (83 sectors, `check2_corridor_w13.json`):** **`map_2619_count=0`**, `errors={}`, `loadingScreenTriggers=0`, `managedChunks=40`, `72.62 km/h` drive, `bld_atlas_strips`/`bld_atlas_facade` `emissiveIntensityNits=950`, zero streetlamp poles on asphalt.
  - **Circular HUD Minimap diagnosis (`check3_minimap_diag.json`, `ivanovo_city_slice`):** `map.getMap()` healthy (**`15,825` nodes**), `roadsResetOk=true`, `log_hits_count=0`; `ui_apps_minimap_minimap.onUpdate` is `nil` in 0.41 (driven by CEF app calling `setDrawTransform`/`drawOcclusion`, not a Lua `onUpdate` hook).
  - **Tier 4 (`check4_tier4_golden.json`, `ivanovo_golden_sector` + `living_windows: "room_box"` + `interactive.enabled: true`):** build+deploy `166.9 s`, all 4 extensions loaded (`DrivingSchool`, `Fuel`, `Interactive`, `Night`), **`log_error_count=0`**, Day VRAM `4,243 / 10,240 MiB` (`RAM 4,975.1 MiB`), Night VRAM `4,205 / 10,240 MiB` (`RAM 4,883.3 MiB`). (FPS query returned `0` via MCP Lua; needs `onPreRender(dt)` hook.)
- **Honest Open Items (Post Wave 13):**
  1. Re-verify `rusng_oblast_corridors` **night** windows live after `scripts/deploy.py` fix (previously `rusngRusngOblastCorridorsNight` wasn't copied to UserDir `lua/ge/extensions/`), ensure `setTimeOfDay` hits true night & dismiss BeamNG 0.41 Welcome modal for clean corridor screenshots, and trigger initial `syncActiveWindow` so `navNodeCount > 0` on spawn.
  2. Measure true avg/1% low FPS for Tier 4 via `onPreRender(dt)` hook (instead of MCP `getLastFrameTime()`).
  3. Pack full **`3,055`-sector `full_oblast`** (`~18.67 GiB` stratified vs `57.26 GiB` free on `F:`).
  4. `2560×1440` remains `NOT_TESTED` (physical `1920×1080` monitor cap).

---

## Wave 12 — `950-nit` Clamp, `GOST 1.3.1` Crossbuck, Composite DEM & `83/83` Priority Real-GIS Corridors Packed (`35915a2`)

- **Code delivered & pushed (`e1ea77d` + `0b61c69` → `35915a2`, `69/69` targeted pytest green):**
  - `beamng/night_lighting.py`: bidirectional `emissiveIntensityNits` clamp (`2400 → 950` down as well as up, cleanly restored on unload).
  - `roads/railways.py`: real Russian GOST R 52290-2004 `1.3.1` St. Andrew's cross proportions (`1.21×0.70 m`, ratio `1.73`, `+0.004 m` depth offset).
  - `sectors/oblast.py` + `cli.py` + `configs/ivanovo_oblast_sectors.yaml`: `CompositeDemElevationSampler` (14 cached `.tif`s), `--fetch-dem` (Copernicus GLO-30 opt-in), `--corridors` union/dedup, procedural roadside streetlamps (~50 m spacing), multi-sector `3×3` sliding-window `rusngStreamProto.lua`, and `deploy_license_plates()` in `scripts/qa_oblast_2sector_real_gis.py`.
- **Live BeamNG `0.41.0.0.332972` Results (`.scratch/wave12_qa/`):**
  - **`ivanovo_shuya_v2` `950-nit` clamp (`check1_shuya_950.json`):** **PASS** — `bld_atlas_facade.nits == 950` & `bld_atlas_strips.nits == 950` (`2400→950 changed=true`), Russian plate **`C911PO 37`**, `minimapRoadsReset=true`.
  - **`stream_optb_v6` (`stream_optb_v6.json`):** **`6/8` gates PASS** (`has_asphalt=true`, `hit_z_valid=true (0.0 m)`, `mapmgr_errors=0`, `loading_screen_triggers=0`, `rebase_settled=true` @ `57.59 km/h` `damageDelta=0`, `nav_seam_connected=true` `1.57 ms`, soak RAM `-2.37 MiB` / VRAM `-3.0 MiB`, `worstCommitMs=2.02 ms`; open: `crossed_seam_driving=false` `last_wx=3999.30`, `max_damage=455860`).
  - **Priority Real-GIS Ivanovo Oblast Corridors Packed (`build/oblast_sectors/`):**
    - `ivanovo_shuya` (`10` sectors): `built=10, failed=0`, `max_seam_dz_m=0.0`, `455.24 MiB`, `2,028` streetlamps, `12,258` buildings, `3,716` trees, `6,927` roads, `327` railways, `37` AZS.
    - `ivanovo_teikovo,ivanovo_plyos,ivanovo_kineshma_yuryevets` (`--fetch-dem --resume`): `selected=74, built=73, skipped=1, failed=0`, `max_seam_dz_m=0.0`, `14` DEM sources.
    - **Grand total packed:** **`83 / 83` unique real-GIS sectors**, **`1.17 GiB` (`1,193.86 MiB`)** on disk, **`6,790` streetlamps**, **`F:` free: `57.26 GiB`**.
    - Live drive (`check3_corridor_live.json`): **`T081PA 37`** plate visible, `loading_screen_triggers=0`, `managed_chunks=75` (`3×3` window), `81 km/h` drive across pitched roofs/panelki/streetlamps.
- **Honest Open Items (Post Wave 12 `35915a2`):**
  1. Multi-sector Lua streamer: `map.lua:2619: attempt to index field 'inPos' (a nil value)` (`navSeamConnected=null`); `--emit-level-dir build/levels/rusng_oblast_corridors` still writes `levelId = "rusng_oblast_2sector"`; wire `rusngNight` into corridor build so night windows glow; shift 1 roadside lamp post off road edge.
  2. `roads/signage.py:555-563`: `1.3.1`/`1.3.2` still drawn on a wide solid white rectangle (separate from `roads/railways.py`).
  3. **Circular HUD minimap** root cause identified in BeamNG 0.41 UI (`ui/modules/apps/Navigation/app.vue:328` + `minimap.lua:826` + `roads.lua:32-35` nil `mapNodes[lid]` / `drivability` throwing before `drawPlayer`/`drawCompass`, outside level-scoped Lua).
  4. `stream_optb_v6`: `crossed_seam_driving=false` (`last_wx=3999.30` drop).
  5. Optional Tier 4 `room_box`/`interactive` live benchmarks deferred; `2560×1440` remains `NOT_TESTED`.

---

## Wave 11 — SDR HDR-Fixed Trailer, `real_gis_2sector_v3` `6/6` Gates PASS & Stratified `18.67 GiB` Oblast Budget (`85060a4`)

- **Live Video Trailer HDR Fix (`v0.9-live-video-trailer`, updated via `--clobber`):**
  - Replaced clipped `gdigrab` daytime captures with 16-bit DXGI **`ddagrab=output_fmt=16bit` → `hwdownload,format=rgbaf16` → 65,536-entry `float16→uint8` sRGB LUT (`scRGB / 3.5`) → `libx264`**. All 6 verified frames (`t=5, 16, 28, 40, 52, 62 s`) are sharp with rich blue skies, natural colors, readable Cyrillic, active Russian `37` plates (`E638EK 37`, `M397BE 37`, `K312PX 37`), courtyard `blk_24`, cathedral, live rail crossing drive-over (`1022724814`), night city, and 33 km Р152 highway cruise.
  - Files (`media/` untracked): `RusNG_Progress_Trailer_W9.mp4` (`173.59 MiB`) + `RusNG_Progress_Trailer_W9_web.mp4` (`23.60 MiB`), exact `66.454 s` AAC soundtrack.
- **Real-GIS 2-Sector Seamless Streaming v3 (`85060a4`, `.scratch/wave11_qa/real_gis_2sector_v3.json`) — ALL `6/6` GATES PASS (`all_gates_ok=true`):**
  - Added real pitched gable/hipped roofs, cornices/parapets, 3D balconies, Orthodox church domes/crosses (strict non-Orthodox guard), real OSM birch/pine trees (`653` forest trees across 2 sectors), AZS canopies, streetlamps, `rusng_37` plates, and fixed BeamNG 0.41 `map.lua:2136` `inNode` inversion (previously dropped 100% of real-GIS road edges!).
  - **`zero_loading_screens = PASS (0)`**, **`zero_damage = PASS (0.0)`**, **`sub_30ms_chunk_swap = PASS (max 7.1 ms, steady 1.36–5.43 ms)`**, **`floating_origin_delta = PASS (0.00275 m)`**, **`no_large_elev_step = PASS (0.1026 m)`**, **`nav_seam_connected = PASS (6,644 nodes, 7,336 edges)`**. Soak: RAM `+69.59 MiB`, VRAM **`+0.0 MiB`**.
  - **Stratified Full 3,055-Sector 1:1 Ivanovo Oblast Disk Budget (`--budget-sample`):** Urban `75.056 MiB` (`x0000_y0000`) · Suburban `9.151 MiB` (`x0001_y0000`) · Rural `3.423 MiB` (`x0003_y0000`) → stratified (`3%/12%/85%`) **`18.67 GiB` (`fits_drive_stratified=true`, `F:` `54.36 GiB` free!)**.
- **`stream_optb_v5.json` (`main` `85060a4`):** `has_asphalt=true`, `hit_z_valid=true (0.0 m)`, `mapmgr_errors=0`, `loading_screen_triggers=0`, `rebase_settled=true` at **`78.91 km/h`** (`damageDelta=0`), `nav_seam_connected=true (1.63 ms)`, RAM `-1.73 MiB`, VRAM `+6.0 MiB`, `worst_commit_ms=2.75 ms`. Open: `crossed_seam_driving=false` past `x=4033` (synthetic ribbon overshoot).
- **`ivanovo_city_slice` & `ivanovo_shuya_v2` Live Refreshes (`check1`/`check2`):**
  - **Russian region-37 plates LIVE on all core builds:** `T195KX 37` / `Y582CT 37` (`city_slice`), **`C266TA 37`** (`shuya_v2`).
  - `rusngIvanovoShuyaV2Night` now **`loaded=true`** (`491/510` windows, `11/2,412` active lights).

### Honest Remaining Open Items (Post Wave 11 `85060a4`)
1. **Circular HUD minimap** still blank dark-grey on `ivanovo_city_slice` even after `minimapRoadsReset=true` + `15,825` nodes + `ui_apps_minimap_roads.reset()` — BeamNG 0.41 `ui/modules/apps/Navigation` / `minimap.lua` needs live draw-state inspection.
2. **`ivanovo_shuya_v2` `nits` clamp:** `bindMat` only raises `emissiveIntensityNits` upward, so pre-built `2400` in `shuya_v2` stayed `2400` instead of `950` (updates on next full rebuild or 1-line `>` check in `bindMat`).
3. **Real-GIS Oblast `rusng_oblast_2sector` polish:** deploy `rusng_37` plate template to UserDir (still showed `XOJ-2354`), boost streetlamp extraction (`streetlamps=1`), visually verify AZS/church inside frustum, and begin T5-4 priority corridor packing (`18.67 GiB` fits `F:`!).
4. **`osm_683784066` / `1022724814` rail crossing:** `GOST 1.3.1` St. Andrew's cross UV looks horizontally squashed; `1022724814` test spawn landed off-road on embankment.
5. **`stream_optb_v5`** `crossed_seam_driving=false` past `x=4033` (synthetic ribbon AI overshoot).
6. **`2560×1440`** remains **`NOT_TESTED`** (physical `1920×1080` monitor cap).

---

## Waves 8–10 — Visual Overhaul, BC7/BC5 DDS, Sparse `950-nit` Night Windows, Russian Plates, `shuya_v2` Rebuild & Real-GIS 2-Sector Streaming (`80cfd3a`)

- **Wave 8 Pass 1–3 + Polish (`73e06b5`, `a4ab9fc`):**
  - **Pre-baked DX10 BC7/BC5 DDS (`beamng/textures.py`, `build.bake_procedural_dds: true` in `ivanovo_city_slice.yaml` & `ivanovo_shuya_v2.yaml`):** `95` DDS files baked; **`IMPORTING TEXTURE` / `NO TEXTURE` checkerboards 100% eliminated** on both `ivanovo_city_slice` and `ivanovo_shuya_v2`. Also fixed `ispc_texcomp.RGBASurface` wrapper in `assets/texture_cook.py` and `tests/test_assets.py`.
  - **Night Emissive Windows FIXED (BeamNG 0.41 `Stages[0]` `instanceEmissive: true`):** Migrated `bld_atlas_facade` & `bld_atlas_strips` from unused `Stages[1]` (no `activeLayers: 2`) to single-layer `Stages[0]` (`emissiveIntensityNits: 950.0`, `instanceEmissive: true`, NO `instanceBaseColor`, `Stages[1]: {}`). Daytime `instanceColor = [0, 0, 0, 1]` (**ZERO daytime glow**); lowered residential `lit_prob` (`0.88–0.92 → 0.38–0.46`), added curtain/blind/TV-glow variation + deterministic per-floor U-phase offsets (`_strip_floor_u_phases`), defeating `core_celestial` blackout (`ensureReadableNightChrome()`) and capping AZS canopy pool (`0.907`).
  - **Architecture V2, Churches, Streetscape & Plates:** Fixed 4:1 arrow-slit window bug in `bld_atlas_strips`, deepened muted concrete/brick PBR palettes, matte green zinc church apse domes + vaulted `zakomary` roof core (`p2_04_day_church.png`), `urb_courtyard_atlas` playgrounds (`blk_24` live verified!), taller anti-bleed `GroundCover`, weathered crosswalk paint, 3D Warren-truss overhead G-/P-gantries (`roads/signage.py`), raised beveled R65 rail crossing decks (`roads/railways.py`), `ui_apps_minimap_roads.reset()` hook (`beamng/night_lighting.py`), and `scripts/deploy.py` `deploy_license_plates()` (**Russian region-37 plates LIVE: `T917OA 37`, `M397BE 37`, `P956XB 37`**).
  - **CCD Overlay (`--overlay configs/local_ccd.yaml`):** Fixed `SuppressionPlan` unpack, `AssetExportStats` in-place provenance, `BuildingFootprint` `NamedTuple` guard in `_collect_hardscape_building_polygons`, `filter_suppressed_buildings` 2-tuple unpack, and `mod_root` plate mirror → **`10/10 validate, 0 warnings, +165 CCD objects`**.
- **Live BeamNG `0.41.0.0.332972` Results (`80cfd3a`):**
  - **`ivanovo_city_slice` CCD Eye-Test v4 (`a4ab9fc`, `.scratch/wave9_qa/eye_test_v4/summary.json`):** Build `462.9 s` (`194.2 MB`), **`10/10 validate, 0 warnings`**, `world_ready_s = 78.74 s`, **`T917OA 37`** plate, **`rusngNight` `loaded=true` `nits=950` `659/712` windows**, solo **`157.15 / 130.75 FPS`** (`+3,489 MiB` VRAM delta), night **`208.87 / 170.42 FPS`** (`+3,495 MiB` delta), rail crossing drive `damage=0`, **`0` `IMPORTING TEXTURE`/audio/missing/Lua errors**.
  - **`ivanovo_shuya_v2` Full DDS Rebuild (`.scratch/wave9_qa/shuya_v2_live.json`):** Build `4,873.4 s` (`957.2 MB` zip, `90,549` objects, `3,496` meshes, `81,246` `DecalRoad`, `31,931` buildings, `82` bridges, `414` railways), **`10/10 validate, 0 warnings`**, load `76.29 s`, **`0` `IMPORTING TEXTURE`/`NO TEXTURE`/`road_col`/audio/missing/Lua errors** (pre-`f766009` build had `2400 nits` windows & `YZC-9636` before `deploy_license_plates()` copy — plates now deployed!).
  - **Real-GIS 2-Sector Seamless Streaming v2 (`80cfd3a`, `.scratch/wave10_qa/real_gis_2sector_v2.json`):** `src/ivanovo2beam/sectors/oblast.py` + `configs/ivanovo_oblast_sectors.yaml` + CLI `build-oblast-sectors --real-gis`. Build `27.84 s`, `max_seam_dz_m = 0.0`, `manifest_ok = true`, separate matte dark roofs (`bld_roof_tar`/`slate`/`metal`, zero window textures on roofs!), clean Central Russian grass & weathered asphalt markings, centered spawn: **`zero_loading_screens = PASS (0)`**, **`zero_damage = PASS (0.0)`** (down from `2,444.0`!), **`floating_origin_delta = PASS (0.00246 m)`** (down from `0.175 m`!), **`no_large_elev_step = PASS (0.1119 m)`**, **`0` `nil_p`/Lua/`mapmgr`/missing errors** (`sector_x0000_y0000 = 61.9 MiB`, `sector_x0001_y0000 = 8.2 MiB`, `F:` `59.79 GiB` free). Open: 1 cold swap spike `463.01 ms`, `navSeamConnected = false`, plus full-detail buildings/trees/courtyards & binary `.cdae` compression before Oblast-wide packing.
  - **Live Video Trailer (`v0.9-live-video-trailer`):** Genuine live D3D12 motion capture uploaded to GitHub Releases (`RusNG_Progress_Trailer_W9_web.mp4` `23.64 MiB` + `RusNG_Progress_Trailer_W9.mp4` `208.49 MiB`, `media/` untracked). **Honest visual caveat:** `ffmpeg gdigrab` over Windows HDR clipped bright midday highlights (`check_05s`/`28s`/`40s`/`62s`); night driving (`check_52s.jpg`) and chase street (`check_16s.jpg`) look crisp.

### Honest Remaining Open Items (Post `80cfd3a`)
1. **Circular HUD minimap circle** still blank dark-grey on `ivanovo_city_slice` v4 (`minimap_reset_logs=[]` — verify `ui_apps_minimap_roads.reset()` timing / `map.json` live).
2. **`osm_683784066` railway crossing camera/deck check:** `damage=0` verified, raised R65 silver rails not yet visually confirmed from close eye-level angle.
3. **Trailer HDR daytime re-capture:** Re-record the 4 clipped daytime clips in SDR (or golden-hour `tod`) so daytime skies/walls match `v4_01_day_ccd_minimap.png`.
4. **Real-GIS Oblast `sectors/oblast.py` next upgrades:** Reuse full `buildings/mesh.py` + forest/vegetation + courtyards, eliminate `463 ms` cold swap spike, fix `navSeamConnected=true`, and measure rural sector size / binary `.cdae` compression against `F:` (`59.8 GiB` free).
5. **`ivanovo_shuya_v2` optional refresh:** Rebuild/re-emit `night_lighting.json` (`950 nits` sparse) + verify `rusngIvanovoShuyaV2Night` `loaded=true` & `37` plate live.
6. **`2560×1440`** remains **`NOT_TESTED`** (physical `1920×1080` monitor cap).

---

## Wave 7 — Option B/C Chunked Mesh Streaming, Tier 4 Wiring & Live BeamNG `0.41.0.0.332972` Verification (`8bf1e52`)

- **Offline test suite (`main` after Wave 7 merges `e794c07`, `570e358`, `f3c0e1e`):** **`1,316 / 1,316` effective passing** (`1,310` system Python 3.13 + `6/6` `ispc_texcomp` tests passing under `.venv\Scripts\python.exe`).
- **Key code delivered & pushed (`origin/main` → `8bf1e52`):**
  - **Tier 4 opt-in readiness (`e794c07`):** `buildings/interiors_proto.py` + opt-in `living_windows: str = "off"` hook in `buildings/export.py` (5 deterministic 1024×1024 PNGs, `0` missing textures when `"room_box"`), hardened camelCase `rusng<Pascal>Interactive.lua` (`enabled: false` default).
  - **Option B/C streaming (`570e358`, `f3c0e1e`):** `streaming/ground_tiles.py` (buried `256×256` anchor `TerrainBlock` at `z=20 m`, `4×4` `.dae` ground sub-tiles + `4` `ASPHALT` road ribbons per sector with `base00 → start01 → nulldetail4 + Colmesh-1`, baked `stream_building.dae` replacing missing `/core/art/shapes/cube.dae`), frame-budgeted `rusngStreamProto.lua` (`1` commit/frame), **1,000× `hptimer():stop()` ms unit fix** (BeamNG `hptimer():stop()` already returns ms!), `rebase_threshold_m = 8000`, `rebaseCooldownS = 1.0`, async `pendingRebaseCheck` (`isRebaseSettled()`), and stricter `scripts/qa_stream_2sector_proto.py`.

### Wave 7 Live BeamNG `0.41.0.0.332972` Results (`.scratch/wave7_qa/`, Active UserDir `C:\Users\kiril\AppData\Local\BeamNG\BeamNG.drive\current`)

| Pass | Key Verified Metrics | Verdict |
|---|---|---|
| **`rusng_stream_proto` v3** (`8bf1e52`, [`seamless_streaming_prototype.md`](research/seamless_streaming_prototype.md)) | **True `hptimer` ms:** `immediate.registerMs = 14.38 ms`, `reloadStaticCollision = 1.01 ms`, `reloadCollision = 0.92 ms`, `worstCommitMs = 18.19 ms`, `chunkSwapMs = 23.96 ms`, `frame_hitch_ms = 4.68 ms`, `navgraph_reset_ms = 1.88 / 2.28 ms` (`navSeamConnected=true`, `81` nodes). **Floating Origin:** `loading_screen_triggers = 0`, `rebaseCount = 1`, `rebase_settled = true`, **`veh_pre_post_delta = 0.00042 m`**, `velocityDelta = 0.057 m/s`, `max_damage = 0.0`, `raycastHits = 15`, `raycastMisses = 0`. **15-cycle `BeamNG.drive.x64` soak:** RAM **`-5.51 MiB`** (`2611.31 → 2605.80 MiB`), VRAM **`0.0 MiB`** (`3280.0 → 3280.0 MiB`). **Errors:** `cube_dae = 0`, `missing_resource = 0`, `invalid_detail = 0`, `scene_static_manager = 0`, `buffer_budget = 0`. Visual 5/5: intact ETK800 on continuous sunlit asphalt ribbon, zero seam step, shift visually invisible. | **Option B/C architecture PROVEN sub-25 ms** *(QA-harness open items: `crossed_seam_driving=false` due to `first_wx=4120.005`, `hitZ=0` vs `113.90 m`, `mapmgr_errors=12` toast)* |
| **`ivanovo_city_slice` public** | Build `480.6 s`, validate **`10/10`** (`0` warnings), load `75.83 s` (`world_ready = 74.83 s`), `1,352` TSStatics, `static_col = 58.98 MB`. **`DrivingSchool` `ext_loaded=true` (`3` scenarios)**, `Night`/`Fuel`/`Navigation` loaded, `audio_error_count = 0`, `missing_resource = 0`, `rusng_error_count = 4` (expected optional probes). Solo steady **`127.23 / 94.28 FPS`** (`5,102 MiB`), `traffic6` **`48.61 / 8.92 FPS`** (`5,143 MiB`). | **PASS** *(minor `NO TEXTURE` apron on far-left yellow building)* |
| **`ivanovo_city_slice` + `--overlay configs/local_ccd.yaml`** | Build `383.5 s`, validate **`10/10`**, load `73.77 s` (`world_ready = 70.12 s`), **`1,516` TSStatics (`+164` CCD)**, `static_col = 59.17 MB`. **`DrivingSchool` `ext_loaded=true` (`3` scenarios)**, `audio_error_count = 0`, `missing_resource = 0`, `0` missing CCD assets. Solo steady **`145.40 / 107.54 FPS`** (`4,936 MiB`), `traffic6` **`87.57 / 16.93 FPS`** (`4,980 MiB`). Zero CCD files committed. | **PASS** *(2 minor build warnings: `SuppressionPlan` unpack & `AssetExportStats` iterable)* |
| **`ivanovo_shuya_v2` full rebuild** | Build `5,508.9 s` (`8192×8192`, `32.76 km`, `90,485` objects, `3,495` meshes, `81,246` DecalRoads, `31,931` buildings, `82` bridges, `414` railways), validate **`10/10`** (`0` warnings). Cold load `306.98 s` (`world_ready = 300.52 s`), `static_col = 424.6 MB`. **`invalid_detail_total = 0`, `road_col_invalid_detail_count = 0` (down from `121`!)**. **`DrivingSchool` `ext_loaded=true` (`3` scenarios)**, `audio_error_count = 0`, `rusng_error_count = 4` (expected probes). VRAM `8,492 → 8,576 MiB` (`traffic6`). | **PASS** *(cold shader-compile solo `3.96 FPS`; visual bug: `NO TEXTURE` sidewalk/curb strips)* |

### Current Honest Open Items (Post Wave 7)

1. **`rusng_stream_proto` v3 QA-harness polish:** `crossed_seam_driving=false` (`first_wx=4120.005` spawned past seam), `probeChunkCollision` `hitZ=0` vs `expected_road_z=113.9028`, and `mapmgr_errors=12` (`ai.lua`/`mapmgr.lua:235` `etk800` corrupted toast) — fix before promoting to T5-4 acceptance run.
2. **T5-4 Real-GIS Seamless Ivanovo Oblast (`sectors/oblast.py`):** Unblocked technically by Option B/C sub-25 ms measurements (`F:` free disk: **`63.9 GiB`**); deferred to next session after weekly Gemini quota resets (`2026-12-26T12:46:19Z`).
3. **Minor visual/build bugs caught in Wave 7:**
   - `ivanovo_shuya_v2` sidewalk/curb strips show `NO TEXTURE` in `01_spawn.png` / `02_traffic.png`.
   - `ivanovo_city_slice` (both public & CCD) far-left yellow building apron shows `NO TEXTURE`.
   - `build.py` CCD overlay logs 2 non-fatal warnings (`SuppressionPlan` unpack & `AssetExportStats` not iterable).
   - `scripts/benchmark_level.py` `DEFAULT_USER_DIR` still points to stale `F:\Games\BeamNG.drive\current` (active is `C:\Users\kiril\AppData\Local\BeamNG\BeamNG.drive\current`).
4. **`ivanovo_shuya_v2` `2` `DecalRoad` `overObjects` BVH errors & `2` CBV cap warnings** (`8191`/`8192` D3D12 limit on single 33 km static level; cleared by Tier 5 streaming).
5. **`2560×1440`** remains **`NOT_TESTED`** (physical `1920×1080` monitor cap).
6. **Narrow `4 m` diagonal outer edges** (`-3/+3 m` single `GRASS` wheel); `R152` diagonal highway is `100% ASPHALT`.

---

## Wave 5–6 — Tier 3–5 Expansion & Live BeamNG `0.41.0.0.332972` Verification (`23c2690`)

- **Full offline test suite (`pytest -m "not network"`):** **`1,310 / 1,310` passed** (`0` failed, `254.71 s`) on `23c2690`.
- **New modules integrated (`config.py`, `build.py`, `deploy.py`, `cli.py`, `mainLevel.lua`):**
  - **T3-1 (`038e406`):** GOST `5.23`/`5.24`/`6.10.2` + river name plates (`roads/wayfinding.py`), BigMap `QuickTravel` `SpawnSphere`s & categorized POIs (`beamng/bigmap.py`), 100% offline HTML5 Canvas 2D/3D web companion (`scripts/rusng_companion.py`, A* routing honoring `oneWay` + zero-length junction connectors).
  - **T3-2 (`c667e8f`):** Verified BeamNG 0.41 spatial audio (`beamng/audio.py` — `forestData.audioSFX.json`, `ribbonData.audioSFX.json`, `SFXEmitter`), `rusng_37` Russian license plates, OSM `route=bus` → `buslines/`, optional traffic/event schedule (`urban/living_world.py`).
  - **T3-3 (`22f7744`, `23c2690`):** `WorldFeatureIR` + `RoadNetworkIR` delivery facilities (`rusng_deliveries.{facilities,sites}.json`), procedural `taxi`/`delivery`/`rally`/`speed_traps`, and **Russian PDD Driving School** (`driving_school.json` + `rusng<Pascal>DrivingSchool.lua`).
  - **T4-2 (`3784ef1`):** Opt-in (`enabled: false` default) Physics LOD interactive environment (`interactive/`, `docs/research/interactive_environment_prototype.md`).
  - **CLI `--overlay` (`a2331d1`):** Repeatable `--overlay <yaml>` deep-merge support in `ProjectConfig.load()` + `external_assets.manifest` resolution (`configs/local_ccd.yaml` verified cleanly with `--json info`).

### Wave 5–6 Live BeamNG `0.41.0.0.332972` Results (`.scratch/wave5_qa/`)

| Pass | Key Verified Metrics | Verdict |
|---|---|---|
| **`rusng_stream_proto` v2** (`ca69693`, `docs/research/seamless_streaming_prototype.md`) | `25/25` 0.41 APIs true; `0` loading screens; auto-deployed `rusngStreamProto.lua`; **Q2 Floating Origin `setClusterPosRelRot(-1)`**: `2000 m` shift, `0` vel/dmg delta, **`2.40 ms` hitch**; **Q4 `map.reset`**: **`ok=true`**, `navSeamConnected=true`, `81` nodes, `1,444.3 ms` (`0` `rusngStreamProto` errors); **Q5 10-cycle soak**: RAM **`+0.09 MiB`**, VRAM `+33.0 MiB` (`3,237→3,270 MiB`), `0` buffer budget errors; **Q1 `importMaps`**: **`34,535.0 ms`** (`reloadCollision = 511.6 ms`) | **Q2/Q4/Q5 PASS · Q1 sync `importMaps` = empirical BLOCKER** (use Option B/C async/chunked surfaces for full Oblast) |
| **`ivanovo_city_slice` Wave 5** (public) | `10/10 validate`; `wall_load = 75.29 s` (`world_ready = 74.32 s`); **`audio_error_count = 0`**, `missing_resource = 0`; solo **`144.67 / 116.25 FPS`** (`4,634–4,914 MiB` VRAM), traffic6 **`137.33 / 105.70 FPS`** (`4,912 MiB`); Companion HTTP `/api/route` (`Lenina`): **`HTTP 200, ok=true, 2,287.2 m, 136.6 s, 70 steps`** | **PASS** *(pre-`23c2690` run missed `DrivingSchool` due to `Mapping` import — fixed & verified live on `golden_sector` below)* |
| **`ivanovo_golden_sector` Wave 5** (`23c2690`) | `build = 224.5 s` (`0` `gameplay export failed`); `wall_load = 35.91 s` (`world_ready = 27.98 s`); **`DrivingSchool` `ext_loaded=true` (`scenarios_ok=true`, `scenario_count=2`)**, **`Night` `night_snapshot.loaded=true`** *(post-D4 open item FIXED)*, `Fuel` `true`, `Navigation` `true`; **`audio_error_count = 0`, `0` unexpected RusNG errors**; solo `155.59 / 46.04 FPS`, `3,962 MiB` VRAM | **PASS** |
| **`ivanovo_shuya_v2` Warm Load** | **`wall_load = 73.70 s`** (down from **`301.71 s`** cold → **`4.09×` speedup!**), `world_ready = 60.78 s`, `TSStatic` `4,163` in **`20.45 s`** (vs `240.7 s` cold), `DecalRoad` `81,246` in `9.40 s`, `Forest` `320k` in `1.19 s`, `audio_error_count = 0` | **PASS** |
| **Regional Validation (6/6 Oblast Cities)** (`4bebd74`, [`regional_validation.md`](research/regional_validation.md)) | **Kineshma (`87.4 km`), Teikovo (`30.9 km`), Vichuga (`62.6 km`), Plyos (`60.6 km`), Palekh (`58.0 km`), Yuryevets (`134.1 km`)** — all **`10/10 validate, 0 warnings, 0 crashes, 0 Z=0 rails`**; skipped-building mystery 100% matched to `±250 m` extraction halo (`clip_bounds` vs `bld_bounds`, zero unintended water/slope drops) | **6/6 PASS** |
| **Residual `DecalRoad` & CBV Forensic Audit** (`8f1978c`) | `81,246/81,246` JSON `DecalRoad`s verified finite (`nonfinite=0, dup<1mm=0, bad_width=0`). Both errors (`way488516208_0`, `way488516208_0_mark_1_2`) are `overObjects:true` triggering internal BeamNG 0.41 BVH `inf/-nan` projection; 2 CBV warnings hit D3D12 hard caps (`8191` prim / `8192` mat CBVs) on the single static 33 km map | **Root cause confirmed** (permanent fix = Tier 5 sector streaming) |

### Current Honest Open Items (Post Wave 5–6)

1. **`rusng_stream_proto` Q1 (`TerrainBlock:importMaps` = `32.5–34.5 s`):** Synchronous runtime terrain map replacement cannot run mid-drive on BeamNG 0.41. Tier 5 full Oblast streaming must switch to **Option B/C** (chunked/async ground meshes + `Colmesh-1` road ribbons, or background tile preparation).
2. **`ivanovo_shuya_v2` `121` `road_col_*.dae` invalid detail errors** on the pre-`68a510b` deployed build (fixed & unit-tested via `nulldetail4` in `68a510b`; clears on next full 33 km rebuild).
3. **`ivanovo_shuya_v2` `2` `DecalRoad` `overObjects` BVH errors & `2` CBV cap warnings** (`8191`/`8192` D3D12 limit on single 33 km static level; cleared by Tier 5 streaming).
4. **`ivanovo_city_slice` needs next rebuild** to pick up `23c2690` (`Mapping` import) so `DrivingSchool` emits there too (already verified live on `ivanovo_golden_sector`).
5. **Local CCD hybrid visual benchmark drive** (`-c configs/ivanovo_city_slice.yaml --overlay configs/local_ccd.yaml`) parsed cleanly (`exit 0`), not yet live-benchmarked in BeamNG.
6. **`2560×1440`** remains **`NOT_TESTED`** (physical `1920×1080` monitor cap).
7. **Narrow `4 m` diagonal outer edges** (`-3/+3 m` single `GRASS` wheel) remain unchanged; `R152` diagonal highway is `100% ASPHALT`.

---

## BeamNG 0.41 Quality Overhaul & 22-Section Modernization (`68a510b`)

Executed via autonomous `/swarm` across Waves 0–4 + live 0.41 QA/fix passes (`f32eb34`..`68a510b`) on **AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 32 GB RAM**, **BeamNG.drive `0.41.0.0.332972` D3D12** (`1920×1080`, paired BEFORE in `.scratch/baseline/` vs AFTER in `.scratch/after/`).

- **Offline test suite (`pytest -m "not network"`):** **`1,264` collected** — full run on `68a510b` yielded `1,262` passed (`203.06 s`) and `2` stale assertions from intentional `shuya_v2` perf commits (`d808884` `chunk_size_m=1500.0`, `4d44178` `grid_step_m=10.0`), both updated and re-verified (`38/38` passed in `test_build_offline.py` + `test_urban_dressing.py`).
- **Scope delivered:** 6-tier / 22-section [`ROADMAP.md`](ROADMAP.md), [`BACKLOG.md`](BACKLOG.md), [`beamng_041_audit.md`](research/beamng_041_audit.md); BeamNG 0.41 atmosphere/6 weather presets + solar night Lua controller + `seasons.py` (`Snow Anywhere`/North Cascades); Railway System V2 (`1520 mm`, LOD0/1, `Colmesh-1`, bridges, flush crossings, catenary); Water/Forest/GroundCover & `SpatialKeepoutIndex`; PDD V2 (`1.3`, matte glare-free paint, `5.15.1/5.15.2`, Г-/П-gantries, `1.34.1–1.34.3`, OSM trolleybus catenary); bounded `RoadVerge` & `hybrid_ribbon` `Colmesh-1`; AZS suppression & native 0.41 refueling (`facilities/rusng_fuel.facilities.json`) + block-level OSM courtyards; Russian Architecture V2 + modular Orthodox churches (non-Orthodox tag guard) + `_g0.._g5` night windows; hybrid local CCD pipeline (`ccd_n2.py` `.tga.dds`/`DiffMap2`/`MatDiffuse` fix, gitignored `configs/local_ccd.yaml`, `32` groups / `66` `.n2`, `0` missing); `DecalRoad` IR sync + `navgraph.py` v2 + `WorldFeatureIR`; `OverrideStore` + offline Leaflet `world_inspector.py`; Quality Presets; camelCase 0.41 Lua extensions (`M.onExtensionLoaded = M.load`); `shuya_v2` coarse chunking & geometry slimming clearing the 4.0 GB bindless byte arena cap; `nulldetail4` collider fix (`68a510b`).

### Live BEFORE vs AFTER (`BeamNG.drive 0.41.0.0.332972`, `1920×1080 D3D12`)

> FPS below uses `frame_dt_stats` (`fps_avg_exact / fps_1pct_low_exact`). Where `frame_dt_stats` is `None` (static `night_pose_perf`), sampled `telemetry` `fps_avg / fps_1pct_low` is explicitly labeled `(tel)`. Binary `MiB` and decimal `MB` are labeled explicitly.

| Metric | `ivanovo_golden_sector` BEFORE → AFTER (`edb57bc`) | `ivanovo_city_slice` v2 BEFORE → AFTER (`e753a49`) | `ivanovo_shuya_v2` final BEFORE → AFTER (`79445c5`) |
|---|---|---|---|
| `validate --beamng` | `10/10` | `10/10` | `10/10` |
| Wall load / `world_ready_s` | `53.06 / 36.50 s` → **`47.21 / 43.90 s`** | `73.63 / 64.26 s` → `113.01 / 97.73 s` | `114.23 / 102.21 s` → `301.71 / 285.51 s` *(open delta)* |
| Solo drive FPS (avg / 1% low) | `197.10 / 179.44` → `182.09 / 167.43` (`dmg 2338.5→1715.8`) | `174.35 / 70.91` (`21` hitches) → **`165.71 / 124.94` (`0` hitches, `dmg=0`)** | `133.09 / 91.48` → **`153.16 / 105.41` (`+15.1%`, `0` hitches, `dmg=0`)** |
| Stock Traffic FPS (avg / 1% low) | `173.80 / 142.01` → `160.15 / 146.10` (`5/5`) | `157.20 / 125.07` → `145.38 / 137.22` (`6/6`) | `71.33 / 53.16` (`5/6` moving) → **`82.48 / 72.12` (`+15.6% / +35.7%`, `6/6` moving)** |
| Night pose FPS `(tel)` | `29.97 / 29.75` *(DWM cap)* → **`191.16 / 132.34`** | `239.23 / 212.49` → **`258.40 / 194.04`** | `250.58 / 170.33` → `153.35 / 172.21` |
| Peak NV VRAM (`MiB`) | `4,941` → **`4,107`** | `5,872` → **`5,197`** | `9,491` → **`8,981` (`-510 MiB`)** |
| Process RAM peak (`MiB`) | `4,029.3` → `4,025.7` (solo) | `5,246.7` → `5,761.8` (solo) | `12,035.5` → `11,898.1` (solo) |
| Static / Physics collision (`MB`) | `123.35 / 102.96` → `122.87 / 102.63` | `55.33 / 46.38` → `58.99 / 49.44` | `385.43 / 319.88` → `424.60 / 354.64` |
| Rail chunks above ground | `0 / 0` | `8` underground → **`18 / 18` above** | `71` underground → **`46 / 46` above** |
| Native AZS (`gasStations` / `POIs`) | `0` → **`3 / 3`** (`ext_loaded=True`) | `0` → **`11 / 11`** (`ext_loaded=True`) | `0` → **`74 / 74`** (`ext_loaded=True`) |
| Night controller (`night_snapshot`) | `loaded=False` *(pre-D4 `df7b3f7`)* | **`loaded=True`** (`712/712` win, `42` globes, `267/573` lights) | **`loaded=True`** (`510/510` win, `696` globes, `799/2349` lights) |
| Solo wheel `groundModel` | `N/A` → `ASPHALT:48, CONCRETE:20, GRASS:20` | `ASPHALT:68, GRASS:12` → **`ASPHALT:76, GRASS:2, GRAVEL:8, SAND:2`** | `ASPHALT:55, GRAVEL:32, id_-1:1` → `ASPHALT:56, GRAVEL:31, id_-1:1` |
| `art/shapes` / `rusng_navigation.json` | nav `14.21 MiB` | nav **`9.14 MiB`** (`9.58 MB`, `-85.7%` vs `66.87 MB`) | **`3,454.7 MiB`** on disk (down from `~7.5+ GB`); nav `58.03 MiB` (`60.84 MB`) |
| `level_error_lines` / `dr_batch_err` | `1 / 0` (`import_tex=0`) | `1 / 0` (`import_tex=0`) | `124* / 2` (`0` bindless arena errors, `import_tex=0`) |

*\*`124` level errors on `after_ivanovo_shuya_v2_final.json` are pre-`68a510b` `SceneStaticManager::_rebuildNodes| Shape with invalid detail levels` on `road_colliders/*.dae`; fixed & unit-tested in `68a510b` (`nulldetail4` node).*

### Regional Validation & Wave 4 Prototypes

- **Regional Validation ([`regional_validation.md`](research/regional_validation.md), `e6c684d`):** Built & passed `validate --beamng` **`10/10` (`0` warnings, `0` crashes, `0` `Z=0` rails)** on 3 new cities up to `87.4 km` from TM origin: **Kineshma** (`27` rails, `5` AZS), **Teikovo** (`15` rails, `2` AZS), **Vichuga** (`15` rails, `2` AZS). Noted `27.4%` Kineshma / `17.2%` Vichuga vs `2.8%` Teikovo skipped buildings for future riverfront/border audit.
- **Living Windows Prototype ([`living_windows_prototype.md`](research/living_windows_prototype.md), `56c5852`):** Read-only audit of BeamNG 0.41 HLSL shaders confirmed `parallaxInfo` is unused (no safe custom shader hook without core overrides). Implemented offline recessed 3D `room_box` prototype (`buildings/interiors_proto.py`, 8 deterministic Russian room variants, `6/6` pytest).
- **Seamless 1:1 Streaming Prototype ([`seamless_streaming_prototype.md`](research/seamless_streaming_prototype.md), `f49e41c`):** Researched `TecnaGamer/BeamNG.Earth` (portal Variant A rejected). Implemented pure-Python `src/ivanovo2beam/streaming/` (`SectorLRUCache`, `plan_prefetch`, `FloatingOrigin`, IEEE-754 `float32_ulp` checks; `17/17` pytest). Live 2-sector BeamNG 0.41 probe remains future Tier 5 work.
- **World Inspector & Overrides (`eea25e2`):** Persistent `OverrideStore` with license/scrape guard and `affected_chunks` + offline HTML/Leaflet `scripts/world_inspector.py` (`6/6` pytest).

### Honest Open Deltas

1. `ivanovo_shuya_v2` `124` `SceneStaticManager::_rebuildNodes` errors in `after_ivanovo_shuya_v2_final.json` are pre-`68a510b`; requires next full `shuya_v2` rebuild + live run to confirm `0` in `beamng.log`.
2. `ivanovo_shuya_v2` retains `2` `DecalRoad` batch / bindless CBV warnings (`0` bindless byte arena errors after `79445c5`).
3. `ivanovo_shuya_v2` load time increased `114.23 s → 301.71 s` (`285.51 s` `world_ready_s`) due to expanded 3D urban/building/rail/trolleybus meshes; binary `.cdae` & Tier 5 sector streaming address this long-term.
4. Narrow `4 m` diagonal streets (`1-ya Nagornaya`, `Shuya historic`) still show a single `GRASS` wheel on the outer `-3 m / +3 m` cross-section offset (`R152` diagonal highway is `100% ASPHALT` across all offsets; `city_slice` solo drive cut `GRASS` contacts `12 → 2`).
5. `ivanovo_golden_sector` AFTER capture ran at `edb57bc` (prior to D4 `df7b3f7` `M.onExtensionLoaded = M.load`), so `night_snapshot.loaded=False` there (verified `True` on `city_slice` v2 and `shuya_v2` final).
6. Local CCD hybrid profile (`configs/local_ccd.yaml`) was smoke-verified offline (`32` groups / `66` `.n2`, `0` missing, `0` git leaks); a dedicated live CCD-profile visual benchmark drive was not separately run.
7. `2560×1440` remains **`NOT_TESTED`** (physical `1920×1080` monitor cap).

---

## Verification & Quality Gates

| Check | Result | Notes |
|---|---|---|
| Offline test suite (`pytest -m "not network"`) | **1,080 passed, 0 failed (`75be232`)** | Verified on `75be232`: System Python (`1,063` passed across `tests/ -m "not network" --ignore=tests/test_assets.py`) + `.venv` (`17` passed in `tests/test_assets.py`) |
| **City Realism V2 & Core Defect Overhaul (`75be232` `ivanovo_shuya_v2`, `1cc32c2` `ivanovo_city_slice` & `ivanovo_golden_sector`)** | **Verified (`10/10` validate on all 3 levels, `all_passed: true` defect audit)** | **`ivanovo_shuya_v2` (`75be232`)**: `10/10` validate (`0` warnings), `p1_clusters=0` (`340` P.1 vs `514`), `unsupportedSchemes=0` (vs `111`), **Core Ivanovo `42.45 stems/ha`** (`25,386` woody stems / `598 ha`, `11.5×` vs `3.7/ha`), **`17,212` OSM fences** (`4.86×` vs `3,544`), `min_surface_decal_bias=0.015`, `320k` forest items, `12`-pose audit **`167.04 FPS` avg / `98.18` 1% low** (`79.45 s` warm load), P9 zones **`191.35–215.40 FPS` exact (`0` hitches)**, corridor drive FE **`135.27 FPS`** (`0` hitches) / SS **`142.07 FPS`** (`7,442.8 MiB` DXGI). **`ivanovo_city_slice` (`1cc32c2`, `1.0 m`)**: `10/10` validate, **`0` level/DecalRoad errors**, `60.47 stems/ha`, `0.0` damage across all 3 previously broken collision spots (`ul. 8 Marta`, `ul. Zhideleva`, `Sheremetevsky N`), uncapped `160.05 FPS` (`062dd11`). **`ivanovo_golden_sector` (`1cc32c2`)**: `10/10` validate, **`0` errors**, `two_way_drive` **`all_reached_target=true`, `max_damage_sum=0.0`** (down from `4429.85`). **Honest remaining deltas**: 1 residual multi-slice bridge marking overflow (`way488516208_0_mark_1_2` `m_line_white_discontinue`, down from `16`); Leg 9 Uvod bridge AI veer on `shuya_v2` corridor drive (`12/15` reached, Legs 1–8 & 13–15 `0.0` damage); `city_realism_v2_regimes.json` captured under unfocused 30 FPS DWM cap (`cpu 8.2–10.2 ms`, `gpu 5.53 ms`); `2560×1440` `NOT_TESTED` ([gallery](benchmarks/gallery/city_realism_v2/), [`rusng_ivanovo_inventory.md`](audit/rusng_ivanovo_inventory.md)) |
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

## City Realism V2 & Core Defect Overhaul (`75be232` / `1cc32c2`) vs Pre-Fix Baseline (`5e4026e`)

Full cross-level visual and engineering closeout addressing playtest defects across signals, streetlights, markings, road/terrain edges, urban tree canopy, fences, АЗС, storefronts, and bridge/urban collisions ([`city_realism_v2_shuya_audit.json`](benchmarks/city_realism_v2_shuya_audit.json), [`city_realism_v2_shuya_p9.json`](benchmarks/city_realism_v2_shuya_p9.json), [`city_realism_v2_corridor_drive.json`](benchmarks/city_realism_v2_corridor_drive.json), [`city_realism_v2_city_slice_audit.json`](benchmarks/city_realism_v2_city_slice_audit.json), [`city_realism_v2_golden_sector_two_way.json`](benchmarks/city_realism_v2_golden_sector_two_way.json)):

| Metric | Pre-Fix (`5e4026e` `ivanovo_shuya_v2`) | City Realism V2 (`75be232` `ivanovo_shuya_v2` / `1cc32c2` slices) | Status |
|---|---|---|---|
| Offline pytest suite | Passed | **`1,080 passed, 0 failed`** | **PASS** |
| `validate --beamng` (all 3 levels) | `10/10` | **`10/10` (`0` warnings) on `shuya_v2`, `city_slice`, `golden_sector`** | **PASS** |
| Pedestrian signal `P.1` clusters (`>2` within `10 m`) | Multiple 4-pole clusters (`514` P.1) | **`0` clusters** (`340` P.1 globally deduplicated; `rotationMatrix` transposed) | **FIXED** |
| `unsupportedSchemes` in `signals.json` | `111` | **`0`** (clean BeamNG-native 2–3-phase cycles + muted galvanized rear) | **FIXED** |
| Core Ivanovo woody canopy density (`598 ha`) | `3.7 stems/ha` | **`42.45 stems/ha`** (`25,386` woody stems, `320k` total forest; `60.47/ha` on `1 m` slice) | **+11.5× FIXED** |
| Real OSM fences restored (`ivanovo_shuya_v2`) | `3,544` (private houses only) | **`17,212`** (`ПО-2`, parks/schools, courtyards, private yards) | **+4.86× FIXED** |
| Ground `DecalRoad` `min_surface_decal_bias` | `0.0015–0.005` (terrain poke-through) | **`0.015`** (`18,688` ground surfaces; `0.034/0.040` markings; `0` `4 m` gravel teeth) | **FIXED** |
| `beamng.log` errors (`city_slice` / `golden_sector` / `shuya_v2`) | `0` / `0` / `0–16` | **`0` / `0` / `1`** (`way488516208_0_mark_1_2` residual multi-slice bridge marking) | **1 residual on `shuya_v2`** |
| Previously broken collision spots (`8 Marta`, `Zhideleva`, `Sheremetevsky N`, `golden_sector`) | `4429.85`–`394.9M` damage | **`damage_sum = 0.0`** on all 4 verified drives | **FIXED** |
| Live FPS (`shuya_v2` 12-pose audit / P9 zones / corridor FE & SS) | `102.9–116.4 FPS` | **`167.04 FPS`** (`98.18` 1% low) / **`191.4–215.4 FPS` (`0` hitches)** / **`135.3` FE & `142.1` SS** | **PASS (`7,443 MiB` DXGI)** |
| `shuya_v2` 15-leg corridor drive (`2.78 km`) | `14/15`, `damage=0.0` | `12/15` reached — Legs 1–8 & 13–15 **`0.0` damage**; Leg 9 AI veered off Uvod bridge (`1.56M`) | **Honest open item** |

See the 11-shot curated 1080p gallery in [`docs/benchmarks/gallery/city_realism_v2/`](benchmarks/gallery/city_realism_v2/).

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
- **Next Engineering Follow-Ups:** (1) Eliminate the 1 residual multi-slice bridge marking overflow (`way488516208_0_mark_1_2` `m_line_white_discontinue`) on `ivanovo_shuya_v2`; (2) Investigate the Leg 9 AI navgraph veer on the Uvod river bridge north of Pl. Revolyutsii (`y~144`) in `city_realism_v2_corridor_drive.json` and re-capture `phase_b_regimes` with desktop foreground focus; (3) Implement AI red-light compliance & traffic inside Phase 6 AI Traffic; (4) Re-test on native `2560×1440` hardware to resolve `NOT_TESTED`.
