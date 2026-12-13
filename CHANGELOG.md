# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions are assigned by what actually works, not by schedule. A version number
that claims a capability the project does not have would be worse than no
release at all.

## [Unreleased]

### Changed (RusNG Rebranding)
- **Rebranded project publicly to `RusNG — Russian World Generator`** with Ivanovo Oblast designated as the first regional profile:
  - Added minimal original SVG visual identity assets ([`docs/assets/rusng_logo.svg`](docs/assets/rusng_logo.svg), [`docs/assets/rusng_banner.svg`](docs/assets/rusng_banner.svg)) and [`docs/migration_rusng.md`](docs/migration_rusng.md) preserving `ivanovo2beam` internal package, configs, QA scripts, caches, and level IDs (`pre-rusng-458e4e7` rollback tag).
  - Updated `README.md`, `docs/ROADMAP.md`, `docs/STATUS.md`, `docs/architecture.md`, `docs/performance.md`, `pyproject.toml` (adding `rusng` CLI script alongside `ivanovo2beam`), and user-facing `LEVEL_METADATA` titles in `src/ivanovo2beam/beamng/level.py`.

### Added
- **Urban Corridor Fabric, Sidewalk Hardscape Masking & Conflict-Free N-Phase Signals (`1a46f5b` → `5e4026e`)**:
  - **Sidewalk & Hardscape Terrain/Vegetation Masking (`1a46f5b`, `terrain/builder.py`, `vegetation/groundcover.py`, `vegetation/forest.py`, `build.py`)**: Removed `DryGrass` bleed in `_apply_urban_grounding`, added `stamp_urban_hardscape_layers` (stamping padded `Concrete` and `Asphalt_worn` without overwriting `Asphalt` carriageways), enforced `EXCLUDED_TERRAIN_LAYERS` + `UrbanTurf <= 0.09 m` / `Grass <= 0.12 m` across all 8 `GroundCover` layers, and added `+0.8 m` `urban_hardscape_geoms` keepouts in `forest.py`.
  - **Coherent Urban Corridor Fabric (`d56253e`, `8aa4b91`, `393d494`, `5e4026e`, `urban/dressing.py`, `roads/props.py`, `build.py`)**: Preserved T-junction outer sidewalk continuity (eliminating the 16 m Golden Sector gap), added Bezier corner fillets (`1..18 m`), `1.5 m` tapered end ramps (`gz + 0.015 m`) + `0.5 m` tactile strips near crosswalks, multi-entrance walkways (`<= 35 m`), `3.6 m` apartment courtyard drives, `5.0×10.0 m` parking bays, `<= 22 m` bus connectors + steel/glass shelters (`Colmesh-1` on columns only), removed duplicate `bus_stop` emissions in `roads/props.py` (`s_busstop_it = 0` on `5e4026e`), fixed per-face planar UVs on АЗС kiosk/canopy (`5e4026e`), suppressed duplicate `amenity=fuel`+`building` boxes (`8aa4b91`), and added `16 m` spatial-grid parking/KDTree lookup optimizations (`393d494`).
  - **Conflict-Free N-Phase Signal Export & Staggering (`2d4bedd`, `fdeeecf`, `roads/junctions.py`)**: Kept un-arrowed `T.1` approaches atomic, eliminated 3-phase slot compression (`2..7+` phases supported), preserved multi-phase `phase_indices` via phase-0 controllers, staggered `202` controllers across `14` sequences (`<= 16`), documented BeamNG 0.40 `useCurrentLane=false` cases in `unsupportedSchemes` (`111` entries), and added `verify_native_signals_export` (`0` vehicle/clearance/pedestrian conflicts across `3,170` intervals in `ivanovo_shuya_v2` and `20` in `ivanovo_golden_sector`).
  - **Controlled Ablation, Belasco Urban Reference & Phase B2 QA (`scripts/qa_urban_corridor.py`, `scripts/qa_road_system.py`, `docs/benchmarks/`)**: Measured cold vs warm signal cost (`A_warm` `102.88 FPS` SS vs `B_warm_recheck` `101.40 FPS`, `+0.87 ms` Lua; cold load `+34.32 s`), stock `west_coast_usa` Belasco City (`52.97 s` load, `113.53` FE / `98.37` SS FPS), 6 locked BEFORE/AFTER pairs ([`docs/benchmarks/gallery/urban_corridor_v1/`](docs/benchmarks/gallery/urban_corridor_v1/)), `two_way_drive` (`393d494`, `all_reached_target=true` on both levels), **`2.774 km` `urban_corridor_drive` (`5e4026e`, `damage_sum=0.0`, `14/15` reached, SS `105.54 FPS` / `0` hitches)**, live `2phase` (`8`), `3phase` (`7`), & `4plus_phase` (`8`) signal transitions, and clean-GPU `phase_b_regimes` (`0` hitches across all 4 regimes, SS `76.28` / `92.80` / `118.40` / `107.30 FPS`). Honest unclosed deltas documented in [`docs/audit/rusng_ivanovo_inventory.md`](docs/audit/rusng_ivanovo_inventory.md): BeamNG 0.40 `drive_to` AI ignored RED (`71.39 km/h` red run vs `72.37 km/h` green), `rural_p152` `nv=8,275 MiB` (`>8,192`), 3 alternate-route collision points (`8 Marta` bridge, `Zhideleva`, `Sheremetevsky N`), and `2560×1440` `NOT_TESTED`.
- **Russian Road System V1 & Coherent City Pipeline (`ae91f87` → `9d9a681`)**:
  - **Universal Semantic Road Model (`roads/semantics.py`, `roads/junctions.py`)**: Engine-neutral `RoadNetworkIR` / `TrafficRuleIR` with multi-source confidence tiers, turn/lane topology, intersection conflict groups, and export to BeamNG `settings/trafficSignals.json` + `signals/traffic_interface.json` + `urban_interface.json`.
  - **Procedural GOST Markings & Cyrillic Signage (`roads/markings.py`, `roads/signage.py`, `roads/materials.py`, `roads/props.py`)**: Full GOST taxons (`1.1..1.23.1`, upright `1.18` lane arrows & `А` bus stencils, harmonized urban street asphalt surfaces), dynamic Cyrillic P5 destination/street atlases (`6.10.2` offset cleanly outside sidewalks), galvanized sign backs, `Colmesh-1` props, lightweight sagging overhead wires, and `2,654` warm downward `SpotLight` streetlights (`STREETLIGHT_SPOT_SPACING_M = 64.0`, `nightEmissive="1"`).
  - **Dynamic Traffic Signals & Zero Bridge-Marking Errors (`roads/junctions.py`, `roads/markings.py`, `3fb0cd2`)**: Fixed signal `TSStatic`s (`dynamic=True`, `useInstanceRenderData=False`) on a 3-sequence shared pool (`14` controllers / `846` instances) for live GPU lens transitions, and omitted outer bridge edge decals so `SceneStaticDecalRoadManager` `inf` errors dropped **`16 → 0`**.
  - **Coherent Urban Hardscape & Ecological Greenery (`urban/dressing.py`, `terrain/builder.py`, `vegetation/`)**: `758` chunked urban dressing groups with `-0.20 m` concrete curb gutters (eliminating grass gaps), mid-width `gz_mid` sidewalk sampling + `UrbanTurf` grass cap (`0.05–0.10 m`), dropped curbs, bus-stop pads, quad pedestrian crosswalk guardrails, courtyard aprons/walkways, procedural `amenity=fuel` АЗС, Phase 2 mid-way T-junction terrain pinning (`17c5ace`, eliminating the `(8033.0, -8332.9)` cliff -> `damage_sum=0`), and urban `natural=tree` / `tree_row` extraction (`min_urban_share=0.25`, `DryGrass` excluded from `gc_low_scrub`).
  - **Live D3D12 Verification (`1920×1080 Ultra DLSS`, `scripts/qa_road_system.py`)**:
    - `ivanovo_golden_sector` (`17c5ace`): **`10/10` validate, ALL gates PASS** (`36.57 s` `world_ready_s`, `0` level/DecalRoad/Bounds errors, `two_way_drive` `fwd` & `rev` `damage_sum=0`, `145.37 FPS` night drive, clean sidewalk closeup).
    - `ivanovo_shuya_v2` (`9d9a681`, `docs/benchmarks/ivanovo_shuya_v2_road_system_live_final_comparison.json`): **`10/10` validate, 7/8 automated gates PASS** — **`0`** level / `SceneStaticDecalRoadManager` / bridge errors (`16 → 0`), **`0`** post-warmup hitches across all 6 P9 zones (`116.44–196.96 FPS`) and stabilization regimes, Urban Shuya **`126.90 FPS` (`91.41%`)** PASS, Rural Р152 **`107.84 FPS` (`85.72%`)** PASS, DXGI VRAM peak **`5,260.4 MiB`** (< stock `west_coast_usa` `5,787 MiB`; `nvidia-smi` `7,981 MiB` `<= 8,192`), `4` live Lua signal transitions with RED→GREEN→RED visual confirmation, `209.84 FPS` night test (`damage_sum=0`), `two_way_drive` `damage_sum=0`. Honest remaining delta: `urban_ivanovo_fps_retention` measured **`100.20 FPS` (`73.69%`)** vs `>= 85%` target (`2560×1440`: `NOT_TESTED`; BeamNG AI obedience deferred to Phase 6). See [`docs/audit/rusng_ivanovo_inventory.md`](docs/audit/rusng_ivanovo_inventory.md) and [`docs/benchmarks/gallery/road_system_v1/`](docs/benchmarks/gallery/road_system_v1/).
- **Russian Architecture V1 — Procedural Buildings, PBR Atlases, Private-Sector Fences & Universal External Asset Import (`b8025a2` → `93f4635`)**:
  - **Architectural Research & 4 Visual Reference Zones ([`docs/research/russian_architecture.md`](docs/research/russian_architecture.md))**: Full census of cached OSM corridor (`42,114` extracted / `41,569` in-bounds footprints, showing `max_buildings=12000` dropped `71.5%` including `94.9%` of private houses), Russian architectural grammar spec, and 4 verified `500 × 500 m` visual benchmark zones (`golden_sector_private`, `ivanovo_multistory`, `shuya_historic_lowrise`, `industrial_textile_warehouse`).
  - **Russian Architectural PBR Material & Atlas Library (`src/ivanovo2beam/buildings/materials.py`)**: 20 BeamNG Material v1.5 materials (`12` free-tiling wall/plinth/yard maps, `5` roof materials, plus shared `bld_atlas_facade` [windows/carved *nalichniki*/doors/balconies/trims], `bld_atlas_strips` [8 multi-storey LOD1 strips], and `bld_atlas_fence` [picket cutout, `profnastil`, concrete `PO-2`, gates/wickets]) synthesized deterministically with muted realistic Central Russian tones and zero `WarningMaterial`.
  - **OSM-Faithful Procedural Grammar & Private-Sector Yards (`src/ivanovo2beam/buildings/grammar.py`, `footprints.py`, `mesh.py`, `fences.py`, `export.py`)**: Deterministic 12-typology grammar (`izba_wood`, `house_brick`, `khrushchevka_brick`, `khrushchevka_panel`, `brezhnevka_panel`, `commercial_retail`, `industrial_mill`, `industrial_warehouse`, `civic_soviet`, `church`, `garage`, `shed`), `landuse` disambiguation for `building=yes`, `3-tier` Collada LODs (`900/320/18`, `nulldetail6`) collapsed to `<= 19` material batches per `750 m` chunk (`7.86M` visual tris, `623.45 MiB` DAE across `31,985` buildings), `Colmesh-1` prism colliders, and OSM + procedural yard fences/gates strictly clipped from road corridors.
  - **Universal External Asset Import & Geo-Pinned Replacement (`src/ivanovo2beam/assets/`, `configs/asset_manifest.example.yaml`, `tests/test_assets.py`)**: Simulator-neutral `ExternalAssetIR` with X-Plane OBJ8 / DSF / COLLADA / clean-room CCD `.nvx2`+`.n2` importers, WGS84→TM geo-pinning (`auto_osm_obb`, `terrain_max_corner` skirts), pre-chunk OSM ID/polygon suppression, multi-tier LODs, `Colmesh-1` proxies, BC7/PNG cooking, `_LIT` emissive materials, standalone CC0 pilot fixture, and `proprietary_local_only` redistribution gate tested locally against `UUBI_Ivanovo` (`terminal.obj`, `tower.obj`, `ivcity`) inside gitignored `assets_external/`.
  - **P0 Fixes & `corridor_aware` Scaling (`roads/build.py`, `roads/bridges.py`, `terrain/builder.py`, `build.py`, `config.py`, `configs/ivanovo_shuya_v2.yaml`)**: Eliminated `way493492348` vertical sag (`damageSum = 0` at `(3910.96, -3875.09)`), eliminated all `19` `road_asphalt_2lane` (`way488516208`) `SceneStaticDecalRoadManager` errors (plus follow-up `improvedSpline=False` fix on bridge child markings), fixed `EDGE_GRASS_RENDER_PRIORITY = 25` (below surfaces), padded coarse `4.0 m` paved `Asphalt` physics (`in_cw`), and scaled `ivanovo_shuya_v2` building coverage from `28.85% -> 76.94%` (`31,985 / 41,591`) via `corridor_aware` selection.
  - **Live D3D12 Architecture V1 QA (`93f4635`, `scripts/qa_arch_benchmark.py`, `docs/benchmarks/`)**: `135.98 FPS` Urban Ivanovo (`136.4%` vs `b8025a2`), `138.82 FPS` Urban Shuya (`124.9%`), `125.81 FPS` Rural Р152 (`118.1%`), `183.55–194.23 FPS` across 4 visual zones (`0` spin hitches), `4,270 MiB` DXGI VRAM peak, and `136.55 / 118.96 FPS` on `ivanovo_golden_sector` (`damageSum = 0`, `0` errors).
- **33 km Corridor Stabilization, Optimization & Continuous Round-Trip QA (`9f0fc11` → `7985014`)**:
  - **Live Before → After D3D12 Benchmarks (`docs/benchmarks/{stabilization_before,stabilization_after,golden_sector_v2_regression}.json`, `scripts/qa_scaling_experiment.py`)**:
    - Urban Ivanovo: `45.65 / 36.61 FPS` → **`99.72 / 80.04 FPS`** (`+118.4%`); Urban Shuya: `47.73 / 38.82 FPS` → **`111.16 / 88.18 FPS`** (`+132.9%`); Rural Р152: `50.99 / 39.13 FPS` → **`106.53 / 87.62 FPS`** (`+108.9%`).
    - 720° fast camera-spin stress test: **`166.40 FPS`** avg / **`115.65`** 1% low (`8.73 ms` max) in Urban Ivanovo and **`159.99 FPS`** avg / **`119.14`** 1% low (`8.52 ms` max) in Forest Corridor with **`0` hitches `> 33 ms`**.
    - Cold load time `91.38 s` → **`64.30 s`** (`-29.6%`); static collision `735.64 MB` (`18.01M` tris) → **`166.66 MB`** (`4.10M` tris, **`-77.3%`**); physics memory `618.46 MB` → **`140.78 MB`** (`-77.2%`); `Bounds collision not supported` errors **`0`** (from `1,001`); `SceneStaticDecalRoadManager` batch warnings `38` → **`19`** (`0` in Golden Sector V2).
    - **Continuous unbroken 5-leg round-trip (`59.646 km`, Ivanovo → Kokhma → Kitovo → Shuya → Kokhma → Ivanovo)**: **`5/5` `reached_target = true`** at **`113.19 FPS`** avg / **`91.67`** 1% low (`0` new damage on legs 2/3/4 and clean twin-bridge portal crossings; minor `way493492348` `10.8%` sag scrape on `rt_1/5`).
    - **Golden Sector V2 Regression (`7985014`)**: `142.88 FPS` avg / `105.77 FPS` 1% low (`4,700 MiB` VRAM, `35.81 s` cold load, `0` level errors, `damageSum = 0` over `1.986 km`).
  - **Level Picker Metadata, Real Previews & Cleanup (`beamng/level.py`, `beamng/previews/`, `configs/ivanovo_shuya_v2.yaml`, `scripts/cleanup_beamng_levels.py`)**: Added curated `LEVEL_METADATA`, `install_bundled_previews()` copying real `1280×720` in-game screenshots to `<level_id>_preview.png` and `preview.png`, and `scripts/cleanup_beamng_levels.py` (`--dry-run` / `--stop-beamng`; identifies `14` obsolete builds / `1,030.14 MiB` in `F:\Games\BeamNG.drive\current` while preserving `ivanovo_golden_sector`, `ivanovo_shuya_v2`, and third-party maps).
  - **Long-Term Roadmap & External Asset Reuse Architecture (`docs/ROADMAP.md`, `docs/research/asset_reuse.md`)**: Authored 8-phase roadmap including the dedicated **Procedural Urban Environment Subsystem** (`src/ivanovo2beam/urban/`) and license-isolated `assets_external/` + `asset_manifest.yaml` / `ExternalAssetIR` research audit covering `ccd2beam` and `UUBI_Ivanovo`.
- **P0/P1/P2 Scaling Study & 33 km Production Corridor V2 (`configs/ivanovo_shuya_v2.yaml`, `docs/p3_scaling_study.md`)**:
  - **P0 (`configs/experiment_single_8192_2m.yaml`, `scripts/experiment_single_8192.py`, `terrain/dem.py`)**: `8192×8192 @ 2.0 m` (`16.382 × 16.382 km`) single `TerrainBlock` benchmark + offline overlapping GeoTIFF DEM cropping/resampling fallback. Live D3D12 (`1920×1080 Ultra DLSS`): `105.50 FPS` avg / `89.64 FPS` 1% low, `4,930 MiB` VRAM, `27.72 s` warm / `37.08 s` cold load, `6.37 km` `etk800` drive with `damageSum = 0`.
  - **P1 Hybrid (`sectors/hybrid.py`, `configs/experiment_hybrid_corridor.yaml`, `scripts/experiment_hybrid_terrain.py`)**: `4096×4096 @ 4.0 m` depressed base `TerrainBlock` + `134` RTIN `1.0 m` Collada corridor chunks (`0.08 m` tolerance, `1.65M` tris). Verified `DecalRoad overObjects=true` on `Visible Mesh` and clean `0.54–0.55 m` collision separation, but measured `97.82 FPS` avg / `78.66 FPS` 1% low, `+40%` collision memory, `33.05 s` warm / `52.98 s` cold load, baked checkerboard/sawtooth shoulder seams, and lost `GroundCover` on `.dae`s.
  - **P2 Production Corridor (`configs/ivanovo_shuya_v2.yaml`, `config.py`, `build.py`)**: Selected **Single `TerrainBlock 8192×8192 @ 4.0 m`** (`32.764 × 32.764 km`, `192.00 MiB` `.ter`, `corridor_half_width_m = 14.0`) with optional `buildings.max_buildings = 12000` (`11,945` placed across Ivanovo, Kokhma, and Shuya), `vegetation.max_trees = 120000` (`32` `.link` species + `8` `GroundCover` layers), `82` 3D bridges, `23,711` roadside props, and `6` corridor `SpawnSphere` presets. Live D3D12 (`p2_ivanovo_shuya_v2.json`, cold): `80.32 FPS` avg / `48.68 FPS` 1% low, `6,333 MiB` VRAM, `78.35 s` cold load, `25.229 km` unbroken Ivanovo→Shuya `navgraph` (`486` nodes, `0` `z=0` nodes), `0.0000–0.0051 m` `castRayStatic` accuracy, `damageSum = 0` on Ivanovo→Kokhma and Shuya legs, and `0` `GroundCover`/`ForestData`/`TerrainBlock`/`WarningMaterial`/`SceneContainer::checkBins` errors (`2560×1440`: `NOT_TESTED`).
  - **Reusable Live Scaling QA Suite (`scripts/qa_scaling_experiment.py`, `docs/benchmarks/`)**: Automated anonymized D3D12 benchmark JSONs for Golden Sector V2 regression, P0, P1, and P2 (`1920×1080`).
- **Golden Sector V2 Visuals, GroundCover, Roadside Props & Buildings**:
  - **14-surface Central Russian summer terrain PBR (`beamng/materials.py`, `terrain/builder.py`)**: Muted `east_coast_usa`-inspired palette, added `Meadow` and `DryGrass` materials, isotropic 512 px FBM base maps (eliminating directional banding), multi-scale organic landcover dithering/breakup, feathered canopy-strip transitions, and narrowed `Gravel` road shoulder trim so grass billboards never poke onto asphalt edges or bridge decks.
  - **Native `GroundCover` (`vegetation/groundcover.py`)**: 8 distance-dissolved `GroundCover` layers (`322,000` maxElements, `.link` 3D foliage shapes + stock billboards) masked strictly to meadow/grass/field/forest soils.
  - **Denser organic summer forests (`vegetation/forest.py`)**: Expanded from 26 to 30 zero-copy `.link` species with 14 m noise-feathered edge tapering.
  - **Russian roadside infrastructure (`roads/props.py`)**: 604 scene objects (`TSStatic` signs for speed/priority/give-way/crosswalk/bridge/bend, streetlights, wooden utility poles, OSM bus stops, and localized W-beam steel guardrails on bridge approaches & steep curves).
  - **Regional OSM buildings in Golden Sector (`configs/golden_sector.yaml`, `buildings/`)**: Enabled 500 m spatial chunked houses, dachas, sheds, apartments, and industrial buildings (`1,426` placed inside terrain bounds across `34` `.dae` chunks with slope skirts and pitched/skillion roofs; out-of-bounds footprints clipped).
- **P2 Multi-`TerrainBlock` Experiment (`sectors/multiblock.py`, `configs/experiment_dual_terrain.yaml`, `scripts/experiment_dual_terrain.py`, `docs/p2_multiblock_experiment.md`)**: Isolated 2×1 `2048×2048 @ 1.0 m` dual-block level (`0.000 m` seam ΔZ) with live BeamNG 0.40 proof of single-`TerrainBlock` bindings for `castRayStatic`, `core_terrain`, `GroundCover`, and cross-seam `DecalRoad` projection, plus hybrid scaling recommendation.
- **Localhost BeamNG Host Bridge (`scripts/beamng_host_bridge.py`, `scripts/benchmark_level.py`)**: Allowlisted HTTP bridge (`127.0.0.1:29300`, token-authenticated) bypassing Windows Low-IL sandbox isolation (`antigravity-cli#1575`) for autonomous level install, cache clearing, start/stop, MCP forwarding, and log inspection.
- **Test & V2 live verification status**: `777 passed, 3 deselected` (`pytest tests/ -m "not network"`), `ivanovo2beam validate` `9 passed, 0 failed, 0 warnings`. Live D3D12 verification on `ivanovo_golden_sector` V2 (`1920×1080 Borderless, Overall: Ultra`) measured `133.39 FPS` avg / `106.03 FPS` 1% low (`4,729 MiB` VRAM, `27.89 s` cold load) and `134.39 FPS` avg / `108.70 FPS` 1% low (`4,666 MiB` VRAM, `21.82 s` warm load), high-speed `etk800` Р152 crossings up to `176.19` / `178.60 km/h` (`151.48–173.04 km/h` over `way/274102985` bridge) with `damageSum = 0`, and `0` level/material/GroundCover errors in `beamng.log` (`2560×1440`: `NOT_TESTED` due to `1920×1080` monitor cap).

### Changed
- **Stabilization pipeline optimizations (`roads/`, `buildings/`, `water/`, `terrain/`, `vegetation/`)**:
  - `roads/props.py`: switched stock poles/bus shelters/signs & procedural guardrails to `Colmesh-1` / `"Collision Mesh"`, enabled `useInstanceRenderData` + `meshCulling`, thinned minor residential dead-end poles (`14,008 → 4,460`), fixed carriageway clearance checks (`0` road-blocking props/guardrails), and expanded `TSStatic` reduction (`24,743 → 12,464`).
  - `buildings/mesh.py`, `buildings/export.py`: added simplified `Colmesh-1` prism colliders (`-36.9%` building collision tris), `nulldetail6` LOD, `750 m` spatial chunks (`797 → 456`), and pruned unused `buildings/main.materials.json` entries (`-98.0%`).
  - `roads/build.py`, `roads/bridges.py`: pruned minor `_edge_` decals (`DecalRoad`s `69,000 → 40,601`), tamed tight hairpin bends, welded bridge `.dae` vertices, snapped bridge portals to `0.000 m`, and suppressed twin-bridge inner parapets.
  - `water/export.py`: clipped `WaterBody` polygons to `terrain_bounds` before tiling and added `O(nx·ny)` scanline RLE maximal-rectangle `WaterBlock` coalescing (`9,764 → 1,859`, `-81.0%`).
  - `terrain/builder.py`, `vegetation/groundcover.py`, `vegetation/forest.py`: eliminated `4.0 m` urban road grass bleed, softened `Field`/`Meadow`/`ForestFloor` borders, and tuned `GroundCover` culling.
- **Ground `DecalRoad` bounds clipping & prop scaling (`build.py`, `roads/props.py`)**: Added `_clip_ground_decal_roads_to_bounds` to keep `overObjects=false` road decals strictly inside `TerrainBlock` bounds (eliminating `SceneContainer::checkBins` octree warnings without trimming `ROAD_RENDER_MARGIN_M = 250 m` grading/cuts) and replaced `O(N×M)` `bus_stop`/`crossing` road scanning with a `32 m` spatial hash grid.
- Tightened `roads/build.py` `CarriagewayIndex.is_blocked` circular endpoint balloons and T-junction fork partner logic (`crossing_margin_m = 1.5`, `min_piece_m = 1.5`), switched `m_road_asphalt_edge_grass` to `t_eca_asphalt_dirt_grass_edge_*.dds` without sawtooth alpha artifacts, and added `decalBias` (`0.0015..0.0025`).
- Upgraded `water/extract.py` and `terrain/builder.py` with transverse + longitudinal bank clamping (eliminating floating rivers and stepped vertical cliffs) and buffered curved `WaterBlock` tiling (`water/export.py`).
- Upgraded `roads/bridges.py` to `DECK_STEP_M = 2.0` C1 cubic Hermite profiles with textured concrete/steel parapets.
- Previously added: Golden Sector benchmark target (`configs/golden_sector.yaml`), Ivanovo–Shuya (`configs/ivanovo_shuya.yaml`), `.osm.pbf` streaming (`osm/pbf.py`), WorldCover 2021 (`vegetation/worldcover.py`), coupled hydrology & split bridges, railways, crossing cuts/LOD, provenance, and `benchmark_level.py`.

### Changed
- Reduced default terrain base texture resolution (`DEFAULT_BASE_TEX_SIZE = 512`)
  for 4× lower base-map VRAM usage, and expanded the terrain material library to
  12 surfaces across 100 base-game texture paths.
- Added `"decalBias": 0.0005` on `LevelInfo` in `beamng/level.py` to prevent
  decal z-fighting.
- Hardened `ivanovo2beam install --force` (`cli.py`) to purge stale target
  subdirectories in-place before mirroring.
- Extended `validation/level.py` to ignore `HOLE=255` terrain cells in layer-index
  bounds checks and validate `art/road`, `art/forest`, and `art/shapes/**`
  `main.materials.json` files + duplicate `persistentId`s.

### Fixed
- Terrain landcover painting preserves interior polygon holes via
  `v.to_polygon()` in `Grass -> Field -> ForestFloor -> Concrete` order.
- Eliminated bridge portal fade artifacts by zeroing `startEndFade` on bridge
  surface and marking `DecalRoad`s.

## [0.1.0] — 2026-10-07

First working end-to-end pipeline. **Not yet verified inside BeamNG.drive** —
see `BEAMNG_TEST` in the README.

### Added

**Coordinate system**
- A custom Transverse Mercator centred on Ivanovo Oblast, with an
  automatically derived scale factor `k0 = 1 − W²/4` that balances distortion
  between the central meridian and the region edge.
- `geo_to_world` / `world_to_geo` with exact inverses and vectorised variants.
- Measured accuracy: 0.0106 % worst case; Ivanovo → Shuya projects to
  29.138 km against a 29.141 km WGS84 geodesic.

**BeamNG interchange**
- `.ter` terrain codec for format version 9, derived by byte-accounting real
  files and verified by re-encoding six terrains shipped with the game and
  requiring byte-identical output.
- Level scene writer producing `info.json`, `map.json` and the
  `main/**/items.level.json` scene tree with deterministic object UUIDs.
- Terrain material library covering 12 surfaces, referencing 40 base-game
  shared textures by path so that no game asset is copied.
- DecalRoad export with per-node widths.

**Geodata**
- Tiled Overpass acquisition with mirror failover, content-addressed caching and
  a wall-clock budget, merged by element id so a way reported by several tiles
  appears once with full geometry.
- Streaming OSM XML parser (13 MB peak versus 54 MB for a DOM parse on a
  60,000-node document).
- DEM acquisition from Copernicus GLO-30 with automatic fallback to AWS Terrain
  Tiles and SRTM GL1, each verified against live endpoints.
- Road extraction with real OSM tag precedence over class defaults.

**Terrain generation**
- DEM sampling onto the world grid, row by row, so a 4096² grid does not need
  16.7 million points in memory at once.
- Road corridor grading: centreline profiles are resampled, smoothed over
  ~120 m and clamped to a maximum grade, then blended into the heightmap so the
  carriageway is flat and the terrain returns smoothly across the shoulder.

**Tooling**
- `ivanovo2beam` CLI: `info`, `download`, `build`, `package`, `validate`,
  `install`.
- Structural level validator checking required files, scene-tree parent
  resolution, `.ter`/`.terrain.json` agreement and asset-path resolution.
- 550+ tests; CI runs lint, the offline suite on Python 3.12 and 3.13, a
  complete synthetic end-to-end build, and config sanity checks.

**First generated level**
- `ivanovo_mvp`: 5.118 km square of central Ivanovo. 4096² terrain at 1.25 m
  (elevations 105.0–153.4 m from real Copernicus DEM), 5,688 roads totalling
  638 km, 19 bridges, 37 tunnels, 34,599 DecalRoad nodes.

### Fixed

Bugs found and corrected during development, each caught by a test rather than
by inspection:

- Road corridor grading painted the carriageway as *shoulder* wherever a cell
  lay beyond the endpoints of the nearest segment, because painting happened
  per segment instead of from the accumulated influence field.
- The material-ownership test compared a running maximum against itself after
  updating it, so no surface was ever painted.
- `TerrainMaterialSpec.all_asset_paths` merged base and macro texture mappings
  by channel key, which silently discarded every base texture.
- The DEM gap filler was quadratic and attempted a 3.5 TiB allocation once
  unfilled cells exceeded a few thousand; replaced with a linear morphological
  fill.
- `SceneTree.render` never emitted the root group's own `items.level.json`,
  leaving every top-level group with a dangling parent — a level BeamNG would
  not have loaded correctly.
- `SectorId` parsing rejected negative indices because the sign consumed one
  character of the zero-padded field.

### Known issues

- **The level has not been loaded in BeamNG.drive.** The development
  environment cannot write to BeamNG's user data folder and Steam was not
  running. Status is reported as `BEAMNG_TEST=NOT_TESTED`.
- `tunnel=*` ways are graded as surface roads.
- Buildings, vegetation, water and rail are not implemented.
