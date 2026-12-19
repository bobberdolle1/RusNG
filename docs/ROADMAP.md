# RusNG — Russian World Generator: Long-Term Roadmap

**Project:** **RusNG** (*Russian World Generator*, internal compatible package `ivanovo2beam`; [`migration plan`](migration_rusng.md)) — reproducible 1:1 GIS → BeamNG.drive (and future Assetto Corsa) generator across Russian regions  
**Target Engine Baseline:** **BeamNG.drive 0.41.0.0.332972** (North Cascades / `snowy_mountain.zip` audited in [`research/beamng_041_audit.md`](research/beamng_041_audit.md))  
**Benchmark Profiles:**
1. **Golden Sector:** `ivanovo_golden_sector` (`configs/golden_sector.yaml`, `4096 × 4096 @ 1.0 m`, `4.095 × 4.095 km`, Kokhma SE / Р152 Uvod crossing)
2. **Ivanovo City Slice:** `ivanovo_city_slice` (`configs/ivanovo_city_slice.yaml`, `4096 × 4096 @ 1.0 m`, dense downtown Ivanovo iteration lab)
3. **Ivanovo–Shuya Corridor V2:** `ivanovo_shuya_v2` (`configs/ivanovo_shuya_v2.yaml`, `8192 × 8192 @ 4.0 m`, `32.764 × 32.764 km`, `1,073.5 km²`, shared Transverse Mercator origin `[40.97393, 56.99987]`)

**Execution Backlog:** See [`BACKLOG.md`](BACKLOG.md) for milestone IDs, module ownership, and acceptance criteria across all 6 tiers.

---

## Architectural Anchor (Proven Empirical Baseline)

Live D3D12 benchmarking across four terrain architectures ([`p3_scaling_study.md`](p3_scaling_study.md), [`p2_multiblock_experiment.md`](p2_multiblock_experiment.md)) and the BeamNG 0.41 engine audit ([`research/beamng_041_audit.md`](research/beamng_041_audit.md)) established the foundation that all subsequent phases build upon:

1. **Metric 1:1 Projection (`gis/projection.py`):** Transverse Mercator centered on `central_meridian = 41.10`, `latitude_of_origin = 57.00`, `origin = [40.97393, 56.99987]` (`~10.65 m / 100 km` worst-case geodesic error across `220 × 145 km`), ensuring every city, corridor, override, and future Oblast streaming sector aligns byte-for-byte.
2. **Single `TerrainBlock` Ceiling (`8192 × 8192`):** Torque3D binds `core_terrain`, `castRayStatic`, `GroundCover`, and `DecalRoad` projection exclusively to block 0, and `.ter` v9 caps grids at `8192 × 8192`. Within a single static level, `8192 × 8192 @ 4.0 m` (`32.764 km`) delivers smooth `TerrainMaterial` blending, native `GroundCover`, zero-copy `.link` forests, and strong FPS/VRAM efficiency; scaling beyond a single sector to the full Oblast requires dynamic seamless streaming + Floating Origin (see **Tier 5**).
3. **One-Way Pipeline & Single-Source-of-Truth IR (`src/ivanovo2beam/`):** `gis` / `osm` / `terrain` / `water` / `roads` (`RoadNetworkIR`) / `buildings` / `vegetation` / `urban` / `assets` (`ExternalAssetIR`) converge toward a unified **`WorldFeatureIR`** and shared **`SpatialKeepoutIndex`** (`world_constraints.py`) before serialization by `beamng/`. `RoadNetworkIR` is the single source of truth for road geometry, markings, signs, signals, and AI navigation.
4. **Strict Modding & Licensing Isolation:** Never modify the BeamNG installation directory (`NOTE_FOR_MODDERS.md`) or global BeamNG user settings. Never commit or redistribute proprietary third-party assets (e.g., City Car Driving) in git or public releases.

---

## Completed Foundation & V1 Milestones (Historical Record)

All completed V1/V2 milestones remain preserved as verified checkpoints (see [`STATUS.md`](STATUS.md) for measured telemetry):

| Phase | Milestone | Primary Scope | Verified Output |
|---|---|---|---|
| **V1-1** | Corridor Stabilization & Optimization | Fix `DecalRoad` packing errors, cut bloat/hitches, verify unbroken round-trip driveability, clean level picker | **Done (`b8025a2`)** + `way493492348` / `0` bridge errors (`3fb0cd2`) |
| **V1-2** | Procedural Russian Architecture V1 | Parametrized Russian houses (`наличники`), `хрущёвки`/`брежневки`, brick factories, fences, courtyards, landmark hooks | **V1 Done (`93f4635`, `7da9984`)**: `buildings/` grammar (`31,986` buildings), PBR atlases, `assets/` `ExternalAssetIR` |
| **V1-3** | Russian Road System V1 (PDD & GOST) | GOST markings, Cyrillic signs, traffic lights, turn lanes, intersection priorities | **V1 Live-Verified (`9d9a681`)**: `RoadNetworkIR`, GOST markings (`0` bridge errors), P4/P5 signs, live cycling signals (`846` props) |
| **V1-4** | Urban Infrastructure & City Realism V2 | Sidewalks, physical & dropped curbs (`бордюры`), urban canopy, OSM fences, `P.1` dedup, bridge/urban collision fixes | **V2 Live-Verified (`75be232`, `1cc32c2`)**: `1,080` pytest passed, `10/10` validate on all 3 profiles, `42.45 stems/ha` Ivanovo canopy, `17,212` OSM fences, `0.0` damage on previously broken urban/golden-sector routes |

---

## 6-Tier Expanded Roadmap (22-Section Architecture)

| Tier | Name | Primary Scope | Gating Rule |
|---|---|---|---|
| **Tier 1** | **Mandatory Fixes (World Integrity & Core Physics)** | Road asphalt physics & grades, Railway V2 (`Z=0` fix), PDD/markings/overhead/trolleybus catenary, native AZS refueling & canopy clearance, water/road/sidewalk keepouts, stock AI Traffic | Must pass offline pytest + live BeamNG 0.41 verification on all 3 benchmark profiles |
| **Tier 2** | **Core Quality Overhaul** | Official-map-grade visuals/atmosphere/clouds/fog, deterministic per-building/window night lighting, Seasons & Snow Anywhere architecture, Russian Architecture V2 & multi-typology Orthodox churches, block-level OSM courtyards, Hybrid CCD local profile, `WorldFeatureIR` & Quality Presets | Must pass matched before/after day & night screenshots + RTX 3080 telemetry budgets |
| **Tier 3** | **Extended Gameplay, Navigation, Audio & Editor** | Maps/BigMap/Companion navigation, Living World & 0.41 spatial audio, Career/Gameplay/Driving School, persistent World Inspector → World Editor overrides | Manual edits must survive full world regeneration |
| **Tier 4** | **Experimental Prototypes (Opt-In)** | Living Windows (Interior Mapping / POM), Interactive Environment with strict Physics LOD | Gated behind config flags; must not regress RTX 3080 frame times |
| **Tier 5** | **Final Stage: Full Seamless 1:1 Ivanovo Oblast** | Generator universality on new Oblast cities → `BeamNG.Earth` Floating Origin & dynamic streaming research → 2-sector seamless streaming prototype → Full 1:1 seamless Oblast (**NO portals**) | **Strictly AFTER Tiers 1–2** and ONLY after 2-sector seamless prototype succeeds |
| **Tier 6** | **Long-Term Content Expansion & Multi-Sim** | Simulator-agnostic `WorldIR` / `WorldFeatureIR`, Assetto Corsa `.kn5`/CSP exporter, generalized multi-region Russian World Generator | Reuses same region YAML + OSM/DEM pipeline |

---

## Tier 1 — Mandatory Fixes (World Integrity, Roads, Railways V2, PDD, AZS & Traffic)

### 1.1 Roads, Asphalt Physics, Grades & GroundModel Integrity
- **Bounded `RoadVerge` Compromise (NOT Universal):** Introduce `RoadVerge` (`groundModelName: "ASPHALT_OLD"` / `"ASPHALT"`, visual trimmed roadside verge, excluded from all `GroundCover` layers) strictly on `TerrainBlock` boundary quads intersecting paved carriageways on coarse grids (`>= 2.0 m`). **`RoadVerge` is a technical compromise, never a blanket paint**: it must never turn large lawns, parks, or courtyards into physical asphalt.
- **Optional Local Collision Road Mesh Ribbons:** On coarse grids (`>= 2.0 m`, e.g., `ivanovo_shuya_v2 @ 4.0 m`) where `TerrainBlock` quad resolution cannot cleanly isolate narrow/diagonal urban streets, support optional lightweight `Colmesh-1` road collider slabs carrying native `ASPHALT` groundModel.
- **Configurable Per-Class Grade Limits Respecting Real Relief:** Replace uniform `8%–12%` caps with per-class Russian road limits (`motorway/trunk <= 4.5%`, `primary/secondary <= 5.5%`, `tertiary/unclassified <= 6.5%`, `residential/service <= 7.5%`, `track <= 10%`) configurable in YAML so authentic relief is respected without artificial cliffs or roller-coaster jumps.
- **Continuous Profile Smoothing & Post-Junction/Bridge Relaxation:** Chain contiguous collinear OSM segments before profile smoothing, run iterative `pin_junction_profiles()` + `enforce_max_grade()` relaxation across short intersection and bridgehead approaches (`DECK_MAX_GRADE <= 4.5%`), control transverse cross-slope (`<= 4%`), and verify actual wheel `groundModel` and final geometry live in BeamNG.

### 1.2 Railway System V2 (Issue #7 Fix + Full 1520 mm Russian Railways)
- **Root Cause Fixed (`.scratch/railways_audit.json`):** `build.py:1480` called `export_railways()` without `ground_sampler` (exporting every `rail_chunk_*.dae` at `Z = 0.0`, 100–130 m underground), and `build.py:1056` called `railways_to_corridors()` without `build` (skipping `3.5%` grade smoothing). Guard `export_railways()` so silent `Z = 0` export can never regress.
- **1520 mm Track Geometry, Sleepers, LOD & Safe Collision:** Chain-connected smooth embankments (`<= 3.5%` mainline), non-overlapping parallel double tracks, concrete/wooden sleepers (`шпалы`), R65 steel rails using verified BeamNG 0.41 PBR textures, `500–1000 m` spatial chunks, `detail_lod0`/`detail_lod1` far-LOD silhouettes, and lightweight `Colmesh-1` (eliminating `4 km` `Visible Mesh Final` physics cost).
- **Bridges, Drivable Level Crossings & OSM Rail Infrastructure:** Steel-girder/concrete railway bridges with piers over rivers/roads; flush rubberized/concrete level crossing decks (`переездной настил`, `damage = 0` at `40–60 km/h`) with GOST `1.3.1`/`1.3.2` St. Andrew's Cross signs, red-white signal masts, and shlagbaum barriers cleanly outside lanes; OSM `railway=platform`, `railway=signal`, turnout/switch ballast cleanup, electrified-only overhead catenary (`electrified=True`), and `railways_map.json` export.

### 1.3 PDD, Markings, Overhead Gantries & Trolleybus Overhead Catenary
- **`RoadNetworkIR` Single Source of Truth:** All road geometry, GOST markings, signs, overhead gantries, traffic signals, and AI navigation derive deterministically from `RoadNetworkIR` + `IntersectionModelIR`.
- **Markings & Surface Realism:**
  - Fix stop-line (`1.12`/`1.13`) lateral span strictly to **incoming lanes only** (zero oncoming-lane overlap).
  - High-contrast double-solid `1.3` (`0.48 m` wide, crisp center gap) clearly distinct from single `1.1` at distance; eliminate low-sun bluish marking glare; crisp `1.18` lane arrows and `1.25` speed-bump markings.
  - Variable asphalt wear, patches, cracks, wheel ruts, and smooth junction `startEndFade` referencing verified BeamNG 0.41 textures.
- **GOST Signage & Overhead Gantries:**
  - Priority focus on curve/T-junction chevron boards **`1.34.1`–`1.34.3`**, dynamic lane-direction boards **`5.15.1`/`5.15.2`** rendered from `LaneSpec.turn_allowances`, fluorescent-framed crosswalk **`5.19.1`/`5.19.2`**, and Cyrillic destination boards **`6.10.1`/`6.10.2`** mounted on G-arm cantilevers and P-frame gantries.
  - Retroreflective sign fronts, galvanized backs with mounting clamps, delineator posts `С1`/`С2` and guardrail reflectors, and strict keepout ensuring **zero signs or poles inside driving lanes**.
- **Procedural Trolleybus Overhead Catenary (`roads/trolleybus.py`):**
  - Generated directly from real OSM data (`trolley_wire=yes` and `route=trolleybus` relations — `875` segments and `20` routes in Ivanovo).
  - Config-toggleable (`roads.trolleybus_wires: true`), visual-only for now (`LOD0` batched without `Colmesh-1` physics overhead), with verified wire height (`~5.75 m`, `0.60 m` pair spacing), realistic span-wire/pole placement, clean intersection wire crossings, and zero geometry overlaps.

### 1.4 Native BeamNG AZS Refueling & Forecourt Clearance
- **Zero Buildings Inside Fuel Pumps:** Extract OSM `amenity=fuel` nodes/polygons *before* building export and suppress overlapping `amenity=fuel` / `building=roof` / `building=canopy` / small intruding boxes inside the `canopy_clear_zone`, while preserving real adjacent shop buildings without duplicate procedural kiosks.
- **Native BeamNG 0.41 Refueling (Zero Global Settings Mutation):** Export `levels/<id>/facilities/facilities.facilities.json` (`gasStations` with `energyTypes`, `pumps`, `prices`), native `BeamNGGameplayArea` stall boxes, `BeamNGPointOfInterest` icons, and a level-scoped Lua hook so refueling works out-of-the-box in freeroam **without modifying any global BeamNG user settings**.

### 1.5 World Integrity, Water Visuals & Shared Keepouts (`world_constraints.py`)
- **Shared `SpatialKeepoutIndex` (`src/ivanovo2beam/world_constraints.py`):** Unified spatial constraint registry enforcing zero illegal overlaps across roads, sidewalks, railways, waterbodies, buildings, AZS canopies/forecourts, playgrounds, parking entrances, and intersection sight triangles.
- **100% Fix for Trees in Water & Grass on Roads/Sidewalks:**
  - Fix all 5 `WaterBody.outer_ring` (replacing broken `.ring`) lookups in `vegetation/forest.py`, honoring `inner_rings` islands above water, `+3.0 m` bank buffers, flooded-bank `z <= water_z + 0.35 m` guards, and `_WATER_TERRAIN_LAYER_NAMES`.
  - Keep `Asphalt`, `RoadVerge`, and `Water` strictly blocked on coarse grids (`>= 3.0 m`), stamp hardscape terrain layers under sidewalks/plazas/AZS, exclude `RoadVerge` from `GroundCover`, tighten `UrbanTurf` `clumpRadius`, and upgrade `water/export.py` with verified BeamNG 0.41 water textures.

### 1.6 Stock BeamNG Traffic Compatibility
- Synchronize `DecalRoad` directional lanes (`oneway=-1` reversal, asymmetric `2+1`/`3+2` `lanesLeft`/`lanesRight`, `speedLimit`, `drivability`, bridge portal continuity `<= 0.05 m`) and `signals.json` stop-line position/direction vectors with `RoadNetworkIR`.
- Support lane-level directed navigation graph (`roads/navgraph.py`, clean-room adapted from verified `ccd2beam` `map.reset(nodes)` patterns) with config switch `traffic.navgraph_mode: decalroad | lane_graph`, live-verified with stock BeamNG **Spawn Traffic** (lane discipline, bridge crossings, red-light obedience, FPS impact).

---

## Tier 2 — Core Quality Overhaul (Visuals, Night, Seasons, Architecture V2, Courtyards & Hybrid CCD)

### 2.1 Official-Map-Grade Atmosphere, Sky, Clouds & Fog (Eliminate "Roblox" Feel)
- Upgrade `beamng/level.py` to official BeamNG 0.41 / North Cascades quality:
  - Verified 0.41 `CloudLayer` (`altitudeKm`, `cirrusCoverage`, `cirrusDensity`, `coverage`, `SkyNormals_05.dds`, multi-layer cumulus + high cirrus).
  - Verified 0.41 `ScatterSky` (day + night gradients, `nightCubemap`, `moonMat: "Moon_Glow_Mat"`, `starVisibility`, natural `mieScattering`/`rayleighScattering`), `TimeOfDay` v2 pinned to Ivanovo coordinates (`57.00°N, 41.00°E`), `ForestWindEmitter`, and `LevelInfo` aerial-perspective fog + temperature curve.
  - **6 selectable weather presets:** `clear_day`, `partly_cloudy` (default), `overcast`, `morning_fog`, `sunset`, `night`.
- Eliminate plastic terrain/facade shading via weathered PBR roughness/macro tuning, realistic Russian facade atlases (vertical grime/AO gradients, panel joints, realistic windows with reflections/curtains, varied Soviet balcony glazing, roof superstructures, muted Cyrillic storefronts), and natural multi-species vegetation.

### 2.2 Deterministic Night Lighting (`beamng/night_lighting.py`)
- Clean-room solar-driven level-scoped Lua controller reading `core_solarTimeOfDay` / `tod.time` and updating `Stages[1]` `emissiveMap` + `instanceOpacity` via `updateInstanceRenderData()` at ~0 FPS overhead.
- **Deterministic Per-Building & Per-Window Variation (No Repeating Patterns):** Staggered dusk turn-on waves across building chunks/groups, late-night partial lights-out, warm amber (`2700K–3400K`) vs cool white/TV room tints, all-night AZS/storefront/stairwell illumination, and warm sodium + neutral LED street/courtyard luminaires.
- **Mandatory Live Night Verification:** Verify night lighting live across **courtyards, small residential streets, AZS stations, and rural highways** (visual atmosphere + FPS/frametime budget).

### 2.3 Seasonal Architecture & Mod Compatibility (`beamng/seasons.py`)
- Clean architectural groundwork for future **`summer` / `autumn` / `winter` / `spring`** profiles (sky/fog/temperature overrides, foliage/roof/road seasonal material hooks, native BeamNG 0.41 `SNOW`/`SNOW_PACKED`/`SNOWBANK`/`ICE`/`SLUSH`/`ASPHALT_WET` groundmodels).
- Strict compatibility with **Snow Anywhere** and **SkyCycle** mods (standard BeamNG `groundModelName` contracts, non-destructive `TimeOfDay`/`ScatterSky` wiring).

### 2.4 Russian Architecture V2 & Multi-Typology Orthodox Churches
- **Deep Visual Quality Overhaul** (not just adding more props):
  - Multi-typology procedural **Russian Orthodox churches** (`buildings/mesh.py`, `buildings/materials.py`): `bld_dome_gold`, `bld_dome_blue`, `bld_dome_green` PBR materials; main `четверик` with arched windows and apse; cylindrical/octagonal drums; true 3D lathe onion domes (`луковичные купола`) with spheres and 8-pointed Orthodox crosses; 5-dome cathedrals (`пятиглавие`); tiered bell towers (including accurate heights such as Shuya's ~106 m Resurrection Cathedral bell tower); recognizable far-LOD silhouettes (`LOD1`).
  - **Strict Typology Guard:** Parse `amenity=place_of_worship`, `religion=*`, `denomination=*`, `building=church|cathedral|chapel|monastery` so **non-Orthodox religious buildings are never auto-converted into Orthodox churches**.
  - Dedicated Soviet garage cooperatives (`ГСК` — varied weathered metal doors, zero residential windows), red-brick Ivanovo textile mills, 3D entrance groups (`подъезды`), real 3D balconies/loggias, and `наличники` private houses.

### 2.5 Block / Quarter-Level Courtyard System
- Replace simplistic wall-adjacent prop rectangles with **block/quarter-level courtyard planning**:
  - Prioritize real OSM objects first: `leisure=playground` (`162` in Ivanovo–Shuya), `leisure=pitch` (`116`), `amenity=parking` (`618`), courtyard drives (`service=driveway`), and building entrances (`entrance=*`).
  - Procedurally fill **only missing gaps** (benches, bins, dumpster enclosures, drying racks, footpaths, courtyard lamps) aligned to nearest facade/path edges with per-corner terrain height sampling and zero entrance/sidewalk/tree collisions.

### 2.6 Hybrid City Car Driving (CCD) Local Asset Profile
- Complete inventory (`.scratch/ccd_full_inventory.md`) and integration of suitable local CCD assets (`F:\SteamLibrary\steamapps\common\City Car Driving\export`) and clean-room technical patterns from `F:\Projects\ccd2beam` (PDD signs `1.34`/`5.15.2`/`5.19`, traffic lights, streetlights/gantries, railway barriers/signals/platforms, bus stops, kiosks, AZS canopies, garages, courtyard props, selected church hero).
- **Local-Default / Public-Clean Split:** Local config (`assets_external/ccd_ivanovo.yaml`, gitignored) is enabled by default for local developer builds with cached `.dae`/BC7 `.dds` cooking, while the **public repository and default open build remain 100% independent of CCD** and never commit or bundle proprietary files.

### 2.7 Unified `WorldFeatureIR` & Quality Presets
- Evolve intermediate representations into a unified **`WorldFeatureIR`** spanning roads, railways, buildings, courtyards, water, vegetation, and geo-pinned external assets.
- Expose 4 clean **Quality Presets** (`Performance`, `Balanced`, `High`, `Ultra`) governing chunk LOD distances, vegetation/courtyard density, dynamic light budgets, and optional local collision ribbons so maps scale cleanly across hardware tiers while targeting RTX 3080 10 GB as the reference tier.

---

## Tier 3 — Extended Gameplay, Maps/Navigation, Living World & World Editor Trajectory

### 3.1 Maps, Navigation, POI Markers & Companion Integration
- Complete GOST settlement entry/exit boards (`5.23`/`5.25`), bridge river plates (`р. Уводь`, `р. Теза`), and corner street plaques (`6.10.2`).
- Rich BeamNG BigMap / `QuickTravel` `SpawnSphere` network, street/district labels, exported `railways_map.json` and bus-route layers, and clean JSON/WebSocket hooks for an optional **RusNG Maps / Companion** navigation view.

### 3.2 Living World & BeamNG 0.41 Spatial Audio
- Native BeamNG 0.41 `dynamicAudioEmitters` (`forestData.audioSFX.json` for forests/wind, `ribbonData.audioSFX.json` for rivers and major arteries), `SFXEmitter` urban/industrial/rail ambient zones, `ForestWindEmitter`, scheduled transit bus loops (`busLine`), and ambient urban life.

### 3.3 Gameplay, Career & Russian PDD Driving School
- Native BeamNG 0.41 gameplay/career hooks: `freeformDelivery`, `delivery`, `parking.lua`, `speedTraps.lua`, `taxi.lua`, `police`/`pursuit`, `rally` (rural gravel stages), `career/modules/fuel.lua`, and Russian PDD **Driving School** scenarios (intersections, rail crossings, parking, night/weather driving).

### 3.4 World Inspector → World Editor Trajectory (Persistent Geographic Overrides)
- Start with the interactive **World Inspector / Reality Audit** (`scripts/road_reality_audit.py` — self-contained Leaflet overlay of `RoadNetworkIR` / `WorldFeatureIR` over OSM/imagery with external links to Mapillary / Panoramax / Yandex Panoramas; zero tile scraping or redistribution).
- Evolve into a **World Editor & Persistent Override Layer** (`configs/overrides/<region>/`):
  - Persistent geographic overrides pinned to **OSM ID and metric coordinates** (`lat/lon` + Transverse Mercator anchor).
  - Local fixes for buildings (heights, roofs, materials), roads (lanes, turn rules, grades, signs, signals), and infrastructure/courtyards.
  - Unique hero model replacements (`ExternalAssetIR`) and **incremental rebuild of changed areas** without regenerating the entire sector.
  - Explicit **data source & license provenance tracking** per override, enabling future geometry/texture refinement from user-permitted photos or panoramas.
  - **Core Guarantee:** All manual edits and overrides survive full procedural regeneration.

---

## Tier 4 — Experimental Prototypes (Opt-In, Performance-Gated)

### 4.1 Living Windows (Interior Mapping / Parallax Occlusion)
- Experimental shader/material prototype adding 3D room depth behind apartment and storefront windows via **Interior Mapping / POM** (referencing Humus Interior Mapping, ArtStation architectural POM techniques, and BeamNG's shader/material stage capabilities) combined with deterministic night room lighting — zero extra building geometry triangles.

### 4.2 Interactive Environment & Physics LOD
- Opt-in prototype for physically interactive roadside elements (flexible delineators, breakable wooden fences, yieldable signposts, courtyard bollards) governed by strict **Physics LOD** (sleeping/static beyond near radius, pooled active rigid bodies) to keep frametimes flat under stock Traffic.

---

## Tier 5 — Final Scaling Stage: Full Seamless 1:1 Ivanovo Oblast (`~220 × 145 km`)

> [!IMPORTANT]
> **Architectural Decision — Portal-Based Level Federation (Variant A) Is REJECTED as Target Architecture.**  
> Highway `BeamNGTrigger` portals that reload separate sector levels with loading screens will **not** be the target architecture for Ivanovo Oblast.

### Target Architecture: True Seamless 1:1 Open World (Zero Loading Screens)
- **Single Continuous World:** Drive across the entire `~220 × 145 km` (`~31,900 km²`) Ivanovo Oblast at true `1:1` scale with **no loading screens and no level switching while driving**.
- **Pre-Generated Sectors as Storage Format:** Pre-generated metric sectors (anchored to the shared Ivanovo Oblast Transverse Mercator projection) are used as the **on-disk storage and build cache format**, dynamically streamed in and unloaded within one continuous game world.

### Mandatory Research Track: `https://github.com/TecnaGamer/BeamNG.Earth`
Before implementing Oblast scaling, RusNG will formally research and document [`TecnaGamer/BeamNG.Earth`](https://github.com/TecnaGamer/BeamNG.Earth) to design a clean-room local streaming runtime covering:
1. **Floating Origin:** Dynamic world-origin rebasing as the vehicle travels so coordinates stay near `(0, 0)` and float32 physics/rendering precision jitter is eliminated beyond 40–60 km.
2. **Dynamic Physical Surface:** Streaming collidable terrain/road surfaces seamlessly around the player without hitting single-`TerrainBlock` limits.
3. **Geometry, Object & Vegetation Streaming:** Async loading/unloading of building chunks, road/railway meshes, urban props, and forest instances per active sector ring.
4. **Velocity-Based Prefetching:** Predictive sector loading along the vehicle's velocity vector and road heading.
5. **Multi-Tier LOD Management:** Far-horizon terrain/landmark proxy meshes transitioning cleanly into full-detail nearby sectors.
6. **Dynamic `navgraph` Updates:** Updating AI road/lane navigation and traffic spawning seamlessly as sectors stream in and out.
7. **Vehicle State Preservation Across Origin Shifts:** Preserving vehicle position/velocity, suspension/wheel physics, damage, fuel, camera, and nearby AI traffic seamlessly across Floating Origin shifts.
8. **Local Pre-Generated Sector Cache:** Replacing live internet tile fetches with fast local pre-generated RusNG sector packs.

### Strict 4-Step Execution Sequence (No Shortcuts)
1. **Step 1 — Finish Procedural Quality (Tiers 1–2):** Complete and live-verify all quality, physics, railway, PDD, AZS, night, church, courtyard, and traffic phases on `ivanovo_golden_sector`, `ivanovo_city_slice`, and `ivanovo_shuya_v2`.
2. **Step 2 — Verify Generator Universality Across New Oblast Cities:** Run the unchanged generator on several distinct Ivanovo Oblast cities (**Kineshma, Plyos, Vichuga, Palekh, Teikovo, Yuryevets**) to prove regional generalization (Volga riverfronts, hilly Plyos terrain, historic centers, rural corridors) and fix any Ivanovo-specific assumptions.
3. **Step 3 — Experimental 2-Sector Seamless Streaming Prototype:** Build and live-test a 2-sector seamless streaming prototype (e.g., `ivanovo_shuya_v2` + adjacent sector) proving Floating Origin, dynamic surface/object/vegetation streaming, navgraph continuity, and zero-hitch vehicle state preservation.
4. **Step 4 — Full Ivanovo Oblast Build (Gated):** Execute the full `~220 × 145 km` Ivanovo Oblast build **ONLY after Step 3's 2-sector seamless streaming prototype succeeds** in live BeamNG verification.

---

## Tier 6 — Long-Term Content Expansion & Multi-Sim Russian World Generator

- **Simulator-Agnostic `WorldIR` / `WorldFeatureIR` Layer:** Decouple geodata ingestion, procedural synthesis, and persistent overrides from BeamNG-specific formats.
- **Assetto Corsa Exporter (`src/ivanovo2beam/exporters/assettocorsa/`):** Export sector-rebased Y-up (`(x, z, -y)`) road/curb/terrain meshes (`1ROAD_*`, `1WALL_*`, `GRASS`/`GRAVEL`), `ksPerPixel*`/`ksTree` shaders, `.fbx`/`.kn5` packs, `fast_lane.ai`/`surfaces.ini`, and CSP `GrassFX`/`RainFX`/`LightsFX`.
- **Generalized Russian World Generator:** Package regional biome presets (Central Plain, Volga Riverfront, Northern Taiga, Steppe), regional architectural trim packs, and GOST rule sets so generating any Russian city or Oblast requires only a YAML region config (`configs/regions/<name>.yaml`) and open OSM/DEM inputs.

---

## Iterative QA & Benchmark Policy

Every milestone in Tiers 1–5 follows strict, empirical verification:

1. **Three Standardized Benchmark Profiles:**
   - `ivanovo_golden_sector` (`configs/golden_sector.yaml`, `4096 × 4096 @ 1.0 m`) — fast physics, bridge, railway, and visual regression lab.
   - `ivanovo_city_slice` (`configs/ivanovo_city_slice.yaml`, `4096 × 4096 @ 1.0 m`) — dense urban Ivanovo streets, courtyards, churches, night lighting, and traffic lab.
   - `ivanovo_shuya_v2` (`configs/ivanovo_shuya_v2.yaml`, `8192 × 8192 @ 4.0 m`, `32.764 km`) — full-corridor production stress test (coarse-grid physics, VRAM/RAM ceilings, long-distance driving).
2. **Offline + Mandatory Live BeamNG Gates:**
   - Offline: `pytest -m "not network"` (`0` failures) + level validation (`10/10` checks, `0` warnings).
   - Live BeamNG.drive 0.41+: mandatory in-game testing (never rely solely on offline tests for physics, visuals, night lighting, AZS refueling, or AI Traffic).
3. **Reference Target Hardware:** **AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 32 GB RAM** (`1920 × 1080` Ultra D3D12 reference).
4. **Required Measured Metrics:** Real **avg FPS**, **1% low FPS**, **frametime (ms)**, **VRAM (DXGI & `nvidia-smi`)**, **process RAM**, **cold/warm load time**, **stock Traffic FPS**, live **wheel `groundModel` probes** (road center & outer edges), and **pixel-matched before/after screenshots** (day + night).
5. **Zero-Fabrication Rule:** Never claim performance numbers, visual quality, or physics fixes without real measured telemetry and live verification.

---

## Dedicated Architectural Reference: Procedural Urban Environment Subsystem (`src/ivanovo2beam/urban/`)

Because `TerrainBlock` at `2.0–4.0 m` grid spacing cannot resolve `15 cm` vertical curbs, `1.5–3.0 m` sidewalks, or crisp courtyard cutouts, urban hardscape is generated by a dedicated **Procedural Urban Environment Subsystem** unified with `WorldFeatureIR` and `SpatialKeepoutIndex`:

| Element | Russian Term | Geometry & Placement Rules |
|---|---|---|
| **Sidewalks** | `тротуары` | Continuous paved ribbons (`1.5–4.0 m` wide) offset from urban carriageway edges and OSM `highway=footway/sidewalk`, paved with asphalt or concrete pavers (`плитка`). |
| **Physical Curbs** | `бордюры` | Extruded granite/concrete curb profiles (`height = 0.12–0.15 m`, `width = 0.15 m`) bounding carriageways, traffic islands, and green medians. |
| **Dropped Curbs** | `пониженные бордюры` | Smooth `1.0–1.5 m` sloped curb transitions (`0.00–0.02 m` lip) spliced at crosswalks (`crossing=*`), courtyard driveways, and parking aprons with yellow tactile plates. |
| **Urban Lawns** | `газоны` | Polygonal turf strips suppressed from wild forest/tall-weed layers and seeded with trimmed lawn `GroundCover` (never turned into blanket asphalt). |
| **Courtyard Infrastructure** | `дворовая среда` | Block/quarter-level planner prioritizing real OSM `leisure=playground`, `leisure=pitch`, `amenity=parking`, `service=driveway`, and `entrance=*`, filling only missing gaps procedurally. |
| **Riverfront Embankments** | `набережные` | Terraced stone/concrete retaining walls, upper promenade decks, stairs, and pedestrian railings along urban riverfronts. |
| **Bus-Stop Pads** | `посадочные площадки` | Widened pull-out pockets (`заездные карманы`) with raised `0.18 m` boarding platforms, tactile edge strips, and shelter foundations. |

- **LOD, Spatial Batching & Collision Optimization:** `250–500 m` spatial chunks (`<= 2–3` batched `.dae` objects per tile), 3-tier LOD (`LOD0 0–120 m`, `LOD1 120–400 m`, `LOD2 > 400 m` culled), `Colmesh-1` planar/single-bevel collision (no `Visible Mesh Final`), and `-0.30 m` anti-bleed skirts.

---

## Dedicated Architectural Reference: Universal External Asset Import & Hybrid Local Profiles (`src/ivanovo2beam/assets/`)

Alongside procedural generation, [`research/asset_reuse.md`](research/asset_reuse.md) specifies how externally authored Russian assets (local City Car Driving / `ccd2beam` packs, X-Plane 12 `UUBI_Ivanovo` sceneries, or open-licensed CC-BY packs) integrate cleanly:

1. **Strict License Isolation & Local-Default / Public-Clean Gate:** Proprietary third-party assets live strictly under gitignored `assets_external/` governed by `asset_manifest.yaml` (SHA-256 checksums + `allow_redistribute` flag). Local developer builds enable the hybrid CCD profile by default via local config; public repos and builds remain **100% independent of CCD** with zero proprietary assets committed or bundled.
2. **Pre-Chunk Geo-Pinned Suppression:** Registered manifest entries suppress overlapping OSM way/relation IDs or footprints before building/prop chunking so hero landmarks and CCD replacements produce zero double-geometry overlap.
3. **Transform, Material & Safe Collision Normalization:** WGS84 → Transverse Mercator geo-pinning (`auto_osm_obb` yaw, `3.0 m` foundation skirts), `(x, -z, y)` `det=+1` axis alignment, cached BC7 DDS + `_LIT` night emissive maps, Torque3D `detail_*` LODs, and `Colmesh-1` (`proxy_boxes` / `proxy_hull`, `<= 256` tris — never `Visible Mesh Final`).
4. **Shared `ExternalAssetIR` / `WorldFeatureIR`:** Same geo-pinned catalog targets BeamNG `.dae`/`items.level.json` and future Tier 6 Assetto Corsa export.
