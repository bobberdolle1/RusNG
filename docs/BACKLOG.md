# RusNG — Prioritized Engineering Backlog & Acceptance Criteria

This backlog decomposes the 6-tier architecture in [`ROADMAP.md`](ROADMAP.md) into concrete, verifiable engineering milestones.  
**Reference Engine:** BeamNG.drive `0.41.0.0.332972` ([`research/beamng_041_audit.md`](research/beamng_041_audit.md))  
**Reference Hardware:** AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 32 GB RAM  
**Benchmark Profiles:** `ivanovo_golden_sector` (`1.0 m`), `ivanovo_city_slice` (`1.0 m`), `ivanovo_shuya_v2` (`4.0 m`)  
**Current Execution Snapshot (`8bf1e52`, `1,316/1,316` effective offline pytest, see [`STATUS.md`](STATUS.md)):** **T1-1..T1-6** live-verified (`shuya_v2` rebuilt: **`road_col` invalid detail errors `121 → 0`!**) · **T2-1..T2-7** live-verified (incl. **live CCD overlay drive**: `+164` TSStatics, `0` missing CCD assets, `145.4/107.54 FPS` solo, `87.57 FPS` traffic6) · **T3-1..T3-4** live-verified (`DrivingSchool` `ext_loaded=true` `3` scenarios on `city_slice` public/CCD & `shuya_v2`, `0` audio errors) · **T4-1..T4-2** opt-in ready (`e794c07`, default OFF) · **T5-1** **6/6 Oblast cities `10/10 validate`** · **T5-2** complete · **T5-3** **Option B/C v3 PROVEN sub-25 ms** (`registerMs=14.38 ms`, `reloadStaticCollision=1.01 ms`, `worstCommitMs=18.19 ms`, `chunkSwapMs=23.96 ms`, `frame_hitch_ms=4.68 ms`, Floating Origin `0.42 mm`, RAM `-5.51 MiB` / VRAM `0.0 MiB` soak; fix harness spawn/probe `hitZ` + `mapmgr.lua:235`) · **T5-4 & T6-1..T6-2** next (`F:` `63.9 GiB` free).

---

## Tier 1 — Mandatory Fixes (World Integrity & Core Physics)

| ID | Milestone | Primary Modules | Offline & Live Acceptance Criteria |
|---|---|---|---|
| **T1-1** | **Road Asphalt Physics & Per-Class Grades** | `terrain/builder.py`, `beamng/materials.py`, `roads/bridges.py`, `tests/test_road_physics_and_grades.py` | Bounded `RoadVerge` (`ASPHALT_OLD`, excluded from `GroundCover`, zero lawn-to-asphalt bloat) + optional local `Colmesh-1` `ASPHALT` road collision ribbons for narrow/diagonal streets on `>= 2 m` grids. Configurable per-class grade limits (`4.5%` trunk – `7.5%` residential), chained profile smoothing, post-junction/bridge relaxation. **Live:** 4-wheel `groundModel` = `ASPHALT`/`ASPHALT_OLD` across road center & outer edges on `ivanovo_shuya_v2`; `damage = 0` on bridges & junctions. |
| **T1-2** | **Railway System V2 (Issue #7 Fix)** | `roads/railways.py`, `build.py`, `tests/test_railways_v2.py` | Fix silent `Z = 0` export (`ground_sampler` required) and pass `build` to `railways_to_corridors()`. 1520 mm gauge + sleepers + R65 rails + `Colmesh-1` + far LOD (`500–1000 m` chunks), railway bridges, flush drivable level crossings (`damage = 0` at `40–60 km/h`, GOST `1.3.1`/`1.3.2`, shlagbaums), platforms/signals/switches, electrified-only catenary, `railways_map.json`. **Live:** railways clearly visible at ground level on `city_slice` & `shuya_v2`, smooth crossing drive. |
| **T1-3** | **PDD, Markings, Overhead Gantries & Trolleybus Catenary** | `roads/semantics.py`, `roads/markings.py`, `roads/signage.py`, `roads/materials.py`, `roads/props.py`, `roads/trolleybus.py`, `tests/test_pdd_markings_overhead.py` | `RoadNetworkIR` single source of truth. Stop lines `1.12`/`1.13` strictly on incoming lanes; crisp `1.3` vs `1.1`; zero bluish glare; variable asphalt wear/patches/ruts (verified 0.41 textures); signs `1.34.1`–`1.34.3`, dynamic `5.15.1`/`5.15.2`, `5.19`, `6.10.1`/`6.10.2` on G-/P-gantries; zero signs/poles inside lanes; config-toggleable OSM trolleybus catenary (`trolley_wire=yes` / `route=trolleybus`, visual-only `LOD0`, verified height/poles/intersections). **Live:** visual inspection across downtown Ivanovo & Р152. |
| **T1-4** | **Native AZS Refueling & Canopy Clearance** | `urban/fuel_facilities.py`, `urban/dressing.py`, `build.py`, `tests/test_azs_and_keepout_integrity.py` | Suppress overlapping OSM `building=roof`/canopy/small buildings inside `canopy_clear_zone` before building export; preserve real adjacent shop buildings. Emit native 0.41 `facilities/facilities.facilities.json`, `BeamNGGameplayArea`, `BeamNGPointOfInterest`, and level-scoped Lua hook **without modifying global BeamNG user settings**. **Live:** 3+ AZS stations clean of intruding buildings and natively refuelable in freeroam. |
| **T1-5** | **World Integrity (`SpatialKeepoutIndex`) & Water/Keepout Fixes** | `world_constraints.py`, `vegetation/forest.py`, `vegetation/groundcover.py`, `water/extract.py`, `water/export.py`, `tests/test_keepout_water_roads.py` | Fix all 5 `WaterBody.outer_ring` (+ `inner_rings`) bugs, flooded-bank `z <= water_z + 0.35 m` guard, `_WATER_TERRAIN_LAYER_NAMES`, `GroundCover` anti-bleed. Unified `SpatialKeepoutIndex` covering roads, sidewalks, railways, water, buildings, AZS, playgrounds, parking entrances, sight triangles. Upgrade water visuals with verified 0.41 textures. **Live:** 0 trees in Uvod/Teza/lakes; 0 grass through asphalt/sidewalks. |
| **T1-6** | **Stock BeamNG AI Traffic Compatibility** | `roads/build.py`, `roads/junctions.py`, `roads/navgraph.py`, `tests/test_navgraph_traffic.py` | Sync `DecalRoad` directional lanes/bridges + `signals.json` stop-line alignment; clean-room lane-level directed `navgraph` with config toggle `traffic.navgraph_mode: decalroad | lane_graph`. **Live:** stock **Spawn Traffic** drives right-hand lanes cleanly, crosses bridges without veering, obeys red lights, and records real Traffic FPS. |

---

## Tier 2 — Core Quality Overhaul

| ID | Milestone | Primary Modules | Offline & Live Acceptance Criteria |
|---|---|---|---|
| **T2-1** | **Official-Map-Grade Atmosphere, Sky, Clouds & Weather Presets** | `beamng/level.py`, `tests/test_night_and_atmosphere.py` | BeamNG 0.41 `CloudLayer` (`altitudeKm`, `cirrusCoverage`, `cirrusDensity`, multi-layer), `ScatterSky` (day + night gradients, `nightCubemap`, `Moon_Glow_Mat`, stars), `TimeOfDay v2` (`57°N, 41°E`), `ForestWindEmitter`, `LevelInfo` aerial fog + temperature curve. 6 presets (`clear_day`, `partly_cloudy`, `overcast`, `morning_fog`, `sunset`, `night`). **Live:** matched before/after daylight & overcast screenshots with natural aerial perspective. |
| **T2-2** | **Deterministic Night Lighting & Street/Courtyard Lamps** | `beamng/night_lighting.py`, `buildings/materials.py`, `buildings/export.py`, `roads/props.py` | Solar-driven level-scoped Lua controller driving `Stages[1]` `emissiveMap` + `instanceOpacity` (`~0 FPS` cost) with deterministic per-building and per-window variation (staggered dusk turn-on, late-night lights-out, warm/cool tints, no repeating patterns), plus warm sodium & neutral LED street/courtyard/AZS lamps. **Live:** verified across courtyards, small streets, AZS, and rural highways with measured night FPS. |
| **T2-3** | **Seasons & Snow Anywhere / SkyCycle Groundwork** | `beamng/seasons.py`, `tests/test_night_and_atmosphere.py` | `SeasonProfile` registry (`summer` default + `autumn`, `winter`, `spring` profiles) using native 0.41 groundmodels (`SNOW`, `SNOW_PACKED`, `SNOWBANK`, `ICE`, `SLUSH`, `ASPHALT_WET`) and preserving **Snow Anywhere** & **SkyCycle** compatibility. |
| **T2-4** | **Russian Architecture V2 & Multi-Typology Orthodox Churches** | `buildings/mesh.py`, `buildings/materials.py`, `buildings/grammar.py`, `buildings/footprints.py`, `tests/test_churches_and_courtyards.py` | Weathered PBR facade atlases (vertical grime/AO, realistic windows, varied balconies, Cyrillic storefronts), 3D entrance groups (`подъезды`), roof superstructures, `ГСК` garages. Procedural Orthodox churches (3D onion domes, 8-pointed crosses, drums, apses, tiered bell towers, `bld_dome_{gold,blue,green}`, far-LOD silhouettes) with strict non-Orthodox guard. **Live:** matched before/after screenshots of facades & Ivanovo/Shuya churches. |
| **T2-5** | **Block/Quarter-Level Courtyard System** | `urban/dressing.py`, `buildings/fences.py`, `tests/test_churches_and_courtyards.py` | Prioritize real OSM `leisure=playground`, `leisure=pitch`, `amenity=parking`, `service=driveway`, and `entrance=*`; procedurally fill only missing gaps with facade-aligned, terrain-sampled props and zero overlaps. **Live:** courtyard walkthrough & overhead verification on `city_slice` & `shuya_v2`. |
| **T2-6** | **Hybrid CCD Local Profile & Asset Manifest Automation** | `scripts/build_ccd_manifest.py`, `assets/manifest.py`, `assets/ccd_n2.py`, `assets_external/` (gitignored) | Exhaustive inventory (`.scratch/ccd_full_inventory.md`) mapped to local-default CCD manifest (PDD signs, signals, gantries, railway barriers/platforms, AZS, bus stops, kiosks, garages, courtyard props, hero church) with cached `.dae`/BC7 `.dds` cooking. Public repo & default open build remain **100% CCD-independent** (`git status` / `validate` verified). |
| **T2-7** | **`WorldFeatureIR` & Quality Presets** | `world_ir/` (or `ir/`), `config.py`, `build.py` | Unified `WorldFeatureIR` across subsystems + 4 build/runtime Quality Presets (`Performance`, `Balanced`, `High`, `Ultra`) controlling LODs, vegetation/courtyard density, lighting budgets, and optional collision ribbons. |

---

## Tier 3 — Extended Gameplay, Navigation, Audio & World Editor

| ID | Milestone | Primary Modules | Acceptance Criteria |
|---|---|---|---|
| **T3-1** | **Maps, BigMap POIs & Companion Navigation** | `beamng/level.py`, `roads/signage.py`, `roads/railways.py`, `roads/navgraph.py` | Settlement/river/street signage (`5.23`/`6.10.2`), BigMap/QuickTravel POIs, `railways_map.json` + bus-route layers, clean JSON telemetry/map export for optional Companion view. |
| **T3-2** | **Living World & BeamNG 0.41 Spatial Audio** | `beamng/audio.py` [NEW], `beamng/level.py`, `urban/` | Native 0.41 `dynamicAudioEmitters` (`forestData.audioSFX.json`, `ribbonData.audioSFX.json`), `SFXEmitter` urban/river/rail zones, `ForestWindEmitter`, scheduled transit bus loops (`busLine`). |
| **T3-3** | **Gameplay, Career & Russian PDD Driving School** | `gameplay/` [NEW], `facilities/`, `missions/` | Native 0.41 hooks for `freeformDelivery`, `delivery`, `parking.lua`, `speedTraps.lua`, `taxi.lua`, `rally`, `career/modules/fuel.lua`, and Russian PDD Driving School missions. |
| **T3-4** | **World Inspector → World Editor & Persistent Overrides** | `scripts/road_reality_audit.py`, `overrides/` [NEW], `configs/overrides/` | Interactive Leaflet inspector with external panorama links (zero tile scraping); persistent overrides pinned to OSM ID + coordinates for buildings/roads/infrastructure/hero models; incremental area rebuild; source/license provenance tracking; **100% of manual edits survive regeneration**. |

---

## Tier 4 — Experimental Prototypes (Opt-In, Performance-Gated)

| ID | Milestone | Primary Modules | Acceptance Criteria |
|---|---|---|---|
| **T4-1** | **Living Windows (Interior Mapping / POM)** | `buildings/materials.py`, `shaders/` | Opt-in parallax interior mapping prototype for residential/commercial windows (Humus / ArtStation / BeamNG POM reference); verified visual depth and `< 2%` FPS delta on RTX 3080. |
| **T4-2** | **Interactive Environment & Physics LOD** | `roads/props.py`, `urban/dressing.py`, `lua/` | Opt-in breakable/yieldable roadside props (delineators, light fences, signposts) with distance-gated Physics LOD; `0` hitches `> 33 ms` under stock Traffic. |

---

## Tier 5 — Final Stage: Full Seamless 1:1 Ivanovo Oblast (Strictly AFTER Tiers 1–2)

| ID | Milestone | Primary Modules | Acceptance Criteria |
|---|---|---|---|
| **T5-1** | **Multi-City Generator Universality Validation** | `configs/regions/` | Build and live-verify unchanged RusNG pipeline on **Kineshma, Plyos, Vichuga, Palekh, Teikovo, Yuryevets** (Volga riverfronts, hilly terrain, historic centers); zero Ivanovo-hardcoded failures. |
| **T5-2** | **`BeamNG.Earth` Seamless Streaming Research** | `docs/research/beamng_earth_streaming.md` [NEW] | Deep technical study of `https://github.com/TecnaGamer/BeamNG.Earth`: Floating Origin, dynamic physical surface, geometry/object/vegetation streaming, velocity prefetch, multi-tier LOD, dynamic `navgraph`, vehicle state preservation across origin shifts, local pre-generated cache. Explicitly confirms **portal-based Variant A remains rejected**. |
| **T5-3** | **2-Sector Seamless Streaming Prototype** | `streaming/` [NEW], `lua/ge/extensions/rusng_stream.lua` | Live-verified 2-sector continuous drive with **zero loading screens, zero level switching**, Floating Origin shift with intact vehicle/suspension/camera/AI state, dynamic surface + building + forest + navgraph streaming, and stable RTX 3080 FPS/VRAM. |
| **T5-4** | **Full 1:1 Seamless Ivanovo Oblast Build** | `sectors/oblast.py`, `configs/ivanovo_oblast_sectors.yaml` | **Gated on T5-3 success.** Pre-generated local sector cache covering `~220 × 145 km` streamed seamlessly in one continuous BeamNG world, verified across multi-city Oblast road trips (e.g., Ivanovo → Plyos, Ivanovo → Kineshma → Yuryevets). |

---

## Tier 6 — Long-Term Content Expansion & Multi-Sim

| ID | Milestone | Primary Modules | Acceptance Criteria |
|---|---|---|---|
| **T6-1** | **Assetto Corsa `.kn5`/CSP Exporter** | `exporters/assettocorsa/` | Export `WorldFeatureIR` sectors to Y-up `.fbx`/`.kn5` (`1ROAD_*`/`1WALL_*`, `ksPerPixel*`, `fast_lane.ai`, CSP `GrassFX`/`RainFX`/`LightsFX`). |
| **T6-2** | **Multi-Region Russian World Generator** | `configs/regions/*.yaml`, `biomes/` | Regional biome, architecture, and GOST preset packs enabling any Russian Oblast build from a single YAML config + open OSM/DEM data. |
