# BeamNG.drive 0.41 & North Cascades Local Engine Audit

**Engine Build Audited:** `BeamNG.drive 0.41.0.0.332972` (local read-only inspection)  
**Reference Official Level:** **North Cascades** (`content/levels/snowy_mountain.zip`, `2,161` packaged files, `4096 × 4096` terrain, `wip: true`)  
**Raw Audit Sources:** `.scratch/beamng_041_deep.json`, `.scratch/railways_audit.json`  
**Modding Policy (`NOTE_FOR_MODDERS.md`):** Never modify `F:\SteamLibrary\steamapps\common\BeamNG.drive`. All RusNG user levels deploy strictly to `C:\Users\kiril\AppData\Local\BeamNG\BeamNG.drive\current\levels\`.

---

## 1. Native GroundModels (`gameengine.zip -> art/groundmodels.json`)

BeamNG 0.41 defines **34 native groundmodels**. Using standard native names (rather than custom or non-standard aliases) guarantees full tire physics, particle/skidmark behavior, and compatibility with seasonal mods such as **Snow Anywhere**.

| Category | Native `groundModelName` Values | Key Empirical Parameters (0.41) |
|---|---|---|
| **Paved / Urban** | `ASPHALT`, `ASPHALT_OLD`, `ASPHALT_PREPPED`, `ASPHALT_WET`, `COBBLESTONE` | `ASPHALT`: `static=0.98`, `sliding=0.70`, `skidMarks=true`, aliases `groundmodel_asphalt1`, `concrete`, `concrete2`. `ASPHALT_OLD`: `static=0.96`, `sliding=0.67`. `ASPHALT_WET`: `static=0.89`, `sliding=0.57`, `roughness=0.30`. |
| **Unpaved / Natural** | `DIRT`, `DIRT_DUSTY`, `DIRT_DUSTY_LOOSE`, `GRASS`, `GRAVEL`, `GRAVEL_WET`, `MUD`, `ROCK`, `SAND` | `GRAVEL`: `static=0.69`, `sliding=0.74`, `roughness=0.44`. `GRAVEL_WET`: `static=0.62`, `sliding=0.60`. `DIRT`: `static=0.70`, `sliding=0.73`. `MUD`: `static=0.55`, `defaultDepth=0.15`. |
| **Winter / North Cascades** | `ICE`, `SLUSH`, `SNOW`, `SNOWBANK`, `SNOW_PACKED` | `SNOW`: `static=0.38`, `sliding=0.31`, `roughness=0.65`. `SNOW_PACKED`: `static=0.57`, `sliding=0.36`. `SNOWBANK`: `static=0.60`, `defaultDepth=0.10`, `shearStrength=12000`. `ICE`: `static=0.40`, `sliding=0.22`. `SLUSH`: `static=0.65`, `sliding=0.45`, `defaultDepth=0.005`. |
| **Structures / Special** | `BRANCHES_STRONG`, `FRICTIONLESS`, `KICKPLATE`, `LEAVES_STRONG`, `LEAVES_THIN`, `METAL`, `METAL_TREAD`, `PLASTIC`, `RUMBLE_STRIP`, `SHOCK_ABSORBER`, `SLIPPERY`, `SOFT_COLLISION_GENERAL`, `SPIKE_STRIP`, `VOID`, `WOOD` | Native support for metal bridge decks/rails (`METAL`), timber/sleepers (`WOOD`), and tactile/rumble surfaces (`RUMBLE_STRIP`). |

**RusNG Implications:**
- `RoadVerge` uses `ASPHALT_OLD` / `ASPHALT` strictly on boundary quads intersecting paved carriageways (never broad lawns).
- Optional local collision road ribbons (`Colmesh-1`) for narrow/diagonal streets on coarse grids (`>= 2 m`) can assign `ASPHALT` directly without bloating terrain-layer painting.
- Future winter/autumn presets (`beamng/seasons.py`) map directly to native `SNOW`, `SNOW_PACKED`, `SNOWBANK`, `ICE`, `SLUSH`, `ASPHALT_WET`, and `GRAVEL_WET`, preserving **Snow Anywhere** compatibility.

---

## 2. Atmosphere, Clouds, Sky & TimeOfDay v2 (North Cascades Reference)

Inspection of `levels/snowy_mountain/main/MissionGroup/Level_object/` confirmed the exact BeamNG 0.41 schemas:

- **`CloudLayer` (verified 0.41 fields):**
  - `altitudeKm` (`1.3`), `cirrusCoverage` (`0.5`), `cirrusDensity` (`0.05`), `coverage` (`0.8`), `texture` (`levels/snowy_mountain/art/skies/SkyNormals_05.dds`), `windDirection` (`[0.996, 0.087]`), `windSpeed` (`0.3`).
  - Note: `altitudeKm`, `cirrusCoverage`, and `cirrusDensity` are **valid official BeamNG 0.41 fields** (not deprecated).
- **`ScatterSky` (verified 0.41 fields):**
  - Day gradients: `ambientScaleGradientFile`, `colorizeGradientFile`, `fogScaleGradientFile`, `sunScaleGradientFile`.
  - Night & astronomy: `nightGradientFile`, `nightFogGradientFile`, `nightCubemap: "nightCubemap"`, `moonEnabled`, `moonMat: "Moon_Glow_Mat"`, `moonScale`, `moonAngularSize`, `moonIllumination`, `moonLightColor`, `starVisibility`, `starLatitude`, `starLocalSiderealTime`, `meteorRate`.
  - Scattering & flare: `skyBrightness` (`40`), `mieScattering`, `occlusionScale`, `flareType: "BNG_Sunflare_3"`, `flareScale`.
- **`TimeOfDay` (version 2):**
  - `version: 2`, `latitude`, `longitude`, `month`, `day`, `dstRule`, `startTime`, `axisTilt`, `play`, `enableStartTimeFallBack`.
  - RusNG can pin real Ivanovo Oblast coordinates (`lat ~57.00`, `lon ~41.00`) for authentic Central Russian sun angles and summer/winter day length.
- **`LevelInfo`:**
  - `fogDensity`, `fogAtmosphereHeight`, `fogColor`, `temperatureCurveC` (time-of-day temperature curve in °C), `visibleDistance` (`50000`), `globalEnviromentMap`.
- **`ForestWindEmitter`:**
  - `strength` (`1.5`), `gustFrequency` (`0.1`), `gustStrength` (`0.1`) — adds natural wind motion to tree canopies and groundcover.

---

## 3. Terrain, Road, Water & Scene Architecture (North Cascades Reference)

North Cascades (`snowy_mountain.zip`) SceneTree class inventory (`2,161` files total):
- `TSStatic`: `11,300` | `DecalRoad`: `3,101` | `SimGroup`: `276` | `Prefab`: `167` | `SpotLight`: `74` | `PointLight`: `47` | `GroundCover`: `26` | `River`: `26` | `SpawnSphere`: `8` | `BeamNGGameplayArea`: `2` | `BeamNGPointOfInterest`: `2` | `TerrainBlock`: `1` | `forest`: `1`.

Key verified asset patterns:
- **Terrain Materials:** 21 `TerrainMaterial` entries bound via `TerrainMaterialTextureSet`, referencing shared `/assets/materials/terrain/asphalt/m_asphalt/t_sm_terrain_base_asphalt_{b,r,nm}.png` and level-local snow/ice/rock/grass layers.
- **Road Wear & Edge Decals (`art/decalroad/`):** Built-in 0.41 textures for damaged asphalt normals, dirt/moss road edges, asphalt variation layers, fallen leaves, parking lines, slippery road edges, and snow roads; bridge guardrails via `/assets/meshes/props/assembly_kit/ak_guardrail_001/ak_bridge_guardrail_001.dae`.
- **Water (`WaterPlane`, `River`, `WaterBlock`):** Uses `rippleTex: "/levels/snowy_mountain/art/water/ripple_2.png"`, `foamTex: "/core/art/water/foam_b.color.png"` (or `riversuds_b.color.png`), and `depthGradientTex: "/levels/snowy_mountain/art/water/depthcolor_ramp_washington_01.png"`.

---

## 4. Native Gas Stations (`facilities/facilities.facilities.json`)

BeamNG 0.41 uses a clean declarative format verified in `levels/snowy_mountain/facilities/facilities.facilities.json`:
- `gasStations[]` entries with `id`, `name`, `description`, `energyTypes` (`["gasoline", "diesel"]`), `pumps: [["<area_obj>", "<icon_obj>"], ...]`, and `prices` (`priceBaseline`, `priceRandomnessGain`, optional `displayObjects`).
- Paired with native `BeamNGGameplayArea` (oriented pump stall box) and `BeamNGPointOfInterest` (pump marker) in the SceneTree.
- Combined with a level-scoped Lua hook, RusNG AZS refueling works in freeroam **without modifying any global BeamNG user settings**.

---

## 5. Native Spatial Audio, Gameplay, Career & UI Systems (0.41)

- **Spatial Audio (`dynamicAudioEmitters/`):**
  - `forestData.audioSFX.json` (forest/wind ambient emitters), `ribbonData.audioSFX.json` (river/road ribbon audio), plus `SFXEmitter` nodes grouped under `Amb_2D`, `Amb_3D`, and `Snapshots`.
- **Gameplay & Career Lua Hooks:**
  - Gameplay (`lua/ge/extensions/gameplay/`): `freeformDelivery`, `delivery`, `parking.lua`, `speedTraps.lua`, `taxi.lua`, `police.lua`, `pursuit`, `rally`, `traffic.lua`, `walk.lua`, `discover.lua`, `markerInteraction.lua`.
  - Career (`lua/ge/extensions/career/modules/`): `fuel.lua`, `delivery`, `speedTraps.lua`, `quickTravel.lua`, `spawnPoints.lua`, `milestones`, `garageMode.lua`, `testDrive.lua`.
- **UI Apps & Editor Tooling:**
  - UI Apps: `Navigation`, `ArrowGPS`, `Compass`, `Traffic`, `busLine`, `PoliceInfo`, `PhotoSpeedCameraOverlay`, `MoveOffInstructor`, `WheelsDebug`, `AdvancedWheelDebug`.
  - Editor tools: `audioForestEditor.lua`, `audioRibbonEditor.lua`, `heroRoadEditor.lua`, `biomeTool.lua`, `groundModelDebugHelper.lua`, `assemblySpline.lua`.

---

## 6. Diagnosed Railway Defect Root Cause (`.scratch/railways_audit.json`)

Parallel inspection of `src/ivanovo2beam/build.py` and deployed `ivanovo_city_slice` / `ivanovo_shuya_v2` railway chunks exposed the exact cause of invisible railways (Issue #7):
1. `build.py:1480` called `export_railways(...)` **without passing `ground_sampler`**, causing `build_railway_geometry()` to fall back silently to `base_z = 0.0` — placing all `rail_chunk_*.dae` vertices (`Z = 0.0 / -0.35`) **100–130 m underground** beneath Ivanovo's `105–135 m` terrain.
2. `build.py:1056` called `railways_to_corridors(railways)` without `build`, skipping `3.5%` longitudinal embankment grade smoothing.
3. Legacy chunks used `4000 m` extents with `collisionType: "Visible Mesh Final"`, lacked sleepers, bridges, level crossing decks/barriers, far LODs, and electrified catenary.

This audit directly governs **Tier 1 (Railway System V2)** in [`ROADMAP.md`](../ROADMAP.md) and [`BACKLOG.md`](../BACKLOG.md).
