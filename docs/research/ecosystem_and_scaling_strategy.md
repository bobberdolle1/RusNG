# RusNG Ecosystem Benchmarks, Analogs & All-Russia Scaling Strategy

> [!NOTE]
> Research & architectural decision record (Step P10+ / Post-Road-System-V1). All claims about external projects below reflect publicly documented repositories and architectures verified on 2026-12-12; no proprietary third-party game assets are used.

---

## 1. Comparative Landscape: Real-World & Russian BeamNG Mapping Projects

| Project | Core Paradigm | Tech Stack | Strengths | Gaps vs. RusNG |
|---|---|---|---|---|
| **TecnaGamer / BeamNG.Earth** (MIT) | Companion server streams a local ~8 km East-North-Up (ENU) bubble around the vehicle with dynamic floating-origin rebasing | Python companion (`earthd`) + Rust native crate (`native/earthfast`) + BeamNG Lua mod (`ProceduralMesh` + hidden `TerrainBlock` collision) | Eliminates `float32` jitter at planetary scale; allows 1,000+ km cross-country drives without rebuilding fixed maps; real WGS84 ellipsoid (no Web-Mercator warp) | Generic world styling; relies heavily on satellite/OSM basics rather than deep regional GOST PDD signage, Soviet/Russian building grammar, or curated curb/sidewalk urban dressing |
| **Alezx311 / EarthNG & Earth2Road (TerraDrive)** | OSM + DEM → procedural 3D roads, stitched junctions, sidewalks, buildings, traffic rules + Godot preview or BeamNG mod ZIP | Python / 3D runtime + SUMO traffic integration | Good inspiration for intersection polygon stitching, traffic light signal coordination via SUMO concepts, and direct `.zip` export UX | Focused on broad geometry/traffic prototyping rather than tuned BeamNG 0.40 8192×8192 PBR TerrainBlock, `SceneStaticDecalRoadManager` constraints, or 240k native instanced forest |
| **MapNG** (`mapng.com` / `nikkiluzader/mapng`) | Web-hosted 1-click coordinate selector generating BeamNG `.zip` levels | Cloud backend + GeoTIFF/OSM pipeline | Zero-setup UX for casual players picking any location | Shallow procedural dressing, no Russian traffic semantics (`RoadNetworkIR`), no GOST R 51256/52289 markings or Cyrillic direction boards |
| **BeamNG_LevelCleanUp** (`alexkleinwaechter`) | Desktop GUI "Create Level Wizard" & cleanup utility | C# / .NET GUI wrapping GeoTIFF + OSM + material cleanup | Polished GUI wizard and Torque3D material/asset hygiene reference | Manual map creator workflow rather than fully procedural country-wide generator |
| **RusNG (Current)** | Pre-built 1:1 Transverse Mercator `8192×8192` single-`TerrainBlock` regional corridors + full Russian semantic IR (`RoadNetworkIR`, GOST markings/signs/Cyrillic, T.1/P.1 signals, `urban/`, Soviet architecture, 240k native `.forest4` foliage) | Python 3.13 + NumPy/Shapely/SciPy + Pillow + deterministic COLLADA `.dae` generator | Top-tier native Torque3D FPS (121–133 FPS @ 1080p Ultra DLSS, 0 steady-state hitches), deep Russian cultural/PDD fidelity, deterministic automated live BeamNG QA | Currently bounded per build (~33×33 km per level pack); heavy CPU stages (CPU-bound geometry/mesh generation in pure Python) |

---

## 2. Concrete Ideas Worth Adopting & Adapting

### A. From `TecnaGamer/BeamNG.Earth` (MIT License)
Under MIT license terms (with proper attribution if any code patterns are adapted):
1. **Floating-Origin ENU Rebasing ("Bubble World") for Tier-2 Endless Russia:**
   - BeamNG/Torque3D uses 32-bit floats for rendering and physics; single maps degrade beyond ~32–40 km from origin (`SceneStaticDecalRoadManager` already enforces a 2048 m local packing range).
   - `BeamNG.Earth` proves that keeping the player in an `~8 km` local ENU window and applying a periodic rigid-body rebase (`be:reloadCollision()` + Lua/native tile swap) removes fixed map boundaries completely — enabling **Ivanovo → Kostroma → Yaroslavl → Vladimir → Moscow** as a single seamless drive!
2. **Velocity-Vector Predictive Streaming + Hybrid Collision:**
   - Using an active local `TerrainBlock` strictly as a collision plane while streaming visual LOD chunks ahead of vehicle velocity fits our exact future multi-oblast streamer.
3. **Python Orchestrator + Rust Native Accelerator (`earthfast` pattern):**
   - Instead of abandoning Python, `BeamNG.Earth` kept Python for GIS/networking/coordination and moved tight vector/mesh/heightmap loops into a compiled Rust crate.

### B. From `Earth2Road` / `TerraDrive` & `MapNG`
1. **SUMO-Informed Signal Phases & Micro-Traffic Integration:**
   - Our `src/ivanovo2beam/roads/junctions.py` already outputs `trafficSignals.json` + `traffic_interface.json`. Borrowing SUMO-style actuated green-wave/phase validation for multi-junction corridors is the cleanest path to believable Russian AI traffic.
2. **Region Profile Picker CLI / UI (`MapNG` UX):**
   - RusNG already supports regional YAML configs (`configs/golden_sector.yaml`, `configs/ivanovo_shuya_v2.yaml`). Adding a thin TUI/Web wizard (`rusng wizard --bbox ...` or city-pair corridor presets) unlocks any Russian region in minutes.

---

## 3. Technology Stack Decision: Python vs. Rust vs. Go

**Recommendation: Hybrid Python + Rust (`PyO3` / `maturin` crate `rusng_core`), NOT a Go rewrite.**

### Why NOT Rewrite in Go?
- Go has strong HTTP/concurrency primitives, but weak geospatial, computational geometry, and raster ecosystems compared to Python's C/C++-backed `Shapely` (`GEOS`), `NumPy`, `SciPy`, `Rasterio` (`GDAL`), and `Pillow`.
- Rewriting 100+ modules, `RoadNetworkIR`, building grammars, and `pytest` suites into Go would stall feature velocity for months for zero runtime advantage over Rust+Python.

### Why Selective Rust (`PyO3` + `rayon`) Fits RusNG Perfectly
Looking at our real full-build timing on `ivanovo_shuya_v2` (`32.76 × 32.76 km`):
- `bridges` took `1346.7 s` (mesh extrusion + ground probing across 82 bridges & complex polygons),
- `buildings` took `272.1 s` (32,000 extruded buildings + fences across 562 chunks),
- `terrain` took `216.3 s` (DEM resampling + corridor grading + water carving on 67M cells),
- `urban_dressing` took `3146.7 s` originally due to an $O(N^2)$ `STRtree` rebuild inside `urban/dressing.py` (fixed now by hoisting pre-built spatial trees + `cKDTree` outside the edge loop!).

Once the Python algorithmic bottlenecks are fixed, the **4 ideal `PyO3`/`rayon` Rust kernels** (`rusng_core` crate) to take Ivanovo Oblast builds from ~30 min down to **< 45–60 seconds** (and enable real-time streaming) are:
1. **`rusng_core::osm`:** Parallel `.osm.pbf` block decoding + topological road/intersection slicing.
2. **`rusng_core::terrain`:** Multi-core (`rayon`) 8192×8192 bilinear DEM sampling, corridor profile solving, distance-field grading, and `.ter` binary encoding (cuts `216 s` terrain stage to **~5–10 s**).
3. **`rusng_core::mesh`:** Parallel COLLADA `.dae` XML buffer emission + vertex/index deduplication + `Colmesh-1` prism generation for buildings, bridges, urban curbs, and chunked signage (cuts minutes of pure-Python XML formatting to **~3–6 s**).
4. **`rusng_core::dds`:** Native parallel BC7/BC5 `.dds` texture cooking (`intel_tex_2` / `bc7enc`) for fast, crisp VRAM-efficient textures without Python subprocess/wrapper mismatches.

---

## 4. Two-Tier Roadmap: Ivanovo 1:1 Today → All of Russia Tomorrow

```
Tier 1 (Now -> Near Term): High-Detail Regional Mod Packs (.zip)
  ├── Any Russian region via YAML/OSM PBF + Copernicus GLO-30 DEM
  ├── 8192x8192 TerrainBlock + 240k native forest + 500m chunked urban/signage/buildings
  ├── Full Russian RoadNetworkIR (GOST markings, Cyrillic shields, T.1/P.1 signals)
  └── Ideal for multiplayer ("with friends" BeamMP packs!), consistent 120+ FPS, zero external daemon needed

Tier 2 (Mid -> Long Term): "RusNG Live" Floating-Origin Streamer
  ├── Companion daemon `rusngd` (Python + Rust `rusng_core`) serving pre-indexed Russian `.osm.pbf` + DEM
  ├── Dynamic ~8 km ENU bubble & rebase adapted cleanly from MIT `BeamNG.Earth` architecture
  ├── Streams RusNG's exact RoadNetworkIR chunks (bridges, GOST signs, Soviet blocks, birch belts) ahead of car
  └── Unlocks seamless multi-oblast driving (Ivanovo <-> Vladimir <-> Kostroma <-> Yaroslavl <-> Moscow)
```

### Immediate Next Engineering Milestones After Road System V1 Closeout
1. **Live Verification & Tuning (Current Build):** Confirm `8/8` live BeamNG gates, zero `SceneStaticDecalRoadManager` errors, edge `ASPHALT` physics, sign readability, and lush `240k` forests on `ivanovo_shuya_v2`.
2. **Real Russian Infrastructure Polish (`Urban V2 + Highways`):** Roadside guardrails (барьерные ограждения 11ДО), bus shelters (павильоны), streetlamps lighting at dusk/night, railroad crossing barriers/lights (`Т.6` / АПС), and custom multi-lane asphalt wear decals (колейность/трещины/заплатки — huge visual authenticity boost for Russian roads!).
3. **Multiplayer / BeamMP Packaging + Region Expansion:** Optimize mod `.zip` size (texture DDS compression + shared atlases -> target `< 180 MiB` compressed mod) and add a **2nd Golden Ring profile** (`ivanovo_vladimir` or `ivanovo_kostroma`) to prove 100% regional portability.
4. **Rust (`PyO3`) Native Core + AI Traffic V1:** Introduce `rusng_core` to drop rebuild time < 1 min and wire `trafficSignals.json` + lane graph into BeamNG AI traffic.
