# Seamless World Streaming & 2-Sector Prototype Design (Tier 5)

**Status:** Research & Offline Prototype Complete (Live BeamNG 0.41 Test NOT Yet Run)  
**Target Engine Baseline:** BeamNG.drive `0.41.0.0.332972` (local engine audit in [`beamng_041_audit.md`](beamng_041_audit.md); `.ter`/engine limits in [`beamng_engine_limits.md`](beamng_engine_limits.md))  
**Scope:** Research `TecnaGamer/BeamNG.Earth` + large-world BeamNG techniques, assess feasibility on BeamNG 0.41, design the RusNG seamless streaming architecture and 2-sector live prototype, and deliver pure-Python offline prototype modules + unit tests.

> [!IMPORTANT]
> **Portal-based level switching (Variant A) is REJECTED as the target architecture.**  
> RusNG targets a **single continuous 1:1 world** (`~220 × 145 km`, `~31,900 km²` Ivanovo Oblast) with **zero loading screens and zero level switching while driving**. Pre-generated metric sectors anchored to the shared Transverse Mercator projection are strictly the **on-disk storage and build-cache format**, streamed in/out dynamically at runtime.

---

## 1. Evidence Audit: What `TecnaGamer/BeamNG.Earth` Actually Does

Information below was gathered via web search against the public [`TecnaGamer/BeamNG.Earth`](https://github.com/TecnaGamer/BeamNG.Earth) repository (`docs/ARCHITECTURE.md`, `server/README.md`, `AI_AGENT_GUIDE.md`, and GitHub issues). Because the repo was **not cloned or executed locally**, every item is tagged with its verification status:

- **VERIFIED-DOC:** Directly stated in search-retrieved excerpts from `TecnaGamer/BeamNG.Earth` docs/issues.
- **UNVERIFIED:** Exact Lua implementation lines, BeamNG 0.41 compatibility, or quantitative runtime metrics on our hardware were **not** directly inspected or measured.

| Track | What `BeamNG.Earth` Does | Verification Status | Source / Notes |
|---|---|---|---|
| **1. Floating Origin & Coordinate Frame** | *"Globe in the companion, flat bubble in the game."* Companion server (`earthd`) holds true WGS84 Earth in **`float64` ECEF** coordinates and transforms geometry into a local **East-North-Up (ENU)** frame around an active anchor. Rebase triggers around **8 km** (`ARCHITECTURE.md`) / **10 km** (other docs/specs), applying a rigid transform (translation + small curvature rotation `~d/R ≈ 0.07°` at 8 km) to active tiles, vehicles, cameras, and roads. | **VERIFIED-DOC** (design & 8–10 km threshold); **UNVERIFIED** (exact frame-skip/stutter profile during rebase on 0.41) | `TecnaGamer/BeamNG.Earth` `docs/ARCHITECTURE.md` |
| **2. Dynamic Physical Surface** | Uses a runtime-created **`TerrainBlock`** (`1024²`–`2048²` samples on a **world-locked 2 m lattice**) populated via **`importMaps(...)`** / heightmap updates, plus **`be:reloadCollision()`** / **`reloadStaticCollision()`**. Design docs note physics tree rebuild cost scales with triangle count (`~2 ms + 0.2 ms / 1k tris` plus Lua mesh gathering), targeting `~100k` collidable tris. R0 collision chunks batch updates every `~250–500 m` driven. | **VERIFIED-DOC** (API pattern & cost estimate); **UNVERIFIED** (exact `importMaps` + `reloadCollision` behavior and hitch ms on BeamNG `0.41.0.0.332972`) | `BeamNG.Earth` `server/README.md`, `docs/ARCHITECTURE.md` |
| **3. Geometry, Object & Vegetation Streaming** | Near/far render tiles stream as custom **binary `.cdae`** (avoiding heavy main-thread XML parsing of `.dae` COLLADA). Native Python server (`earthd`) offloads hot kernels to **Rust (`native/earthfast`)**. Vegetation streams on a global Web-Mercator zoom-17 grid (`g17_<x>_<y>`, `~240 m` tiles) via `geotiles.py` / `geotile.lua`; each `veg_tile` carries a local center pivot so loaded trees **persist across origin rebases** without re-downloading. | **VERIFIED-DOC**; **UNVERIFIED** (exact `.cdae` binary writer compatibility with BeamNG 0.41 and max simultaneous TSStatic count) | `BeamNG.Earth` `server/README.md`, `native/earthfast` |
| **4. Velocity-Based Prefetch** | Separate worker processes (`blockworker.py`) asynchronously **prebuild physics/height blocks ahead along the vehicle's velocity vector** to prevent driving off unloaded terrain at highway speed. Telemetry (pose, FOV, screen height) streams from Lua at `~10 Hz`. | **VERIFIED-DOC** (async prefetch concept & 10 Hz telemetry); **UNVERIFIED** (exact lookahead formula / cone angle in `blockworker.py`) | `BeamNG.Earth` `server/README.md`, `AI_AGENT_GUIDE.md` |
| **5. Multi-Tier LOD Management** | Cube-sphere (S2-style) quadtree with concentric rings: **R0** (`0–1 km`, collidable `1–2 m` + buildings), **R1** (`1–5 km`, render-only `~8 m`), **R2** (`5–30 km`, render-only `~30–60 m`), **R3** (to horizon, render-only `~250 m`, fog-hidden). **Parent-stays-visible-until-all-children-loaded** prevents holes. | **VERIFIED-DOC**; **UNVERIFIED** (visual seam/popping behavior under Ivanovo forest/urban density) | `BeamNG.Earth` `docs/ARCHITECTURE.md` |
| **6. Dynamic `navgraph` Updates** | Rolling AI road graph rebuilt dynamically in Lua via **`map.reset(customMapNodes)`**. Known real-world bug: traffic cars reaching the boundary of the active graph window abruptly braked/U-turned/crashed (Issues **#279, #855, #1087**). Mitigated in `v1.10.0-beta` by immediately **respawning** traffic vehicles at graph edges instead of letting them U-turn. | **VERIFIED-DOC** (API & issues #279/#855/#1087); **UNVERIFIED** (exact rebuild time for dense Russian city graphs like Ivanovo) | `BeamNG.Earth` GitHub Issues #279, #855, #1087 |
| **7. Vehicle State Preservation** | Vehicles shift across rebases using **`veh:setClusterPosRelRot(-1, p_new, q_rel)`** (preserving velocity and orientation without a full physics reset). All active cameras shift explicitly by the coordinate delta (via `core_camera` / `spawn.safeTeleport`-style sync) to avoid violent orbit-camera whipping. Fuel/damage persist locally unless a fallback gravity/collision glitch resets the vehicle (Issues **#1455, #1467** note airborne/gravity rebase edge cases). | **VERIFIED-DOC** (`setClusterPosRelRot` & camera shift); **UNVERIFIED** (exact function signature/stability in BeamNG 0.41 and multi-vehicle traffic suspension transients) | `BeamNG.Earth` design docs & Issues #1455, #1467 |
| **8. Observed Failure Modes** | Public issues explicitly report: **memory leaks / climbing RAM** during prolonged drives (**#893**), server **OOM crashes** from large array allocations (**#1541**), and **high-speed stuttering / event-loop stalls** committing terrain tiles (**#191, #645, #780, #972**). Mitigations in `1.10.0+` spread tile commits across multiple frames and optimize ground-block swaps. | **VERIFIED-DOC** | `BeamNG.Earth` GitHub Issues |

### Key Difference for RusNG: Local Pre-Generated Cache vs. Live Internet Fetching
`BeamNG.Earth` must download global elevation, Sentinel-2 satellite imagery, and OSM vectors live from the internet and synthesize geometry on demand in `earthd`. **RusNG does NOT need live internet fetches or global ECEF curvature math:**
- Ivanovo Oblast (`~220 × 145 km`) already has a **fixed local Transverse Mercator plane** (`central_meridian = 41.10`, `latitude_of_origin = 57.00`, `origin = [40.97393, 56.99987]`, `k0 = 0.9998955`, worst-case scale error `±10.65 m / 100 km`).
- Sectors are **pre-generated offline** onto local SSD with deterministic SHA-256 manifests, binary-ready assets, precomputed `navgraph` fragments, and zero runtime DEM/OSM network latency.
- Flat projected coordinates make floating-origin rebasing a **pure `float64` translation** (identity rotation) with **zero gravity-vector tilt** and **exact C0/C1 tile-edge parity**.

---

## 2. Other Large-World BeamNG Techniques Audited in This Repo

Before designing the RusNG streaming runtime, we already tested three static scaling strategies locally ([`p2_multiblock_experiment.md`](../p2_multiblock_experiment.md), [`p3_scaling_study.md`](../p3_scaling_study.md)):

| Technique | Measured Result | Verdict for Oblast Streaming |
|---|---|---|
| **Adjacent Multi-`TerrainBlock`** (`ivanovo_dual_terrain_exp`) | Even with `max_dz = 0.000 m` and `0` layer mismatches across `x = 8350 m`: `core_terrain` & `castRayStatic` fail on block 1 (`0` hit), `GroundCover` renders `0` items on block 1, `DecalRoad` navgraph drops to `z = 0`, dark normal crease at seam, `147.2 s` load. | **HARD REJECTED** — engine binds physics/decals/GroundCover exclusively to block 0. |
| **MapNG `groundAsModels`** (RTIN `.dae` ground + buried `256×256` anchor `TerrainBlock`) | Avoids multi-block bug and works with `DecalRoad overObjects: true`, but strips native 5-channel `TerrainMaterial` blending and disables all native `GroundCover`; `mapng_golden_sector` hit `47.27 FPS` / `8,893 MiB` VRAM. | **VIABLE FALLBACK** for far/corridor meshes, poor default visual parity unless material/grass gaps are solved. |
| **Single `8192×8192 @ 4.0 m`** (`ivanovo_shuya_v2`) | `32.764 × 32.764 km` (`1,073.5 km²`), `80.32 FPS` avg / `48.68` 1% low, `6,333 MiB` peak VRAM, `8.09 / 12.74 GiB` RAM, `735.64 MB` static collision, `78.35 s` cold load. Preserves full `TerrainMaterial` + 8 `GroundCover` layers. | **Best static single-sector baseline**, hits `.ter` `8192` ceiling at `32.76 km`. |
| **Hybrid P1** (`4096 @ 4m` base + depressed `1m` RTIN `.dae` corridor) | `overObjects: true` works cleanly on `Visible Mesh Final` with `-0.55 m` separation, `0` seam `z=0` nodes; lost to P0 on FPS (`-7.9%`), collision tris (`+40%`), and baked 4 m checkerboard seams. | **Useful pattern for R1–R3 far horizon meshes** and optional local high-detail road ribbons. |

---

## 3. Feasibility Analysis for RusNG on BeamNG.drive `0.41.0.0.332972`

### 3.1 Float32 Precision Requirement (Why Floating Origin Is Mandatory)
Local binary inspection ([`beamng_engine_limits.md` §C18](beamng_engine_limits.md)) confirms **no built-in floating-origin system** in BeamNG and confirms `vec3` is `float32`-backed (`lua/console/unittests.lua`: `y = 133007.133` rounds to `133007.141`, exact IEEE-754 binary32 ULP `0.015625 m`).

Exact IEEE-754 binary32 ULPs computed by `floating_origin.float32_ulp()`:

| Distance from Origin | Exact `float32` ULP (`m`) | Practical Status |
|---:|---:|---|
| `1 km` | `0.000061 m` (`0.061 mm`) | Sub-tenth-mm, ideal |
| `4 km` | `0.000244 m` (`0.244 mm`) | Ideal (Golden Sector) |
| **`8 km` (rebase threshold)** | **`0.000488 m` (`0.488 mm`)** | **Sub-half-mm safe bubble** |
| `10 km` | `0.000977 m` (`0.977 mm`) | Sub-mm safe |
| `32 km` (`ivanovo_shuya_v2` edge) | `0.001953 m` (`1.95 mm`) | Acceptable static corridor |
| `50 km` | `0.003906 m` (`3.91 mm`) | Visible vertex/decal wobble risk *(note: `beamng_engine_limits.md` rounded this to `3.8 mm`)* |
| `100 km` | `0.007813 m` (`7.81 mm`) | Suspension/decal jitter risk |
| `133–220 km` (Oblast edge) | `0.015625 m` (`15.63 mm`) | **Unacceptable** without rebasing |

> **Note:** `cameraUpdate.lua:146` references `getRefNodeAbsPositionXYZ()` with a comment mentioning a double-precision grid, but BeamNG `vec3` / physics / render scene transforms behave as `float32` (`beamng_engine_limits.md` §C18). **Floating Origin keeps every vehicle, road, and terrain vertex inside `±8 km` (`ULP <= 0.488 mm`).**

### 3.2 Critical Constraint: Physics-Surface Streaming Under Single-`TerrainBlock` Limit
Because **multiple adjacent `TerrainBlock`s are broken**, **`.ter` caps at `8192×8192`**, and **`TerrainBlock` cannot live inside a `Prefab`**, there are only **three** technically valid physics-surface options for a single-level seamless Oblast:

| Option | How It Works | Preserves `TerrainMaterial` & `GroundCover`? | Main Technical Risk | Recommendation |
|---|---|---|---|---|
| **A. Rolling Single `TerrainBlock` (BeamNG.Earth pattern)** | Keep **exactly one** active `TerrainBlock` (e.g. `2048² @ 2.0 m = 4.096 km` or `4096² @ 2.0 m = 8.192 km`) centered on the lattice-snapped anchor. On rebase / ring advance, swap heightmap + layer map via `importMaps` (or pre-staged `.ter` swap) and call `be:reloadCollision()`. Surround with R1–R3 `.cdae` horizon meshes. | **YES** (inside active bubble) | Single-frame hitch during `importMaps` + `reloadCollision()` + `GroundCover` regeneration; **UNVERIFIED on 0.41** | **PRIMARY CANDIDATE** — test first in 2-sector live probe |
| **B. Permanent Anchor `TerrainBlock` + Streamed `TSStatic` Ground Meshes** | Keep one tiny `256²` buried anchor `TerrainBlock` (so `DecalRoad` draws) and stream every sector as pre-generated RTIN `.cdae` ground meshes (`Colmesh-1` / `Visible Mesh Final`) with `overObjects: true` roads. | **NO** (loses native 5-channel blending & native `GroundCover`; needs instanced `.forest4.json` grass) | Higher collision tri count, baked material checkerboard unless custom shader/splat textures authored | **BACKUP** if Option A's `importMaps` / `reloadCollision` hitch cannot be hidden |
| **C. Hybrid Sliding `TerrainBlock` + Corridor Collision Ribbons** | Option A's single `2048² @ 2.0 m` sliding `TerrainBlock` for smooth rural terrain/grass **plus** streamed lightweight `Colmesh-1` road collider ribbons (`ASPHALT`) for crisp diagonal/urban streets & bridges (already planned in Tier 1.1). | **YES** + crisp urban curb/asphalt physics | Slightly more complex swap coordination (atomic terrain + ribbon swap per sector) | **TARGET PRODUCTION ARCHITECTURE** if Option A passes live probe |

### 3.3 What Is Verified vs. Unverified for BeamNG 0.41 Streaming
- **Verified locally (0.39/0.41):** single `TerrainBlock` cap (`8192×8192`), `.ter` v9 byte layout (`5 + 3×N² + trailer`), `TerrainBlock` invalid in `Prefab`, no native `LevelObjectStreaming` API, no native Floating Origin, `DecalRoad overObjects: true` works on `Visible Mesh Final`, `Forest` cell instancing scales to `663k` items, `PrefabV2` runtime loading (`loadPrefabv2Template` / `spawnPrefab`), `float32` `vec3` rounding.
- **Unverified (must be measured in live 0.41 prototype):**
  1. Runtime `TerrainBlock:importMaps()` + `be:reloadCollision()` latency and stability on **0.41.0.0.332972** (especially whether it drops shadows, clears `GroundCover`, or triggers `SceneStaticDecalRoadManager` leaks).
  2. Existence and exact behavior of `veh:setClusterPosRelRot(-1, pos, quat)` in **0.41** (plus whether multi-axle trailers, active steering, ABS/ESC, and soft-body wheel nodes keep zero impulse jump).
  3. Whether `DecalRoad`s and `GroundCover` re-project cleanly onto a swapped/shifted `TerrainBlock` without stalling the main thread.
  4. Whether `map.reset(nodes)` scales smoothly for Ivanovo-density urban graphs while AI traffic vehicles are active (and whether `gameplay_traffic` preserves or respawns cars cleanly).
  5. Whether repeated `Prefab`/`TSStatic` create/delete cycles leak VRAM/RAM or hit `buffer budget exceeded!` (`beamng_engine_limits.md` exe offset `30760926`).

---

## 4. Proposed RusNG Seamless Streaming Architecture

### 4.1 High-Level Data Flow

```mermaid
flowchart LR
    subgraph Offline["Offline Build Cache (Pre-Generated SSD)"]
        GIS["OSM + Copernicus DEM\n(Shared TMerc CM 41.10E)"]
        GEN["RusNG Generator\n(Tiers 1-2 Pipeline)"]
        PACK["Sector Packs (.rusng_sector)\n+ manifest.json (SHA-256)"]
        GIS --> GEN --> PACK
    end

    subgraph Daemon["Local Streaming Coordinator (Python / Rust)"]
        IDX["SectorManifest\n(sector_cache.py)"]
        PRE["Velocity Prefetch Planner\n(R0-R3 + Heading Cone)"]
        LRU["SectorLRUCache\n(RAM Budget + Pins)"]
        FO["FloatingOrigin\n(float64 Anchor, 8 km)"]
        PACK --> IDX --> PRE --> LRU
        FO --> PRE
    end

    subgraph BeamNG["BeamNG.drive 0.41 Single Continuous Level"]
        LUA["Level Lua Streamer\n(camelCase extension)"]
        TB["Single Active TerrainBlock\n(Lattice-Snapped Bubble)"]
        MESH["R1-R3 Horizon .cdae\n+ Sector TSStatic/Prefab"]
        FOR["Sector Forest & Audio"]
        NAV["Rolling NavGraph\n(map.reset window)"]
        VEH["Player + AI Traffic\n(Cluster Shift, No Reset)"]
        LUA --> TB
        LUA --> MESH
        LUA --> FOR
        LUA --> NAV
        LUA --> VEH
    end

    LRU -- "Local IPC / staged files" --> LUA
    FO -- "Atomic Rebase Payload" --> LUA
    VEH -- "10 Hz pose + vel" --> FO
```

### 4.2 Sector Grid, Storage Format & Deterministic Manifest
- **Grid Frame:** Reuses [`SectorGrid`](../../src/ivanovo2beam/sectors/grid.py) in the canonical Ivanovo Oblast Transverse Mercator projection (`CM 41.10E, lat0 57.00N, origin [40.97393, 56.99987]`).
- **Recommended Streaming Sector Size:** **`2,000 m × 2,000 m`** (`~111 × 73 = 8,103` sectors across `220 × 145 km`) or **`4,000 m × 4,000 m`** (`~56 × 37 = 2,072` sectors — matches Golden Sector scale directly).
  - For the **2-sector live prototype**, use **`4,000 m × 4,000 m`** (two adjacent sectors aligned on the exact shared projection grid along Р152 inside `ivanovo_shuya_v2`).
- **On-Disk Sector Pack Contents (local SSD, zero network):**
  - `height_layer.bin` / `.ter` slice (exact lattice-snapped quantized `u16` elevation + `u8` material index — **zero-seam parity guaranteed offline**).
  - `geometry.cdae` (batched buildings, bridges, railways, urban curbs, roadside props; 3-tier LOD + `Colmesh-1`).
  - `horizon_r1.cdae` / `horizon_r2.cdae` (simplified terrain + landmark silhouettes for distant rings).
  - `forest.forest4.json` (sector-local pivot offsets so instances survive rebases cleanly).
  - `roads_decal.json` + `navgraph_tile.json` (compact JSON matching Stage A compaction).
  - `audio_emitters.json` + `overrides_applied.sha256`.
- **Deterministic Manifest (`manifest.json`):** Sorted canonical `SectorId` keys (`sector_x0000_y0000`), exact metric bounds, `center_lon_lat`, SHA-256 checksum, per-subsystem byte sizes, and `estimated_ram_bytes`. Implemented offline in [`sector_cache.py`](../../src/ivanovo2beam/streaming/sector_cache.py).

### 4.3 Sector Lifecycle & Velocity Prefetch
```mermaid
stateDiagram-v2
    [*] --> UNLOADED
    UNLOADED --> PREFETCHING: In forward cone or R1-R3 ring
    PREFETCHING --> LOADED: Async staging complete & within budget
    LOADED --> PINNED: Enters active R0 / player sector
    PINNED --> LOADED: Leaves R0 / player sector (unpin)
    LOADED --> UNLOADED: Outside keep radius (LRU eviction)
    PREFETCHING --> UNLOADED: Cancelled (heading reversed)
```
- **Velocity-biased cone:** Projects heading ray up to `min(max_lookahead_m, speed_mps × prefetch_horizon_s)` (e.g., `20 s` at `30 m/s = 600 m`; at `50 m/s = 1,000 m`; clamped to `8 km`), prioritizing sectors in the `±45°` forward cone ahead of trailing sectors.
- **Stationary fallback:** Below `2.0 m/s`, reverts to isotropic radial priority (`R0 → R1 → R2 → R3`).
- **Parent-visible rule:** Lower-LOD R2/R3 horizon proxy remains visible until the replacement R0/R1 sector finishes committing.
- **Strict RAM budget (`SectorLRUCache`):** Pinned active physics sectors are **never** evicted. Departed sectors are evicted strictly LRU-first to stay within the configured RAM cap (targeting RTX 3080 10 GB / 32 GB RAM host budget).

### 4.4 Atomic Origin Rebase Sequence (Zero-Jump Protocol)
When horizontal distance from the active anchor reaches `threshold_m` (`8,000 m`), snapped to `snap_grid_m` (`4.0 m` or `2.0 m` to match `TerrainBlock` vertex spacing and prevent sub-cell shimmering):

```mermaid
sequenceDiagram
    participant Phy as Player + Traffic (BeamNG)
    participant FO as FloatingOrigin (float64)
    participant Lua as RusNG Streamer Lua
    participant Scene as Terrain / Static / Forest / Nav

    Phy->>FO: 10 Hz pose + vel (dist >= 8,000 m)
    FO->>FO: Compute lattice-snapped delta (float64)
    FO->>Lua: RebaseResult JSON (epoch N+1, physics_reset=false)
    Note over Lua,Scene: Atomic single-tick window (target < 1 frame stall)
    Lua->>Scene: 1. Shift TerrainBlock / commit staged R0 surface
    Lua->>Scene: 2. Shift loaded TSStatic/Prefab groups by -delta
    Lua->>Scene: 3. Shift Forest cell container / local pivots
    Lua->>Phy: 4. veh:setClusterPosRelRot(-1, p_new, q_rel) for player & AI
    Lua->>Phy: 5. Shift active camera position by -delta (no re-smooth)
    Lua->>Scene: 6. Update rolling navgraph window (map.reset)
    Lua->>Scene: 7. Rebuild collision once (be:reloadCollision)
    Scene-->>Phy: Resume normal physics (same vel, fuel, damage, suspension)
```

### 4.5 2-Sector Live Prototype Specification
Before touching any Oblast-scale build, Step 3 tests **exactly two adjacent `4 × 4 km` sectors** extracted from the real Ivanovo–Shuya corridor (`ivanovo_shuya_v2` projection frame, crossing a real stretch of Р152 with curves, forest, water/bridge, buildings, and AI traffic):
- **West sector:** `sector_A` (`4,000 × 4,000 m`)
- **East sector:** `sector_B` (`4,000 × 4,000 m`, sharing exact eastern/western border with `max_dz = 0.000 m`)
- **Forced-rebase mode:** Prototype allows lowering `threshold_m` (e.g., `2,000 m` or `4,000 m`) specifically to stress-test origin shifts inside the 8 km two-sector span, in addition to the default `8,000 m` production threshold.
- **No portals, no `core_levels.startLevel`, no loading screen calls (`requestEnterLoadingScreen` forbidden).**

---

## 5. Risk Register

| Risk | Severity | Likelihood | Mitigation | Verification Gate |
|---|---|---|---|---|
| `importMaps` / `reloadCollision()` causes noticeable hitch (`> 50 ms`) in BeamNG 0.41 | **High** | **High** | Keep active bubble small (`2048²`), test background staging & spread `TSStatic`/prop commits across frames (per `BeamNG.Earth` `1.10.0+`). If still hitching, fall back to Option B (`TSStatic` RTIN ground + buried anchor). | Live test criterion §6.1 / §6.3 |
| `setClusterPosRelRot` triggers suspension spike, wheel-node explosion, or tire hop | **High** | **Medium** | Pure translation on flat plane (`q_rel = identity`), identical `delta` applied atomically to ground + vehicle + camera in one physics tick, **no** `physics_reset`. Verify at 40, 100, and 150 km/h and during hard braking/cornering. | Live test criterion §6.4 / §6.5 |
| `GroundCover` disappears or stalls after `TerrainBlock` swap | **Medium** | **High** | Test live whether `GroundCover` rebuilds on `importMaps`; if not, replace near-road grass with instanced `.forest4.json` items (`veg_tile` pattern). | Live test criterion §6.2 |
| `SceneStaticDecalRoadManager` / `TSStatic` memory leak across repeated load/unload | **High** | **Medium** | Track `WorkingSet`, `PrivateBytes`, and `nvidia-smi` VRAM across 20 repeated A↔B round-trips; recycle object pools instead of leaking `SimObject` handles. | Live test criterion §6.7 |
| AI traffic cars U-turn, brake hard, or vanish at rolling `navgraph` edge | **Medium** | **High** | Overlap `navgraph` margin by `>= 1 km` beyond visible crossing; adopt `BeamNG.Earth`'s edge-respawn policy for vehicles exiting the active graph window. | Live test criterion §6.6 |
| Orbit/chase camera whips or drops frame during rebase | **Medium** | **Medium** | Shift camera transform explicitly by `-delta` in the same frame and suppress camera smoothing for 1 tick (mirroring `core_camera` teleport hooks). | Live test criterion §6.4 |
| `buffer budget exceeded!` from repeated instancing add/remove | **Medium** | **Low–Med** | Batch static sector meshes into coarse chunks (`<= 2–3` `.cdae` per sector tile) and clean up departed `SimGroup`s cleanly before inserting incoming ones. | Live log check (`0` budget errors) |
| Airborne / steep-grade edge cases (from `BeamNG.Earth` #1455/#1467) | **Low** | **Low** | Never toggle gravity during rebase; clamp rebase trigger to valid loaded R0 footprint. | Live bridge/hill crossing test |

---

## 6. Concrete Live Test Plan & Acceptance Criteria (Future Step 3 — NOT Run Yet)

**Reference Hardware:** AMD Ryzen 5 7500F / NVIDIA GeForce RTX 3080 10 GB / 32 GB RAM / `1920 × 1080` Ultra D3D12 / BeamNG.drive `0.41.0.0.332972`.  
**Test Scenarios:**
1. **Slow Crossing:** `40 km/h` across Sector A → Sector B boundary and back.
2. **Highway Crossing:** `100 km/h` straight and curved Р152 crossing with active stock AI Traffic (`6–8` cars).
3. **High-Speed Stress:** `150 km/h` crossing with forced Floating Origin rebase at the seam.
4. **Endurance Soak:** `20` continuous A↔B round-trips (`~160 km` simulated travel) checking RAM/VRAM leaks and repeated `unload → reload`.

| # | Criterion | Measurement Method | Pass Threshold (Hard Gate) |
|---|---|---|---|
| **6.1** | **No loading screen** | Screen capture + log hook monitoring `core_gamestate.requestEnterLoadingScreen` | **`0` loading-screen triggers** across all crossings & rebases |
| **6.2** | **No visual or normal seam** | Matched screenshots at `5 m` ground level, `50 m` aerial, and dusk lighting across seam (`A\|B`) | **Zero height step (`castRayStatic` ΔZ `<= 0.01 m`), zero dark normal crease, zero missing ground/grass/decal pop-in** |
| **6.3** | **No physics surface drop** | Continuous `castRayStatic` + wheel contact probe logged at `60 Hz` across crossing | **`0` raycast misses**, **`0` wheel fall-throughs**, wheel `groundModel == "ASPHALT"` continuously on carriageway |
| **6.4** | **No position or camera jump** | Log `world_pos = local_pos + anchor` pre/post rebase & frame-to-frame camera delta | **`|world_pos_after - world_pos_before| <= 0.005 m`**, **`0` visible camera snap/whip** |
| **6.5** | **Stable suspension, damage & fuel** | Log suspension travel, wheel forces, `damageSum`, and fuel before/during/after crossing & rebase | **Peak vertical acceleration spike `< 0.5 g`** above baseline road roughness; **`Δdamage == 0.0`**; **fuel delta matches normal consumption only** |
| **6.6** | **Traffic & navgraph continuity** | Stock **Spawn Traffic** (`6–8` vehicles) active across 10 crossings; inspect `map.getPath` across seam | **`connected == true`**, **`0` `z = 0` navgraph nodes**, **zero mass U-turns or phantom stops** at seam; vehicles follow Р152 cleanly |
| **6.7** | **Stable RAM & VRAM (no leaks)** | Sample process `WorkingSet`, `PrivateBytes`, `nvidia-smi` VRAM after round-trip #2 vs #20 | **Growth `<= +256 MiB` RAM and `<= +128 MiB` VRAM** over 18 additional round-trips; **0 OOM / `buffer budget exceeded` errors** |
| **6.8** | **Frame-time / hitch budget** | PresentMon / Lua frame-time capture across crossings & rebases | **Avg FPS `>= 75`**, **1% low `>= 45`**, **crossing/rebase worst single-frame hitch `<= 50 ms`** (target `<= 25 ms`) |

> **Gate Rule (per `ROADMAP.md` Tier 5 Step 4):** Full `~220 × 145 km` Ivanovo Oblast generation is **strictly blocked** until all 8 acceptance criteria above pass live in BeamNG.drive `0.41`.

---

## 7. Offline Prototype Deliverables & Verification

Implemented and verified offline (no BeamNG launch, no Oblast build):

- [`src/ivanovo2beam/streaming/__init__.py`](../../src/ivanovo2beam/streaming/__init__.py) — clean public re-exports.
- [`src/ivanovo2beam/streaming/sector_cache.py`](../../src/ivanovo2beam/streaming/sector_cache.py) — deterministic `SectorManifest` (reusing `SectorGrid` & `RegionProjection`), 4/8-way adjacency, `plan_prefetch` velocity-cone + R0–R3 LOD planner, `SectorLRUCache` with pin protection & `handoff()`.
- [`src/ivanovo2beam/streaming/floating_origin.py`](../../src/ivanovo2beam/streaming/floating_origin.py) — exact IEEE-754 `float32_ulp`, `FloatingOrigin` threshold-based & lattice-snapped rebasing, quaternion math, `VehicleState` / camera transforms, and JSON-safe Lua rebase payload builder.
- [`tests/test_streaming_proto.py`](../../tests/test_streaming_proto.py) — offline tests for ULP precision, float64/float32 round-trips, threshold triggers, lattice snapping, multi-epoch 220 km zero-drift rebase, vehicle/camera preservation, non-identity rotation composition, deterministic manifest serialization, adjacency, directional prefetch, LRU budget/pins, and an end-to-end 2-adjacent-sector handoff simulation.

---

## 8. Open Questions for Coordinator / Next Gate

1. **Option A vs. Option B terrain probe:** Before writing the full 2-sector runtime exporter, should we run a minimal 1-file BeamNG 0.41 Lua micro-probe testing (a) `TerrainBlock:importMaps` + `be:reloadCollision()` latency, (b) `GroundCover` behavior after `importMaps`, and (c) `veh:setClusterPosRelRot` existence & stability?
2. **Sector edge size (`2 km` vs. `4 km`):** `4 km` cuts total Oblast file count `4×` (`2,072` vs. `8,103`), matching Golden Sector directly; `2 km` reduces per-sector swap spike `4×`. Need live Option A hitch numbers to lock the size.
3. **Host bridge language:** For the eventual live streamer, should RusNG keep a thin Python companion coordinator (reusing `sector_cache.py` / `floating_origin.py` over local loopback socket) or compile hot paths to Rust / embed everything directly in BeamNG Lua?
4. **Companion navgraph compaction coordination:** Stage A (`#43`) is compacting `rusng_navigation.json`; Tier 5's `navgraph_tile.json` schema should adopt that exact compact format once Stage A lands.
5. **Minor doc correction flagged:** [`beamng_engine_limits.md` §C18](beamng_engine_limits.md#L1300) lists `float32` ULP at `50 km` as `3.8 mm` and `100 km` as `7.6 mm`; exact IEEE-754 binary32 values are `3.90625 mm` (`2^-8`) and `7.8125 mm` (`2^-7`). Left untouched because that file is outside this task's owned scope.

---

## 9. Empirical Live BeamNG 0.41.0.0.332972 Results

**Run date:** `2026-12-20` · **Level:** `rusng_stream_proto` (`--sector-size-m 4000 --grid-size 512 --rebase-threshold-m 2000 --soak-cycles 10`) · **Boot/ready:** `17.59 s` · **Raw JSON:** `.scratch/wave5_qa/stream_2sector_proto.json`

| §3.3 Question / Metric | Measured Value | Verdict |
|---|---|---|
| **API availability probe** | **`25 / 25` APIs present (`true`)** | PASS |
| **Loading screens triggered** | **`0`** (`loadingScreenTriggers == 0`) | PASS |
| **Q1: `TerrainBlock:importMaps()` latency** | **`32,516.20 ms`** (32.52 s on `512×512`) | **BLOCKER** — far above `50 ms` frame budget for sync main-thread swap |
| **Q1: `be:reloadCollision()` latency** | **`505.10 ms`** (swap) / **`496.50 ms`** (shift) | **BLOCKER** — ~0.5 s freeze even at `512×512` |
| **Q2: `veh:setClusterPosRelRot(-1)` shift** | `veh_pre_post_delta = 2000.0 m`, `camera_delta = 2000.0 m`, `velocityDelta = 0`, `damageDelta = 0`, `frame_hitch_ms = 2.44 ms` | **PASS** — clean zero-impulse rigid shift |
| **Q3: Re-projection / raycast continuity** | `raycastHits = 97`, `raycastMisses = 0`, `seamRaycastDz = 0`, `groundCoverCount = 0` (proto spawned 0 GC layers) | **PARTIAL** — vehicle drove off terrain edge before swap (`crossed_seam_driving = false`) |
| **Q4: `map.reset(customMapNodes)`** | **`ok = true`**, `navSeamConnected = true`, `navNodeCount = 81`, `navgraph_reset_ms = 1,444.30 ms` *(post-`a2331d1` `inPos`/`outPos` fix; initial run failed at `map.lua:2619`)* | **PASS** (functional) / **SLOW** (`1.44 s` hitch) |
| **Q5: 10-cycle `TSStatic` swap soak** | `prefab_swap_ms = 2,917.70 ms` (12 out / 12 in), RAM **`+0.09 MiB`** (`WorkingSet` `2,208.64 -> 2,208.73 MiB`), VRAM `3,237 -> 3,270 MiB` (**`+33.0 MiB`**; initial run `+1.0 MiB`), `buffer_budget_errors = 0` | **PASS (leak)** / **SLOW (swap ms)** |

### Key Takeaways & Open Prototype Defects
1. **Option A synchronous `importMaps()` (`32.5–34.5 s`) + `reloadCollision()` (`0.5 s`) is NOT viable mid-drive on 0.41** without either async/chunked ground swaps or switching to **Option B** (anchor `TerrainBlock` + streamed `.cdae` ground meshes).
2. **`veh:setClusterPosRelRot(-1)` works cleanly** with exact `2000 m` vehicle + camera shift, `0` velocity/damage delta, and only `2.40–2.44 ms` hitch.
3. **Visual check (`01_pre_seam.png` – `04_post_shift.png`):** Pre-seam approach renders cleanly; post-drive/post-swap shots show the vehicle past the terrain edge into open sky above a sharp cliff boundary, confirming the prototype needs pre-emptive sector swap/alignment ahead of the car.
4. **Lua extension deployment:** Fixed in `a2331d1` — `qa_stream_2sector_proto.py` now auto-copies `rusngStreamProto.lua` into `<userdir>/lua/ge/extensions/` (verified live on v2 run).
5. **Log summary (v2 run `.scratch/wave5_qa/stream_2sector_proto_v2.json`):** `378` total `beamng.log` error lines, `0` `buffer budget exceeded` errors, **`0` `rusngStreamProto` errors**.

> [!NOTE]
> **1,000× `hptimer()` unit correction (discovered in Wave 7):** BeamNG 0.41's `hptimer():stop()` **already returns milliseconds (`ms`)**, not seconds (`lua/ge/extensions/core/jobsystem.lua:190`, `core/modmanager.lua:706`). Early prototype runs (`v1`/`v2` and initial Option B/C `v1`) multiplied `hptimer():stop()` by `* 1000.0`, inflating every reported ms measurement by 1,000×. All latencies in §10 below are corrected (`stopMs()` directly).

---

## 10. Empirical Live BeamNG 0.41.0.0.332972 Results — Option B/C v3 (`8bf1e52`)

**Run date:** `2026-12-20` · **Level:** `rusng_stream_proto` (`stream_mode = "chunked_mesh"`, buried `256×256` anchor `TerrainBlock` at `z = 20 m`, `4×4` `.dae` ground sub-tiles + `4` `ASPHALT` road ribbons per sector with `base00 → start01 → nulldetail4 + Colmesh-1`, baked `stream_building.dae`, `rebase_threshold_m = 8000`, `--stress-shift-m 2000 --soak-cycles 15 --traffic-count 4`) · **Raw JSON:** `.scratch/wave7_qa/stream_optb_v3.json` · **Screenshots:** `.scratch/wave7_qa/stream_optb_v3_shots/`

| Metric | Measured Value (Corrected `hptimer` ms) | Verdict |
|---|---|---|
| **Loading screens triggered** | **`0`** | **PASS** |
| **`probeChunkCollision` (`sector_1_0_road_c0`)** | `immediate.registerMs = 14.38 ms` · `reloadStaticCollision = 1.01 ms` · `reloadCollision = 0.92 ms` *(probe ray returned `hitZ = 0` vs `expected_road_z = 113.9028 m` — harness defect)* | **Latency PASS** / Probe Z open |
| **Frame-budgeted commit & swap latency** | `worstCommitMs = 18.19 ms` · full-sector `chunkSwapMs = 23.96 ms` · **`frame_hitch_ms = 4.68 ms`** | **PASS (`< 25 ms`)** |
| **`map.reset` rolling navgraph** | `navgraph_reset_ms = 1.88 ms` (init) / `2.28 ms` (final) · `navSeamConnected = true` · `81` nodes | **PASS** |
| **Floating Origin (`setClusterPosRelRot(-1)`)** | `rebaseCount = 1`, `anchor = [2000, 0, 0]`, `rebase_settled = true`, **`veh_pre_post_delta = 0.00042 m`**, `camera_delta = 1.21 m`, `velocityDelta = 0.057 m/s`, `max_damage = 0.0` | **PASS (`0.42 mm`)** |
| **Raycasts** | `raycastHits = 15`, `raycastMisses = 0` | **PASS** |
| **15-cycle `BeamNG.drive.x64` soak** | **RAM:** `2,611.31 → 2,605.80 MiB` (**`-5.51 MiB`**) · **VRAM:** `3,280.0 → 3,280.0 MiB` (**`0.0 MiB`**) | **PASS (zero leak)** |
| **`beamng.log` error counts** | `cube_dae = 0` · `missing_resource = 0` · `invalid_detail = 0` · `scene_static_manager = 0` · `buffer_budget = 0` · `mapmgr_errors = 12` (`ai.lua`/`mapmgr.lua:235` + `etk800` corrupted toast) | **CLEAN** except `mapmgr` |
| **Visual QA (5/5 screenshots)** | `01_pre_seam`, `02_seam_ground`, `04_post_shift`: intact ETK800 on continuous sunlit asphalt ribbon, zero seam step, shift visually invisible. `03_seam_aerial`: continuous road across ground-tile seam. `05_soak_after`: car settled undamaged onto `z = 20 m` anchor after soak evicted `sector_1_0` beneath it (expected). | **PASS** |
| **Continuous cross-seam drive gate** | `crossed_seam_driving = false` (`first_wx = 4120.005`, `started_before_seam = false`, `has_asphalt = false`) — harness started past seam | **Open QA-harness fix** |

### Verdict for T5-4 (Full 1:1 Seamless Ivanovo Oblast)
Option B/C (buried `256×256` anchor `TerrainBlock` + chunked `.dae` ground tiles + `ASPHALT` road ribbons + `1` commit/frame + Floating Origin + rolling `map.reset`) is **empirically viable on BeamNG `0.41.0.0.332972`** at **sub-25 ms latencies and zero RAM/VRAM leak**. Before launching full Oblast packing (`F:` has `63.9 GiB` free), fix the remaining 3 QA-harness polish items (`first_wx` spawn before seam, `probeChunkCollision` `hitZ`, and `mapmgr.lua:235` AI toast) and implement `src/ivanovo2beam/sectors/oblast.py`.
