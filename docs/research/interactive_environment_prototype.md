# Interactive & Destructible Environment — Research & Physics LOD Prototype

**Scope:** Tier 4 opt-in prototype for RusNG (`ivanovo2beam`) on **BeamNG.drive `0.41.0.0.332972`**  
**Status:** Research audit + offline Python/Lua prototype (`src/ivanovo2beam/interactive/`). **Default `enabled: false`. Not yet benchmarked live in BeamNG.**  
**Isolation Guarantee:** Read-only inspection of `F:\SteamLibrary\steamapps\common\BeamNG.drive`. Zero modifications to the BeamNG installation, zero global user settings changes, zero third-party mod bundling.

---

## 1. Executive Summary

RusNG's city slices contain thousands of static roadside props (`TSStatic` chunks). Spawning all of them as live jbeam vehicles/objects at load time would saturate CPU physics threads, break bindless/draw budgets, and violate the **`0` hitches `> 33 ms`** frame budget.

The safe, stock-BeamNG-0.41-compatible design is an **opt-in Spatial Physics LOD system**:
- **Far away:** props remain zero-cost batched static meshes (`TSStatic` chunk).
- **Inside activation radius (`activate_radius_m`):** up to `max_swaps_per_frame` eligible props (strictly gated by per-category toggles) swap from their static representation to a lightweight dynamic representation (or native jbeam prop vehicle / pre-pooled prop slot).
- **Hysteresis (`deactivate_radius_m > activate_radius_m`):** prevents thrashing/flicker when a player drives along the boundary.
- **Persistent state:** displaced transforms, damage states, and broken flags persist in memory (and are serialisable) across chunk sleep/despawn cycles so knocked-over signs do not magically teleport upright until reset.
- **Settling / sleep:** dynamic props whose speed stays below `settle_velocity_eps` for `settle_time_s` freeze/simplify to a low-cost static sleeping pose at their displaced transform.

---

## 2. BeamNG.drive 0.41 Native Breakable & Prop Mechanisms (Locally Verified)

Read-only inspection of `F:\SteamLibrary\steamapps\common\BeamNG.drive\content\vehicles\` confirmed the following built-in stock jbeam prop archives in `0.41.0.0.332972`:

| Prop Archive (Verified) | Included `.jbeam` File(s) | Relevant RusNG Category |
|---|---|---|
| `delineator.zip` | `vehicles/delineator/delineator.jbeam`, `delineator_posts.jbeam` | `delineator` |
| `roadsigns.zip` | `vehicles/roadsigns/roadsigns.jbeam`, `roadsigns_sign.jbeam` | `road_sign` |
| `trashbin.zip` | `vehicles/trashbin/bin.jbeam` | `trash_bin` |
| `crowdbarrier.zip` | `vehicles/crowdbarrier/crowdbarrier.jbeam`, `crowdbarrier_L1..L4.jbeam` | `light_fence` |
| `barrier.zip` | `vehicles/barrier/barrier.jbeam` | `barrier` |
| `barrier_plastic.zip` | `vehicles/barrier_plastic/barrier_plastic.jbeam` (+ color variants) | `barrier` |
| `bollard.zip` | `vehicles/bollard/bollard.jbeam` | `bollard` |
| `cones.zip` | `vehicles/cones/cones.jbeam` | (auxiliary traffic prop) |
| `trafficbarrel.zip` | `vehicles/trafficbarrel/trafficbarrel.jbeam` | (auxiliary workzone prop) |
| `streetlight.zip` | `vehicles/streetlight/streetlight.jbeam` | (future heavy pole candidate) |

> [!NOTE]
> Stock BeamNG 0.41 does **not** ship dedicated native jbeam vehicles for `dumpster`, `young_tree`, or `bus_stop_glass`. For those categories, our prototype tracks metadata and reserves safe placeholder/custom-jbeam slot names (`none` / custom opt-in asset paths) rather than referencing nonexistent game zips.

### 2.1 Static-to-Dynamic Swap Constraints in 0.41
- **Full `spawnObject()` / `core_vehicles.spawnNewVehicle()` per prop is expensive:** spawning a jbeam vehicle compiles/instantiates physics nodes, beams, and flexbodies. Spawning dozens in a single frame **will** cause `> 33 ms` hitches.
- **Mitigation:**
  1. Strict `maxSwapsPerFrame` cap (default `2` swaps/frame).
  2. Pre-filtered spatial grid query (never scan all world props each frame).
  3. Distance-sorted activation queue (nearest prop inside `activate_radius_m` swaps first).
  4. Dynamic prop lifecycle states: `static` → `dynamic` → `settled` (sleep/frozen at displaced transform) → `static` (restored only on explicit reset or after clearing displaced state).

### 2.2 Terrain & Snow Deformation Prospects (0.41 GroundModels)
As documented in [`beamng_041_audit.md`](beamng_041_audit.md), BeamNG 0.41 exposes native groundmodels with depth/shear parameters:
- `MUD`: `defaultDepth=0.15`
- `SNOWBANK`: `defaultDepth=0.10`, `shearStrength=12000`
- `SLUSH`: `defaultDepth=0.005`
- `SNOW`, `SNOW_PACKED`, `ICE`, `GRAVEL`, `GRAVEL_WET`, `SAND`, `DIRT`

Stock BeamNG handles tire sinkage/drag via groundmodel depth parameters, **not** persistent runtime 3D terrain heightfield carving saved in `.ter` files. Any runtime 3D rut carving or crash-dirt mesh overlay requires an external script/mod (or a dedicated future decal/mesh-strip prototype).

---

## 3. Community Mod Assessment (Honest Verification Status)

RusNG does **not** bundle, modify, or redistribute any third-party destruction mod. Below is an honest assessment distinguishing **verified public info** from **unverified details**.

### 3.1 *PROP DESTRUCTION & TERRAIN DEFORMATION* (author: `astiwhyte`)

| Aspect | Status | Notes |
|---|---|---|
| **Distribution** | Verified (public web search) | Distributed via the official BeamNG.drive Repository / forums. |
| **Reported Features** | Verified (public descriptions) | Session-based 3D ruts on mud/sand/snow/dirt, grass tearing, crash dirt, knockable roadside props (signs, bollards, bins, cones, fences, guardrails, heavy poles), smart prop reset when driving away, in-game settings overlay (`\`), compatibility notes with *Snow Anywhere*. |
| **Non-Destructive Map Behavior** | Verified (public descriptions) | Changes are dynamic/session-only; disabling the mod or reloading resets the map. |
| **License / Redistribution** | **UNVERIFIED (no explicit SPDX license found)** | Standard BeamNG Repository terms restrict redistribution/re-uploading/repurposing source code or assets without author permission. **Do NOT copy or bundle.** |
| **Exact 0.41.0.0.332972 Compatibility** | **UNVERIFIED live** | Public listings cite 0.41-era support, but RusNG has **not** installed or benchmarked this mod against `ivanovo_city_slice` / `ivanovo_shuya_v2`. |
| **Performance / Hitch Behavior** | **UNVERIFIED live** | Public forum notes warn heavy crashing / dense prop clusters can impact performance. Must be benchmarked separately if tested by a user. |

### 3.2 *Breakable World* (author: `MLMods` / `ML2000`)

| Aspect | Status | Notes |
|---|---|---|
| **Distribution & Pricing Model** | Verified (public web search) | Proprietary community mod; versions initially released behind paid early access (e.g., Patreon). |
| **License / Redistribution** | Verified (restrictive / proprietary) | Author retains all rights; explicit prohibition on re-uploading, mirroring, or redistributing files. **Do NOT copy, reverse-engineer, or bundle.** |
| **Exact Internal Architecture** | **UNVERIFIED** | Not inspected (closed/proprietary distribution). |
| **Exact 0.41.0.0.332972 Compatibility** | **UNVERIFIED live** | Not installed or tested against RusNG levels. |
| **RusNG Interoperability** | **UNVERIFIED** | Unknown how it detects or overrides RusNG batched `TSStatic` chunks without custom per-prop scene nodes. |

**Conclusion:** Both mods remain strictly **optional user-installed experiments**. RusNG's own core must stay 100% self-contained, stock-BeamNG-safe, and free of proprietary third-party code.

---

## 4. Chunk Unbatching Strategy (Zero Full-Chunk Rebuilds)

In RusNG, static roadside props are normally merged into spatial chunks (e.g., `250–500 m` `.dae` meshes) to keep draw calls low. Rebuilding an entire chunk `.dae` on impact is **unacceptable** (causes massive CPU/GPU stalls and invalidates bindless buffers).

Our recommended **slot-based unbatching architecture** avoids full-chunk rebuilds:

1. **Tier A — Always Batched (Non-Interactive):** Distant props and static infrastructure (heavy concrete poles, curbs, curbsides, distant fences) remain in merged `.dae` chunks permanently.
2. **Tier B — Individual Static `TSStatic` Pool (Opt-In Interactive Categories):** Only when `interactive.enabled = true` **and** a specific category toggle is `true`, props belonging to that category are emitted as lightweight **individual `TSStatic` instances** sharing a single instanced mesh/material (or grouped into a small `interactive_props` manifest referencing their exact object name, transform, and category).
   - **Swap static → dynamic:** toggle `staticObj:setHidden(true)` (plus disable static collision via `col = false` or pre-assigned non-colliding placeholder when active) and spawn/unpool the dynamic representation at the exact world transform. **Zero chunk rebuilds.**
   - **Settle:** once speed `< settleVelocityEps` for `settleTimeS`, freeze/sleep the dynamic object at its displaced `(pos, rot)` or update `staticObj` to the displaced transform and release the dynamic slot back to the pool.
   - **Reset:** restore `staticObj` to original `(pos, rot)` with `setHidden(false)` and clear persisted damage state.

---

## 5. Physics LOD Frame Budget (`0` Hitches `> 33 ms`)

| Parameter | Default | Purpose |
|---|---|---|
| `enabled` | `false` | Master opt-in switch; zero runtime overhead when disabled. |
| `cell_size_m` | `64.0` | Spatial hash grid cell size for O(1) neighbourhood lookup. |
| `activate_radius_m` | `60.0`–`120.0` (per category) | Distance from camera/vehicle to enqueue static → dynamic swap. |
| `deactivate_radius_m` | `activate_radius_m + 20.0`..`30.0` | Hysteresis margin preventing boundary thrashing. |
| `max_swaps_per_frame` | `2` | Hard cap on static↔dynamic transitions per `onUpdate` tick. |
| `max_active_dynamic` | `16` | Hard ceiling on simultaneously simulated dynamic props. |
| `settle_velocity_eps` | `0.15` m/s | Speed threshold below which a prop is considered resting. |
| `settle_time_s` | `1.5` s | Duration below `settle_velocity_eps` before sleeping/simplifying. |

**Target hardware budget (Ryzen 5 7500F / RTX 3080 10 GB / 32 GB RAM):**
- Spatial grid query (9-cell neighbourhood around player): **ESTIMATE** `< 0.05 ms` / frame.
- `max_swaps_per_frame = 2` with pre-loaded prop pool: **ESTIMATE** `< 1–2 ms` peak frame delta, targeting **`0` hitches `> 33 ms`**.
- All estimates above are **NOT measured** — live profiling in BeamNG 0.41 is required before enabling by default on any slice.

---

## 6. Prototype Module Layout (`src/ivanovo2beam/interactive/`)

- [`physics_lod.py`](../../src/ivanovo2beam/interactive/physics_lod.py):
  - Priority categories: `delineator`, `road_sign`, `trash_bin`, `dumpster`, `light_fence`, `barrier`, `bollard`, `young_tree`, `bus_stop_glass`.
  - `InteractiveConfig` (defaults to `enabled=False`, every category individually toggleable and disabled by default).
  - `SpatialGrid` for deterministic O(1) cell lookup and activation/deactivation hysteresis.
  - `PhysicsLODManager` offline state machine enforcing `max_swaps_per_frame`, `max_active_dynamic`, persistent displaced/damaged state, and settle/sleep transitions.
  - `export_interactive_manifest()` writing `interactive_props.json`.
- [`lua_gen.py`](../../src/ivanovo2beam/interactive/lua_gen.py):
  - Generates camelCase underscore-free level-scoped GE Lua extension `rusng<PascalLevel>Interactive.lua` with `M.onExtensionLoaded = M.load`.
  - Exports `interactive_config.json` / `interactive_props.json` bindings cleanly for future `integrator-w5` wiring.
