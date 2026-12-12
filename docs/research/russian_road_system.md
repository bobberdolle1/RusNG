# Russian Road System V1 (ПДД РФ / GOST), Clean-Room `ccd2beam` & BeamNG Engine Audit, and P7 `urban/` Integration Contract

**Author:** `research-integration`  
**Date:** 2026-12-02  
**Target Project:** RusNG (`ivanovo2beam`) — Russian Road System V1 (`ivanovo_shuya_v2` & `ivanovo_golden_sector`)  
**Standards Covered:** ПДД РФ, ГОСТ Р 52289-2019, ГОСТ Р 51256-2018, ГОСТ Р 52290-2004 (with revisions), ГОСТ Р 50597-2017, ГОСТ 32945-2014, ГОСТ 32953-2014  

> [!IMPORTANT]
> **Clean-Room & Licensing Boundary:** `F:\Projects\ccd2beam` and local City Car Driving / BeamNG.drive game files were audited **strictly read-only** for engineering lessons, shader/collada/navgraph constraints, and asset inventory. **Zero proprietary geometry, textures, `.nvx2`, `.dds`, or `.dae` bytes** from CCD or BeamNG are copied into the RusNG repository. All Russian GOST signage, markings, and signal heads must be procedurally synthesized or reference BeamNG's shared runtime `/assets/materials/...` paths by URI only where appropriate.

---

## 1. Executive Summary

The existing `ivanovo2beam` road pipeline (`src/ivanovo2beam/roads/{network.py,build.py,materials.py,props.py,bridges.py,railways.py}`) produces clean, Z-aware `DecalRoad` surfaces, bridge decks, 1520 mm railways, W-beam guardrails, and basic `roadMarkingCuts` junction trimming. However, four structural gaps block authentic Russian road fidelity and safe AI/urban expansion:

1. **Italian Sign & Generic Marking Placeholders (`props.py`, `materials.py`):** `SIGN_SHAPES` points to BeamNG's Italian clutter signs (`italy_traf_sign_*` — wrong icons, missing `40`/`70` km/h buckets, no yellow-green fluorescent `5.19.1/5.19.2` crosswalk frames, no Cyrillic `5.23.1`/`5.24.1` settlement boards or `6.10.1`/`6.10.2` directional plates, no Russian `Т.1`/`П.1` traffic lights). Markings only emit uniform solid/dashed centerlines (`1.1`/`1.5`), double yellow lines (`m_line_yellow_double`, incorrect for Russian white `1.3` centerlines), and single edge lines (`1.2`), lacking `1.6`, `1.11`, `1.12`, `1.13`, `1.14.1/1.14.2`, `1.16`, `1.18`, and `1.23.1`.
2. **Missing Semantic / Rule Layer:** OSM tags (`lanes:forward`/`lanes:backward`, `turn:lanes*`, `maxspeed=RU:urban|RU:rural`, `type=restriction` relations, `crossing=*`, `highway=traffic_signals`, `bus_stop`, `railway=level_crossing`, settlement polygons) are not unified into a typed, provenance-tracked IR (`EXPLICIT`, `INFERRED`, `MANUAL_OVERRIDE`). Asymmetric 1-lane one-way splits such as `way55544193` (`lanes=1, oneway=yes`) currently fall back to `spec.width_m = 10.0 m`, causing oversized carriageways and roadside prop encroachment.
3. **Stock BeamNG AI & Signal Limits:** Inspection of BeamNG `0.40` Lua (`map.lua`, `graphpath.lua`, `trafficSignals.lua`, `ai.lua`, `settings/trafficSignals.json`) and `ccd2beam` confirms that stock BeamNG `core_trafficSignals` ignores `useCurrentLane` (`SignalInstance:getBestRoad` snaps only to nearest road centerline) and `DecalRoad` navgraphs cannot encode parallel same-pair edges or lane-specific signal permissions without splitting directional corridors.
4. **No P7 `urban/` Anchor or Reservation Contract:** Curbs (`бордюры`), dropped curbs (`пониженные бордюры`), sidewalks (`тротуары`), crosswalk aprons, driveway cuts (`дворовые проезды`), and bus-bay pads (`заездные карманы`) require deterministic carriageway edges and a 2D `SpatialReservationIndex` so poles, signs, signals, and trees never collide with roadbeds, bridges, guardrails, buildings, or each other.

---

## 2. Clean-Room Engineering Audit of `F:\Projects\ccd2beam`

Audited read-only across `src/ccd2beam/beamng/` and `src/ccd2beam/scene/`. *(Note: `traffic_signal_materials.py` does not exist as a standalone module in `ccd2beam`; signal material planning and pixel composition reside in `beamng/materials.py` (`_plan_traffic_signal`) and `beamng/texture_composition.py` (`traffic_signal_color`).)*

| Module(s) | Core Mechanism Audited | Clean-Room Engineering Lesson for RusNG |
| --- | --- | --- |
| `traffic_signal_geometry.py`, `texture_composition.py`, `materials.py` (`_plan_traffic_signal`) | Decodes CCD `TrafficlightLamp` / `TrafficlightLampBillboard` shaders: lens (`_0`) and halo (`_1`) share parent color channels, UV1 stores signed metre offsets for distance/frontness halo expansion, and `VisibilityCoeff` + fog alpha modulate opacity separately from RGB gain (`1.5`/`2.5`). | **Do not bake static halos into lenses or use per-vertex billboards with baked fog.** In BeamNG, either use BeamNG's native `instanced_trafficlight` (`instanceColor`..`instanceColor3`, `emissiveIntensityNits: 5000`, single combined shape) **or** separate per-channel sub-nodes (`main_red`, `main_yellow`, `main_green`, `left_green`, `right_green`) toggled cleanly with `setHidden()` (`hide stale first, then reveal new` to guarantee zero simultaneous green conflicts). |
| `scene/traffic_signal_state.py`, `traffic_controller.py` | Separates 9-bit channel masks (`main_red`, `main_yellow`, `main_green`, `left_green`, `right_green`, `left_yellow`, `right_yellow`, `left_red`, `right_red`) from mesh LODs. Compiles `RedProlongation` -> `RedYellow` -> `Green` -> `GreenBlink` (`0.5 s` half-period) -> `Yellow`. Includes explicit `pedestrian_red_only` safety fallback when turning vehicles conflict with crosswalks (PDD 13.1). | **Never conflate signal phase state with LODs or material variants.** Keep a clean state-machine schema separate from scene geometry, always hide stale channels before revealing active ones, and verify a **static phase-conflict matrix** across all simultaneous vehicle maneuvers and crosswalks before emission. |
| `signal_generator.py`, `signal_inventory.py` | Compiles multi-intersection controllers with 2D polyline conflict checks (`polylines_intersect_2d`), crosswalk stop-line clearance (`MIN_CROSSWALK_MARGIN_M = 1.0`, `MIN_PEDESTRIAN_TRAJECTORY_CLEARANCE_M = 2.0`), head-facing vector alignment (`HEAD_FACING_ALIGNMENT_MIN = 0.8`), and `lightsBasicEU` projection (`project_beamng_signals_json`). | Adopt **exhaustive static conflict-matrix verification** in `RoadNetworkIR` / `junctions-signals`: (a) stop lines must sit upstream of crosswalks by `>= 1.0–3.0 m`; (b) no phase may enable two intersecting vehicle trajectories simultaneously (or unprotected left turns on arrow sections); (c) vehicle AI stop positions need a **`2.5 m` planner clearance margin** upstream of the physical stop line (`DEFAULT_PLANNER_STOP_CLEARANCE_M = 2.5`). |
| `collision_pole.py`, `collision_proxy.py`, `collision_proxy_family.py`, `collision_breakaway.py` | Replaces fragile/high-poly visual sign & fence triangles with float32-safe quantized convex hulls (`_TOLERANCE = 0.00025 m`, `_MAX_HULL_FACES = 256`, `Colmesh-1` + `collision-1` marker) and proves sign-board hulls preserve thin non-snagging thickness (`0.005–0.02 m` board depth) without modifying pole cylinders. Explores dynamic JBeam breakaway posts (`body_mass_kg = 57`, `beamStrength = 3000` ground shear). | **Every sign, traffic light, and gantry pole must use lightweight `Colmesh-1` box/prism/cylinder proxies (`<= 32–64` tris) or `collisionType="None"` on elevated overhead sign boards/arms (`z > 4.5 m`).** Never enable `Visible Mesh Final` on procedural sign boards, brackets, or truss lattices—that causes physics snags and camera-spin hitches. |
| `scene/navigation_graph.py`, `beamng/navigation.py`, `traffic_routing.py`, `traffic_indicators.py` | Builds detached lane-level `Graphpath` nodes/edges (`oneWay=true, lanes="+"`, reciprocal `links[a][b] == links[b][a]`, `map.reset(nodes)` after `worldReadyState == 2`). Discovers hard BeamNG navgraph constraints: `Graphpath` rejects parallel/opposing edges on the same node pair; `Traffic` AI sinks/dead-ends require cycle-peeling; stock AI ignores turn-lane restrictions and hits tight curb corners unless `turnForceCoef` / turn exclusions are guarded. | **Critical Navgraph Reality:** Stock BeamNG `DecalRoad` navgraphs store one bidirectional or unidirectional polyline per road, not per-lane splines. When publishing lane-level AI graphs via `map.reset` (Phase 6), every directed lane must have unique `(from, to)` node IDs, reciprocal `links` tables, and cycle-viable routing (no dead-end sinks for random traffic). |
| `texture_charts.py`, `materials.py` | Demonstrates chart-packed static texture atlases with pixel gutters (`>= 2 px`) and UV remapping, plus strict BC7_UNORM DDS cooking via `ispc-texcomp`. Note: `ccd2beam` relies on pre-baked CCD `.dds` sign plates and does **not** render Cyrillic text dynamically at runtime. | RusNG must build its own **deterministic PIL/Pillow Cyrillic Sign Texture & Atlas Baker** (GOST R 52290 font/glyph proportions, multi-plate UV-packed BC7/PNG atlases with `2–4 px` padding) so draw calls stay low across hundreds of unique Ivanovo/Kokhma/Shuya destination and street plates. |

---

## 3. BeamNG.drive Shipped Asset & Engine Audit

Audited read-only at `F:\SteamLibrary\steamapps\common\BeamNG.drive` (`0.40.x`).

### 3.1 Native Assets Available vs. Required Russian GOST Synthesis

| Asset Category | Observed in Shipped BeamNG (`art_shapes.zip`, `content/assets/materials/`, `italy.zip`, `east_coast_usa.zip`, `west_coast_usa.zip`) | Verdict for RusNG V1 |
| --- | --- | --- |
| **Road Markings (`decalroad.zip`, `italy.zip`, `east_coast_usa.zip`)** | `t_line_white_b/nm/o/r`, `t_line_white_dashed_nm`, `t_line_dashed_long_b/o`, `t_line_white_large_b/o/r`, `t_line_crossing_white_*` (zebra), `t_marking_triangles_*` (yield teeth), `t_marking_slash_white_*`, `t_road_chevrons_o`, `t_decal_roadmarkings_*`. Notice `italy_road_markings_zebra` & `crossing_yellow` exist. | **Hybrid Reuse + GOST Synthesis:** Native white/dashed/chevron/triangle DDS maps can be referenced via `/assets/materials/decalroad/lines/...` for base PBR roughness/wear, **but** exact GOST stroke/gap ratios (`1.5` 1:3, `1.6` 3:1, `1.11` combined solid+dashed, `1.12` 0.40 m stop bar, `1.14.1/1.14.2` yellow-white zebra, `1.16` 45° chevrons, `1.18` turn arrows, `1.23.1` `А` bus symbol) require dedicated GOST marking textures/decals (and `1.3` must be **white** double solid, not US yellow). |
| **Traffic Signs (`art_shapes.zip`, `italy.zip`, `west_coast_usa.zip`, `signage.zip`)** | `italy_traf_sign_*` (Vienna-like Italian signs: speed `30/50/60/80/100`, `priorityroad`, `give_way`, `stop`, `zebra`, `roundabout`, `one_way`) and `italy_road_sign_dir_*` (baked Italian town names). **Zero** `40`/`70` km/h signs, **zero** yellow-green `5.19.1/5.19.2` pedestrian frames, **zero** Russian `2.1/2.4/3.20/3.24/5.16/5.23/5.24/6.10` artwork, and **zero** Cyrillic plates. | **Full Clean-Room Procedural Synthesis Required:** Build procedural GOST R 52290 sign geometry (`TSStatic` / `Colmesh-1` pole + thin sign face) paired with a shared **GOST Sign Icon Atlas + Dynamic Cyrillic Plate Atlas** (`5.23.1`, `5.23.2`, `5.24.1`, `5.24.2`, `6.10.1`, `6.10.2`, `6.13` km posts). |
| **Traffic Lights (`art_shapes.zip`, `italy.zip`)** | `trafficlight_city1.dae`, `trafficlight_overhead1.dae`, `s_trafficlight_boom_sn.dae` (uses `instanced_trafficlight` material with `instanceDiffuse: true, instanceEmissive: true, emissiveIntensityNits: 5000`, `baseColorMap: instanced_trafficlight_lights.png`, `colorPaletteMap: instanced_trafficlight_palette.color.dds`), `italy_traffic_light_ew_pd_*.dae` (`trafficlight-material`, `SOFT_COLLISION_GENERAL`). | **Procedural Russian `Т.1` / `Т.1.л` / `Т.1.п` / `П.1` Heads + Native Material Pattern:** Shipped `trafficlight_city1`/`s_trafficlight_boom_sn` lack Russian extra-section arrows (`Т.1.л`/`Т.1.п`), white rectangular contrast shields, and Russian pedestrian countdown `П.1` heads. Synthesize clean GOST `Т.1` / `П.1` meshes using BeamNG's `instanceColor`/`instanceEmissive` (`instanced_trafficlight`-style shader setup) or explicit per-lens sub-nodes driven by `core_trafficSignals` / RusNG signal Lua. |
| **Poles, Gantries, Bus Stops, Guardrails** | `pole_light_single.dae`, `pole_light_double.dae`, `pole_light_bridge.dae` (with `Colmesh-1` + `nulldetail25`), `electric_pole_wood_old_01/02.dae`, `s_sign_busstop.dae`, `s_busstop_it.dae`, `italy_guardrails_*`, `guardrail_painted` PBR textures. | **Reuse + Selective Synthesis:** Keep `pole_light_single.dae`, `electric_pole_wood_old_01.dae`, and `guardrail_painted` textures (already proven in `props.py`); synthesize Russian **cantilever / portal overhead gantries (`рамные/консольные опоры` П-образные / Г-образные)** and authentic Russian **bus stop shelters (`остановочный павильон` + `5.16` pole)**. |
| **Curbs (`italy.zip`)** | `curb_straight_4m/8m/16m.dae`, `curb_round_8m.dae`, `italy_curb_3m.dae`. | **Reference Only for P7 `urban/`:** Modular rigid curb DAEs fail on arbitrary curved/sloped OSM urban polygons; P7 `urban/` must extrude terrain-conforming `250–500 m` chunked curb/sidewalk meshes. |

### 3.2 BeamNG Engine AI, Navgraph & Signal Constraints

Direct verification of BeamNG `0.40` scripts reveals exact engine behaviors:

1. **`DecalRoad` → `Graphpath` (`lua/ge/map.lua:590-730`, `lua/common/graphpath.lua:189-231, 903-924`):**
   - `map.lua` builds one graph polyline per `DecalRoad` when `drivability > 0`, encoding lane counts as `lanesLeft` / `lanesRight` converted to `'+'` (with direction) and `'-'` (against direction) strings (`rightHandDrive = true` -> `'+'` left, `'-'` right; flips `oneWay` if `lanes` is all `'-'`).
   - **No Per-Lane Turn Allowances or Centerline Rules:** `Graphpath` edges store `speedLimit` (m/s; if `<= 0` or omitted, `map.lua:211-227` auto-computes speed from road radius `autoSpeed`), `oneWay`, `lanes`, `drivability`, and `type` (`'private'` if `gatedRoad`). `Graphpath` has **zero** representation of `turn:lanes`, `1.1` no-passing barriers, or `type=restriction` turn bans!
   - **Auto-Junction Snapping (`autoJunction`):** Only endpoints merge cleanly when `autoJunction = true`; interior overlaps do **not** split edges unless nodes coincide within snap tolerance, and **markings/shoulder `DecalRoad`s MUST set `drivability = 0.0` and `autoJunction = false`** so they never pollute the navgraph.
2. **Stock `core_trafficSignals` (`lua/ge/extensions/core/trafficSignals.lua`, `settings/trafficSignals.json`):**
   - Built-in `settings/trafficSignals.json` explicitly defines **`lightsBasicEU`** (`redYellowTrafficLight` -> `greenTrafficLight` -> `yellowTrafficLight` -> `redTrafficLight`), **`greenFlashingTrafficLight`** (`action: "none"`), **`yellowFlashingTrafficLight`**, **`signStop`** (`action: "briefStop"`), and **`signSlow`** (`action: "slow"`).
   - **Critical Limitation (`trafficSignals.lua:126, 286-320`):** `SignalInstance.useCurrentLane` is explicitly commented `-- unused at the moment (lane data is unsupported)`. `SignalInstance:getBestRoad()` snaps each signal instance to the single closest `(n1, n2)` road segment via `map.findClosestRoad(pos)`. Consequently, stock BeamNG AI cannot obey a dedicated left-turn arrow (`Т.1.л`) independently of a through green on the same multi-lane `DecalRoad` edge—separate directional `DecalRoad` / navgraph edges or Phase 6 custom Lua are required for split-phase arrow approaches.
   - `SignalInstance` drives up to 4 `instanceColor`..`instanceColor3` fields (`'0 0 0 1'` off / `'1 1 1 1'` on) on linked `TSStatic` objects tagged with dynamic field `signalInstance`.
3. **Stock Vehicle AI (`lua/vehicle/ai.lua:14, 1670, 2381, 4640-4815, 5785`):**
   - `driveInLane` defaults to `'off'` unless explicitly enabled (`ai.driveInLane('on')`), and divides road width uniformly across `rangeLaneCount` without respecting turn pockets (`turn:lanes`) or solid-line overtaking bans (`5430-5480` overtakes based only on lateral clearance and grip).
   - Unsignalized intersection yielding (`ai.lua:4644-4805`) implements generic right-hand-rule (`rightHandDrive`) and 4-way stop heuristics, **not** Russian `2.1 Главная дорога` priority-road chains or `1.13`/`2.4 Уступите дорогу` priority ranks.
   - **Conclusion (Phase 3 vs. Phase 6 Split):**
     - **V1 (Phase 3):** Export accurate `oneWay`, `lanesLeft`, `lanesRight`, `speedLimit` (m/s), and `drivability` (`1.0` paved, `0.5` unpaved, `0.0` non-drivable/markings) on carriageway `DecalRoad`s, **plus** full Russian `signals.json` / `trafficSignals` (`lightsBasicEU` + `signStop`) and rich `RoadNetworkIR` metadata.
     - **Phase 6 (Realistic AI Traffic):** Publish a detached lane-level `Graphpath` via `map.reset()` (following `ccd2beam` `navigation.py` + `traffic_routing.py` sink-peeling) combined with a RusNG vehicle/GE Lua traffic extension enforcing `turn:lanes`, `type=restriction` bans, `2.1`/`2.4` priority ranks, bus-bay stops, and `Т.1.л`/`Т.1.п` arrow phases.

---

## 4. Authoritative Russian ПДД РФ & GOST Standards Specification

### 4.1 Horizontal Road Markings (`ГОСТ Р 51256-2018`, `ГОСТ Р 52289-2019`)

All RusNG paved road markings use **white** paint (`#F2F2F2`) unless explicitly **yellow** (`#F0B41A`, `1.14.1/1.14.2` high-visibility zebra background, `1.4`/`1.10`/`1.17` curb/stop-prohibition zones) or **orange** (temporary roadworks, out of V1 scope).

| GOST Code | Russian Name & Function | Width ($a$) | Stroke / Gap (or Geometry) | Application Rule (`ГОСТ Р 52289-2019`) |
| --- | --- | --- | --- | --- |
| **1.1** | Сплошная (single solid centerline / lane divider / stop-prohibition boundary) | `0.10 m` (city/minor) or `0.15 m` (arterial/highway) | Continuous | Separates opposing flows on 2–3 lane roads in hazard/no-sight zones, junction approaches, rail crossings (`100 m`), and divides same-direction lanes `20–50 m` before junctions/crosswalks. |
| **1.2** | Краевая линия (carriageway edge line) | `0.15 m` (arterials/highways) or `0.20 m` (Category I) | Continuous (dashed `1.0 / 2.0 m` permitted at minor driveways) | Marks outer edge of paved carriageway on `HIGHWAY`, `ARTERIAL`, and rural `COLLECTOR` roads (`width >= 6.0 m`); omitted where physical raised curb (`бордюр`) bounds the carriageway unless shoulder >= 1.0 m. |
| **1.3** | Двойная сплошная (double solid centerline) | `2 × 0.10–0.15 m`, gap `c = 0.10–0.15 m` (total ~`0.35–0.45 m`) | Continuous pair | **Mandatory** on all paved two-way roads with **`>= 4` lanes total** (or `2–3` lanes where lane width `> 3.75 m` per ГОСТ Р 51256-2018 / ПДД). **Always white**, never yellow. |
| **1.5** | Прерывистая 1:3 (dashed center / lane divider) | `0.10 m` or `0.15 m` | `v <= 60 km/h`: `1.0 / 3.0 m` (or `2.0 / 6.0 m`, `3.0 / 9.0 m`); `v > 60 km/h`: `4.0 / 12.0 m` | Divides opposing flows on 2-lane roads with sufficient sight distance, and divides same-direction lanes on multi-lane carriageways (`2+` lanes per direction). |
| **1.6** | Линия приближения 3:1 (approach warning line) | `0.10 m` or `0.15 m` | `v <= 60 km/h`: `3.0 / 1.0 m` (or `6.0 / 2.0 m`); `v > 60 km/h`: `9.0 / 3.0 m` | Warns of approaching `1.1`, `1.3`, or `1.11`. Minimum length: **`50 m` in settlements (`v <= 60 km/h`), `100 m` outside settlements (`v > 60 km/h`)** (ГОСТ Р 52289-2019 п. 6.2.8). |
| **1.11** | Сплошная + прерывистая (one-side passable barrier) | `2 × 0.10–0.15 m`, gap `c = 0.10–0.18 m` | Solid line + dashed (`3:1` or `1:3`) | Crossing permitted **only from the dashed side**. Used on asymmetric sight zones (e.g., exiting a crest/curve where oncoming sight clears for one direction earlier, or passing pocket exits). |
| **1.12** | Стоп-линия (stop line) | `0.40 m` transverse bar | Continuous across incoming lane(s) | Placed before signalized junctions (`3–10 m` from roadside signal, `10–20 m` from overhead gantry), before `2.5 STOP` signs, and `>= 1.0–3.0 m` upstream of `1.14.1` crosswalks (and `>= 5 m` from nearest rail at unbarriered crossings). |
| **1.13** | Линия уступки (yield triangles) | Base `0.50 m`, height `0.50 m` | Row of triangles pointing toward oncoming vehicles | Placed across incoming lane(s) at `2.4 Уступите дорогу` approaches (`0.5–1.0 m` behind carriageway intersection edge or `1.0 m` before crosswalk). |
| **1.14.1 / 1.14.2** | Пешеходный переход («зебра») | Stripe width `0.40 m`, gap `0.40–0.60 m` | Length `4.0–6.0 m` (min `4.0 m` default; `1.14.2` adds directional arrows, length `6.0 m`) | White stripes (`1.14.1`), or alternating **white + yellow** stripes (`zebra:bicolour` observed 17 times in `ivanovo_shuya_v2` OSM!) for high-visibility uncontrolled crossings per ГОСТ Р 51256-2018. |
| **1.16.1–1.16.3** | Направляющие островки (channelizing islands) | Hatch stripe `0.40 m`, spacing `1.20 m`, angle `45°` | Bounded by `0.15–0.20 m` `1.1` outline | Placed in gore areas at `ONEWAY_SPLIT_MERGE` ramps (e.g., `way55544193`), wide multi-lane junctions, and roundabout splitter noses (`1.16.1` opposing, `1.16.2` diverging, `1.16.3` merging). |
| **1.18** | Стрелы по полосам (lane-direction arrows) | Proportional stencil | Length **`5.00 m`** (`v <= 60 km/h`) or **`7.50 m`** (`v > 60 km/h`) | Emitted per lane from `turn:lanes` / `turn:lanes:forward` / `turn:lanes:backward` at `15–40 m` upstream of `1.12`/`1.13` (repeated once `40–60 m` earlier on multi-lane arterials). |
| **1.23.1** | Полоса маршрутных ТС («А») | Stencil `1.40 × 3.00 m` | White capital Cyrillic `А` centered in lane | Paired with sign `5.14` and solid `1.1` lane divider where OSM indicates `bus:lanes` / `lanes:bus` (currently `0` ways in `ivanovo_shuya_v2`, supported for overrides/future Oblast cities). |

### 4.2 Vertical Road Signs (`ГОСТ Р 52290-2004` + Revisions, `ГОСТ Р 52289-2019`, `ГОСТ 32945-2014`)

**Standard Size Classes (`типоразмеры`):**  
- **Size I (Small):** urban streets/residential (`600 mm` circle/square, `700 mm` triangle side)  
- **Size II (Standard):** normal 2–4 lane arterials & rural highways (`700 mm` circle/square, `900 mm` triangle side) — **primary default for Р152 & Ivanovo/Shuya arterials**  
- **Size III (Large):** multi-lane trunk/highway (`900 mm` circle/square, `1200 mm` triangle side)  

**Placement & Clearance (`ГОСТ Р 52289-2019`):**  
- **Mounting Height** (road edge surface to bottom of lowest sign): **`2.0–4.0 m`** in settlements (above pedestrian headroom), **`1.5–3.0 m`** outside settlements, **`5.0–6.0 m`** overhead on gantries/cantilevers (`рамные/консольные опоры`), **`0.6–1.5 m`** on traffic islands.  
- **Lateral Offset** (carriageway/shoulder edge to nearest sign edge): **`0.5–2.0 m`** standard (`0.5–5.0 m` for large `5.23.1`/`6.10.1` boards). In urban areas with curbs, place poles in the **sidewalk utility strip `>= 0.50 m` behind curb face**.  

| Group | Priority GOST Codes for V1 | Geometry / Color / Placement Trigger |
| --- | --- | --- |
| **1.x Warning** | `1.1` (rail w/ barrier), `1.2` (rail w/o barrier), `1.3.1` / `1.3.2` (single/multi-track rail crossbuck), `1.4.1–1.4.6` (rail approach stripes 3/2/1 bars), `1.11.1/1.11.2` (sharp curve L/R), `1.12.1/1.12.2` (S-curve), `1.22` (pedestrian crossing ahead), `1.25` (roadworks) | Equilateral triangle (`#FFFFFF` face, `#D42020` border). Outside settlements placed **`150–300 m`** ahead of hazard (`50–100 m` in settlements). Rail `1.4.1–1.4.3` (right) / `1.4.4–1.4.6` (left) outside settlements at `150–300 m` / mid / `>= 50 m`; `1.3.1` at `6–10 m` from nearest rail. |
| **2.x Priority** | `2.1` (Главная дорога), `2.2` (Конец главной дороги), `2.3.1–2.3.3` (Примыкание второстепенной дороги), `2.4` (Уступите дорогу), `2.5` (STOP) | `2.1` rotated yellow-center diamond; `2.4` inverted triangle; `2.5` red octagon (`STOP`) where `highway=stop` or blind rail/junction sight. Placed at junction approach (`<= 25 m` before intersection, `0–1.5 m` from `1.12`/`1.13`). Note: `2.1` is suppressed/disabled on approaches controlled by active traffic lights (`Т.1`). |
| **3.x Prohibition** | `3.1` (Въезд запрещён / brick), `3.20` (Обгон запрещён), `3.21` (Конец запрещения обгона), `3.24` (Ограничение скорости: `20/30/40/50/60/70/80/90`), `3.25` (Конец ограничения скорости), `3.27` (Остановка запрещена) | Circle (`#FFFFFF` face, `#D42020` border; `3.1` solid red with white bar; `3.27` blue face + red cross). `3.20` paired with every `1.1`/`1.3` non-junction no-passing zone outside settlements; `3.24` placed at speed transitions and `traffic_sign=maxspeed` nodes. |
| **4.x Mandatory** | `4.1.1`–`4.1.6` (Движение прямо/направо/налево), `4.2.1`–`4.2.3` (Объезд препятствия), `4.3` (Круговое движение) | Blue circle (`#0D5CA8`) with white arrows. `4.3` mandatory on all `junction=roundabout` approaches (paired with `2.4`); `4.1.x` derived from `type=restriction` (`only_*`) relations and divided carriageway splits (`4.2.1` on splitter island nose). |
| **5.x Special Regulations** | `5.5`/`5.6` (Одностороннее движение / конец), `5.7.1`/`5.7.2` (Выезд на дорогу с односторонним движением), `5.14` (Полоса маршрутных ТС), `5.15.1`/`5.15.2` (Направления движения по полосам), `5.16` (Место остановки автобуса), `5.19.1`/`5.19.2` (Пешеходный переход — fluorescent yellow-green border!), `5.21`/`5.22` (Жилая зона), `5.23.1`/`5.24.1` (Начало/конец НП — white background), `5.23.2`/`5.24.2` (Начало/конец НП — blue background), `5.25`/`5.26` (Зона с ограничением скорости) | `5.19.1/5.19.2` placed right/left at **every** marked crosswalk (`1.14.1`); `5.16` at every `bus_stop`; `5.15.1/5.15.2` where `turn:lanes` has `>= 2` lanes; `5.23.1/5.24.1` at settlement boundary crossings (`Иваново`, `Кохма`, `Шуя`, `Китово`, etc.) and `traffic_sign=city_limit` (`colour:back=white|blue`). |
| **6.x Directional & Service** | `6.10.1` (Указатель направлений — rectangular board), `6.10.2` (Указатель направления — chevron arrow), `6.16` (Стоп-линия — white plate «СТОП») | Individual-design Cyrillic plates (`h_n` capital height `150–300 mm` per ГОСТ Р 52290): **blue (`#0D5CA8`)** on rural/regional `Р152`/`24К-*` highways (`Шуя`, `Иваново`, `Кохма`, `Владимир`, `Кинешма`), **white (`#FFFFFF`)** inside settlements for city streets (`ул. Лежневская`, `Кохомское шоссе`). `6.16` paired with `1.12` at signalized intersections. |

### 4.3 Traffic Lights (`ГОСТ Р 52289-2019` §7, `ГОСТ Р 52282-2004`)

- **Vehicle Head `Т.1`:** Vertical 3-aspect (`Red` top, `Yellow` middle, `Green` bottom), diameter `200 mm` (`300 mm` on highways/overhead gantries).
  - **Extra Arrow Sections (`Т.1.л`, `Т.1.п`, `Т.1.лп`):** Attached laterally at the level of the green lens, equipped with a **mandatory white rectangular contrast backboard screen (`белый экран`)** around the housing (ГОСТ Р 52289-2019).
  - **Russian Phase Sequence:** `Red` (all-red clearance `1.0–2.0 s`) -> **`Red + Yellow` (`1.0–2.0 s`)** -> `Green` (steady) -> **`Green Blinking` (`3.0 s`, `0.5 s` half-period = 3 off/on flashes)** -> `Yellow` (`3.0 s`) -> `Red`.
- **Pedestrian Head `П.1`:** Vertical 2-aspect (`Red` standing silhouette top, `Green` walking silhouette bottom + optional countdown timer), mounted at crosswalk poles facing pedestrians.
  - **Conflict-Free Gating:** Per ГОСТ Р 52289-2019, conflicting turning vehicles and pedestrian `П.1` green phases must either be separated into dedicated phases (e.g., all-pedestrian phase or protected turn arrow) or strictly verified; in V1, any `П.1` head without a conflict-free phase must fall back safely or run in a dedicated pedestrian-only phase.
- **Stop-Line Sight Geometry:** `1.12` stop bar sits **`3–10 m`** upstream of roadside `Т.1` poles or **`10–20 m`** upstream of overhead gantry `Т.1` heads.

### 4.4 Operational & Maintenance Standards (`ГОСТ Р 50597-2017`)

For realistic surface aging & visibility design:
- Roadway potholes/rutting/marking wear remain bounded on major `Р152` arterials (`roughness`/`detail` wear subtle on `HIGHWAY`/`ARTERIAL`), while secondary/unpaved roads show higher surface distress (`m_asphalt_damaged` / `m_dirt_road`).
- Markings and signs must never be occluded by procedural vegetation/trees or utility poles (enforced by `SpatialReservationIndex` sight cones & `1.5–2.0 m` vegetation clearance buffers).

---

## 5. Non-Naive Engineering Rules: Solid Lines, Overtaking Zones & Unpaved Suppression

> [!WARNING]
> **Anti-Pattern Prohibition:** Never paint continuous solid centerlines (`1.1`/`1.3`) across every gentle bend in the road, and never paint lane/center markings on unpaved dirt/gravel roads or courtyard driveways.

### 5.1 Sight-Distance & Geometry Criteria for `1.1` / `1.11` / `3.20` (`ГОСТ Р 52289-2019` Table 4)

Under ГОСТ Р 52289-2019 Table 4, driver eye height and opposing vehicle target height are both **`h = 1.20 m`**. Minimum required opposing-vehicle sight distance $S_{\min}(v)$ by design/posted speed $v$:

| Speed $v$ (km/h) | $\le 40$ | $50$ | $60$ | $70$ | $80$ | $90$ | $100$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Min Sight Distance $S_{\min}$ (m)** | `110 m` | `140 m` | **`170 m`** | `210 m` | `230 m` | **`250 m`** | **`300 m`** |

Because OSM ways lack explicit `overtaking=*` (`0` ways in `ivanovo_shuya_v2`), `OvertakingZone` computation on paved 2-lane two-way roads (`lanes_forward == 1 and lanes_backward == 1`) evaluates **actual 3D geometric visibility** along arc-length $s$ (using ray/chord clearance against horizontal corridor boundaries and vertical terrain/bridge profile at $z + 1.20\text{ m}$), **not** a blind curvature threshold:

1. **Horizontal Curve Sight Check:** For a corridor lateral clear-sight half-offset $d_{\text{clear}} \approx \frac{w}{2} + 2.5\text{ m}$ (road half-width + cleared shoulder), a circular bend of radius $R$ limits chord sight distance to $S_{\text{horiz}} \approx 2\sqrt{2 R\, d_{\text{clear}}}$.
   - On a typical 2-lane rural road ($w = 7.5\text{ m} \Rightarrow d_{\text{clear}} \approx 6.25\text{ m}$) at $90\text{ km/h}$ ($S_{\min} = 250\text{ m}$): only curves with **$R < \frac{250^2}{8 \times 6.25} = 1,250\text{ m}$** whose **total deflection arc** causes the chord at $s \pm S_{\min}/2$ to leave the clear sight envelope fail $S_{\min}$! A brief or shallow bend ($R > 1,200\text{ m}$ or small total deflection angle $\Delta\theta < 12^\circ$) keeps full `250 m` sight and remains **dashed `1.5`**.
   - Instead of raw $R$ alone, directly sample 2D ray/corridor-envelope clearance between $(x(s), y(s))$ and $(x(s + \Delta s), y(s + \Delta s))$ for $\Delta s \in [20, S_{\min}]$, marking no-passing only where lateral obstruction offset exceeds $d_{\text{clear}}$.
2. **Vertical Crest Sight Check (`перелом профиля`):** Sample $z(s) + 1.20\text{ m}$ along `points_z` and test if intermediate road stations $s' \in (s_1, s_2)$ rise above the straight line-of-sight segment connecting $(s_1, z(s_1)+1.20)$ to $(s_2, z(s_2)+1.20)$. Where crest occlusion reduces sight $< S_{\min}(v)$ in direction $s_1 \to s_2$, forbid passing in that direction (`1.11` if only one direction is occluded, `1.1` if both overlap).
3. **Mandatory Structural Solid Zones (Deterministic):**
   - **Multi-lane two-way roads (`lanes_forward + lanes_backward >= 4` or `divided`):** Always **`1.3`** double solid centerline (never `1.5` or `1.11`).
   - **Junction Approaches:** `1.1` solid centerline (and `1.1` between same-direction lanes if multi-lane) for **`30 m` (urban) / `50 m` (rural)** upstream of `T_JUNCTION`, `FOUR_WAY`, `MULTILANE`, or `ROUNDABOUT` stop/yield lines (clamped to `<= 40%` of short segment lengths so short city blocks retain gaps for legal left turns into driveways).
   - **Railway Level Crossings:** `1.1` centerline for **`100 m`** on both sides of `RAIL_CROSSING` (`ПДД 11.4`).
   - **Pedestrian Crosswalks & Bridges:** `1.1` centerline for **`20 m`** upstream of uncontrolled `1.14.1` crosswalks (urban) and across single-lane-per-direction `bridge=True` spans (`ПДД 11.4` forbids overtaking on bridges and crosswalks).
   - **Transition Rule (`1.6`):** Precede every `1.1` / `1.3` / `1.11` no-passing start with a **`1.6`** approach marking (`50 m` at $v \le 60\text{ km/h}$, `100 m` at $v > 60\text{ km/h}$), merging short gaps $< 50\text{ m}$ between consecutive `1.1` zones into one continuous `1.1` span (ГОСТ Р 52289-2019).

### 5.2 Strict Suppression Rules (No Markings)

`RoadSegmentIR.markings_suppressed = True` (zero centerlines, zero edge lines, zero arrows) whenever **any** holds:
1. `paved == False` (`surface` in `unpaved`, `dirt`, `ground`, `gravel`, `grass`, `sand`, `mud`, `compacted`, `wood`, or `highway == "track"`).
2. `role == RoadRole.SERVICE_DRIVEWAY` (`highway=service`, `service=driveway|parking_aisle|alley`) or `highway=living_street` (`жилая зона`, `5.21`, `20 km/h`).
3. Narrow single-track paved rural/village lane (`width_m < 5.0 m` and not `oneway` and `role in {RESIDENTIAL, SERVICE_DRIVEWAY}`) — emit at most crosswalks (`1.14.1`) or stop/yield bars at collector/arterial junctions, never centerline paint (`ГОСТ Р 52289-2019` forbids longitudinal centerlines where lane width would drop below `2.75–3.0 m`).

---

## 6. OSM Tag Reality in `ivanovo_shuya_v2` & Confidence Taxonomy

Inspected directly on `F:\Projects\ivanovobeamng\.cache\osm\ivanovo_oblast-latest.osm.pbf` clipped to `ivanovo_shuya_v2` (`[40.89575, 56.77283, 41.44396, 57.07537]`: `452,849` nodes, `19,683` tagged nodes, `86,163` ways, `2,200` relations; cross-checked with `@road-semantics` #172).

### 6.1 Empirical Tag Coverage Census

| Feature / Tag | Count in `ivanovo_shuya_v2` | Observed Values & Pipeline Implications |
| --- | ---: | --- |
| **Highway Ways** | `21,157` | `service` (`9,212`: `8,062` unspec, `887` `driveway`, `160` `alley`, `103` `parking_aisle`), `residential` (`3,539`), `footway` (`3,137`), `path` (`1,474`), `track` (`948`), `secondary` (`746`), `unclassified` (`646`), `primary` (`573`), `tertiary` (`502`), `trunk` (`292`), `living_street` (`106`), `*_link` (`5`). |
| **`lanes` / `lanes:forward` / `lanes:backward`** | `6,205` / `109` / `107` | Asymmetric lane pairs exist (`1|2`: 50, `2|1`: 41, `3|1`: 4, `2|3`: 2, `3|2`: 2). `70%+` of ways lack `lanes` and must infer from `highway` + `oneway`. |
| **`oneway` / `junction=roundabout`** | `1,611` (`1,460 yes`, `151 no`) / `53` | Well-tagged on divided arterials (`trunk`/`primary`) and roundabouts. |
| **`maxspeed`** | `5,973` | Top values: `20` (`3,776` courtyard/service), `60` (`1,248`), `40` (`313`), `30` (`286`), `90` (`84`), `RU:rural` (`83`), `RU:urban` (`61`), `50` (`55`), `70` (`51`), `5` (`14`), `RU:living_street` (`6`). **Note:** `40` (`313`) & `70` (`51`) are common; current `props.py` lacked `40`/`70` sign assets! Missing `maxspeed` must be inferred via enclosing settlement polygons (`60 km/h` inside white-board settlements, `90 km/h` outside, `20 km/h` in `living_street`/`service`). |
| **`turn:lanes*` / `change:lanes*` / `overtaking`** | `246` (+`48` fwd, `56` bwd) / **`0`** / **`0`** | `turn:lanes` covers major Ivanovo/Kokhma/Shuya signalized approaches (e.g. `left\|through;right`, `left\|through\|through;right`, `\|\|merge_to_left`). **`change:lanes` and `overtaking` are completely absent (`0`)** -> lane-change and no-passing zones **must** be inferred geometrically and tagged `INFERRED`. |
| **`surface`** | `4,850` | `asphalt` (`3,411`), `ground` (`794`), `unpaved` (`256`), `dirt` (`204`), `gravel` (`97`), `paving_stones` (`68`), `compacted` (`35`), `grass` (`20`), `paved` (`18`), `concrete` (`11`). Unmapped `track` defaults unpaved; unmapped `residential` in private sector needs careful handling (no markings if narrow/unpaved). |
| **`type=restriction` Relations** | **`279`** | `no_u_turn` (`100`), `no_left_turn` (`79`), `only_straight_on` (`55`), `no_right_turn` (`20`), `no_straight_on` (`18`), `only_right_turn` (`5`), `only_u_turn` (`1`), `only_left_turn` (`1`). Essential for `JunctionIR.maneuvers` and `4.1.x` mandatory signs. |
| **`traffic_signals` / `give_way` / `stop`** | `197` / `312` / `8` | Explicit `highway=traffic_signals` nodes (`197`) and `give_way` (`312`) provide strong signal/priority anchors; unsignalized intersections infer priority from `highway` class rank (`trunk > primary > secondary > tertiary > residential > service`). |
| **`crossing` Nodes** | `1,482` | `traffic_signals` (`430`), `uncontrolled` (`485`, incl. `231` `crossing:markings=yes`, `14` `zebra`, `9` `zebra:bicolour`), `marked` (`178`), `unmarked` (`69`), bare `crossing` (`342`, incl. `8` `zebra:bicolour`). |
| **`bus_stop` / `railway=level_crossing`** | `488` / `111` | `195` bus stops have `shelter=yes`, `135` have `bench=yes`. `111` rail crossings (`4` with `crossing:barrier=yes`, `6` with `crossing:light=yes`, `104` bare `level_crossing` requiring inferred `1.2`/`1.3.1`/`1.4.x` warning + `1.12` stop bar). **Bus lanes (`bus:lanes`) = `0`.** |
| **`traffic_sign` & `place=*`** | `147` (`104 maxspeed`, `43 city_limit`) | `city_limit` (`43`) has `colour:back=white` (`Иваново`, `Кохма`, `Шуя`, `Китово`, `Богданиха`, etc.) and `colour:back=blue` (`Остапово`). Enclosing `place=city|town|village|hamlet` polygons (`~165+`) provide settlement boundaries for `60 vs 90 km/h` and `5.23/5.24` placement. |

### 6.2 `way55544193` Case Study (`18170.75, -14331.42`)

Inspected by `@road-semantics` (`#172`): `way55544193` (`highway=primary, lanes=1, oneway=yes, maxspeed=RU:rural, old_ref=P152, surface=asphalt`) is a `66.4 m` curved one-way split ramp diverging from two-way `way105513736` (`lanes=2`) and merging with `way1247305283` (`lanes=1, oneway=yes`) into `way49922863` (`lanes=2, oneway=yes`, `24К-172`), governed by `only_straight_on` restrictions `rel3153758` and `rel3153759`.
- **Width Bug Root Cause:** `road_width_m(spec, 1)` used `max(spec.width_m=10.0, 1*3.5) = 10.0 m`, inflating a 1-lane one-way split into a `10 m` slab and pushing props/guardrails into collision on the tight outer curve.
- **Required Fix in `RoadSegmentIR`:** One-way `lanes == 1` segments must compute `width_m` from **`lanes_total * lane_width_m + shoulder_allowance`** (`~3.75–4.5 m` for a 1-lane paved ramp), and gore splits (`ONEWAY_SPLIT_MERGE`) must emit `1.16.2` / `1.16.3` channelizing islands + `4.2.1` splitter-nose signs rather than overlapping `10 m` road decals.

### 6.3 Mandatory Confidence & Provenance Taxonomy

Every rule, speed limit, lane spec, overtaking zone, priority rank, and signal phase in `RoadNetworkIR` / `TrafficRuleIR` **must** carry `RuleProvenance(source, confidence, reason, osm_id, raw_tags)` using `ConfidenceLevel`:
1. **`EXPLICIT`:** Directly parsed from authoritative OSM tags or relations on the element itself (e.g., `maxspeed=60`, `lanes:forward=2`, `turn:lanes=left|through`, `type=restriction`, `highway=traffic_signals`, `crossing:markings=zebra:bicolour`, `traffic_sign=city_limit`).
2. **`INFERRED`:** Derived deterministically by GOST / ПДД / geometric rules where OSM tags are absent (e.g., `60 km/h` inside settlement polygon / `90 km/h` outside, `1.1`/`1.11` overtaking prohibition from 3D sight occlusion or junction/rail proximity, `2.1`/`2.4` intersection priority rank from `highway` hierarchy, `4-phase` default signal timing where `traffic_signals` lacks timing tags). **Never** label inferred rules as explicit OSM data.
3. **`MANUAL_OVERRIDE`:** Supplied by an external YAML/JSON override map (`RuleOverrideSet`, keyed by `osm_id`, `segment_id`, `node_id`, or `junction_id`) for local ground-truth corrections (e.g., known Ivanovo/Shuya speed cameras, bespoke signal phases, or dedicated `1.23.1` bus lanes). Always wins over both `INFERRED` and `EXPLICIT`.

---

## 7. Integration Contract: `semantics.py`, P7 `urban/`, and Phase 6 AI

Aligned directly with `@road-semantics` (`#172`, `src/ivanovo2beam/roads/semantics.py`) and `docs/ROADMAP.md` (P7 `urban/`):

### 7.1 Upstream Contract (`RoadNetworkIR` -> `road-markings`, `signage-assets`, `junctions-signals`)

- **`road-markings` consumes:** `RoadSegmentIR.marking_zones` (`1.1`, `1.2`, `1.3`, `1.5`, `1.6`, `1.11`, `1.23.1` with `solid_side` convention `"forward"`/`"backward"` relative to segment travel), `markings_suppressed` (hard gate for unpaved/driveways), `JunctionIR.{stop_lines, crosswalks, islands}` (`1.12`, `1.13`, `1.14.1/1.14.2`, `1.16.1–1.16.3`), and `LaneSpec.turn_allowances` (`1.18` arrows). All junction markings retain MapNG-style `roadMarkingCuts` (`6–10 m` setback from junction conflict polygons) and `improvedSpline=False` + `break_angle <= 0.5` on bridges.
- **`signage-assets` consumes:** `TrafficRuleIR`, `RoadSegmentIR.speed_limit_kph` transitions, `SettlementZoneIR` boundary crossings (`5.23.1/5.24.1` white vs `5.23.2/5.24.2` blue), `JunctionIR.{approaches, turn_restrictions}` (`2.1/2.4/2.5`, `4.1.x/4.3`, `5.5/5.7`, `5.15.1/5.15.2`, `6.10.1/6.10.2`), `PedestrianCrossingIR` (`5.19.1/5.19.2`), `BusStopIR` (`5.16` + shelter), `LevelCrossingIR` (`1.1/1.2`, `1.3.1/1.3.2`, `1.4.1–1.4.6`), and **`SpatialReservationIndex.try_reserve_prop(...)`** so no pole/sign/gantry ever spawns inside a carriageway, bridge deck, guardrail, building, fence, crosswalk, or bus bay.
- **`junctions-signals` consumes:** `JunctionIR` (`signalized`, `approaches`, `maneuvers`, `conflict_pairs`, `stop_lines`, `crosswalks`, `signal_groups`), emitting Russian `Т.1` / `Т.1.л` / `Т.1.п` / `П.1` signal heads (placed via `SpatialReservationIndex`), static conflict-verified `SignalGroupIR` timelines (`red_yellow_s`, `green_s`, `green_blink_s=3.0`, `yellow_s=3.0`, `all_red_s`), and BeamNG `core_trafficSignals` (`lightsBasicEU`) bindings with `2.5 m` upstream AI stop-clearance awareness.

### 7.2 P7 `urban/` Contract (`UrbanExportIR` / `UrbanInfrastructureInterface`)

Future `src/ivanovo2beam/urban/{layout.py,mesh.py,export.py}` reads `RoadNetworkIR.urban` (`UrbanExportIR`) as its single geometric & semantic input from `roads/`:

1. **`CarriagewayEdgeIR` (`carriageway_edges`):** Left and right outer asphalt edge polylines `(x, y, z)` computed from true `RoadSegmentIR.width_m` (including `way55544193`-style 1-lane one-way widths) and trimmed at `junction_polys`. Must carry `segment_id`, `in_settlement`, `bridge`, `road_role`, and `curb_kind` (`standard_015m` in urban/settlement paved streets, `none_rural_shoulder` outside settlements or on unpaved tracks, `skip_bridge` when `bridge=True`).
2. **`PedestrianCrossingIR` & `crosswalk_polys`:** Crosswalk centerline, width (`4.0–6.0 m`), polygon, and exact **curb-cut intervals** along intersecting `CarriagewayEdgeIR` polylines so `urban/mesh.py` splices `1.0–1.5 m` sloped **dropped curbs (`пониженные бордюры`, `0.00–0.02 m` lip)** + yellow tactile paving strips cleanly without overlapping sidewalk meshes.
3. **`JunctionIR.polygon_xy` (`junction_polys`) & `island_polys`:** Exact 2D fillet/corner junction envelopes and physical/painted splitter island polygons (`1.16` / concrete islands) so `urban/` extrudes rounded corner curbs and island kerbs seamlessly around intersections.
4. **`SidewalkCorridorIR` (`sidewalk_corridors`):** Offset sidewalk ribbons (`1.5–4.0 m`) + **utility strip offset (`0.5 m` behind curb face)** derived from urban carriageways and OSM `highway=footway/sidewalk`, clipped against `buildings/` footprints and `water/` embankments.
5. **`DrivewayAnchorIR` (`driveway_anchors`):** Intersection anchors where `SERVICE_DRIVEWAY` (`дворовые проезды`) meets an urban carriageway edge (`width 3.5–5.5 m`), directing `urban/` to splice dropped-curb driveway aprons cleanly.
6. **`BusBayAnchorIR` (`bus_bay_anchors`):** Anchors from `BusStopIR` providing station coordinates, road-right orientation, pull-out pocket geometry (`заездной карман`, `3.0–3.5 m` lateral indent, `15–20 m` raised `0.18 m` boarding pad), and shelter footprint reservation.
7. **`SpatialReservationIndex` (`reservation_index`):** Shared 2D grid index pre-populated with carriageway envelopes, bridges, guardrails, crosswalks, junction islands, bus bays, buildings, and fences, then updated as V1 `roads/` places signs, streetlights, traffic signals, and overhead gantries—guaranteeing that P7 `urban/` shelters, benches, pedestrian railings, and street trees never overlap V1 road props (and vice versa).

### 7.3 Phase 6 AI Traffic Export Readiness

To unlock realistic Phase 6 AI traffic without rebuilding `RoadNetworkIR`:
- Every `RoadSegmentIR` already preserves `start_node_id`/`end_node_id`, per-lane `LaneSpec` (`direction`, `turn_allowances`, `speed_limit_kph`, `can_change_left/right`), `OvertakingZone`, and `in_settlement` density profile.
- Every `JunctionIR` already preserves directed `ManeuverIR` pairs, `TurnRestrictionIR` bans, `ConflictPairIR`, `priority_rank` / `ControlType` (`MAIN`, `YIELD`, `STOP`, `SIGNAL`), and `SignalGroupIR` phases.
- Phase 6 will read `RoadNetworkIR` directly to emit a detached lane-level `Graphpath` (`map.reset`, cycle-viable, unique directed edge IDs) and a RusNG GE/vehicle Lua controller implementing GOST `2.1`/`2.4` priority yielding, `Т.1.л`/`Т.1.п` arrow obedience, solid-line overtaking bans, and scheduled bus loops stopping at `BusBayAnchorIR` pads.

---

## 8. Real-World Street-Level & Satellite Imagery Visual Audit

To validate Russian Road System V1 and Urban Dressing V1 against real-world ground truth in Ivanovo, Kokhma, and Shuya, two qualitative visual audits were performed against real photographic and orbital reference imagery.

### 8.1 Street-Level Photo Comparison (`commons.wikimedia.org`)

Reference street-level photographs from `commons.wikimedia.org` covering **Ivanovo urban arterials**, **R132 (`Р132`) highway approaches**, and **Shuya historic streets** were compared side-by-side against BeamNG steady-state P9 street-level and sidewalk captures:

- **Verified V1 Strengths (GOST & Urban Proportion Fidelity):**
  - **Road Markings:** Authentic high-visibility alternating **yellow-white `1.14.1` zebra crosswalks**, **white `1.3` double solid centerlines** on multi-lane Ivanovo/Kokhma arterials (correctly replacing legacy yellow US double lines), and proportional `1.5` dashed lane dividers / `1.12` stop bars.
  - **Signage & Contrast Frames:** Fluorescent yellow-green framed **`5.19.1` / `5.19.2`** pedestrian crossing signs, blue **`6.10.1`** intercity directional plates (`Иваново`, `Кохма`, `Шуя`), and settlement threshold boards (`5.23.1` / `5.24.1`).
  - **Urban Dressing & Architectural Proportions:** Beveled concrete urban curbs (`бордюры`), paved/tiled sidewalk ribbons with crosswalk & driveway curb cuts, and realistic massing/facade proportions across both Soviet multi-storey blocks and wooden/brick private-sector streetscapes.
- **Identified Gaps (`Urban V2` Backlog):**
  1. **Dense Mature Boulevard & Courtyard Greenery:** Real Ivanovo and Shuya streets feature dense mature deciduous tree canopies along boulevard medians, sidewalk strips, and apartment courtyards that currently read sparse in V1.
  2. **Urban Overhead Trolleybus & Power Catenary:** Real Ivanovo primary arterials carry prominent overhead trolleybus contact wires, span-wire crossarms, and roadside power distribution lines not yet synthesized in V1 (`Urban V2`).

### 8.2 Aerial 1:1 Satellite Comparison (`Esri World_Imagery` Zoom-16 vs. P9 `aerial_oblique`)

Zoom-16 `Esri World_Imagery` orthophoto tiles were compared 1:1 against BeamNG P9 `aerial_oblique` renders across all six representative P9 verification polygons (`scripts/qa_road_system.py`):

| P9 Polygon | Corridor Context | 1:1 Geometric Fidelity Verified | Concrete Follow-Ups Recorded for V2 |
| --- | --- | --- | --- |
| `p9_golden_sector` | Kokhma SE / `Р152` Uvod bridge (`way274102985`) & private sector | Uvod bridge deck/embankment alignment, `Р152` junction geometry, and private-sector street grid match 1:1. | Add urban park, courtyard, and riparian trees/shrubs along the Uvod banks and residential yards. |
| `p9_r152_highway` | `Р152` (`24К-260`) dual-carriageway splits, twin bridges & cloverleaf loops | Mainline carriageway separation, twin bridge spans, and overall cloverleaf loop topology match 1:1. | (a) **Smooth outer cloverleaf collector curves** (replace `sharp acute corners` with smooth rounded arcs matching real ramp curvature); (b) **Tighten roadside forest canopy edge clearance** along rural `Р152` approaches. |
| `p9_ivanovo_junction` | Sheremetevsky Pr / 8 Marta / Naberezhnaya 5-lane signalized junction | Asymmetric lane-group widths, Sokovsky bridge alignment, and intersection footprint match 1:1. | Add urban boulevard/park/riparian trees & shrubs; add paved commercial parking lots/market squares (`Urban V2`). |
| `p9_kokhma_transition` | Kokhma urban-to-rural threshold (`5.23.1` / `5.24.1`) | Corridor taper, bus-bay geometry, and adjacent street layout match 1:1. | Add roadside/courtyard tree clusters and commercial forecourt paving where present in imagery (`Urban V2`). |
| `p9_shuya_historic` | Shuya Lenin Sq / Gostiny Dvor narrow one-way fabric | Tight historic block grid, one-way street widths, and square layout match 1:1. | Add historic square/park greenery and paved market-square/commercial parking surfaces (`Urban V2`). |
| `p9_complex_split_roundabout` | `way55544193` / `way1247305283` 1-lane one-way split into `24К-172` | Channelized triangular split geometry, 1-lane ramp width, and gore separation match 1:1. | Tighten adjacent rural forest canopy edge clearance along `24К-172` approaches. |

**Consolidated V2 Visual Fidelity Action Items:**
1. **Cloverleaf Collector Curvature (`p9_r152_highway`):** Smooth outer cloverleaf collector curves so `sharp acute corners` become continuous rounded arcs matching real-world ramp geometry.
2. **Urban Park, Courtyard & Riparian Vegetation (`p9_ivanovo_junction`, `p9_golden_sector`, `p9_shuya_historic`):** Populate urban parks, courtyard interiors, and riverbank corridors with appropriately scaled trees and shrubs (gated by `SpatialReservationIndex` so sight cones and carriageways remain unobstructed).
3. **Commercial Parking Lots & Market Squares (`Urban V2`):** Synthesize paved commercial parking bays and market-square hardscaping around retail/civic footprints.
4. **Rural `Р152` Forest Canopy Edge Clearance:** Tighten forest edge placement along rural `Р152` and `24К-172` approaches so roadside tree lines sit closer to the real-world cleared shoulder boundary without encroaching on sight triangles or carriageways.
5. **Overhead Trolleybus & Utility Catenary (`Urban V2`):** Add Ivanovo arterial trolleybus contact-wire spans and roadside distribution poles.
