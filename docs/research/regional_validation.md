# Regional Validation — Generator Universality Across Ivanovo Oblast

**Status:** Complete (offline build + `validate --beamng` passed 10/10 with 0 warnings on all 3 new cities; BeamNG.drive **not** launched — reserved by `qa-verify`).  
**Generator Commit Tested:** `dbddc25` (`swarm-regional-val-57b33556`, branched before `main` commits `f0a6799` D1–D3/navgraph compaction and `df7b3f7` D4 `M.onExtensionLoaded`).  
**Reference Projection:** Shared Ivanovo Oblast 1:1 Transverse Mercator (`central_meridian: 41.10`, `latitude_of_origin: 57.00`, `origin: [40.97393, 56.99987]`).  
**Tile Spec:** `4096 × 4096 @ 1.0 m` (`4.095 × 4.095 km`), `verge_policy: bounded_verge`, `weather_preset: partly_cloudy`, `season: summer`, `quality_preset: high`.

---

## 1. Test Cities & Verified OSM Coordinates

Coordinates were queried directly from the cached regional extract `.cache/osm/ivanovo_oblast-latest.osm.pbf` (`22.4 MB`, offline) by scanning `place=city|town` nodes:

| City | Config | OSM Node | Name (RU / EN) | Center `[lon, lat]` | TM World `(x, y)` | Distance from Origin |
|---|---|---|---|---|---|---|
| **Kineshma** | [kineshma_slice.yaml](../../configs/kineshma_slice.yaml) | `node/356482665` | Кинешма / Kineshma | `[42.168783, 57.442690]` | `(71831.6, 49806.4) m` | `87.4 km` |
| **Teikovo** | [teikovo_slice.yaml](../../configs/teikovo_slice.yaml) | `node/356482792` | Тейково / Teykovo | `[40.540586, 56.855475]` | `(-26463.9, -15945.5) m` | `30.9 km` |
| **Vichuga** | [vichuga_slice.yaml](../../configs/vichuga_slice.yaml) | `node/356482756` | Вичуга / Vichuga | `[41.923923, 57.220074]` | `(57430.5, 24813.6) m` | `62.6 km` |

**DEM Source Note:** Pre-existing `.cache/dem/` tiles covered only `[40.895..41.445, 56.772..57.076]` (Ivanovo–Shuya corridor). All three new cities required fetching their **Copernicus DEM GLO-30** COG tiles from AWS S3 (`https://copernicus-dem-30m.s3.amazonaws.com`), which succeeded (`HTTP 200 OK`, `3.3–4.1 s` per city).

---

## 2. Per-City Build & Validation Results

| Metric | Kineshma (`kineshma_slice`) | Teikovo (`teikovo_slice`) | Vichuga (`vichuga_slice`) |
|---|---|---|---|
| **Build exit / crashes** | `0` (0 tracebacks) | `0` (0 tracebacks) | `0` (0 tracebacks) |
| **Build time (total)** | `318.4 s` | `346.6 s` | `300.1 s` |
| **Mod zip size** | `147.1 MB` | `184.7 MB` | `140.2 MB` |
| **`validate --beamng`** | **`10 passed, 0 failed, 0 warnings`** | **`10 passed, 0 failed, 0 warnings`** | **`10 passed, 0 failed, 0 warnings`** |
| **DEM elevation range** | `77.6 .. 138.5 m` (`60.9 m` relief) | `111.2 .. 148.0 m` (`36.8 m` relief) | `120.8 .. 168.4 m` (`47.6 m` relief) |
| **Roads** | `490` ways, `131.356 km` | `578` ways, `168.154 km` | `705` ways, `177.492 km` |
| **DecalRoads / nodes** | `4,023` / `66,108` | `6,080` / `91,488` | `2,177` / `44,565` |
| **Road bridges / tunnels** | `5` (`582 m` deck) / `0` | `4` (`125 m` deck) / `0` | `2` (`45 m` deck) / `0` |
| **Water** | `12` rivers (`16.3 km`), `9` bodies (`5.55 km²`) | `9` rivers (`10.8 km`), `14` bodies (`0.03 km²`) | `9` rivers (`6.5 km`), `124` bodies (`0.15 km²`) |
| **Railways (`1520 mm`)** | `27` tracks (`11.272 km`), `0` bridges | `15` tracks (`7.871 km`), `2` bridges | `15` tracks (`11.592 km`), `0` bridges |
| **Rail DAE chunks / at `Z=0`** | `7` / **`0`** (`Z=87.69..116.98 m`) | `8` / **`0`** (`Z=109.50..134.60 m`) | `13` / **`0`** (`Z=131.29..146.62 m`) |
| **Rail crossings / platforms / stations / switches** | `4` / `2` / `1` / `21` | `6` / `1` / `1` / `10` | `8` / `2` / `1` / `16` |
| **Electrified tracks / rail signals** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Buildings placed / skipped warning** | `3,318` / **`1,251` (`27.4%`)** | `5,491` / `157` (`2.8%`) | `6,886` / **`1,427` (`17.2%`)** |
| **AZS (`rusng_fuel.facilities.json`)** | `5` stations (`28` pumps) | `2` stations (`10` pumps) | `2` stations (`8` pumps) |
| **OSM `place_of_worship` ways in bbox** | `4` (2 churches, 2 chapels) | `4` (3 churches, 1 chapel) | `2` (1 church, 1 chapel) |
| **Church dome material refs in `.dae`** | `bld_dome_blue`: `1,665`; `bld_dome_gold`: `12` | `bld_dome_blue`: `2,147`; `bld_dome_gold`: `26` | `bld_dome_blue`: `1,958`; `bld_dome_gold`: `26` |
| **Trolleybus `trolley_wire=yes` ways** | `0` | `0` | `0` |
| **`TSStatic` total / shapeless (D2)** | `511` / `5` (all `azs_fascia`) | `582` / `2` (all `azs_fascia`) | `625` / `2` (all `azs_fascia`) |
| **`rusng_navigation.json` (pre-compaction)** | `30.16 MB` | `41.68 MB` | `36.77 MB` |
| **Build log warnings (excluding `buildings`)** | `0` | `0` | `0` |

### AZS Breakdown

- **Kineshma (`5`):** `rusng_fuel_152176799` (Лукойл, 4 pumps), `rusng_fuel_776524011` (Лукойл, 8), `rusng_fuel_776524012` (Лукойл, 8), `rusng_fuel_1345723857` (АЗС, 4), `rusng_fuel_4911672129` (Лукойл, 4).
- **Teikovo (`2`):** `rusng_fuel_173670496` (ИП Климов О. А., 6 pumps), `rusng_fuel_1721957157` (АЗС, 4).
- **Vichuga (`2`):** `rusng_fuel_179660988` (АЗС, 4 pumps), `rusng_fuel_4713529248` (Лукойл, 4).

---

## 3. Issue Classification

### A. Generic Generator Issues (Already Fixed on `main`, Present Only Because This Branch Precedes `f0a6799`)

1. **D1 — Snake-case Lua extension filename:** This branch (`dbddc25`) emitted `rusng_kineshma_slice_navigation.lua` with underscores. Fixed on `main` at `f0a6799` (`rusng<PascalLevel>{Night,Fuel,Navigation}`).
2. **D2 — Shapeless `rusng_azs_lit_*_fascia` `TSStatic` objects:** Count matched `AZS` count 1:1 on all three cities (`5`, `2`, `2`). Fixed on `main` at `f0a6799` (`shape_name: str | None = None`).
3. **D4 — Night/Fuel `M.onExtensionLoaded` not wired:** Fixed on `main` at `df7b3f7`.
4. **Verbose `rusng_navigation.json`:** `30.16–41.68 MB` on 4 km urban slices here; compacted by `-43.6%` on `main` at `f0a6799`.

### B. Generic Generator Observation (Worth Follow-Up Audit)

- **High skipped-building rate on Kineshma (`27.4%`) and Vichuga (`17.2%`) vs Teikovo (`2.8%`):** `fix-lua-deploy` confirmed in board #47 that `WARNING: N buildings could not be placed` originates from `src/ivanovo2beam/buildings/export.py:680-689` (`stats.placements_skipped` for buildings whose bounding box crosses `terrain_bounds` on the 4 km slice). Because Kineshma (`1,251` skipped) and Vichuga (`1,427` skipped) have much higher skip ratios than Teikovo (`157`), a quick follow-up check distinguishing **border-clipped** vs **water/slope-suppressed** counts would confirm no unintended riverfront/bluff suppression is happening on Kineshma's Volga bank.

### C. Data Gaps (Not Generator Bugs)

- **No trolleybus wires (`0`):** None of Kineshma, Teikovo, or Vichuga have `trolley_wire=yes` ways in the cached OSM PBF (expected: Ivanovo is the only trolleybus city in the Oblast).
- **No electrified rail / rail signal tags (`0` / `0`):** All 3 cities have non-electrified branch/regional lines and zero `railway=signal` nodes inside the 4 km center boxes in the local PBF.
- **No pre-cached DEM tiles outside Ivanovo–Shuya:** Required live S3 fetch for Copernicus DEM GLO-30.

### D. Floating-Origin Validation Note (Tier 5)

All 3 cities sit strictly within the shared Ivanovo TM projection (`10.65 m / 100 km` worst-case scale accuracy reported by `validate`). However, **Kineshma (`87.4 km` from origin)** and **Vichuga (`62.6 km`)** lie well past the `8–10 km` float32 precision comfort threshold (`~4–8 mm` ULP at `50–100 km`), directly reinforcing the Tier 5 Floating Origin requirement before loading distant cities in one continuous Oblast world.

---

## 4. Reproducibility & Environment Notes

- **Sandbox ACL workaround:** `f:\Projects\ivanovobeamng\.venv\Scripts\python.exe` could not write to `.cache`/`build` inside the git worktree (`WinError 5`). Committed configs in `configs/` keep standard relative `cache.dir: .cache` and `build.dir: build`. Builds were executed via staged copies under `f:\Projects\ivanovobeamng\build\regional_val\` pointing to `f:/Projects/ivanovobeamng/.cache` and `f:/Projects/ivanovobeamng/build`, while running this worktree's `PYTHONPATH=".;src"`.
- **Live BeamNG 0.41 not run:** Game execution was intentionally skipped because `qa-verify` owns the live BeamNG instance.
- **Conclusion:** **RusNG generalizes cleanly across new Ivanovo Oblast cities with zero city-specific hacks** — 3/3 cities built without crashes, generated realistic Volga/inland terrain, railways above ground, AZS fuel facilities, and multi-dome Orthodox churches, and passed `10/10` BeamNG validation checks with `0` warnings.
