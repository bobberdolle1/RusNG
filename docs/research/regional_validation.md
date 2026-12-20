# Regional Validation — Generator Universality Across Ivanovo Oblast

**Status:** Complete (**6/6** Ivanovo Oblast cities built offline + `validate --beamng` passed **`10/10` with `0` warnings** on every city; BeamNG.drive **not** launched).  
**Generator Commits Tested:**
- Wave 4 (Kineshma, Teikovo, Vichuga): `dbddc25` (`swarm-regional-val-57b33556`, branched before `f0a6799` D1–D3/navgraph compaction and `df7b3f7` D4 `M.onExtensionLoaded`).
- Wave 5 (Plyos, Palekh, Yuryevets): `634b6d3` (`swarm-t5-regional-part2-3696edbc`, includes D1–D4 fixes & navgraph compaction).

**Reference Projection:** Shared Ivanovo Oblast 1:1 Transverse Mercator (`central_meridian: 41.10`, `latitude_of_origin: 57.00`, `origin: [40.97393, 56.99987]`).  
**Tile Spec:** `4096 × 4096 @ 1.0 m` (`4.095 × 4.095 km`), `verge_policy: bounded_verge`, `weather_preset: partly_cloudy`, `season: summer`, `quality_preset: high`.

---

## 1. Test Cities & Verified OSM Coordinates (All 6 Cities)

Coordinates were queried directly from the cached regional extract `.cache/osm/ivanovo_oblast-latest.osm.pbf` (`22.4 MB`, offline) by scanning `place=city|town` nodes:

| City | Config | OSM Node | Name (RU / EN) | Center `[lon, lat]` | TM World `(x, y)` | Distance from Origin |
|---|---|---|---|---|---|---|
| **Teikovo** | [teikovo_slice.yaml](../../configs/teikovo_slice.yaml) | `node/356482792` | Тейково / Teykovo | `[40.540586, 56.855475]` | `(-26463.9, -15945.5) m` | `30.90 km` |
| **Palekh** | [palekh_slice.yaml](../../configs/palekh_slice.yaml) | `node/356482828` | Палех / Palekh | `[41.853993, 56.802384]` | `(53719.8, -21742.8) m` | `57.95 km` |
| **Plyos** | [plyos_slice.yaml](../../configs/plyos_slice.yaml) | `node/456844533` | Плёс / Plyos | `[41.511353, 57.459187]` | `(32348.2, 51213.7) m` | `60.57 km` |
| **Vichuga** | [vichuga_slice.yaml](../../configs/vichuga_slice.yaml) | `node/356482756` | Вичуга / Vichuga | `[41.923923, 57.220074]` | `(57430.5, 24813.6) m` | `62.56 km` |
| **Kineshma** | [kineshma_slice.yaml](../../configs/kineshma_slice.yaml) | `node/356482665` | Кинешма / Kineshma | `[42.168783, 57.442690]` | `(71831.6, 49806.4) m` | `87.41 km` |
| **Yuryevets** | [yuryevets_slice.yaml](../../configs/yuryevets_slice.yaml) | `node/356482697` | Юрьевец / Yuryevets | `[43.111018, 57.317879]` | `(128807.8, 37193.3) m` | **`134.07 km`** |

**DEM Source Note:** Pre-existing `.cache/dem/` tiles covered only `[40.895..41.445, 56.772..57.076]` (Ivanovo–Shuya corridor). All six cities fetched their **Copernicus DEM GLO-30** COG tiles from AWS S3 (`https://copernicus-dem-30m.s3.amazonaws.com`), which succeeded (`HTTP 200 OK`, `3.3–4.1 s` per city).

---

## 2. Per-City Build & Validation Results

### Wave 4 Cities (`dbddc25`)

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
| **Buildings placed / skipped** | `3,318` / **`1,251` (`27.4%`)** | `5,491` / `157` (`2.8%`) | `6,886` / **`1,427` (`17.2%`)** |
| **AZS (`rusng_fuel.facilities.json`)** | `5` stations (`28` pumps) | `2` stations (`10` pumps) | `2` stations (`8` pumps) |
| **`TSStatic` total / shapeless (D2)** | `511` / `5` (all `azs_fascia`) | `582` / `2` (all `azs_fascia`) | `625` / `2` (all `azs_fascia`) |
| **`rusng_navigation.json` (pre-compaction)** | `30.16 MB` | `41.68 MB` | `36.77 MB` |

### Wave 5 Cities (`634b6d3`)

| Metric | Plyos (`plyos_slice`) | Palekh (`palekh_slice`) | Yuryevets (`yuryevets_slice`) |
|---|---|---|---|
| **Build exit / crashes** | `0` (0 tracebacks) | `0` (0 tracebacks) | `0` (0 tracebacks) |
| **Build time (total)** | `134.1 s` | `136.7 s` | `105.5 s` |
| **Mod zip size** | `60.5 MB` | `75.5 MB` | `50.6 MB` |
| **`validate --beamng`** | **`10 passed, 0 failed, 0 warnings`** | **`10 passed, 0 failed, 0 warnings`** | **`10 passed, 0 failed, 0 warnings`** |
| **DEM elevation range** | `82.0 .. 175.0 m` (`93.0 m` relief) | `94.7 .. 166.4 m` (`71.7 m` relief) | `82.0 .. 169.3 m` (`87.3 m` relief) |
| **Roads** | `394` ways, `88.865 km` | `299` ways, `81.683 km` | `305` ways, `75.601 km` |
| **DecalRoads / nodes** | `1,659` / `38,508` | `2,456` / `47,518` | `2,264` / `39,319` |
| **Road bridges / tunnels** | `5` (`75 m` deck) / `0` | `6` (`295 m` deck) / `0` | `0` / `0` |
| **Water** | `9` rivers (`10.6 km`), `16` bodies (`0.07 km²`) | `13` rivers (`7.5 km`), `18` bodies (`0.13 km²`) | `1` river (`0.1 km`), `3` bodies (`0.00 km²`) |
| **Railways (`1520 mm`) / DAE at `Z=0`** | `0` / **`0`** (no rail in town center) | `0` / **`0`** (no rail in town center) | `0` / **`0`** (no rail in town center) |
| **Buildings placed / skipped** | `1,220` / `48` (`3.8%`) | `2,010` / `55` (`2.7%`) | `799` / `113` (`12.4%`) |
| **AZS (`rusng_fuel.facilities.json`)** | `2` stations (`12` pumps) | `2` stations (`8` pumps) | `0` stations (`0` pumps) |
| **`TSStatic` total / shapeless (D2)** | `311` / **`0`** | `351` / **`0`** | `264` / **`0`** |
| **Lua extension filename (D1)** | `rusngPlyosSliceNavigation.lua` | `rusngPalekhSliceNavigation.lua` | `rusngYuryevetsSliceNavigation.lua` |
| **`rusng_navigation.json` (compacted)** | **`1.64 MB`** | **`1.51 MB`** | **`1.34 MB`** |
| **Scene objects / local meshes / textures** | `2,220` / `311` / `464` (`0` missing) | `3,085` / `351` / `464` (`0` missing) | `2,739` / `264` / `455` (`0` missing) |
| **Build log warnings (excluding `buildings`)** | `0` | `0` | `0` |

### AZS Breakdown (All 6 Cities)

- **Kineshma (`5`):** `rusng_fuel_152176799` (Лукойл, 4 pumps), `rusng_fuel_776524011` (Лукойл, 8), `rusng_fuel_776524012` (Лукойл, 8), `rusng_fuel_1345723857` (АЗС, 4), `rusng_fuel_4911672129` (Лукойл, 4).
- **Teikovo (`2`):** `rusng_fuel_173670496` (ИП Климов О. А., 6 pumps), `rusng_fuel_1721957157` (АЗС, 4).
- **Vichuga (`2`):** `rusng_fuel_179660988` (АЗС, 4 pumps), `rusng_fuel_4713529248` (Лукойл, 4).
- **Plyos (`2`):** `rusng_fuel_124024885` (TD, 8 pumps), `rusng_fuel_6811815386` (Роснефть, 4).
- **Palekh (`2`):** `rusng_fuel_3801328154` (Газпромнефть, 4 pumps), `rusng_fuel_4634924338` (АЗС, 4).
- **Yuryevets (`0`):** No `amenity=fuel` nodes inside the 4 km center box in the cached OSM PBF.

---

## 3. Skipped-Building Audit (`buildings/export.py:680-690`)

**Question:** Why did **Kineshma (`27.4%`)** and **Vichuga (`17.2%`)** report much higher `WARNING: N buildings could not be placed` ratios than **Teikovo (`2.8%`)**?

**Root Cause (100% Exact Match — Zero Water/Slope/Bluff Suppression):**
1. `src/ivanovo2beam/build.py:1007-1010` extracts OSM buildings across `clip_bounds = terrain ± ROAD_RENDER_MARGIN_M` where `ROAD_RENDER_MARGIN_M = 250.0 m` (`4,595 × 4,595 m` = **`21.1 km²`**).
2. `src/ivanovo2beam/build.py:1729` passes a tighter `bld_bounds = (origin_x + 2.0, origin_y + 2.0, origin_x + extent - 2.0, origin_y + extent - 2.0)` (`4,091 × 4,091 m` = **`16.7 km²`**) to `export_buildings()`.
3. `src/ivanovo2beam/buildings/export.py:680-690` drops every footprint not strictly inside `bld_bounds` and increments `stats.placements_skipped`, which `build.py:1764-1767` logs as `"N buildings could not be placed"`.

| City | Total Extracted (`±250 m` halo) | Strictly Inside `bld_bounds` | Fully Outside (in `250 m` halo) | Straddling `bld_bounds` Edge | Total Dropped at `:689` | Reported Skipped | Match | Placed | Diff (AZS `suppressed`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Kineshma** | `4,571` | `3,320` | `1,187` | `64` | **`1,251` (`27.4%`)** | `1,251` (`27.4%`) | **Exact** | `3,318` | `2` |
| **Teikovo** | `5,651` | `5,494` | `141` | `16` | **`157` (`2.8%`)** | `157` (`2.8%`) | **Exact** | `5,491` | `3` |
| **Vichuga** | `8,315` | `6,888` | `1,362` | `65` | **`1,427` (`17.2%`)** | `1,427` (`17.2%`) | **Exact** | `6,886` | `2` |

**Findings:**
- **0 buildings** were lost to Volga water/slope/bluff suppression or silently caught exceptions at `export.py:1064`.
- The difference between `in_bounds` and `placed` (`2`–`3` buildings per city) matches AZS site `suppressed_osm_ids` / `suppression_geoms` (`filter_suppressed_buildings` at `export.py:699-703`).
- Kineshma and Vichuga simply have dense residential neighborhoods falling inside the `250 m` outer perimeter halo around their 4 km tiles, whereas Teikovo's halo is predominantly sparse terrain/forest.
- *Optional UX cleanup (not edited here):* splitting `border_clipped` from `placements_skipped` in `export.py:680-690` would avoid logging expected halo-clipped footprints as `"could not be placed"`.

---

## 4. Issue Classification & Regression Confirmation

### A. Wave 4 Issues Confirmed Fixed on Current `main` (`634b6d3`)
1. **D1 — Snake-case Lua extension filename:** Wave 5 emits clean camelCase (`rusngPlyosSliceNavigation.lua`, `rusngPalekhSliceNavigation.lua`, `rusngYuryevetsSliceNavigation.lua`).
2. **D2 — Shapeless `azs_fascia` `TSStatic` objects:** **`0` shapeless `TSStatic`** across all 3 Wave 5 cities (vs `5`/`2`/`2` on Wave 4).
3. **Navgraph JSON bloat:** Compacted from `30.16–41.68 MB` (Wave 4) to **`1.34–1.64 MB`** (Wave 5).

### B. Data Gaps (Not Generator Bugs)
- **No railways in Plyos, Palekh, or Yuryevets centers (`0`):** Matches real-world geography (none of these three towns have rail lines crossing their 4 km center boxes).
- **No trolleybus wires (`0`):** Ivanovo is the only trolleybus city in the Oblast.
- **No AZS in Yuryevets 4 km center (`0`):** No `amenity=fuel` nodes inside the Yuryevets center box in the cached OSM PBF.

### C. Floating-Origin Validation Note (Tier 5)
All 6 cities align strictly to the shared Ivanovo TM projection (`10.65 m / 100 km` worst-case scale error reported by `validate`). Five of six cities sit **58–134 km** from the TM origin:
- Teikovo: `30.90 km`
- Palekh: `57.95 km`
- Plyos: `60.57 km`
- Vichuga: `62.56 km`
- Kineshma: `87.41 km`
- **Yuryevets: `134.07 km`** (~`15.6 mm` float32 ULP at `2^17` m)

All 5 distant cities sit well past the `8–10 km` float32 comfort threshold, confirming that **Floating Origin** is mandatory before loading multiple Oblast cities into one continuous world.

---

## 5. Reproducibility & Conclusion

- **Sandbox ACL workaround:** `f:\Projects\ivanovobeamng\.venv\Scripts\python.exe` could not write to `.cache`/`build` inside git worktrees (`WinError 5`). Committed configs keep relative `cache.dir: .cache` and `build.dir: build`; builds ran via staged copies under `f:\Projects\ivanovobeamng\build\regional_val_p2\` pointing to `f:/Projects/ivanovobeamng/.cache` and `f:/Projects/ivanovobeamng/build` with worktree `PYTHONPATH=".;src"`.
- **Live BeamNG 0.41 not launched.**
- **Conclusion:** **6/6 Ivanovo Oblast cities** build cleanly with zero crashes, zero missing assets, zero `Z=0` rails, and **`10/10` BeamNG validation with `0` warnings** — confirming RusNG generalizes cleanly across riverfront bluffs (Plyos, Kineshma), inland rural towns (Palekh, Vichuga, Teikovo), and the far-eastern Gorky Reservoir edge (Yuryevets, `134.07 km` from TM origin).
