<p align="center">
  <img src="docs/assets/rusng_banner.svg" alt="RusNG — Russian World Generator" width="880" />
</p>

# RusNG — Russian World Generator

**A reproducible 1:1 GIS → BeamNG.drive (and future multi-sim) world generator turning open geodata into realistic Russian terrain, road networks, architecture, and infrastructure.**

> **Regional Profile #1:** **Ivanovo Oblast** (`ivanovo_shuya_v2` 32.764 × 32.764 km corridor & `ivanovo_golden_sector` 4.095 × 4.095 km benchmark). Internal Python package compatibility alias: `ivanovo2beam` (see [`docs/migration_rusng.md`](docs/migration_rusng.md)).

One metre in the game world equals one metre in the real world. Not
approximately — measurably, and asserted by tests against independent
WGS84 geodesics.

**Play without building:** [Download the three Ivanovo maps for BeamNG.drive 0.41](https://github.com/bobberdolle1/RusNG/releases/tag/region-37-maps).
Place any of the map ZIPs in the BeamNG user folder's `mods/` directory, without extracting them. Disable older copies of the same level first.

```bash
git clone https://github.com/bobberdolle1/RusNG.git
cd RusNG
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[all]"

rusng download --config configs/golden_sector.yaml   # or python -m ivanovo2beam
rusng build    --config configs/golden_sector.yaml
rusng install  --config configs/golden_sector.yaml --beamng "<BeamNG_userdata_dir>"
```

---

## Current status

The end-to-end pipeline generates drivable, 1:1-scale BeamNG.drive levels with
terrain grading, road markings, coupled 3D bridges, rivers/waterbodies,
1520 mm railways, ESA WorldCover summer forests, and structural validation.

| Stage | State | Notes |
|---|---|---|
| Coordinate system (1:1 metric plane) | **Done, verified** | Custom Transverse Mercator (`k0 = 1 − W²/4`); Ivanovo→Shuya 29.138 km vs 29.141 km WGS84 geodesic |
| BeamNG `.ter` terrain format v9 | **Done, verified byte-exactly** | Shipped game terrains round-trip byte-identically |
| Geodata acquisition (DEM + OSM PBF/Overpass + WorldCover) | **Done, cached** | Copernicus GLO-30 / AWS / SRTM DEM, pure-Python `.osm.pbf` streaming + Overpass, ESA WorldCover 2021 10 m `.npz` cache |
| Road network, markings & `renderPriority` | **Done** | Z-aware 3D smoothing, bend taming, junction elevation pinning, crisp crossing cuts (`1.5 m` margin), pruned minor edge decals (`-41.2%` `DecalRoad`s) |
| Coupled hydrology, split bridges & ramps | **Done** | Clamped river channels, scanline-coalesced `WaterBlock`s (`-81.0%`), `2 m` Hermite welded bridge decks with snapped portals & twin inner-parapet suppression |
| Summer vegetation (`.link`, `.forest4.json` & `GroundCover`) | **Done** | 32 zero-copy `.link` species + organic edge tapering, 8 distance-dissolved `GroundCover` layers, `4 m` urban road anti-bleed masking |
| Roadside infrastructure & Russian Architecture V1 | **Done** | `Colmesh-1` GOST signs/props, 12-typology Russian buildings (`izba` carved *nalichniki*, `khrushchevka`/`brezhnevka` balconies, red-brick mills, private-sector fences), `20` PBR materials/atlases, `750 m` LOD0–LOD2 chunks (`31,985` buildings = `76.94%` coverage) |
| External asset import (`assets/`) | **Done** | Simulator-neutral `ExternalAssetIR` (OBJ8/COLLADA/CCD adapters), WGS84 geo-pinning, pre-chunk OSM suppression, LOD + `Colmesh-1` proxies, license-isolated `assets_external/` |
| Structural validator & provenance | **Done** | Validates scene tree, `.ter` (`HOLE=255` safe), base + extra `main.materials.json` files, ODbL / Copernicus / `redistributable` gate |
| **Road system V1, traffic signals & markings (`roads/`)** | **Done, live-verified (`5e4026e`)** | Engine-neutral `RoadNetworkIR`/`TrafficRuleIR`, GOST markings (`1.1..1.23.1`, upright `1.18` arrows, `0` bridge-marking errors), Cyrillic P4/P5 sign atlases offset clear of sidewalks, `846` live cycling traffic lights across `14` staggered `2..6`-phase sequences (`184` controllers, `111` `unsupportedSchemes` documented, **`0` vehicle/clearance/pedestrian conflicts**), `2,654` night `SpotLight`s & catenary wires |
| **Urban hardscape & ecology (`urban/`, `vegetation/`)** | **Done, live-verified (`5e4026e`)** | `748` chunked urban groups (`-0.20 m` concrete curb gutters, continuous T-junction sidewalks, Bezier corner fillets, `1.5 m` tapered end ramps + tactile strips, `3.6 m` apartment courtyard drives, `5×10 m` parking bays, `<= 22 m` bus connectors + single glass/steel shelters with `s_busstop_it=0` in `road_props`, procedural `amenity=fuel` АЗС with planar kiosk/canopy UVs), `stamp_urban_hardscape_layers` (`Concrete` / `Asphalt_worn`) + `0.8 m` forest keepout + `UrbanTurf <= 0.09 m` eliminating sidewalk grass bleed |
| Live BeamNG.drive 0.40+ verification | **Verified (`5e4026e`, 1080p Ultra)** | `ivanovo_shuya_v2` (`9d9a681` baseline `7/8` gates: `116.44–196.96 FPS` across 6 P9 zones); `5e4026e` Phase A/B2 (`393d494` on `golden_sector`): `0/0/0` `signals.json` conflicts, `A_warm` `102.88 FPS` SS (`+0.87 ms` Lua), `west_coast_usa` Belasco ref `98.37–113.53 FPS`, 6 locked BEFORE/AFTER pairs visually clean, **`2.774 km` `urban_corridor_drive` (`damage_sum=0.0`, `14/15` reached, SS `105.54 FPS` / `0` hitches)**, `2ph`/`3ph`/`4+ph` live cycling, clean-GPU regimes `76.28–118.40 FPS` SS (`0` hitches); honest gaps: BeamNG 0.40 `drive_to` AI ran RED (`71.39 km/h`), `rural_p152` `nv=8,275 MiB`, 3 alternate-route collision spots, `2560×1440` `NOT_TESTED` |
| Scaling architecture study (P0/P1/P2) | **Verified (`Single 8192` wins)** | `Single 8192×8192 @ 4.0 m` (`ivanovo_shuya_v2`) beat Hybrid (`4m + 1m DAE`) and Dual-`TerrainBlock` (see [`docs/p3_scaling_study.md`](docs/p3_scaling_study.md)) |

---

## Level targets

| Config | Level ID | Grid & Extent | Focus |
|---|---|---|---|
| `configs/golden_sector.yaml` | `ivanovo_golden_sector` | `4096 × 4096 @ 1.0 m` (`4.095 × 4.095 km`) | Kokhma SE / Р152 Uvod crossing: primary highway, `way/274102985` bridge, hydrology, summer forest, D3D12 baseline |
| `configs/ivanovo_shuya_v2.yaml` | `ivanovo_shuya_v2` | `8192 × 8192 @ 4.0 m` (`32.764 × 32.764 km`) | **Production 33 km Ivanovo–Kokhma–Shuya corridor**: stabilized `Colmesh-1` props/buildings, `120k` `.link` trees, `GroundCover`, `82` bridges, real in-game previews |
| `configs/ivanovo_shuya.yaml` | `ivanovo_shuya` | `4096 × 4096 @ 8.0 m` (`32.760 × 32.760 km`) | Legacy lightweight Ivanovo → Shuya corridor |
| `configs/ivanovo_mvp.yaml` | `ivanovo_mvp` | `4096 × 4096 @ 1.25 m` (`5.118 × 5.118 km`) | Central Ivanovo road-network stress test |
| `configs/experiment_single_8192_2m.yaml` | `ivanovo_single_8192_2m` | `8192 × 8192 @ 2.0 m` (`16.382 × 16.382 km`) | P0 single-block scaling benchmark |
| `configs/experiment_hybrid_corridor.yaml` | `ivanovo_hybrid_corridor` | `4096 @ 4.0 m` + `134` RTIN `.dae`s (`16.380 km`) | P1 hybrid base+RTIN corridor benchmark |

### Live D3D12 benchmark summary

Measured on Ryzen 5 7500F / RTX 3080 10 GB / BeamNG 0.40.6.0 D3D12 at
`1920×1080 Borderless, Overall: Ultra` (DLSS; `2560×1440`: **`NOT_TESTED`** — active
monitor caps at `1920×1080 @ 144 Hz`):

- **Urban Corridor Fabric, Ablation & Multi-Phase Signals (`5e4026e` `ivanovo_shuya_v2` & `393d494` `ivanovo_golden_sector`)**: Zero `signals.json` conflicts (`184` controllers / `14` staggered `2..6`-phase sequences / `846` instances / `111` `unsupportedSchemes`), `s_busstop_it=0` (`road_props` duplicate shelter removed), AZS planar UVs clean, same-session warm signal Lua cost `+0.87 ms` (`A_warm` `102.88 FPS` vs `B_warm_recheck` `101.40 FPS`; cold load `+34.32 s`), Belasco urban reference `west_coast_usa` `113.53 FPS` FE / `98.37 FPS` SS (`4,084 MiB` DXGI), all 6 locked BEFORE/AFTER poses verified ([`gallery/urban_corridor_v1/`](docs/benchmarks/gallery/urban_corridor_v1/)), `two_way_drive` `all_reached_target=true` (`178.02 m`, `393d494`), **`2.774 km` `urban_corridor_drive` (`damage_sum=0.0`, `14/15` reached, SS `105.54 FPS` / `0` hitches)**, `2phase` (`8`), `3phase` (`7`), & `4plus_phase` (`8`) live cycling, clean-GPU regimes `76.28–118.40 FPS` SS (`0` hitches); open deltas: `drive_to` AI ran RED (`71.39 km/h`), `rural_p152` `nv=8,275 MiB`, 3 alternate-route collision points, `2560×1440` `NOT_TESTED` — see [`rusng_ivanovo_inventory.md`](docs/audit/rusng_ivanovo_inventory.md)
- **33 km Road System V1 & Coherent City (`ivanovo_shuya_v2`, `9d9a681`)**: `10/10` validate, **`0` errors** (`SceneStaticDecalRoadManager` `16 → 0`), **`0` post-warmup hitches** across all 6 P9 zones (`116.44–196.96 FPS`) and 720° spins, Shuya `126.90 FPS` (`91.41%` PASS), Р152 `107.84 FPS` (`85.72%` PASS), Ivanovo `100.20 FPS` (`73.69%` FAIL vs `85%` target), Night **`209.84 FPS`** (`2,654` `SpotLight`s), `two_way_drive` `damage_sum=0`, **`5,260.4 MiB`** DXGI VRAM (`7,981 MiB` `nvidia-smi` `<= 8,192`) vs Stock Reference `east_coast_usa` (`113.53 FPS`, `5,192 MiB`) & `west_coast_usa` (`136.86 FPS`, `5,787 MiB`) — see [`gallery/road_system_v1/`](docs/benchmarks/gallery/road_system_v1/)
- **Golden Sector V2 (`ivanovo_golden_sector`, 4.1 km, cold)**: `142.88 / 105.77 FPS` baseline (`7985014`), updated `17c5ace` (`36.57 s` `world_ready_s`, `123.54 FPS` zone / `145.37 FPS` night, `0` level errors, `two_way_drive` `damage_sum = 0`)
- **P0 Single `8192@2m` (`16.4 km`) vs P1 Hybrid (`16.4 km`)**: P0 `105.50 / 89.64 FPS`, `27.72 s` warm, `4,930 MiB` VRAM, `damageSum = 0` (`6.37 km`) vs P1 `97.82 / 78.66 FPS`, `33.05 s` warm, `5,021 MiB` VRAM, `-40%` collision in P0
- **Stabilized 33 km Corridor (`ivanovo_shuya_v2`, 32.8 km / 1,073.5 km², cold)**: improved from `45.65–50.99 FPS` → **`99.72–111.16 FPS`** (urban Ivanovo/Shuya) and **`106.53 FPS`** (rural Р152), **`160.0–166.4 FPS`** in 720° camera-spin (`0` hitches `> 33 ms`), `-77.3%` static collision (`735.64 → 166.66 MB`), `64.30 s` cold load, `0` `Bounds` errors, `38 → 19` `DecalRoad` pack warnings, and **`59.646 km` continuous 5/5 unbroken round-trip** (`113.19 FPS` avg, twin-bridge portals clean; minor `way493492348` `10.8%` sag scrape on `rt_1/5`) — see [Performance & budgets](docs/performance.md) and [Project status](docs/STATUS.md)

## How it works

```
  OpenStreetMap (.osm.pbf / Overpass)     Copernicus DEM GLO-30      ESA WorldCover 2021
                  │                                │                         │
                  ▼                                ▼                         ▼
     roads / water / rail / buildings  ◄──►  terrain/builder.py  ◄──  vegetation/forest.py
     (coupled bridges, ramps, cuts)          (grading, water carve,   (.link + .forest4.json)
                  │                           landcover, u16 + u8)           │
                  └────────────────────────────────┼─────────────────────────┘
                                                   ▼
                                     levels/<id>/ (SceneTree + .ter v9 + PBR materials)
                                                   │
                                                   ▼
                                      ivanovo2beam validate → build/<id>.zip
```

Four design decisions matter most:

1. **The terrain is the road.** In BeamNG a `DecalRoad` is only a decal — it has no
   collision. Each road's centreline is sampled from the DEM, smoothed, grade-limited,
   pinned at shared junctions, and blended into the heightmap so the carriageway is
   smooth and drivable.
2. **Hydrology and bridges are coupled.** Rivers and waterbodies are extracted with
   DEM elevations *before* terrain grading so under-deck carving, bridge vertical
   curves, split Collada `_deck`/`_structure` meshes, and bridgehead ramps meet with
   zero step lip.
3. **Real OSM tags always win.** `width`, `lanes`, `surface`, `maxspeed`, `oneway`,
   `bridge`, `tunnel`, `gauge`, and `layer` are read per way; config defaults only fill gaps.
4. **Nothing from the game is copied.** Terrain (`12` surfaces across `100` base-game
   textures), decal roads, bridges, and summer vegetation (`.link` pointers to stock
   `east_coast_usa` / `italy` species) reference BeamNG's shipped assets *by path*,
   keeping the repository and produced `.zip` archives clean of game asset bytes.

## Installation

Requires **Python 3.12+** and BeamNG.drive **0.39+ / 0.40+**.

```bash
pip install -e ".[all]"
```

| Extra | Pulls in | Needed for |
|---|---|---|
| *(core)* | numpy, pyproj, shapely, PyYAML, Pillow | everything (including pure-Python `.osm.pbf` streaming) |
| `raster` | rasterio | reading GeoTIFF DEMs |
| `smooth` | scipy | road profile smoothing |
| `pbf` | osmium | optional native `.osm.pbf` acceleration |
| `dev` | pytest, ruff | development |

Windows is the primary target because that is where BeamNG runs; the generator
tooling itself is platform-neutral and CI builds levels on Linux.

## Commands

```bash
rusng info      # (or ivanovo2beam info)     what the config describes, including projected scale error
rusng download  # (or ivanovo2beam download) fetch and cache DEM + OSM only
rusng build     # (or ivanovo2beam build)    full build → build/levels/<id> + build/<id>.zip
rusng package   # (or ivanovo2beam package)  re-package an existing build
rusng validate  # (or ivanovo2beam validate) structural checks on a built level
rusng install   # (or ivanovo2beam install)  copy the level into BeamNG's user data folder
```

Every stage caches under `.cache/`, so a re-run after a failure only redoes what
changed. Add `--json` for machine-readable output.

## Repository layout

```
src/ivanovo2beam/
  gis/         projection, geodesy, metric world plane
  osm/         Overpass fetch, streaming XML + .osm.pbf, tile merge
  terrain/     DEM sources (Copernicus/SRTM/Terrain Tiles), corridor grading, water carve, landcover + breakup
  roads/       road network, DecalRoads, markings/cuts, coupled 3D bridges, 1520 mm rail, GOST props & guardrails
  water/       OSM waterways/waterbodies → clamped River splines & curved WaterBlock tiling
  vegetation/  ESA WorldCover 2021 + OSM woods → .link summer species, .forest4.json & GroundCover
  buildings/   optional OSM footprints & 750 m chunked Collada blocks with Colmesh-1 & slope skirts
  beamng/      .ter v9 codec, scene tree writer, previews/, 14-surface terrain PBR library
  sectors/     spatial grid, P2 multi-TerrainBlock & P1 hybrid corridor harnesses
  validation/  structural & material validation of built levels
  provenance.py SHA-256 input manifests & ODbL/Copernicus attribution notices
  config.py    config loading and validation
  build.py     pipeline orchestration
  cli.py       command line interface
configs/       golden_sector.yaml, ivanovo_shuya_v2.yaml, ivanovo_shuya.yaml, ivanovo_mvp.yaml, experiment_*.yaml
docs/          ROADMAP, architecture, performance, status, p2_multiblock_experiment, p3_scaling_study, benchmarks/, research/
scripts/       live BeamNG MCP benchmark, scaling QA, host bridge, cleanup_beamng_levels.py & experiment helpers
tests/         offline unit/integration suite (`-m "not network"`) + 3 live-network tests
```

## Testing

```bash
pytest -m "not network"                # 777 offline tests, everything CI runs
pytest -m network                        # 3 live Overpass / DEM fetch tests
pytest -m beamng                         # tests needing a BeamNG install
```

The live-network tests are excluded from CI on purpose: Overpass is a donated
service that rate-limits and goes down, and a red build caused by someone else's
outage teaches nothing. They are run deliberately, by hand.

Two test classes are worth calling out because they are the reason to trust the
output beyond "it ran":

* `TestAgainstShippedBeamNGTerrain` decodes terrains shipped **inside the game**
  and re-encodes them, requiring byte-identical output. If the `.ter` layout
  description were wrong in any way, these six tests fail.
* `test_build_offline.py` runs the entire pipeline — DEM sampling, road
  projection, corridor grading, scene assembly, packaging — against synthetic
  geodata with no network at all. It caught three real bugs during development.

## Data sources and licensing

| Source | Licence | Used for |
|---|---|---|
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL 1.0 | roads, and later buildings/water/landuse |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/) | Copernicus DEM Instrument Licence (free, open) | elevation |
| AWS [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) | mixed, attribution required | DEM fallback |
| [SRTM GL1](https://lpdaac.usgs.gov/products/srtmgl1v003/) | public domain (NASA/USGS) | DEM fallback |

The project code is **MIT**. OSM-derived geodata remains **ODbL** and is never
relicensed; see [`docs/data_sources.md`](docs/data_sources.md) for the full
obligation list, including why a baked game map qualifies as a *Produced Work*
and what that means for attribution.

No Google, Bing or Yandex imagery is used anywhere in the pipeline, and none may
be added: their terms prohibit building derived mapping datasets.

## Roadmap

See the full 8-phase engineering plan in [`docs/ROADMAP.md`](docs/ROADMAP.md) (including the dedicated **Procedural Urban Environment Subsystem** and **Universal External Asset Import** spec).

| Phase | Contents | State |
|---|---|---|
| **1. Corridor Stabilization & Optimization** | Zero `Bounds` errors, `-77.3%` static collision, `0` spin hitches, `59.646 km` round-trip, `0` bridge-marking errors | **Done** (`b8025a2` + `3fb0cd2`, `1920×1080` verified; `2560×1440` `NOT_TESTED`) |
| **2. Procedural Russian Architecture** | Private houses (`наличники`), `хрущёвки`/`брежневки`, balconies, red-brick factories, fences, landmark hooks (`31,986` buildings) | **V1 Done** (`93f4635`, `7da9984`) |
| **3. Full Russian Road System** | `RoadNetworkIR`, GOST markings, Cyrillic signs, live cycling traffic lights (`846` props), turn lanes & priorities | **V1 Live-Verified** (`9d9a681`, `7/8` gates PASS; `urban_ivanovo` `73.69%` FPS delta noted) |
| **4. Infrastructure & Urban Environment** | `urban/dressing.py` (`758` chunks), curbs/gutters, dropped curbs, walkways, АЗС, night `SpotLight`s (`2,654`), overhead wires, urban trees | **V1 Live-Verified** (`9d9a681`) |
| **5. Street Names, Labels & POI Markers** | Settlement boards (`5.23`/`6.10.2` implemented), river plates, in-game BigMap / QuickTravel POIs | **Signs Done** / BigMap POIs Planned |
| **6. Realistic AI Traffic** | Lane-level PDD `navgraph`, speed/yield/signal rules, Russian vehicle pools, scheduled transit buses | Planned |
| **7. Full 220 × 145 km Ivanovo Oblast** | Tiled `8192 × 8192` sector federation on shared projection with seamless border handoff | Planned |
| **8. Assetto Corsa & Russian World Gen** | Backend-agnostic `WorldIR`, `.kn5`/CSP exporter, generalized multi-region Russian World Generator | Planned |

## Known limitations

* Terrain sampling resolution is 1.0–8.0 m per vertex depending on config while the
  input Copernicus DEM is 30 m: away from graded corridors and carved waterways,
  natural relief follows smooth bilinear DEM interpolation.
* `tunnel=*` ways set `grade_terrain=False` and suppress surface DecalRoad output
  rather than generating subterranean tunnel meshes.
* Overpass is a donated service. Regional builds should use a local Geofabrik
  `.osm.pbf` file in `.cache/` (`osm/pbf.py`); Overpass fallback degrades
  gracefully per tile if rate-limited.
* A complete 220 × 145 km Ivanovo Oblast level has not been demonstrated.
  Adjacent native `TerrainBlock`s failed live boundary checks on BeamNG.drive
  0.40.6.0 ([#10](https://github.com/bobberdolle1/RusNG/issues/10)). Build-time
  sectorization ([#11](https://github.com/bobberdolle1/RusNG/issues/11)) and
  runtime handoff ([#12](https://github.com/bobberdolle1/RusNG/issues/12)) are
  tracked separately.

## Documentation

* [Roadmap](docs/ROADMAP.md) — 8-phase long-term roadmap, Procedural Urban Environment Subsystem, and external asset integration
* [Coordinate system](docs/coordinate_system.md) — why this projection, and how accuracy is proven
* [Architecture](docs/architecture.md) — pipeline stages, coupled subsystems, and module boundaries
* [Performance & budgets](docs/performance.md) — runtime optimizations, MCP benchmark harness, and D3D12 metrics
* [Project status](docs/STATUS.md) — Golden Sector & stabilized 33 km Corridor V2 sign-off, Before/After benchmarks, and cleanup/reproduction CLI
* [P2 multi-TerrainBlock experiment](docs/p2_multiblock_experiment.md) — empirical dual-block BeamNG 0.40 engine findings
* [P3 scaling study](docs/p3_scaling_study.md) — P0 single-block vs P1 hybrid vs P2 33 km corridor benchmark synthesis
* [External asset reuse](docs/research/asset_reuse.md) — `ccd2beam` & `UUBI_Ivanovo` audit, license isolation, and geo-pinned replacement design
* [Data sources](docs/data_sources.md) — datasets, licences, attribution obligations
* [BeamNG install](docs/beamng_install.md) — getting a generated level into the game
* [Development](docs/development.md) — setup, testing, and the sandbox gotchas
* [BeamNG engine limits](docs/research/beamng_engine_limits.md) — measured limits of the real engine
* [Prior art](docs/research/prior_art.md) — what already existed and what we took from it

## Licence

MIT for the code — see [LICENSE](LICENSE). Geographic data keeps its own licence
and is not relicensed by the MIT grant.
