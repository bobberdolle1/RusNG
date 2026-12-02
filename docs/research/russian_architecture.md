# Central Russian Architectural Typology, OSM Census & Parametric Grammar Specification

**Author:** `architecture-research`  
**Date:** 2026-12-01  
**Baseline Commit:** `b8025a2` (`main`)  
**Target Region:** Ivanovo–Kokhma–Shuya Corridor (`configs/ivanovo_shuya_v2.yaml`, `32.764 × 32.764 km`, `8192 × 8192 @ 4.0 m`) & Golden Sector (`configs/golden_sector.yaml`, `4.095 × 4.095 km`, `4096 × 4096 @ 1.0 m`)

---

## 1. Executive Summary & Current Pipeline Audit

The existing building pipeline (`src/ivanovo2beam/buildings/footprints.py`, `mesh.py`, `export.py`) preserves real OSM footprints, inner courtyard holes (`type=multipolygon`), `building:part` volumes, downhill foundation skirts (`min -3.0 m`), `750 m` spatial chunking (`nulldetail6`), and simplified `Colmesh-1` prism colliders. However, three structural bottlenecks prevent architectural realism and full corridor coverage:

1. **Untextured Prism ("Roblox-Box") Geometry:** `_build_extruded_body` emits a single continuous wall strip per ring (`tile_width_m = 3.2`, `tile_height_m = 3.0`) and a flat/gable/hip/skillion roof cap with no plinth (`цоколь`), eaves overhang, window recesses/casings (`наличники`), entrance doors/porches (`крыльцо`), apartment balconies/loggias, entrance canopies (`козырьки`), chimneys, rooftop elevator penthouses, or plot fences (`заборы`).
2. **Severe Coverage Loss from Naive `max_buildings=12000`:** `configs/ivanovo_shuya_v2.yaml` sorts all extracted footprints purely by descending `area_m2`. Against the real `42,114`-building corridor extract, the rank-12,000 cutoff lands at **`240.82 m²`**, dropping **`30,114` buildings (`71.5%`)**—including **`94.9%` of `house` footprints (`11,716 / 12,349`)**, **`70.3%` of `yes` (`16,212 / 23,062`)**, and **`99.0%` of the Golden Sector private-sector test zone (`196 / 198`)**. Critically, **`10,954` of the dropped buildings sit within `25 m` of a drivable road**, leaving suburban and village roadsides artificially empty.
3. **Under-Utilized OSM Context:** `footprints.py` ignores `roof:material`, `roof:colour`, `building:colour`, `shop`, `amenity`, `industrial`, `man_made`, `entrance=*` nodes, `barrier=fence` / `fence_type=*`, and surrounding `landuse=*` polygons—forcing `23,062` untagged `building=yes` buildings (`54.8%`) onto coarse area-only defaults.

This document records the complete census of the cached OSM extract, synthesizes authentic Central Russian (Ivanovo Oblast) architectural typologies, specifies a deterministic parametric **`BuildingGrammar` + `FenceGrammar`** aligned with `src/ivanovo2beam/buildings/materials.py`, and defines **4 exact `500 × 500 m` visual test zones** inside `ivanovo_shuya_v2`.

---

## 2. Empirical Census of Cached OSM Data

Inspected directly via `ivanovo2beam.osm.pbf.parse_osm_pbf` and `ivanovo2beam.buildings.footprints.extract_buildings(..., max_buildings=None)` on `.cache/osm/ivanovo_oblast-latest.osm.pbf`.

### 2.1 High-Level Extract Totals

| Metric | `golden_sector` (`4.095 × 4.095 km`) | `ivanovo_shuya_v2` (`32.764 × 32.764 km`) |
|---|---:|---:|
| WGS84 `clip_bounds` (incl. `120 m` road margin) | `[41.08738, 56.89260, 41.16265, 56.93739]` | `[40.89575, 56.77283, 41.44396, 57.07537]` |
| Raw OSM elements in PBF slice | `27,709` nodes, `4,459` ways, `134` rels | `452,867` nodes, `86,166` ways, `2,200` rels |
| Raw closed `building=*` ways (excl. rel members) | `3,233` | `44,132` |
| Raw `building:part` ways / `multipolygon` rels | `2` / `26` | `43` / `297` |
| Extracted footprints (`max_buildings=None`) | **`2,030`** (`14` rel parts, `2` parts) | **`42,114`** (`332` rel parts, `41` parts) |
| Skipped (`< min_area_m2` / outside `clip_bounds`) | `1` / `1,238` | `722` / `1,660` |
| Inside strict `terrain_bounds` (`+2 m` inset) | **`1,426`** (`604` border-clipped) | **`41,569`** (`545` border-clipped) |
| Total footprint ground area | `0.3757 km²` | `15.549 km²` |
| Tagged `name` / `wikidata` / `addr:housenumber` | `19` / `0` / `2,327` | `914` / `7` / `18,828` |

> [!NOTE]
> `skipped_invalid` in `FootprintStats` primarily reflects PBF tile/bbox margin ways whose centroids fall outside `clip_bounds`, rather than malformed polygons (`skipped_degenerate = 0`).

### 2.2 Class & Height-Source Breakdown (`ivanovo_shuya_v2` vs `golden_sector`)

| `klass` (`BUILDING_CLASSES`) | `ivanovo_shuya_v2` Count | Share | `golden_sector` Count | Share |
|---|---:|---:|---:|---:|
| `yes` (untyped) | `23,062` | `54.8%` | `588` | `29.0%` |
| `house` (`house`, `detached`, `terrace`, `duplex`) | `12,349` | `29.3%` | `1,314` | `64.7%` |
| `apartments` (`apartments`, `residential`, `dormitory`, `hotel`) | `4,244` | `10.1%` | `37` | `1.8%` |
| `garage` (`garage`, `garages`, `service`) | `1,127` | `2.7%` | `22` | `1.1%` |
| `commercial` (`retail`, `commercial`, `office`, `civic`, etc.) | `509` | `1.2%` | `54` | `2.7%` |
| `shed` (`shed`, `ruins`, `greenhouse`, `stable`, etc.) | `339` | `0.8%` | `3` | `0.1%` |
| `industrial` (`industrial`, `factory`, `warehouse`, `hangar`) | `220` | `0.5%` | `2` | `0.1%` |
| `school` (`school`, `kindergarten`, `university`, `college`) | `152` | `0.4%` | `6` | `0.3%` |
| `church` (`church`, `chapel`, `cathedral`) | `62` | `0.1%` | `3` | `0.1%` |
| `hospital` (`hospital`, `clinic`) | `50` | `0.1%` | `1` | `0.05%` |
| **Height Source** | **`levels`: `12,551` (`29.8%`)** / **`height`: `65` (`0.15%`)** / **`default`: `29,498` (`70.0%`)** | | **`levels`: `38` (`1.9%`)** / **`height`: `21` (`1.0%`)** / **`default`: `1,971` (`97.1%`)** | |

### 2.3 Raw OSM Tag Distributions (`ivanovo_shuya_v2` PBF Slice, `44,299` Building Tags)

- **`building=*` (54 distinct values, top 24):** `yes` (`23,627`), `house` (`8,428`), `detached` (`4,376`), `apartments` (`2,884`), `residential` (`1,666`), `garages` (`1,000`), `shed` (`846`), `retail` (`269`), `commercial` (`193`), `industrial` (`175`), `garage` (`167`), `school` (`70`), `construction` (`60`), `terrace` (`57`), `kindergarten` (`53`), `hospital` (`50`), `church` (`46`), `service` (`38`), `roof` (`36`), `factory` (`34`), `ruins` (`23`), `duplex` (`22`), `university` (`20`), `dormitory` (`16`), `office` (`16`), `warehouse` (`15`), `chapel` (`14`), `greenhouse` (`14`), `hotel` (`12`), `college` (`10`), `train_station` (`5`), `public` (`5`), `hangar` (`5`), `civic` (`5`), `cathedral` (`5`).
  - *Important gap:* `construction` (`60`) and `roof` (`36`) currently fall back to `yes` (`1.5F` gable house!). `roof` (`навес`/canopy) should be a flat/skillion open canopy or thin roofed shelter; `duplex` (`22`) is in `_TAG_TO_CLASS`? No—`duplex` is missing from `_TAG_TO_CLASS` and currently falls back to `yes` (`semidetached_house` is mapped, `duplex` is not!). `train_station` (`5`) falls back to `yes` instead of `commercial`/civic!
- **`building:levels` (`12,693` tagged = `28.7%` of raw):** `2` (`7,585`), `5` (`1,536`), `3` (`1,447`), `1` (`989`), `4` (`406`), `9` (`366`), `6` (`77`), `10` (`73`), `14` (`62`), `7` (`35`), `17` (`24`), `8` (`19`), `15` (`17`), `12` (`15`), `20` (`11`), `18` (`8`), `16` (`5`), `11` (`5`), `13` (`5`), `25` (`2`), semicolon multi-values (`3;2`, `2;3`, `2;9`), `1.5` (`1`).
  - *Note:* The huge spike at `building:levels=2` (`7,585`) is predominantly `1.5–2` story private houses/cottages and historic 2-story town houses mapped in Ivanovo/Kokhma/Shuya, plus 5F Khrushchevkas (`1,536`) and 9F Brezhnevkas (`366`).
- **`height` (`64` tagged = `0.14%`):** `2` (`20`), `6` (`8`), `14.7` (`6`), `4` (`5`), `13.5` (`5`), `3` (`3`), `48` (`3`), `5` (`2`), `2.5` (`2`), `12` (`2`), `3.7` (`2`), `120` (`1`), `42` (`1`), `32.58` (`1`), `32.35` (`1`).
- **`building:material` / `material` (`51` tagged = `0.12%`):** `plaster` (`20`), `brick` (`14`), `pebbledash` (`6`), `metal` (`4`), `silicate_brick` (`2`), `wood` (`2`), `Каркасно-монолитный` (`1`), `concrete` (`1`), `steel` (`1`).
  - *Note:* `silicate_brick` and `Каркасно-монолитный` and `metal` are not currently handled in `export.py`!
- **`roof:shape` (`100` tagged = `0.23%`):** `flat` (`35`), `round` (`32`), `hipped` (`21`), `gabled` (`6`), `skillion` (`2`), `gambrel` (`2`), `onion` (`1`), `hipped-and-gabled` (`1`).
- **`roof:material` (`23` tagged = `0.05%`):** `metal_sheet` (`11`), `tar_paper` (`8`), `eternit` (`4` — asbestos-cement slate/`шифер`!).
- **`building:colour` (`4`) / `roof:colour` (`2`):** `white` (`2`), `gray` (`1`), `#FFC3E1` (`1`); `dimgray` (`1`), `blue` (`1`).
- **`building:part` (`175` tagged ways+rels):** `yes` (`123`), `apartments` (`15`), `retail` (`14`), `commercial` (`12`), `stilobate` (`4`), `base` (`3`), `kindergarten` (`1`), `parking` (`1`), `construction` (`1`), `office` (`1`).
- **`shop` on buildings (`230`):** `convenience` (`68`), `mall` (`36`), `supermarket` (`19`), `car_repair` (`15`), `car` (`10`), `department_store` (`8`), `doityourself` (`7`), `kiosk` (`7`), `bakery` (`6`), `clothes` (`5`), `outpost` (`5`), `florist` (`4`), `alcohol` (`3`), `furniture` (`3`), etc.
- **`amenity` on buildings (`452`):** `place_of_worship` (`89`), `school` (`57`), `kindergarten` (`50`), `clinic` (`28`), `university` (`18`), `hospital` (`18`), `townhall` (`13`), `police` (`13`), `college` (`13`), `bank` (`13`), `fuel` (`12`), `car_wash` (`12`), `fire_station` (`9`), `courthouse` (`9`), `library` (`9`), `cafe` (`9`), `community_centre` (`8`), `restaurant` (`8`), `post_office` (`6`), etc.
- **`industrial` (`11`) & `man_made` (`13`):** `industrial=warehouse` (`11`); `man_made=tower` (`4`), `cooling_tower` (`2`), `storage_tank` (`2`), `chimney` (`2`), `water_tower` (`1`).
- **Nodes (`entrance=*` & `barrier=*`):**
  - `entrance`: `staircase` (`1,042`), `yes` (`136`), `main` (`73`), `gate` (`26`), `service` (`14`), `secondary` (`5`), `shop` (`1`), `garage` (`1`).
  - `barrier` nodes: `gate` (`538`), `lift_gate` (`80`), `block` (`60`), `yes` (`39`), `bollard` (`12`), `wicket_gate` (`9`), `swing_gate` (`4`).
- **Linear Barriers & Landuse Polygons:**
  - `barrier` ways: `fence` (`11,157`), `wall` (`104`), `gate` (`87`), `retaining_wall` (`44`), `kerb` (`11`), `guard_rail` (`10`).
  - `fence_type` on fence ways (`469` tagged): `chain_link` (`296`), `concrete` (`65`), `metal` (`43`), `wood` (`24`), `brick` (`10`), `corrugated_metal` (`10`), `bars` (`9`), `metal_bars` (`3`), `wall` (`2`).
  - Closed `landuse` polygons: `residential` (`2,823`), `allotments` (`618`), `grass` (`463`), `industrial` (`169`), `garages` (`163`), `farmland` (`86`), `commercial` (`12`), `retail` (`11`), `religious` (`11`), `farmyard` (`8`).

### 2.4 Area Buckets & Why `max_buildings=12000` Drops `30,114` Footprints

| Area Bucket (`m²`) | Extracted Count | Share | Typical Real-World Objects |
|---|---:|---:|---|
| `[0, 20)` | `139` | `0.3%` | Small kiosks, sheds, garages (`>= 8/10 m²`) |
| `[20, 35)` | `1,644` | `3.9%` | Small dachas, sheds, single garage boxes |
| `[35, 60)` | `2,687` | `6.4%` | Small village izbas, allotment houses, garages |
| `[60, 100)` | `7,728` | `18.3%` | Standard private wooden izbas (`6×10` to `8×12 m`) |
| `[100, 150)` | `11,097` | `26.4%` | Larger private houses (`изба` + `пристройка`/`двор`), cottages |
| `[150, 300)` | `8,510` | `20.2%` | 2-story cottages, small shops, `ГСК` rows, small 2F apartments |
| `[300, 600)` | `4,108` | `9.8%` | Small `хрущёвка` (2–3 `подъезда`), civic, warehouses, garages |
| `[600, 1500)` | `4,639` | `11.0%` | Standard 5F `хрущёвки` / 9F `брежневки`, schools, retail |
| `[1500, 5000)` | `1,352` | `3.2%` | Large apartment complexes, malls, schools, textile mill halls |
| `[5000, inf)` | `210` | `0.5%` | Textile mills, logistics centers (`Магнит` `43,676 m²`), mega-malls |

**Exact Impact of `max_buildings=12000` (`area >= 240.82 m²`):**

| Metric / Slice | Kept (`12,000`, `12.127 km²`) | Dropped (`30,114`, `3.422 km²`) | Drop Rate |
|---|---:|---:|---:|
| **`house`** (`12,349`) | `633` | `11,716` | **`94.9%`** |
| **`yes`** (`23,062`) | `6,850` | `16,212` | **`70.3%`** |
| **`apartments`** (`4,244`) | `2,963` | `1,281` | **`30.2%`** |
| **`garage`** (`1,127`) | `743` | `384` | **`34.1%`** |
| **`shed`** (`339`) | `32` | `307` | **`90.6%`** |
| **`commercial`** (`509`) | `348` | `161` | **`31.6%`** |
| **`industrial`** (`220`) | `197` | `23` | `10.5%` |
| **`church` / `school` / `hospital`** | `34` / `151` / `49` | `28` / `1` / `1` | `45.2%` / `0.7%` / `2.0%` |
| **By Region:** Ivanovo / Kokhma / Shuya / Rural | `8,065` / `1,056` / `1,605` / `1,274` | `16,927` / `4,706` / `2,922` / `5,559` | `67.7%` / `81.7%` / `64.5%` / `81.4%` |
| **Road Proximity `<= 25 m` / `<= 50 m` / `<= 100 m`** | `4,478` / `9,981` / `11,654` | **`10,954` / `22,905` / `29,421`** | **Roadsides stripped!** |

**Spatial Chunk Density (`ivanovo_shuya_v2` all `41,569` in-bounds footprints):**
- `750 m` chunks: `606` populated chunks (`min=1`, `median=20.0`, `p90=199.0`, `max=598`).
- `500 m` chunks: `1,030` populated chunks (`min=1`, `median=19.0`, `p90=112.1`, `max=292`).

> [!IMPORTANT]
> **Recommendation for `@perf-opt`:** Do **not** rank by `area_m2` alone. Replace or supplement `max_buildings=12000` with a **Road-Corridor + Landmark Priority Score** (keeping `100%` of buildings within `60–100 m` of drivable roads, `100%` of `>= 3F` / civic / industrial / church / commercial / named footprints, and culling only deep-interior `< 50 m²` outbuildings/allotment sheds if a budget cap is reached) paired with **3-tier Torque3D LODs** (`LOD0` detailed facade, `LOD1` atlas-strip box, `LOD2` cheap silhouette + `nulldetail`) and simplified `Colmesh-1` prism proxies. With shared atlas materials (`materials.py`), draw calls per `500 m` chunk stay bounded (`<= 20` materials) even at `30,000–41,569` footprints.

### 2.5 Disambiguating `building=yes` via `landuse=*` Context

Over half of the corridor's footprints (`23,062`, `54.8%`) are tagged `building=yes`. Cross-joining against OSM `landuse=*` polygons reveals clear structural separation:

| Enclosing `landuse=*` | `building=yes` Count | Area `p10` (`m²`) | Area `p50` (`m²`) | Area `p90` (`m²`) | `<= 40 m²` | `<= 250 m²` | Dominant Real Typology |
|---|---:|---:|---:|---:|---:|---:|---|
| `residential` | `12,820` | `43.8` | **`111.8`** | `372.9` | `1,090` | `10,831` (`84.5%`) | Private `изба`/house (`<= 250 m²`, `<= 2.5F`) or apartment block (`>= 3F` / `> 300 m²`) |
| `allotments` (`СНТ`) | `1,098` | `24.0` | **`38.9`** | `69.0` | `574` (`52.3%`) | `1,086` (`98.9%`) | Small timber dachas & garden sheds |
| `industrial` | `2,794` | `80.0` | **`453.6`** | `2,234.3` | `56` | `928` | Industrial halls, warehouses, brick workshops |
| `garages` (`ГСК`) | `66` | `95.3` | **`417.0`** | `1,039.2` | `2` | `21` | Row garage blocks (`ГСК`) |
| `commercial` / `retail` | `104` | `~110` | **`~450`** | `~2,400` | `3` | `35` | Shops, strip malls, auto centers |
| `none` (untagged landuse) | `6,180` | `69.0` | **`198.5`** | `1,154.7` | `204` | `3,499` | Mixed rural villages, civic, historic urban blocks |

---

## 3. Central Russian Architectural Typologies (Ivanovo / Kokhma / Shuya)

Ivanovo Oblast's built environment blends four distinct architectural strata visible along the 33 km Р152 corridor:

1. **Private Sector (`частный сектор` — `избы` & `коттеджи`):**
   - **Traditional `изба` (`1–1.5F`, `35–160 m²`):** Rectangular timber log (`сруб`) or horizontal painted clapboard (`вагонка`/`тёс`) body resting on a `0.45–0.70 m` rubble-stone or red-brick plinth (`цоколь`). Wall colors are muted weathered wood, sage green (`bld_wood_sage`), warm ochre (`bld_wood_ochre`), or faded slate-blue (`bld_wood_blue`)—never neon.
   - **Carved Window Casings (`резные наличники`):** Defining regional signature of Ivanovo/Shuya/Palekh wooden houses. Multi-pane (`2×2` or `2×3`) wooden windows framed by decorative white, cyan-blue, or natural-wood carved crown pediments (`очелье`/`кокошник`), vertical side boards, and lower apron (`фартук`). Street-facing gable ends typically feature `2–3` windows (`~1.0 × 1.4 m`) plus an attic gable window (`слуховое окно`), while side walls space windows at `2.4–3.2 m`.
   - **Porch (`крыльцо`) & Roof:** Covered side or street entry vestibule (`1.8 × 2.2 m`) with `2–3` timber/concrete steps and a small pitched canopy. Main roof is steep gable (`30–38°`, pitch `0.35–0.45`) or hip with `0.35–0.45 m` eaves overhang (`карниз`), clad in corrugated grey asbestos-cement slate (`шифер`, `bld_roof_slate`) or painted corrugated steel (`профнастил` galvanized/green/burgundy, `bld_roof_metal*`), topped by `1–2` brick chimneys (`0.55 × 0.55 m`, `+1.1 m` above ridge).
   - **Plot Enclosures (`заборы`, `ворота`, `сараи`):** Street frontage carries a `1.4–1.6 m` painted wooden picket fence (`штакетник`) or `1.8–2.0 m` corrugated steel fence (`профнастил`) with a `3.5–4.0 m` double vehicle gate + pedestrian wicket (`калитка`). Outbuildings (`сарай`, `баня`, `гараж`) sit behind or beside the main house in weathered timber (`bld_wood_shed`) with skillion/gable slate roofs.
   - **Modern Brick/Plaster Cottages (`150–350 m²`, `2–3F`):** Silicate/red-brown brick (`bld_brick_residential`) or warm ochre/beige plaster, hipped or gabled metal roofs, wider 2–3 pane PVC windows without carved `наличники`, `2.0 m` `профнастил` or brick-pillared fences.

2. **Soviet Mass Housing (`хрущёвки` & `брежневки`):**
   - **5-Story `Хрущёвка` (`1-447` Brick / `1-464` Panel, `4–5F`, `~14–15 m`):** Elongated rectangular footprints (`width 11–14 m`, `length 35–85 m`, aspect `>= 2.2`), divided into `2–5` stairwell sections (`подъезды`) spaced `15–22 m` apart along the courtyard facade.
     - *Brick `1-447` (`bld_brick_khrushchevka`):* Unpainted buff/grey-ochre silicate or pale red brick, `0.6–0.9 m` stone/concrete plinth, recessed vertical stairwell window columns (`win_stairwell`, staggered half-floor landings), cantilevered concrete entrance canopies (`козырьки подъездов`) over `door_apt_entrance` + `2–3` concrete steps, shallow projecting balconies on floors `2..5` (never ground floor `1F`), flat tar-paper roof (`bld_roof_tar`) with low parapet (`0.35 m`) or shallow pitched metal/slate retrofit roof.
     - *Panel `1-464` (`bld_concrete_panel`):* Visible `3.2 × 2.8 m` precast panel seams, uniform rhythmic `3-pane` windows, `1F` skips balconies.
   - **9-Story+ `Брежневка` & Late-Soviet/Modern Towers (`111-90`, `1-515`, `9–20F`, `27–58 m`):** Concrete panel (`bld_concrete_panel`) or brick-infill high-rise (`>= 6F`), taller `1.0–1.2 m` concrete plinth (`bld_plinth_stone`), paired recessed/protruding loggias (`balcony_panel_concrete`) on floors `2..N` with varied glazed/open appearance, rooftop elevator/ventilation penthouses (`2.6 × 3.5 × 2.5 m` per `подъезд`) + `0.6 m` parapet wall.

3. **Commercial Ground Floors & Historic Civic Fabric:**
   - **Mixed-Use Ground-Floor Retail (`первые этажи`):** `apartments` or multi-story urban `yes` blocks carrying `shop=*` or `amenity=*` (bank, pharmacy, cafe) convert floor `1` (`height = 3.6–4.2 m`) into glazed storefront bays (`win_shop_storefront`) with a horizontal fascia/signboard band above `z = 3.4 m`, while floors `2..N` retain residential windows/balconies.
   - **Standalone Retail / Kiosks (`commercial`, `retail`, `shop=kiosk`):** `1–2F` flat-roof boxes (`3.6–4.0 m/floor`) with full-height storefront glazing along the street-facing edge, service door on the rear/side, and HVAC/parapet rooftop trim.
   - **Shuya & Ivanovo Historic Merchant / Constructivist Civic (`1–3F` brick/plaster):** Stucco/plaster (`bld_plaster_civic`) or red brick (`bld_brick_residential`), taller `3.6–4.2 m` ceilings, `win_apt_wood_3pane` tall windows, stone plinth, molded concrete/plaster cornice (`trim_concrete_cornice`), and hipped/gabled metal roofs (e.g., Shuya `Гостиный двор`, Ivanovo Constructivist public buildings).
   - **Schools, Kindergartens & Clinics (`school`, `hospital`):** `2–4F` (`3.5–3.6 m/floor`), often H/U/E-shaped footprints or multipolygons with courtyards, plaster or pale brick facades, wide window bays, prominent entrance portico/canopy.
   - **Churches & Chapels (`church`, `amenity=place_of_worship`):** Whitewashed/cream plaster (`bld_plaster_civic`) or historic brick, tall arched windows (`win_industrial_arch` or arched strip), pitched metal/green/blue roofs (`roof:shape=hipped`/`gabled`/`onion`), plus external landmark override priority (`assets_external/`).

4. **Industrial Heritage, Warehouses & Garage Cooperatives (`ГСК`):**
   - **Red-Brick Ivanovo Textile Mills (`industrial`, `factory`, `mill`):** Signature architecture of Ivanovo ("Russian Manchester") and Shuya (`Шуйская прядильная фабрика`, `БИМ`, `НИМ`, `Красная Талка`). Multi-bay `1–4F` structures with `5.5–7.5 m` storey heights, weathered red brick (`bld_brick_industrial`), tall arched/segmented factory windows (`win_industrial_arch`) arranged in regular `3.5–4.5 m` structural bays, brick parapet walls (`0.6–0.9 m`), sawtooth/clerestory roof monitors (`фонари верхнего света`), and `2.5 m` precast concrete **`ПО-2` diamond-panel perimeter fences** (`fence_concrete_po2`).
   - **Warehouses & Hangars (`industrial=warehouse`, `hangar`):** `1F` (`6.0–8.5 m`) corrugated metal (`bld_roof_metal` / `bld_concrete_panel`), skillion/low-gable/round roof, loading dock bays/doors (`door_garage_metal`), `chain_link` or `ПО-2` concrete perimeters.
   - **Garage Cooperatives (`ГСК`, `building=garage/garages`, `landuse=garages`):** Long narrow `1F` (`2.5–2.8 m`) rows (`depth 5.5–7.0 m`, `length 15–120 m`) or individual `4×6 m` boxes, weathered brick (`bld_brick_khrushchevka`) or concrete panel walls, repeated `2.6 m` steel double garage doors (`door_garage_metal`) every `3.2–3.8 m` along the drive-aisle long facade, flat or slight skillion tar/metal roof (`0.25 m` pitch).

---

## 4. Parametric `BuildingGrammar` & Regional Heuristic Rules

This specification is structured for direct implementation in `src/ivanovo2beam/buildings/grammar.py` and `src/ivanovo2beam/buildings/fences.py`, consuming the exact material & atlas keys exported by `src/ivanovo2beam/buildings/materials.py`.

### 4.1 Explicit OSM Tags vs. Regional Heuristics (Resolution Priority)

Every footprint is deterministic-seeded by `seed = abs(int(footprint.osm_id))` (plus `landuse` / `road` context passed into `grammar.py`). **Explicit OSM tags always override inferred defaults:**

| Attribute | Tier 1: Explicit OSM Tag (Authoritative) | Tier 2: Contextual Tag Clue | Tier 3: Regional Heuristic (`seed`, `area_m2`, `landuse`, OBB) |
|---|---|---|---|
| **Archetype** | `building` (`apartments`, `industrial`, `factory`, `warehouse`, `garage`, `garages`, `school`, `hospital`, `church`, `house`, `detached`, `shed`, `kiosk`, `retail`, `commercial`, `train_station`) | `shop=*`, `amenity=*`, `industrial=*`, `man_made=*`, `building:part=*` | For `building=yes` / `residential`: check enclosing `landuse=*` + `area_m2` + `levels` (see §4.2) |
| **Height / Levels** | `height` (`parse_height_m`), then `building:levels` × archetype `level_height_m` | `building:min_level` / `min_height` for parts | Archetype defaults: `izba=1–1.5F`, `cottage=2F`, `khrushchevka=5F`, `brezhnevka=9F`, `industrial=1–2F@6m`, `garage=1F@2.6m`, `commercial=1–2F@3.8m` |
| **Wall Material** | `building:material` (`brick`, `silicate_brick`, `wood`/`log`, `concrete`/`panel`, `plaster`/`pebbledash`, `metal`/`steel`) + `building:colour` tint | `industrial=warehouse` -> metal/concrete; `shop=*` 1F -> storefront | Deterministic palette per archetype (`seed % len(palette)`), e.g., `izba` cycles `bld_wood_wall/sage/ochre/blue`; `khrushchevka` splits brick (60%) / panel (40%) |
| **Roof Shape & Material** | `roof:shape` (`flat`, `gable`, `hip`, `skillion`, `round`, `gambrel`, `onion`->`hip`) + `roof:material` (`metal_sheet`, `tar_paper`, `eternit`) + `roof:colour` | `roof:height` when tagged | `izba`/`shed` -> `gable`/`hip` (`bld_roof_slate` 50%, `bld_roof_metal*` 50%); `apartments <=5F` -> 70% `flat` tar / 30% low `gable` metal; `>=6F` -> `flat` tar; `industrial` -> `flat`/`gable`/`clerestory` |
| **Front / Street Facade** | Edge closest to an `entrance=main/staircase/shop` node | Edge facing `highway=*` centerline (`dist <= 35 m`) | Longest OBB edge if rectangular (`aspect >= 1.4`), else longest exterior edge |

### 4.2 `building=yes` Disambiguation Matrix

When `building` is `yes`, `residential`, or unmapped (`duplex` -> `house`, `roof` -> open canopy/shed, `train_station` -> `commercial`):

1. If `amenity in {place_of_worship}` -> `church_historic`
2. If `amenity in {school, kindergarten, university, college}` -> `civic_school`
3. If `amenity in {hospital, clinic, doctors}` -> `civic_hospital`
4. If `shop` is present or `amenity in {bank, cafe, restaurant, pharmacy, post_office, townhall, police, cinema, theatre}` -> `commercial_retail` (or `commercial_ground` if `levels >= 3`)
5. If `landuse == "industrial"` or `industrial` is present:
   - `area_m2 >= 400` and `levels <= 2`: `industrial_mill` (50% brick mill, 50% metal warehouse) if `aspect <= 4.0`, else `industrial_warehouse`
   - `area_m2 < 120`: `garage_gsk` or `shed_outbuilding`
6. If `landuse == "garages"` or (`area_m2 <= 80` and `aspect >= 2.2` and `levels <= 1.5`): `garage_gsk`
7. If `landuse == "allotments"`: `izba_wood` (`area >= 35 m²`) or `shed_outbuilding` (`area < 35 m²`), `levels = 1.0`
8. If `levels >= 6`: `brezhnevka_9f`
9. If `levels >= 3` and `area_m2 >= 260`: `khrushchevka_5f` (if `aspect >= 1.8`) else `civic_plaster`
10. If `area_m2 < 42` and `levels <= 1.5`: `shed_outbuilding`
11. If `area_m2 <= 185` and `levels <= 2.5`: `izba_wood` (80% timber/painted wood, 20% brick)
12. If `185 < area_m2 <= 360` and `levels <= 3.0`: `cottage_brick` (65% brick/plaster, 35% large timber)
13. Otherwise (`area_m2 > 360`, `levels <= 2.5`): `commercial_retail` (if urban / near primary/secondary road) or `industrial_warehouse`.

### 4.3 `BuildingGrammar` Parametric Schema (`grammar.py`)

```python
@dataclass(frozen=True, slots=True)
class BuildingGrammarSpec:
    archetype: str                  # e.g. "izba_wood", "cottage_brick", "khrushchevka_5f",
                                    # "brezhnevka_9f", "commercial_ground", "commercial_retail",
                                    # "industrial_mill", "industrial_warehouse", "garage_gsk",
                                    # "civic_plaster", "church_historic", "shed_outbuilding"
    levels: float
    level_height_m: float           # 2.8-3.0 residential, 3.6-4.2 commercial/civic, 6.0 industrial, 2.6 garage
    ground_floor_height_m: float    # >= 3.6 m when commercial_ground=True, else level_height_m
    plinth_height_m: float          # 0.0 (shed/garage), 0.45-0.70 (izba/cottage), 0.8-1.2 (apartments/civic)
    wall_material: str              # key from materials.BUILDING_MATERIALS (e.g. "bld_wood_sage")
    plinth_material: str            # "bld_plinth_stone" or wall_material
    roof_shape: str                 # "flat" | "gable" | "hip" | "skillion"
    roof_material: str              # "bld_roof_slate" | "bld_roof_metal*" | "bld_roof_tar"
    roof_pitch: float               # 0.0 (flat), 0.12 (skillion), 0.30-0.42 (izba gable/hip)
    eaves_overhang_m: float         # 0.0 (parapet/flat), 0.35-0.45 (izba/cottage), 0.25 (mill/civic)
    parapet_height_m: float         # 0.0 (pitched), 0.35-0.65 (flat apartments/industrial/commercial)
    has_nalichniki: bool            # True for timber izba_wood
    window_atlas_key: str           # e.g. "win_izba_nalichnik_white", "win_apt_white_2pane", "win_industrial_arch"
    ground_window_key: str | None   # "win_shop_storefront" for commercial_ground, else window_atlas_key
    stairwell_key: str | None       # "win_stairwell" for >=3F apartments
    door_atlas_key: str             # "door_house_wood" | "door_apt_entrance" | "door_garage_metal"
    lod1_strip_key: str             # key in bld_atlas_strips (e.g. "strip_khrushchevka_brick")
    bay_width_m: float              # 2.6-3.2 (residential), 3.6-4.5 (industrial/commercial), 3.4 (garage)
    window_width_m: float           # 1.0 (izba), 1.4-1.7 (apartments/civic), 2.0-2.4 (industrial)
    window_height_m: float          # 1.35 (izba), 1.5 (apartments), 3.2-4.0 (industrial/storefront)
    balcony_mode: str               # "none" | "projecting" (khrushchevka) | "loggia" (brezhnevka)
    balcony_prob: float             # 0.0-0.85 per upper bay on front/rear long facades (skip 1F!)
    has_porch_krylco: bool          # True on izba_wood / cottage_brick front or side entrance
    has_canopy_kozyrek: bool        # True on >=3F apartments & civic/commercial entrances
    has_chimney: bool               # True on izba_wood / cottage_brick / brick_mill
    has_rooftop_penthouse: bool     # True on brezhnevka_9f (>=6F flat-roof apartments)
    has_clerestory: bool            # True on large industrial_mill (area >= 1200 m2, aspect >= 1.6)
```

### 4.4 Contract with `src/ivanovo2beam/buildings/materials.py` (Confirmed `#115`–`#116`)

`grammar.py`, `fences.py`, `mesh.py`, and `export.py` bind directly to the 20 materials in `materials.BUILDING_MATERIALS`:
- **17 free-tiling materials** (UVs in world metres divided by `tile_width_m × tile_height_m`):
  - Walls: `bld_brick_industrial` (`2.4×2.0 m`), `bld_brick_khrushchevka` (`2.4×2.0 m`), `bld_brick_residential` (`2.4×2.0 m`), `bld_concrete_panel` (`3.2×2.8 m`), `bld_plaster_civic` (`4.0×3.0 m`), `bld_wood_wall` (`3.2×2.4 m`), `bld_wood_sage` (`3.2×2.4 m`), `bld_wood_ochre` (`3.2×2.4 m`), `bld_wood_blue` (`3.2×2.4 m`), `bld_wood_shed` (`3.2×2.4 m`).
  - Plinth & Yard: `bld_plinth_stone` (`3.0×1.2 m`), `bld_courtyard_pad` (`4.0×4.0 m`).
  - Roofs: `bld_roof_tar` (`4.0×4.0 m`), `bld_roof_slate` (`2.2×2.2 m`), `bld_roof_metal` (`2.0×2.0 m`), `bld_roof_metal_green` (`2.0×2.0 m`), `bld_roof_metal_red` (`2.0×2.0 m`).
- **3 master atlases** (OpenGL bottom-origin `V`, mapped via `materials.map_atlas_uv(key, u, v)`):
  - `bld_atlas_facade` (`2048×2048`): discrete `512×512` tiles (`win_apt_white_2pane`, `win_apt_wood_3pane`, `win_stairwell`, `win_industrial_arch`, `win_izba_nalichnik_white`, `win_izba_nalichnik_blue`, `win_izba_nalichnik_wood`, `win_shop_storefront`, `door_apt_entrance`, `door_house_wood`, `door_garage_metal`, `balcony_panel_concrete`) + Row 3 seamless-U trim bands (`trim_nalichnik_eaves`, `trim_concrete_cornice`, `trim_metal_canopy`, `trim_porch_steps`).
  - `bld_atlas_strips` (`2048×2048`): 8 seamless-U 1-storey (`12.0 × 3.0 m` = 4 bays) strips for **LOD1** (`strip_khrushchevka_brick`, `strip_brezhnevka_panel`, `strip_industrial_brick`, `strip_civic_plaster`, `strip_commercial_shop`, `strip_izba_wood_white`, `strip_izba_painted_sage`, `strip_izba_brick_cottage`).
  - `bld_atlas_fence` (`1024×2048` cutout `alphaTest=True, alphaRef=128, doubleSided=True`): 8 seamless-U bands (`fence_wood_picket`, `fence_wood_picket_painted`, `fence_wood_solid`, `fence_profnastil_green`, `fence_profnastil_red`, `fence_profnastil_galv`, `fence_concrete_po2`, `fence_gate_wood_metal`).

### 4.5 Geometry, Footprint Fidelity & Private-Sector Yard/Fence Rules (`fences.py`)

1. **Footprint & Terrain Discipline (Invariants):**
   - **Never snap irregular/L/U/courtyard OSM footprints to rectangles.** Preserve exact CCW exterior `ring` and CW `holes`.
   - Maintain `anchor_z = max(ground_z, max_corner - 0.25)` and `skirt_depth = max(3.0, (anchor_z - min_corner) + 2.0)` so hillsides never expose floating foundations.
   - **Facade Details on Irregular Rings:** Iterate each exterior wall edge `e_i` of length `L >= 2.2 m` (skipping narrow chamfer edges `< 2.2 m` for windows/balconies). Place `n_bays = floor((L - 0.8) / bay_width_m)` centered along `e_i`, offsetting detail quads (`windows`, `nalichniki`, `doors`) outward by `+0.02–0.04 m` (or `-0.08 m` recessed window pane + `+0.04 m` casing) along the edge outward normal to guarantee zero Z-fighting.
   - **Road & Urban Keepout:** Before placing porches (`крыльцо`), steps, courtyard pads (`bld_courtyard_pad`), or fences, test against `road_corridors` (carriageway half-width + `1.8 m` sidewalk/shoulder buffer, compatible with future `urban/` `1.5–4.0 m` sidewalks) and clip/omit encroaching segments.
2. **Private-Sector Yard & Fence System (`fences.py`):**
   - **Explicit OSM Fences (`barrier=fence` / `wall`, `11,157` ways):** Render directly along the OSM polyline (sampled to terrain `z`, `-0.35 m` bottom skirt) using `fence_type`: `concrete` -> `fence_concrete_po2` (`2.5 m`); `corrugated_metal`/`metal` -> `fence_profnastil_*` (`1.9 m`); `wood` -> `fence_wood_picket*`/`fence_wood_solid` (`1.5–1.8 m`); `chain_link` -> `fence_wood_picket` or metal mesh (`1.6 m`). Break `4.0 m` gate openings at `barrier=gate` / `wicket_gate` nodes using `fence_gate_wood_metal`.
   - **Procedural Plot Perimeters (P4) around `izba_wood` / `cottage_brick` / `industrial_mill`:**
     - Where no explicit OSM `barrier=fence` exists within `6 m`, synthesize a plot perimeter around `izba_wood` / `cottage_brick` (buffered OBB or Voronoi-clipped setback: `2.5–3.5 m` front setback capped inside road corridor keepout, `2.0–4.0 m` side/rear setback, clipped against neighbor building footprints + `1.0 m` clearance).
     - Front street-facing segment uses `fence_wood_picket` / `fence_wood_picket_painted` (`1.5 m`, `70%` on older izbas) or `fence_profnastil_green/red` (`1.9 m`, `30%` / `70%` on cottages) with a `3.8 m` `fence_gate_wood_metal` driveway gate facing the nearest road; side/rear segments use `fence_wood_solid` or matching `profnastil`.
     - `industrial_mill` / `landuse=industrial` perimeters (when not tagged `chain_link`) receive `fence_concrete_po2` (`2.5 m`).
     - Optionally emit a subtle `bld_courtyard_pad` polygon inside the fenced private yard (`z = ground_z + 0.03 m` or terrain-draped vertices, kept strictly inside plot boundary and outside roads).
3. **3-Tier Torque3D LOD & Collision Budget (`export.py`):**
   - **LOD0 (`detail_a120`):** Full procedural geometry (plinth, recessed/framed windows + `наличники`, doors, porches, balconies/loggias, `козырьки`, eaves overhang, chimneys, rooftop penthouses, fences/gates).
   - **LOD1 (`detail_a35`):** Simplified extruded massing + pitched roof using `bld_atlas_strips` (`1` strip band per storey along each wall edge, `4` tris per wall edge per floor) + simplified roofs; small porches/chimneys/picket fences culled.
   - **LOD2 (`detail_a8`) + `nulldetail6`:** Plain prism + roof cap with base `wall_material` / `roof_material` only; culled completely below `6 px` screen size.
   - **Collision (`Colmesh-1`):** Keep lightweight flat-top prism (`add_prism_collider`, `<= 16` tris per building) for buildings, simple vertical quad strips (`collisionType="Collision Mesh"`) for `PO-2` / `profnastil` / solid fences along roadsides (and `no` collision on thin decorative porch/canopy/eave trim and distant interior fences). Never use `Visible Mesh Final` on high-detail building chunks!

---

## 5. Four Representative Visual Test Zones Inside `ivanovo_shuya_v2`

All 4 zones are `500 × 500 m` boxes aligned to `500 m` spatial chunks in `ivanovo_shuya_v2`'s Transverse Mercator frame (`origin = [40.97393, 56.99987]`), verified directly against the PBF census.

| # | Zone Name | World Bounds `[x0, y0, x1, y1]` (m) | World Center `(cx, cy)` | WGS84 Center `(lon, lat)` | WGS84 BBox `[west, south, east, north]` | Census Summary (`all` / `kept@12k`) |
|---|---|---|---|---|---|---|
| **1** | **Golden Sector Private Sector** *(Kokhma SE — also inside `ivanovo_golden_sector`)* | `[8500, -8500, 9000, -8000]` | `(8750, -8250)` | `(41.11789, 56.92584)` | `[41.11378, 56.92360, 41.12200, 56.92808]` | **`198`** blds (`139` `house`, `59` `yes`; `100%` `1–1.5F`). **`196/198` dropped at `12k`!** Streets: `1-я/2-я Авиационная`, `Гвардейская`, `Дачная`, `Красноармейская`, `Стрелковая`. |
| **2** | **Ivanovo Multi-Story Urban** *(Sovetskaya / Krasnogvardeyskaya)* | `[1000, -1000, 1500, -500]` | `(1250, -750)` | `(40.99452, 56.99318)` | `[40.99041, 56.99090, 40.99863, 56.99540]` | **`155`** blds (`95` `apartments` [`82×5F`, `5×9F`, `3×14F`, `1×20F`], `45` `yes`, `7` `garage`, `4` `commercial`, `4` `house`; `39/155` kept at `12k`). Landmarks: `ЖК «Григ-2/3/4»`, `ЖК «Суворовский»`, `БЦ «Григ»`, `shop=car`, `shop=kiosk`. |
| **3** | **Shuya Historic & Low-Rise** *(Lenin Sq / Gostiny Dvor)* | `[24500, -16500, 25000, -16000]` | `(24750, -16250)` | `(41.38013, 56.85368)` | `[41.37602, 56.85144, 41.38425, 56.85592]` | **`156`** blds (`145` `yes`, `10` `commercial`, `1` `garage`; `1–3F`: `35×1F`, `51×1.5F`, `63×2F`, `7×3F`; `75/156` kept at `12k`). Landmarks: `Гостиный двор`, `Главмаг`, `Комплекс XIX в.`, `Кинотеатр «Родина»`, `Филиал ИвГУ`. |
| **4** | **Industrial Mill & Garage Zone** *(Ivanovo Gromoboya / Slesarny)* | `[-1000, 1000, -500, 1500]` | `(-750, 1250)` | `(40.96155, 57.01108)` | `[40.95744, 57.00883, 40.96565, 57.01333]` | **`44`** blds (`11` `industrial`, `9` `garage`, `23` `yes`, `1` `commercial`; `1–2F`; `35/44` kept at `12k`). Streets: `ул. Громобоя`, `Слесарный пер.`, `Еврострой`, `shop=car_parts`. |

### Optional Secondary Checkpoints (for Extended Coverage / Specific Subtypes)
- **Zone 2b (Ivanovo Lezhnevskaya High-Rise & Mall):** `[0, -3000, 500, -2500]`, center `(250, -2750)` / `(40.97812, 56.97518)` — `113` blds (`16×9F`, `6×5F`, `3×14F`, `2×20F`, `ТЦ «Шоколад»`, `33` `house`, `6` `garage`).
- **Zone 3b (Shuya East Wooden Private Sector):** `[25000, -16500, 25500, -16000]`, center `(25250, -16250)` / `(41.38833, 56.85366)` — `204` blds (`197` `yes`, `1–2F`; `153/204` dropped at `12k`) immediately east of Zone 3.
- **Zone 4b (Kokhma Warehouse & Mixed Industrial along Р152):** `[6000, -7500, 6500, -7000]`, center `(6250, -7250)` / `(41.07682, 56.93482)` — `61` blds (`12` `industrial` incl. `7` explicit `industrial=warehouse`, `14` `commercial`, `16` `apartments`).

### Recommended QA Camera Poses per Zone (`@qa-bench-2`)
For each zone center `(cx, cy)` with terrain height `z0`:
1. **Driver-Eye Street View:** `(cx - 80, cy, z0 + 1.5)` looking along the primary street axis (`+X` / `+Y`) to verify road clearance, fences/gates, `наличники`, `козырьки`, and zero floating skirts.
2. **Sidewalk / Facade Close-Up:** `(cx + 15, cy - 22, z0 + 1.8)` angled `35°` toward the nearest multi-story or izba facade to audit `LOD0` window/plinth/balcony UVs and PBR normal/roughness response.
3. **Aerial Oblique (`~80 m` AGL):** `(cx - 120, cy - 120, z0 + 85)` pitched `-32°` toward `(cx, cy)` to audit coverage completeness (especially Zone 1 recovery from `2 -> 198` buildings), roof variety, courtyard holes, and `LOD1/LOD2` transitions.
4. **720° Spin Benchmark:** Stationary at `(cx, cy, z0 + 12)` in `15°` steps (`0` hitches `> 33 ms`).
