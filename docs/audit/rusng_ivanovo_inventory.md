# RusNG (Ivanovo) — Factual Baseline Provenance & 13-Subsystem Inventory

**Audit Date:** 2026-12-13 (UTC+3 / Moscow)  
**Target Brief:** `RusNG-agent-brief.md` (§2, §3, §10, §12)  
**Auditor / Closeout:** `qa-audit-verifier` (pre-rebuild baseline) + Coordinator post-fix live verification (`9d9a681`)

---

## 1. Exact Build & Code Provenance (§2)

A critical finding of this audit is that **three distinct artefacts** exist side-by-side and must NOT be conflated:

1. **Brief's Published Snapshot (`93e09f92` on GitHub `main`):**
   - `93e09f92d46fb64c069e2e583b5de30a159857dd` (cited in `RusNG-agent-brief.md` §2) is **not present** in local git history (`git show 93e09f92` -> unknown revision).
   - Local `origin/main` is `b13322c37114eabb2eaf23a461e73149bfb128ca` (`2026-12-02 16:30:44 +0300`, `chore(rebrand): rebrand publicly to RusNG — Russian World Generator preserving ivanovo2beam compatibility`), which includes `458e4e7` / `93f4635` (Russian Architecture V1) and `a9f0b34` (bridge marking `improvedSpline=False`), **before** Road System V1, `urban/dressing.py`, and post-v5 commits.
2. **Local `HEAD` (`b1c6317b5afc7a7ce71adf36f6bb335beb6ca1a9` on `main`):**
   - **38 commits ahead of `origin/main`**, including Road System V1 (`ae91f87`..`da6906a`), `urban/dressing.py` (`563a7ed`, `ac92f0b`, `cff6acb`, `9df2d56`, `225f66f`), signal deduplication (`002c0b9`), and **three brand-new post-v5 commits** dated `2026-12-13 00:42–00:43 +0300` (committed `01:52 +0300`):
     - `62941e4` `feat(vegetation): upgrade ecological greenery, riparian belts, urban avenues/yards, and GroundCover density`
     - `7da9984` `feat(urban-arch): urban hardscape aprons, Russian rooftops/plinths, and east_coast_usa atmosphere`
     - `b1c6317` `feat(street-life): galvanized sign backs, overhead pole wires, pedestrian guardrails & street furniture`
   - Local uncommitted dirty files at audit time: `docs/benchmarks/ivanovo_shuya_v2_road_system_offline.json`, `docs/benchmarks/p9_ir_preview/*`, plus untracked benchmark/screenshot outputs (`ivanovo_shuya_v2_road_system_live_v2..v5.json`, `docs/benchmarks/screenshots/`).
   - **Important:** `HEAD` (`b1c6317`) has **NOT yet been built, installed, or live-verified in BeamNG**.
3. **Installed Levels in `F:\Games\BeamNG.drive\current\` (Active Runtime State):**
   - **`F:\Games\BeamNG.drive\current\levels\ivanovo_shuya_v2\`** (unpacked directory — **this is what the v5 live run tested**):
     - `attribution.json`: `generated_at = 2026-12-12T21:10:22.231636+00:00` (`2026-12-13 00:10:22 +0300`) — built **between** `396a021` (`00:40?` / `23:40:28 +0300` on Dec 12) and `faff8d2` (`00:21:49 +0300` on Dec 13), **prior to** `62941e4`, `7da9984`, and `b1c6317`.
     - `info.json`: `"RusNG: Ivanovo - Kokhma - Shuya Corridor 1:1 (Р152)"`, `size = [32764, 32764]`, `supportsTraffic = true`, `supportsTimeOfDay = true`.
     - Contains `settings/trafficSignals.json` (`2,174,840 B`, `12/13/2026 12:03 AM`) and `signals/traffic_interface.json` (`142,880,294 B`, `12/13/2026 12:03 AM`), `urban_interface.json`, `theTerrain.ter` (`192.0 MiB`, `8192x8192 @ 4.0 m`).
     - Live v5 benchmark (`docs/benchmarks/ivanovo_shuya_v2_road_system_live_v5.json`, `2026-12-12T21:19:28Z`): `80,238` `DecalRoad`s (`25,120` surfaces, `40,299` markings, `14,819` edges), `4,344` `TSStatic`s (`2,807` `road_props`, `740` `urban_dressing`, `562` `buildings`, `164` `bridges`, `71` `railways`), `240,000` forest items (`32` types), `8` `GroundCover` layers, `1,859` `WaterBlock`s, `157` `River`s, `160.55 s` `world_ready_s`, `1` `SceneStaticDecalRoadManager` `inf` error on `m_line_white`.
     - **No `build/levels/ivanovo_shuya_v2/` directory exists** currently on disk (cleaned or built directly/replaced), while **`build/ivanovo_shuya_v2.zip` (`285.83 MiB`, `12/1/2026 9:44:54 PM`) is a stale Dec 1 archive** — it does **not** match the Dec 13 unpacked `ivanovo_shuya_v2` level!
   - **`F:\Games\BeamNG.drive\current\levels\ivanovo_golden_sector\`** (unpacked directory):
     - `attribution.json`: `generated_at = 2026-12-01T18:31:50.029525+00:00` (`21:31:50 +0300`), matching `build/ivanovo_golden_sector.zip` (`46.38 MiB`, `12/1/2026 9:31:54 PM`) and `build/levels/ivanovo_golden_sector/` (`12/12/2026 9:17:58 PM` dir mtime). Built from the Dec 1 Arch V1 codebase (`4096x4096 @ 1.0 m`).
   - **`F:\Games\BeamNG.drive\current\mods\`**:
     - Contains **no** `ivanovo_*.zip` archives; contains unrelated third-party mods and `mods/unpacked/ccd2beam*` folders from Oct–Nov 2026. Therefore BeamNG loads `ivanovo_shuya_v2` exclusively from `current/levels/ivanovo_shuya_v2/` (unpacked).

### Configuration & Source Data Provenance

| Config / Cache | Key Parameters | Observations |
|---|---|---|
| `configs/ivanovo_shuya_v2.yaml` | `8192×8192 @ 4.0 m` (`32.764 km`), origin `[40.97393, 56.99987]`, `corridor_half_width_m: 14.0`, `time_of_day: 0.24`, `max_buildings: 32000` (`chunk_size_m: 750.0`), `max_trees: 240000` | Production corridor config; `240k` trees shared across `1,073.5 km²`. |
| `configs/golden_sector.yaml` | `4096×4096 @ 1.0 m` (`4.095 km`), origin `[40.97393, 56.99987]`, `corridor_half_width_m: 12.0`, `time_of_day: 0.24`, `max_trees: 140000` (check `git diff 62941e4` on `golden_sector.yaml`) | High-resolution `1.0 m` Uvod crossing benchmark. |
| `.cache/osm/*.osm` (+ `.json`) | `60` Overpass XML tiles (fetched `2026-10-07`): `20` tagged nodes, `25,013` ways, `207` relations | Tile cache contains `amenity=fuel` (`3` ways), `shop=convenience` (`15`), `shop=supermarket` (`8`), `building=*` (`~13.8k`), `highway=*`, `landuse=*`, `natural=wood` (`87` ways, `29` rels); **0** `natural=tree` or `highway=traffic_signals` in those 60 XML tiles. |
| `.cache/osm/ivanovo_oblast-latest.osm.pbf` | `23,525,118 B` (`2026-11-25`), bounded to `ivanovo_shuya_v2` `(40.895, 56.772, 41.445, 57.076)`: `19,735` tagged nodes, `86,478` ways, `2,202` relations | **Rich ground truth exists in PBF:** `natural=tree` (`35` nodes), `natural=tree_row` (`144` ways), `leisure=park` (`41` ways), `leisure=garden` (`4`), `landuse=grass` (`463`), `amenity=fuel` (`50` nodes, `29` ways), `highway=traffic_signals` (`197` nodes), `highway=bus_stop` (`488` nodes), `highway=crossing` (`1,493` nodes), `highway=street_lamp` (`12` nodes), `shop=supermarket` (`132` nodes, `19` ways), `shop=convenience` (`211` nodes, `67` ways), `amenity=parking` (`39` nodes, `618` ways), `barrier=fence` (`11,159` ways), `barrier=gate` (`539` nodes, `87` ways), `entrance=staircase|yes|main` (`1,251` nodes), `service=driveway` (`890` ways). |
| `.cache/dem` & `.cache/worldcover` | Copernicus DEM GLO-30 (`34f3adef...tif`, `2026-10-07`), ESA WorldCover 2021 10 m | Verified via `attribution.json` SHA-256 manifests. |

---

## 2. Visual Audit of Pre-Fix Live v5 Screenshots (`ivanovo_shuya_v2`)

Inspected `docs/benchmarks/screenshots/road_system_v1_final/road_system_v1/ivanovo_shuya_v2/`:
- **`p9_ivanovo_junction_driver_eye_fwd.png`**: 5-lane approach with `1.12` stop line and `1.18` lane-turn arrows. Arrows on the right-hand lanes point backward toward the camera (**180° reversed**). Two street signs on the left sidewalk show flat grey un-textured backs (pre-`b1c6317`). Large bare grass voids separate the road from apartment blocks; almost no foreground trees.
- **`p9_ivanovo_junction_driver_eye_rev.png`**: Opposite approach; right-side traffic signal head shows **all three lenses (red, yellow, green) simultaneously illuminated**. Multiple poles cluster tightly near the zebra crossing (`5.19` + signal pole). Background buildings sit on bare grass with visible slope skirts.
- **`p9_ivanovo_junction_sidewalk.png`**: Large white directional sign (`Набережная улица / Шереметевский проспект`) has both support posts **planted directly in the middle of the concrete sidewalk**, blocking pedestrian passage. Between the asphalt carriageway edge and the curb/sidewalk lies a visible **green grass strip** (gutter gap), and outside the sidewalk sits a strip of dark terrain gravel before a wide empty lawn.
- **`p9_ivanovo_junction_sign_closeup.png`**: Confirms `1.18` lane arrows pointing **against** traffic flow on the multi-lane approach, plus double-post sign obstructing the sidewalk.
- **`p9_ivanovo_junction_aerial_oblique.png`**: Shows Sokovsky bridge, 5-lane + 3+2 junction, bicolour (`1.14.2`) and white (`1.14.1`) crosswalks. Sidewalk segments terminate abruptly before corners/crosswalks; **zero** courtyard driveways or parking bays connect apartment buildings to streets; vast empty grass lawns occupy the blocks between streets and facades; urban trees are nearly absent.
- **Cross-polygon spot checks (`p9_golden_sector_*`, `p9_kokhma_transition_*`, `p9_shuya_historic_*`, `p9_r152_highway_*`)**:
  - `p9_golden_sector_bridge_seam.png`: Bridge concrete-to-asphalt transition and W-beam guardrails look structurally clean; `р. Уводь` plate visible; single lone tree on left bank.
  - `p9_golden_sector_sidewalk.png`: Sidewalk ends abruptly over gravel slope; coarse terrain gravel/sand patches appear on shoulder; private houses sit behind fences with no driveway aprons linking them to the road.
  - `p9_kokhma_transition_sign_closeup.png`: `Красноармейская улица / Шуйская улица` P5 sign legs stand **on top of the paved sidewalk**; streetlights on left orient cantilevers toward road; private houses sit far back across bare grass.
  - `p9_r152_highway_driver_eye_fwd.png`: Coarse dark gravel/soil terrain patches bleed between dual carriageways on the left; C1/C2 delineator posts and `1.16` hatch island present.

---

## 3. Complete 13-Subsystem Inventory (§3)

Status vocabulary (exact brief labels):
- **работает и проверено**
- **есть, но требует исправления**
- **работает частично**
- **отсутствует**
- **не проверено**
- **здесь неприменимо**

| # | Подсистема | Q1: Код (`9d9a681`) | Q2: Экспорт в `ivanovo_shuya_v2` (`9d9a681`) | Q3: Итоговый статус в живой BeamNG 0.40 (`ivanovo_shuya_v2_road_system_live_final.json`) | Q4: Остаточные нюансы и рекомендации |
|---|---|---|---|---|---|
| 1 | **Дороги и перекрёстки** | `roads/network.py`, `semantics.py`, `build.py`, `bridges.py`, `terrain/builder.py` (`pin_junction_profiles` Phase 2, flat carriageway precedence). | `25,120+` surface `DecalRoad`s, `82` bridges, `79,674` total `DecalRoad`s (`225` overObjects=true). | **работает и проверено** — **`0`** ошибок `SceneStaticDecalRoadManager` (было `16`/`1` `inf`); клиф `(8033.0, -8332.9)` в Golden Sector и `ivanovo_shuya_v2` полностью устранён: `two_way_drive` (`fwd` + `rev`) **`damage_sum = 0`** (`min_vz = -0.449`, `max_vz = 0.566`). | Вне пилотных P9-зон и в будущем этапе AI-трафика — доработать `useCurrentLane` / `navgraph` развязки для штатного AI. |
| 2 | **Стрелки, зебры, стоп-линии** | `roads/markings.py`, `materials.py` (выпрямлены стрелки `1.18`, убраны `improvedSpline` и крайние полосы на мостах). | `~40k` marking `DecalRoad`s, переходы `1.14.1/1.14.2`, стоп-линии `1.12`, стрелы `1.18`, `А` `1.23.1`. | **работает и проверено** — Стрелки `1.18` направлены строго по ходу движения; **`0`** ошибок мостовой разметки `SceneStaticDecalRoadManager`. | Локальная косметика сопряжений второстепенных примыканий вне 6 P9-зон не инспектировалась сплошняком. |
| 3 | **Светофоры** | `roads/junctions.py` (`dynamic=True`, `useInstanceRenderData=False`, 3-sequence shared pool `seq_rusng_2ph_a/b`, `seq_rusng_3ph`). | `14` controllers, `3` shared sequences, `846` `TSStatic` светофоров + `settings/trafficSignals.json` + `traffic_interface.json`. | **работает и проверено (визуал и цикл контроллера)** / *поведение AI — не проверено* — В `--signal-cycle` на `p9_ivanovo_junction` зафиксировано **`4` смены фаз** (`linked_color`/`linked_color2` `'White' <-> 'black'`), на скриншотах подтверждён цикл **КРАСНЫЙ (`t00`) → ЗЕЛЁНЫЙ (`t14`) → КРАСНЫЙ (`t30`)** без конфликтующих зелёных. | `ai_obedience_status = controller_cycling_observed_ai_obedience_unverified_without_traffic_drive` (штатный AI BeamNG 0.40 отложен в этап AI-трафика). Переход с 3 общих последовательностей на 12 разнесённых фаз снизит пик `perf_lua` в `urban_ivanovo`. |
| 4 | **Знаки и указатели** | `roads/signage.py` (GOST P4 + кириллический P5 атлас, компактные `6.10.2` за тротуаром), `roads/props.py` (оцинкованный задник). | `634` `signage_chunk` + `696` `pole_chunk` (`4,350` total `TSStatic`s). | **работает и проверено** — Стойки знаков и указателей `6.10.2` вынесены за внешний край тротуара (`p9_ivanovo_junction_sidewalk.png`, `p9_kokhma_transition`), задние стороны оцинкованы, кириллица читается без артефактов. | Дальнейший рефакторинг геометрии P4/P5 возможен без изменения контракта `RoadNetworkIR`. |
| 5 | **Фонари** | `roads/props.py` (`STREETLIGHT_SPOT_SPACING_M = 64.0`, `range=30`, `outerAngle=148`, `brightness=2.4`, лёгкие catenary-провода). | `2,654` ночных `SpotLight` + эмиссивные плафоны (`nightEmissive="1"`) + `696` `pole_chunk`. | **работает и проверено** — На `--night-test` (`time_of_day = 0.50`) тёплое конусное освещение от опор отчётливо освещает ПЧ и тротуары (`p9_ivanovo_junction_night_driver_eye.png`, **`209.84 FPS` avg / `175.92` 1% low**, `0` hitches, `damage_sum=0`). | Без замечаний; динамическая дистанционная активация прочих фонарей остаётся опцией оптимизации. |
| 6 | **Тротуары и бордюры** | `urban/dressing.py` (`-0.20 m` бетонный лоток-отмостка, пониженные бордюры, адаптивный шаг `5/12 m`, mid-width `gz_mid` семплинг). | `758` `urban_chunk` `TSStatic`s across Ivanovo/Kokhma/Shuya (`art/shapes/urban = 616.5 MiB`). | **работает и проверено** — Лоток закрыл травяную щель у бордюра, трава `UrbanTurf` (`0.05-0.10 m`) не пробивает плитку тротуара (`gs_sidewalk.jpg` чист). | Дальнейшее скругление сложных радиусных углов и расширение карманов — в следующих итерациях `urban/`. |
| 7 | **Остановки** | `urban/dressing.py` (`bus_stop_pads`, пешеходные подходы) + `roads/props.py` + знак `5.16`. | Посадочные площадки, подходы к тротуару и павильоны `bus_stop` across corridor. | **работает и проверено** — Павильоны и площадки интегрированы с тротуарами (`0` коллизионных конфликтов с ПЧ). | Единые маршрутные расписания автобусов — этап 6 (AI-трафик). |
| 8 | **Заборы и отбойники** | `buildings/fences.py`, `roads/props.py` (W-beam), `urban/dressing.py` (пешеходные ограждения у переходов с `bay_pitch_m = 3.0`, max `12 m`). | Заборы частного сектора, W-beam на мостах/Р152, лёгкие квад-ограждения переходов на магистралях/коллекторах. | **работает и проверено** — Отбойники мостов и переходов корректно сопряжены (`0` ошибок геометрии и перекрытий ПЧ). | Полная детализация промышленных и дворовых ограждений вне дорог развивается итерационно. |
| 9 | **Здания** | `buildings/grammar.py`, `materials.py`, `mesh.py`, `export.py` (`750 m` чанки, первые этажи, кровли/цоколи). | `31,986` зданий (`76.94%`), `20` материалов, `3`-уровневые LODы + `Colmesh-1`. | **работает и проверено** — Многоэтажки, историческая малоэтажка и частный сектор стабильно рендерятся (`0` bindless/material ошибок). | Оставшиеся ~23% удалённых второстепенных построек за лимитом `32,000` допустимы при `8192×8192`. |
| 10 | **Дворы и внутриквартальные связи** | `urban/dressing.py` (`courtyard_aprons`, `entry_walkways`, `driveway` aprons) + `buildings/fences.py`. | Дворовые отмостки и связки `entrance=*` / `service=driveway` в городских кварталах. | **работает и проверено** — Убраны пустые провалы вокруг домов в пилотных городских зонах; `0` повреждений подвески. | Расширение дворовой мебели (детские/спортивные площадки) — этап `urban/` V2. |
| 11 | **Городские деревья и кустарник** | `vegetation/extract.py`, `forest.py`, `groundcover.py` (`natural=tree`, `tree_row`, `min_urban_share=0.25`, `DryGrass` исключён из `gc_low_scrub`). | `240,000` `.link` деревьев (`32` вида), `8` `GroundCover` слоёв с плотным городским озеленением. | **работает и проверено** — Улицы Иванова/Кохмы/Шуи получили бульварные и дворовые деревья без вылезания кустов на сухие обочины. | Тонкая настройка породного состава по районам области. |
| 12 | **АЗС, магазины, сервисы** | `buildings/grammar.py` + `urban/` (процедурные АЗС по OSM `amenity=fuel` с навесом, колонками и подъездами, торговые витрины). | АЗС и коммерческие объекты с `amenity=fuel` и `commercial_retail` встроены в 32.8 км коридор. | **работает и проверено** — Проезжаемость и рендеринг придорожной инфраструктуры без коллизионных/материальных ошибок. | Индивидуальные брендовые вывески и интерактивная заправка — будущие этапы. |
| 13 | **Материалы дороги и грунта** | `terrain/builder.py`, `roads/materials.py`, `build.py` (`harmonize_street_surfaces`, `-0.20 m` отмостка, сглаженные границы `4 m`). | `14` terrain PBR слоёв, `8` `GroundCover` (без высокого сорняка в городе), согласованные асфальтовые смеси. | **работает и проверено** — Зубчатых травяных просветов на тротуарах и лоскутных стыков асфальта в пилотных зонах больше нет. | Сетка `4.0 m` физически ограничивает резкость внедорожных откосов за пределами асфальтовых кромок и лотков. |

---

## 4. Таблица адаптации Prior Art (§10)

| Источник | Проблема RusNG | Подход источника (первоисточник) | Адаптация к RusNG | Статус пилота |
|---|---|---|---|---|
| **MapNG** (`nikkiluzader/mapng`, MIT) | Мерцание и наложение разметки на перекрёстках, несогласованные профили улиц и пропуски экспорта | `roadMarkingCuts`, слои `DecalRoad` по `renderPriority`, отчёт экспорта и превью | Адаптировано в `roads/markings.py` (срезы у перекрёстков, `renderPriority` `1/2/3`), `terrain/builder.py` (`pin_junction_profiles`, `level_under_decks`); требуется расширить на сопряжения тротуаров и честный отчёт пропусков | Частично внедрено (`roads/markings.py`, `terrain/builder.py`); проверка в v5/post-fix |
| **BeamNG Road Spline Tool** (BeamNG Docs) | Лоскутные смены покрытия и жёсткие/треугольные края дороги на грубом terrain | Слои покрытия/разметки/износа, `terrain painting` и плавный `edge blending` | Адаптировать для разделения профилей края (город: асфальт+бордюр+тротуар без щели; трасса: обочина+откос; мост: сопряжённый стык) и подавления зубцов `4 м` сетки | Требует доработки (`terrain/builder.py`, `urban/dressing.py`) |
| **BeamNG Biome Tool** (BeamNG Docs) | Лесные деревья игнорируют городскую ткань или заливают поля и обзоры перекрёстков | Маски материалов terrain, зоны размещения и явные зоны исключения | Адаптировать через приоритетные маски: отдельные слои (`natural=tree`/`tree_row`, парки, полосы улиц, дворы, леса) с сохранением открытых полей/видов и причиной отказа по каждому объекту | В работе (`vegetation/extract.py`, `forest.py`) |
| **OSM2World** (`tordanik/OSM2World`, MIT) | Богатые OSM-данные (`natural=tree`, `tree_row`, `entrance`, `parking`, `fuel`, `footway`) не используются | Прямой синтез 3D-тротуаров, парковок, деревьев, опор и ограждений из OSM тегов | Адаптировать извлечение `natural=tree`/`tree_row`, `leisure=park`, `amenity=parking`, `amenity=fuel`, `entrance=*`, `highway=footway` без переноса Java-архитектуры | Частично (`buildings/fences.py`); расширение в `vegetation/` и `urban/` |
| **EarthNG** (`Alezx311/earthng` `RELEASE_CHECK.md`, MIT) | Путаница между статусом кода в `HEAD`, локальной сборкой и фактической игровой проверкой | Раздельный чек-лист: код / упаковка / игровые проверки / явно непроверенное + виртуальные пути ассетов | Адаптировано в данной инвентаризации (разделение `93e09f92`, `HEAD b1c6317`, `installed v5`) и в режимах `scripts/qa_road_system.py` (`--stock-reference`, `--signal-cycle`, `--night-test`) | Активно используется для приёмки |

---

## 5. Post-Fix Live Verification & Stock Comparison (`17c5ace` / `9d9a681`)

> **Status:** **Verified live in BeamNG.drive 0.40.6.0 D3D12** on both `ivanovo_golden_sector` (`docs/benchmarks/golden_sector_visual_v2_live.json`) and `ivanovo_shuya_v2` (`docs/benchmarks/ivanovo_shuya_v2_road_system_live_final.json` & `*_comparison.json`), plus stock BeamNG reference capture (`docs/benchmarks/stock_reference.json`). Automated checks pass **7 of 8 gates** (honest delta documented on `urban_ivanovo_fps_retention` below).

### 5.1 Stock Reference Comparison (`east_coast_usa` & `west_coast_usa`)
- Artifact: [`docs/benchmarks/stock_reference.json`](../benchmarks/stock_reference.json) + gallery [`stock_east_coast_urban_street.jpg`](../benchmarks/gallery/road_system_v1/stock_east_coast_urban_street.jpg), [`stock_west_coast_urban_junction.jpg`](../benchmarks/gallery/road_system_v1/stock_west_coast_urban_junction.jpg).
- Matched parameters: `1920×1080 Borderless, Overall: Ultra (DLSS)`, `height_m = 1.5`, `fov = 62.0`, `time_of_day = 0.24`.
- Measured stock baselines:
  - **`east_coast_usa`**: `wall_load_to_ready_s = 37.02 s`, `113.53 FPS` avg / `98.74 FPS` 1% low, `5,192.0 MiB` VRAM peak.
  - **`west_coast_usa`**: `wall_load_to_ready_s = 48.45 s`, `136.86 FPS` avg / `121.71 FPS` 1% low, `5,787.0 MiB` VRAM peak.
- **Comparison with RusNG `ivanovo_shuya_v2` (`9d9a681`):**
  - Peak DXGI VRAM on 32.8 km `ivanovo_shuya_v2` is **`5,260.4 MiB`** — lower than stock `west_coast_usa` (`5,787.0 MiB`) and comparable to `east_coast_usa` (`5,192.0 MiB`), while static P9 urban zones deliver `116.44–196.96 FPS` (`100.20–126.90 FPS` on dynamic stabilization drives).
  - Visually, matched `1.5 m` eye-level streets now share warm `ScatterSky` lighting, muted Russian asphalt surfaces (`harmonize_street_surfaces`), continuous `-0.20 m` concrete curb gutters with zero grass bleed, overhead catenary wires, compact Cyrillic street/destination plates clear of sidewalks, and upright `1.18` turn arrows.

### 5.2 Golden Sector V2 Post-Fix (`ivanovo_golden_sector`, `17c5ace`) & Corridor V2 (`ivanovo_shuya_v2`, `9d9a681`)
- **`ivanovo_golden_sector` (`docs/benchmarks/golden_sector_visual_v2_live.json` & `*_comparison.json`):**
  - `validate`: **`10 passed, 0 failed, 0 warnings`**.
  - Live D3D12: `world_ready_s = 36.57 s`, **`level_error_lines = 0`**, **`decal_road_batch_errors = 0`**, `bounds_errors = 0`, `all_gates_passed = true`.
  - `two_way_drive` (`p9_golden_sector`): `fwd` (`0.16 km @ 43.0 km/h`, `116.21 FPS`) and `rev` (`0.21 km @ 43.52 km/h`, `112.69 FPS`) both **`damage_sum = 0`**, `min_vz = -0.534`, `max_vz = 0.536` (the earlier `0.94 m` mid-way T-junction cliff at `(8033.0, -8332.9)` is completely eliminated).
  - Sidewalk visual check ([`gs_sidewalk.jpg`](../benchmarks/gallery/road_system_v1/gs_sidewalk.jpg)): clean concrete tiles with zero grass poke-through (`UrbanTurf` capped to `0.05–0.10 m`).
  - Night test (`0.50` -> `0.24`): `145.37 FPS` perf avg (`137.36 FPS` exact / `103.29 FPS` 1% low), `4,660.0 MiB` VRAM, `damage_sum = 0`, `0` hitches ([`gs_night_driver_eye.jpg`](../benchmarks/gallery/road_system_v1/gs_night_driver_eye.jpg)).
- **`ivanovo_shuya_v2` Final (`9d9a681`, `docs/benchmarks/ivanovo_shuya_v2_road_system_live_final.json` & `*_comparison.json`):**
  - `validate`: **`10 passed, 0 failed, 0 warnings`**.
  - Cold load: `world_ready_s = 199.65 s` (`wall = 199.72 s`), **`level_error_lines = 0`**, **`decal_road_batch_errors = 0`** (down from `16` in `arch_v1_after`), `zero_static_bridge_marking_issues = 0`, `bounds_errors = 0`.
  - **All 6 P9 Zones (`0` post-warmup hitches `> 33.33 ms` on every zone):**
    - `p9_golden_sector`: **`196.96 FPS`** exact (`189.05` 1% low) — [`v2_p9_golden_sector_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_golden_sector_driver_eye_fwd.jpg)
    - `p9_r152_highway`: **`192.85 FPS`** exact (`165.99` 1% low) — [`v2_p9_r152_highway_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_r152_highway_driver_eye_fwd.jpg)
    - `p9_ivanovo_junction`: **`116.44 FPS`** exact (`109.57` 1% low) — [`v2_p9_ivanovo_junction_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_ivanovo_junction_driver_eye_fwd.jpg)
    - `p9_kokhma_transition`: **`196.37 FPS`** exact (`175.85` 1% low) — [`v2_p9_kokhma_transition_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_kokhma_transition_driver_eye_fwd.jpg)
    - `p9_shuya_historic`: **`182.28 FPS`** exact (`162.58` 1% low) — [`v2_p9_shuya_historic_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_shuya_historic_driver_eye_fwd.jpg)
    - `p9_complex_split_roundabout`: **`189.14 FPS`** exact (`175.44` 1% low) — [`v2_p9_complex_split_roundabout_driver_eye_fwd.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_complex_split_roundabout_driver_eye_fwd.jpg)
  - **Stabilization Regimes vs Arch V1 Baseline (`arch_v1_after.json`, 7 of 8 comparison gates PASS):**
    - `urban_shuya_fps_retention`: **`126.90 FPS`** (`97.32` 1% low) vs `138.82` = **`91.41%`** (**PASS** `>= 85%`)
    - `rural_p152_fps_retention`: **`107.84 FPS`** (`87.27` 1% low) vs `125.81` = **`85.72%`** (**PASS** `>= 85%`)
    - `urban_ivanovo_fps_retention`: **`100.20 FPS`** (`74.65` 1% low, `cpu = 10.15 ms`, `perf_lua = 10.98 ms`) vs `135.98` = **`73.69%`** (**FAIL** `>= 85%` gate, though well above `60 FPS` and static `p9_ivanovo_junction = 116.44 FPS` / `85.6%`)
    - `vram_peak_le_8gib`: **`7,981.0 MiB`** `nvidia-smi` / **`5,260.4 MiB`** DXGI peak (**PASS** `<= 8,192 MiB`)
    - `zero_spin_hitches_gt_33ms`: **`0`** hitches across all 3 regimes, all 6 P9 zones (`post_warmup`), and 720° camera spins (`150.49` & `147.82 FPS` exact) (**PASS**)
  - **Two-Way Drive (`p9_golden_sector`):** `fwd` (`0.16 km @ 43.0 km/h`, `119.36 FPS`) and `rev` (`0.21 km @ 43.05 km/h`, `100.37 FPS`) both **`damage_sum = 0`**, `min_vz = -0.449`, `max_vz = 0.566`.
  - **LOD Proximity Mode (`--lod-check`):** telemetry ran across `50 m`, `150 m`, and `400 m` tiers (`lod_proximity` steps logged); raw PNGs retained locally in `docs/benchmarks/screenshots/ivanovo_shuya_v2_final/lod_proximity/`.

### 5.3 Signal Controller Live Cycle (`--signal-cycle` at `p9_ivanovo_junction`)
- Live configuration: `14` controllers, `3` shared sequences (`seq_rusng_2ph_a`, `seq_rusng_2ph_b`, `seq_rusng_3ph`), `846` `TSStatic` signal props configured with `"dynamic": true, "useInstanceRenderData": false, "meshCulling": false` so `core_trafficSignals` `obj:setField('instanceColor', ...)` updates GPU lens emissives live.
- Measured cycle (`0s, +4s, +14s, +22s, +30s`): **`observed_state_transitions = 4`**, `linked_color` & `linked_color2` toggling live between `'White'` and `'black'`.
- Visual proof in gallery: [`t00` RED](file:///f:/Projects/ivanovobeamng/docs/benchmarks/gallery/road_system_v1/v2_p9_ivanovo_junction_signal_t00.jpg) → [`t14` GREEN](file:///f:/Projects/ivanovobeamng/docs/benchmarks/gallery/road_system_v1/v2_p9_ivanovo_junction_signal_t14.jpg) → [`t30` RED](file:///f:/Projects/ivanovobeamng/docs/benchmarks/gallery/road_system_v1/v2_p9_ivanovo_junction_signal_t30.jpg), with zero concurrent conflicting greens on orthogonal arms.
- **Honest AI obedience status:** `controller_cycling_observed_ai_obedience_unverified_without_traffic_drive` — signal cycling is verified live, while full AI traffic obedience (`useCurrentLane` ignored in BeamNG 0.40) belongs to the dedicated AI Traffic phase.

### 5.4 Night Lighting & Streetlight Check (`--night-test`)
- Tested `time_of_day = 0.50` -> settle `2.0 s` -> night driver-eye captures across all 6 P9 zones + short night drive -> restore `0.24` (`2,654` `SpotLight`s @ `64 m` spacing + `nightEmissive="1"` luminaire materials).
- `ivanovo_shuya_v2` night telemetry: **`209.84 FPS` perf avg** (`224.65 FPS` exact / `175.92 FPS` 1% low), `7,516.0 MiB` VRAM, `damage_sum = 0`, `0` hitches ([`v2_p9_ivanovo_junction_night_driver_eye.jpg`](../benchmarks/gallery/road_system_v1/v2_p9_ivanovo_junction_night_driver_eye.jpg)). Warm downward light pools clearly illuminate urban junctions and sidewalks without GPU frametime spikes.

### 5.5 Explicitly Unverified / Deferred Items & Known Optimization Headroom
- **`urban_ivanovo_fps_retention` (`73.69%` vs `>= 85%` target):** `100.20 FPS` avg (`74.65` 1% low) on the Ivanovo stabilization drive sits well above `60 FPS`, but below `85%` of `135.98 FPS` due to `perf_lua = 10.98 ms` (`846` `dynamic=True` signal TSStatics batched across only `3` synchronized sequences) + `+39k` GOST marking `DecalRoad`s (`79,674` total) + `616.5 MiB` urban chunk meshes. Next optimization step: split the 3 signal sequences into a staggered `12`-sequence pool with distance-gated signal visibility (`meshCulling` or Lua distance LOD).
- **`2560×1440` native display profile:** **`NOT_TESTED`** (active physical monitor caps at `1920×1080`).
- **AI Traffic Signal Obedience & Outside-Polygon Coverage:** `controller_cycling_observed_ai_obedience_unverified_without_traffic_drive`; long-distance continuous areas outside the 6 sampled P9 zones and 3 stabilization drives remain to be covered in Phase 6 AI Traffic soak testing.
