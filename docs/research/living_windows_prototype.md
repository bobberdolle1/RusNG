# Living Windows (Interior Mapping) — Technical Prototype & Feasibility Report

**Scope:** Tier 4.1 experimental opt-in prototype for RusNG (`ivanovo2beam`) on **BeamNG.drive 0.41.0.0.332972**  
**Status:** Research + offline Python prototype (`src/ivanovo2beam/buildings/interiors_proto.py`). **Not yet benchmarked live in BeamNG.**  
**Isolation Guarantee:** Read-only audit of `F:\SteamLibrary\steamapps\common\BeamNG.drive\shaders`. Zero modifications to the BeamNG installation directory, zero global engine shader overrides, zero global user settings changes.

---

## 1. Executive Verdict

| Approach | Feasibility on Stock BeamNG 0.41 (No Engine Mods) | Recommendation |
|---|---|---|
| **Interior-mapping custom HLSL shader** (ray-box intersection in pixel shader) | **UNSAFE / Blocked** without modifying core ShaderGen files (`defaultMat.hlsl` / `permutations.h.hlsl`) | **Do NOT ship as default.** Keep `quality="shader"` gated with automatic fallback to `room_box`. |
| **Native parallax / POM material fields** | **Not supported** in BeamNG 0.41 v1.5 PBR ShaderGen (`parallaxInfo` is declared but unused) | **Not viable** without third-party core-shader override mods. |
| **Interior cubemaps on glass** (`TextureCube`) | **Supported for reflections only** (env-map lookup via `getCustomCubemap()`), NOT ray-box room projection | **Useful only for exterior sky/street glass reflection**, not interior room depth. |
| **Simplified recessed 3D room-box geometry + curtain/blind masks** | **100% Native & Safe** (plain COLLADA `.dae` + Material v1.5 + `Stages[1]` `instanceOpacity`) | **RECOMMENDED opt-in prototype (`quality="room_box"`)** for hero/close-range buildings and storefronts. |
| **Flat emissive window atlas (`Stages[1]`)** | **100% Native & Production-Proven** (already used by `bld_atlas_facade` and `bld_atlas_strips`) | **RECOMMENDED baseline (`quality="basic"`)** for mid/far LOD and dense city blocks. |

**Bottom line:** Stock BeamNG.drive 0.41 does **not** expose a level-scoped, safe interior-mapping or POM shader hook in Material v1.5. The best safe architecture for RusNG today is a **hybrid tiered system**:
- **`off`**: existing unlit facade geometry only.
- **`basic`** (default): flat emissive atlas (`Stages[1]` + `instanceOpacity` driven by `beamng/night_lighting.py`).
- **`room_box`** (opt-in close-range / hero): simplified recessed 3D room-box geometry (back wall, ceiling, floor, side walls, optional curtain/blind plane, exterior glass plane) using a single batched interior atlas material.
- **`shader`** (future gated): automatically falls back to `room_box` with an explicit reason string until BeamNG exposes a safe moddable custom material shader stage.

---

## 2. Empirical Audit of BeamNG 0.41 Shaders (Read-Only)

Inspected `F:\SteamLibrary\steamapps\common\BeamNG.drive\shaders\common\material\`:

1. **No Parallax / POM / Interior Mapping in `defaultMat.hlsl`:**
   - `shaders/common/material/shadergen/defaultMat.hlsl` implements the v1.5 PBR Material pipeline with `opacity`, `normal`, `roughness`, `metallic`, `emissive`, `clearCoat`, and detail textures. It contains **zero** parallax UV offset, ray-march, or ray-box intersection code.
   - `shaders/common/material/material.h.hlsl:113` declares `float parallaxInfo;`, but a full recursive search across `F:\SteamLibrary\steamapps\common\BeamNG.drive\shaders` confirmed `parallaxInfo` is **not referenced anywhere else**.
   - `shaders/common/material/shadergen/v0/terrainMatV0.hlsl:40-42` contains `detailIdStrengthParallax` and `macroIdStrengthParallax`, which are used only as terrain layer blend weights (`calcBlend(...)`), not parallax occlusion.
   - `shaders/common/debugInteriorsP.hlsl` is a minimal legacy `diffuseMap * shadeColor` debug pixel shader, not an interior-mapping shader.

2. **Cubemap Support (`TextureCube`) Is Reflection-Only:**
   - `shaders/common/material/shadergen/defaultMat.hlsl:41,65` binds `TextureCube cubemap : REGISTER(t10, materialSpace);` (bindless via `materialTexturesCube` in `materialInputBindless.h.hlsl:103`).
   - `shaders/common/material/shadergen/permutations.h.hlsl:210-241` uses `refMap = getCustomCubemap()` strictly with `reflect(eyeToVert, material.normalsWS)` and `correctFocusCubemapReflectVector(...)` for **specular/clearcoat IBL reflections**, never for ray-box interior projection.
   - BeamNG 0.41 also supports **SSSR** (`MFT_Sssr` / `traceClearCoat`) on PBR clearcoat surfaces (`permutations.h.hlsl:195-203`), which gives realistic exterior glass reflections when `clearCoat` is set low-roughness on window panes.

3. **Full `Stages[1]` Emissive & Per-Instance Night Lighting Contract:**
   - `defaultMat.hlsl:278-284` supports `MATERIAL_LAYER_FLAG_instanceEmissive` and `MATERIAL_LAYER_FLAG_instanceOpacity`.
   - `defaultMat.hlsl:324-325` blends `Stages[1]` onto `Stages[0]` via `layerBlendFactor = (layerIdx == 0) ? 1 : inLayer.opacity`.
   - This directly powers `src/ivanovo2beam/beamng/night_lighting.py` (`make_window_emissive_stage()`), allowing per-TSStatic `instanceColor` RGBA updates at ~0 FPS overhead with zero `material:reload()`.

---

## 3. External References Summary

1. **Humus — Interior Mapping (`https://humus.name/index.php?ID=80&page=3D`):**
   Emil Persson's foundational technique renders virtual 3D rooms behind a flat window quad using tangent/local-space ray-box intersection against a room cubemap (walls/floor/ceiling/back wall). Requires a custom pixel shader sampling a cubemap or 2D atlas along the intersected ray.
2. **J Tuason — *Marvel's Spider-Man 2* Window Shader & Pipeline (`https://jtuason.artstation.com/projects/XgVxQL`):**
   Combines ray-traced interiors on select hero windows with Parallax Occlusion / Interior Mapping using baked emissive cubemaps (via Houdini HDA pipeline) and depth-offset curtain variation layers to add parallax depth without per-room geometry.
3. **BeamNG Forum — Parallax Occlusion Mapping Mod (`https://www.beamng.com/threads/parallax-occlusion-mapping.109185/`):**
   Community POM mod by *TheEndOfNether* injects height-based surface relief by **overriding core material shader files**. Because it modifies core engine shaders, it cannot be hosted on the official BeamNG Repository and conflicts with game updates / other shader mods — confirming that RusNG must not depend on core shader overrides.

---

## 4. Detailed Technique Comparison

| Criterion | Custom Interior-Mapping Shader | Material Parallax / POM Fields | Interior Cubemaps (Reflect) | Recessed 3D Room-Box + Curtain Masks | Flat Emissive Atlas (`Stages[1]`) |
|---|---|---|---|---|---|
| **Stock BeamNG 0.41 safe?** | No (core shader override required) | No (not implemented in ShaderGen) | Yes (but wrong projection) | **Yes** | **Yes** |
| **Repo/update survivability** | Breaks on every BeamNG patch | N/A | High | **High** | **High** |
| **Parallax / 3D depth realism** | Excellent | Good (shallow relief only) | Incorrect (moves like mirror, not room) | **Good** (true parallax for near-to-mid angles) | Flat (no parallax) |
| **Daytime appearance** | Dark tinted glass + faint room | Relief only | Sky/mirror reflection | Recessed frame + visible curtains/furniture hints | Painted dark glass + reflection |
| **Night lighting (`night_lighting.py`)** | Needs custom `instanceOpacity` wiring | N/A | Hard to mask per window | **Native `Stages[1]` + `instanceOpacity`** | **Native `Stages[1]` + `instanceOpacity`** |
| **Glass reflections** | Separate Fresnel/clearcoat pass | Standard PBR | Overwritten by interior cube | **Native `clearCoat` / SSSR on outer glass quad** | Native PBR/clearcoat on atlas glass |
| **Variant diversity (Russian housing)** | High (atlas/cubemap array) | Low | Medium (1 cube per material) | **High** (8 deterministic room variants + curtain masks) | Medium (16-cell / 16-strip atlas) |
| **Extra geometry per window** | 0 tris (2 tris quad) | 0 tris | 0 tris | **10–14 tris** (back/4 walls + optional curtain/glass) | 0 tris (baked in facade strip) |
| **Extra draw calls (batched atlas)** | 0–1 per chunk | 0 | 1 per unique cube | **1–2 per chunk** (shared interior + glass mats) | 0 (shared `bld_atlas_*`) |
| **GPU/CPU cost** *(see §5)* | Low ALU, high shader maintenance | Medium texture-tap loop | Very low | Low–medium vertex/overdraw (must be LOD-gated!) | Near zero |

---

## 5. Performance Cost Estimates (**ESTIMATE — NOT MEASURED**)

> [!WARNING]
> **All numbers below are engineering ESTIMATES for planning purposes, NOT measured BeamNG telemetry.** Real RTX 3080 10 GB (`1920x1080` Ultra D3D12) frametimes, VRAM, and draw calls must be measured live after any integration into a benchmark profile.

| Approach | Est. Triangle Delta (per 5-storey Khrushchevka facade, ~40 windows) | Est. Triangle Delta (dense 4 km slice, ~40,000 visible windows if un-culled) | Est. VRAM Delta (shared atlases) | Est. RTX 3080 Frame-Time Impact (1080p) |
|---|---|---|---|---|
| `off` / `basic` (emissive atlas) | `0` tris | `0` tris | `0 MB` (reuses `bld_atlas_*`) | **ESTIMATE:** `~0.0–0.1 ms` |
| `room_box` **un-culled city-wide** | `+480` tris (`12 tris/win`) | `+480,000` tris | `+8–24 MB` (1024–2048px interior atlas) | **ESTIMATE:** `+1.5–4.0 ms` (vertex + overdraw) |
| `room_box` **LOD0-gated (`<= 80–120 m`, hero/street-front only)** | `+480` tris (only near camera) | `~+20,000–60,000` tris active | `+8–24 MB` (shared atlas) | **ESTIMATE:** `+0.2–0.6 ms` |
| `shader` (if BeamNG adds native hook) | `0` tris | `0` tris | `+16–64 MB` (cube array / atlas) | **ESTIMATE:** `+0.2–0.8 ms` (fragment ALU) |

**Key implication for `room_box`:** Never apply recessed room-box geometry globally to LOD1 or background towers. Restrict it to **LOD0 (`<= 80–120 m`)** street-facing/hero buildings, batch all rooms per building chunk into **1 shared interior atlas material + 1 optional outer glass material**, and fall back to `basic` at LOD1+.

---

## 6. Prototype Design (`src/ivanovo2beam/buildings/interiors_proto.py`)

The offline prototype provides:
1. **Deterministic variant selection:** SHA-256 hash seeded by `(osm_id, window_index, floor, col)` — identical across Python runs (`PYTHONHASHSEED`-independent) and regenerations.
2. **8 Russian architectural room variants:**
   - `soviet_apartment` (warm amber, patterned wallpaper, lace tulle curtain)
   - `modern_apartment` (neutral LED, light plaster, roller blind)
   - `kitchen` (cool white / warm table lamp, tiled backsplash, half-blind)
   - `living_room` (warm lamp + optional TV blue glow, heavy side drapes)
   - `stairwell` (cool stairwell fluorescent, uncurtained landing, all-evening glow)
   - `office` (cool fluorescent ceiling, venetian blinds)
   - `shop` (bright showcase interior, open storefront glass, late-dimming commercial schedule)
   - `industrial` (tall bay, steel truss hint, high-bay sodium/fluorescent glow)
3. **Quality selector with safe fallback:**
   - `off`: emits zero interior geometry.
   - `basic`: emits flat single-quad window overlays mapped to the shared atlas (compatible with existing `Stages[1]` night lighting).
   - `room_box`: emits true recessed 3D room boxes (back wall, floor, ceiling, left/right side walls, optional curtain/blind baffle recessed `0.15 m`, optional outer glass quad with `clearCoat` reflection).
   - `shader`: inspects shader capability flag (`NATIVE_INTERIOR_SHADER_SUPPORTED = False`); safely falls back to `room_box` and records the fallback reason in the generation result.
4. **Night lighting contract:** Generated Material v1.5 JSON uses `make_window_emissive_stage()` from `ivanovo2beam.beamng.night_lighting` so `Stages[1]` carries `emissive=True`, `instanceEmissive=True`, and `instanceOpacity=True` with zero daytime glow.

---

## 7. Next Steps (Gated)

1. Synthesize a real 1024×1024 / 2048×2048 room-interior + curtain/blind alpha atlas texture when ready for live visual testing.
2. Wire `room_box` as an opt-in flag (`buildings.living_windows: off | basic | room_box | shader`) on a single LOD0 test block in `ivanovo_city_slice`.
3. Capture matched day/night screenshots and real RTX 3080 FPS / 1% low / VRAM telemetry before considering broader rollout.
4. Re-evaluate `quality="shader"` only if a future BeamNG release exposes a safe, level-scoped custom material shader API.
