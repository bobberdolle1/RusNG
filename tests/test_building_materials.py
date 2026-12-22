"""Tests for Central Russian procedural building PBR materials and texture atlases."""

from __future__ import annotations

import json
import struct
import uuid
import zlib
from pathlib import Path

import numpy as np
import pytest

from ivanovo2beam.buildings.materials import (
    ATLAS_REGIONS,
    BUILDING_MATERIALS,
    AtlasRegion,
    BuildingMaterialSpec,
    build_building_materials_json,
    get_atlas_region,
    get_material_spec,
    map_atlas_uv,
    write_building_materials,
    write_building_textures,
)


def _decode_png(path: Path) -> np.ndarray:
    """Minimal pure-Python PNG decoder for deterministic test verification."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    width = height = color_type = 0
    idat_chunks: list[bytes] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
            assert bit_depth == 8
        elif ctype == b"IDAT":
            idat_chunks.append(payload)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_chunks))
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    stride = 1 + width * channels
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, stride))
    assert np.all(arr[:, 0] == 0)
    pixels = arr[:, 1:].reshape((height, width) if channels == 1 else (height, width, channels))
    return pixels.copy()


class TestMaterialCatalog:
    def test_legacy_and_new_keys_present(self) -> None:
        expected_legacy = {
            "bld_brick_industrial",
            "bld_concrete_panel",
            "bld_brick_khrushchevka",
            "bld_plaster_civic",
            "bld_wood_wall",
            "bld_wood_sage",
            "bld_wood_ochre",
            "bld_wood_blue",
            "bld_wood_shed",
            "bld_brick_residential",
            "bld_roof_tar",
            "bld_roof_slate",
            "bld_roof_metal",
            "bld_roof_metal_green",
            "bld_roof_metal_red",
        }
        expected_new = {
            "bld_plinth_stone",
            "bld_courtyard_pad",
            "bld_atlas_facade",
            "bld_atlas_strips",
            "bld_atlas_fence",
        }
        assert expected_legacy.issubset(BUILDING_MATERIALS)
        assert expected_new.issubset(BUILDING_MATERIALS)
        assert len(BUILDING_MATERIALS) == 20

    def test_persistent_ids_are_unique_and_deterministic(self) -> None:
        ids = [spec.persistent_id() for spec in BUILDING_MATERIALS.values()]
        assert len(set(ids)) == len(ids)
        for pid in ids:
            assert uuid.UUID(pid)
        assert get_material_spec("bld_atlas_facade").persistent_id() == BUILDING_MATERIALS["bld_atlas_facade"].persistent_id()

    def test_normal_strengths_are_subtle(self) -> None:
        for key, spec in BUILDING_MATERIALS.items():
            assert isinstance(spec, BuildingMaterialSpec)
            assert 0.20 <= spec.normal_strength <= 0.70, key
            assert spec.ground_type in {"CONCRETE", "WOOD", "METAL", "ASPHALT", "DIRT"}, key
            assert spec.tile_width_m > 0 and spec.tile_height_m > 0, key


class TestAtlasContract:
    def test_all_expected_regions_exist_and_are_valid(self) -> None:
        expected = {
            # Windows, nalichniki, doors, balcony (12 discrete cells)
            "win_apt_white_2pane",
            "win_apt_wood_3pane",
            "win_stairwell",
            "win_industrial_arch",
            "win_izba_nalichnik_white",
            "win_izba_nalichnik_blue",
            "win_izba_nalichnik_wood",
            "win_shop_storefront",
            "door_apt_entrance",
            "door_house_wood",
            "door_garage_metal",
            "balcony_panel_concrete",
            # Seamless-U horizontal trims (4)
            "trim_nalichnik_eaves",
            "trim_concrete_cornice",
            "trim_metal_canopy",
            "trim_porch_steps",
            # Cyrillic ground-floor shop fascia signboards (8)
            "sign_shop_produkty",
            "sign_shop_apteka",
            "sign_shop_avtozapchasti",
            "sign_shop_pekarnya",
            "sign_shop_kafe",
            "sign_shop_khoztovary",
            "sign_shop_parikmakherskaya",
            "sign_shop_odezhda",
            # Seamless-U LOD0/LOD1 Russian facade strips (16)
            "strip_khrushchevka_brick",
            "strip_khrushchevka_silicate",
            "strip_stalinka_ochre",
            "strip_brezhnevka_panel",
            "strip_brezhnevka_cream",
            "strip_plaster_sage",
            "strip_plaster_terracotta",
            "strip_industrial_brick",
            "strip_civic_plaster",
            "strip_commercial_shop",
            "strip_commercial_shop_brick",
            "strip_izba_wood_white",
            "strip_izba_painted_sage",
            "strip_izba_painted_blue",
            "strip_izba_painted_ochre",
            "strip_izba_brick_cottage",
            # Seamless-U Russian fence & gate bands (11)
            "fence_wood_picket",
            "fence_wood_picket_painted",
            "fence_wood_solid",
            "fence_profnastil_green",
            "fence_profnastil_red",
            "fence_profnastil_galv",
            "fence_concrete_po2",
            "fence_gate_wood_metal",
            "fence_wrought_picket",
            "fence_yard_railing",
            "fence_hedge",
        }
        assert set(ATLAS_REGIONS) == expected

        for key, reg in ATLAS_REGIONS.items():
            assert isinstance(reg, AtlasRegion)
            assert reg.material in {"bld_atlas_facade", "bld_atlas_strips", "bld_atlas_fence"}
            assert 0.0 <= reg.u0 < reg.u1 <= 1.0, key
            assert 0.0 <= reg.v0 < reg.v1 <= 1.0, key
            assert reg.tile_width_m > 0 and reg.tile_height_m > 0, key

    def test_regions_within_each_atlas_do_not_overlap(self) -> None:
        by_mat: dict[str, list[AtlasRegion]] = {}
        for reg in ATLAS_REGIONS.values():
            by_mat.setdefault(reg.material, []).append(reg)

        for mat, regs in by_mat.items():
            for i, a in enumerate(regs):
                for b in regs[i + 1 :]:
                    overlap_u = min(a.u1, b.u1) - max(a.u0, b.u0)
                    overlap_v = min(a.v1, b.v1) - max(a.v0, b.v0)
                    assert overlap_u <= 1e-6 or overlap_v <= 1e-6, f"{mat}: {a.key} overlaps {b.key}"

    def test_map_atlas_uv_respects_wrap_u_and_clamping(self) -> None:
        # Discrete cell clamps both u and v inside inset rect
        win = get_atlas_region("win_izba_nalichnik_white")
        assert not win.wrap_u
        u_lo, v_lo = map_atlas_uv("win_izba_nalichnik_white", -0.5, -0.5)
        u_hi, v_hi = map_atlas_uv("win_izba_nalichnik_white", 2.0, 2.0)
        assert (u_lo, v_lo) == pytest.approx((win.u0, win.v0))
        assert (u_hi, v_hi) == pytest.approx((win.u1, win.v1))

        # Horizontal strip/fence allows free U wrapping while clamping V inside band
        fence = get_atlas_region("fence_concrete_po2")
        assert fence.wrap_u
        u_wrap, v_mid = fence.map_uv(3.25, 0.5)
        assert u_wrap == pytest.approx(3.25)
        assert fence.v0 < v_mid < fence.v1
        _, v_clamped = fence.map_uv(1.0, 5.0)
        assert v_clamped == pytest.approx(fence.v1)


class TestMaterialsJsonAndTextureSynthesis:
    def test_materials_json_v15_and_files_resolve(self, tmp_path: Path) -> None:
        level_id = "test_level"
        shapes_dir = tmp_path / "art" / "shapes" / "buildings"
        mat_path = shapes_dir / "main.materials.json"

        byte_len = write_building_materials(
            mat_path,
            level_id,
            extra_materials=("legacy_archetype_mat",),
            tex_size=128,
            atlas_size=512,
        )
        assert byte_len > 0
        doc = json.loads(mat_path.read_text(encoding="utf-8"))
        assert "legacy_archetype_mat" in doc

        prefix = f"/levels/{level_id}/"
        seen_pids: set[str] = set()
        for key in BUILDING_MATERIALS:
            entry = doc[key]
            assert entry["class"] == "Material"
            assert entry["version"] == 1.5
            assert entry["name"] == key
            assert entry["mapTo"] == key
            pid = entry["persistentId"]
            assert pid not in seen_pids
            seen_pids.add(pid)

            stage = entry["Stages"][0]
            for slot in ("baseColorMap", "normalMap", "roughnessMap", "metallicMap", "opacityMap"):
                if slot in stage:
                    tex_vfs = stage[slot]
                    assert tex_vfs.startswith(f"{prefix}art/shapes/buildings/")
                    assert tex_vfs.endswith(".png")
                    assert (tmp_path / tex_vfs.removeprefix(prefix)).is_file(), tex_vfs

        # Fence atlas must have cutout alphaTest and doubleSided enabled
        fence_mat = doc["bld_atlas_fence"]
        assert fence_mat["alphaTest"] is True
        assert fence_mat["alphaRef"] == 128
        assert fence_mat["doubleSided"] is True

    def test_textures_are_deterministic_byte_for_byte(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        files_a = write_building_textures(dir_a, tex_size=64, atlas_size=256)
        files_b = write_building_textures(dir_b, tex_size=64, atlas_size=256)

        names_a = sorted(p.name for p in files_a)
        names_b = sorted(p.name for p in files_b)
        assert names_a == names_b
        for name in names_a:
            assert (dir_a / name).read_bytes() == (dir_b / name).read_bytes(), name

    def test_pbr_realism_no_cartoon_saturation_valid_normals_and_cutout(self, tmp_path: Path) -> None:
        shapes = tmp_path / "shapes"
        write_building_textures(shapes, tex_size=128, atlas_size=512)

        # 1. Tileable albedo maps must avoid saturated cartoon colors & extreme clipped blacks/whites
        for spec in BUILDING_MATERIALS.values():
            alb = _decode_png(shapes / f"{spec.texture_stem}_b.color.png").astype(np.float32)
            assert alb.ndim == 3 and alb.shape[2] == 3
            cmax = np.max(alb, axis=-1)
            cmin = np.min(alb, axis=-1)
            sat = np.where(cmax > 1.0, (cmax - cmin) / cmax, 0.0)
            assert float(np.mean(sat)) < 0.45, f"{spec.key} too saturated: {np.mean(sat):.3f}"
            assert 20.0 < float(np.mean(alb)) < 215.0, f"{spec.key} extreme luminance"

            # 2. Tangent-space normal maps must have valid unit-like +Z component (B >= 128)
            nm = _decode_png(shapes / f"{spec.relief_stem}_nm.normal.png").astype(np.float32)
            assert float(np.min(nm[..., 2])) >= 128.0, f"{spec.key} inverted normal Z"
            vecs = nm * (2.0 / 255.0) - 1.0
            norms = np.linalg.norm(vecs, axis=-1)
            assert float(np.min(norms)) > 0.90 and float(np.max(norms)) < 1.10

        # 3. Seamless periodicity check on tileable wall/roof surfaces (opposite borders match smoothly)
        for key in ("bld_brick_industrial", "bld_concrete_panel", "bld_wood_wall", "bld_roof_slate", "bld_roof_metal"):
            stem = BUILDING_MATERIALS[key].texture_stem
            alb = _decode_png(shapes / f"{stem}_b.color.png").astype(np.float32)
            # Check wrapped edges don't jump artificially compared to interior step
            x_edge_diff = float(np.mean(np.abs(alb[:, 0] - alb[:, -1])))
            x_mid_diff = float(np.mean(np.abs(alb[:, 1] - alb[:, 0])))
            assert x_edge_diff <= max(25.0, x_mid_diff * 3.5), f"{key} non-periodic X seam"

        # 4. Facade & strips atlases have low-roughness glass (< 0.20) and matte frames (> 0.70)
        for stem in ("t_bld_atlas_facade", "t_bld_atlas_strips"):
            atlas_r = _decode_png(shapes / f"{stem}_r.data.png").astype(np.float32) / 255.0
            assert float(np.min(atlas_r)) < 0.20, stem
            assert float(np.max(atlas_r)) > 0.70, stem

        # 5. Seamless horizontal periodicity on strips and fence atlases
        for stem in ("t_bld_atlas_strips", "t_bld_atlas_fence"):
            alb = _decode_png(shapes / f"{stem}_b.color.png").astype(np.float32)
            x_edge_diff = float(np.mean(np.abs(alb[:, 0] - alb[:, -1])))
            x_mid_diff = float(np.mean(np.abs(alb[:, 1] - alb[:, 0])))
            assert x_edge_diff <= max(25.0, x_mid_diff * 3.5), f"{stem} non-periodic X seam"

        # 6. Fence opacity map has both opaque pickets (255) and transparent gaps (0)
        fence_o = _decode_png(shapes / "t_bld_atlas_fence_o.data.png")
        assert int(np.min(fence_o)) == 0
        assert int(np.max(fence_o)) == 255
        assert np.all((fence_o == 0) | (fence_o == 255))

    def test_subset_textures_and_no_texture_mode(self, tmp_path: Path) -> None:
        subset_dir = tmp_path / "subset"
        written = write_building_textures(subset_dir, tex_size=64, atlas_size=256, materials=("bld_wood_sage",))
        names = {p.name for p in written}
        assert names == {
            "t_bld_wood_sage_b.color.png",
            "t_bld_wood_wall_nm.normal.png",
            "t_bld_wood_wall_r.data.png",
        }

        json_only = tmp_path / "json_only" / "main.materials.json"
        write_building_materials(json_only, "lvl", generate_textures=False)
        assert json_only.is_file()
        assert not (json_only.parent / "t_bld_brick_industrial_b.color.png").exists()

    def test_validation_extra_materials_check_passes(self, tmp_path: Path) -> None:
        from ivanovo2beam.validation.level import ValidationReport, _discover_extra_material_files

        level_dir = tmp_path / "test_lvl"
        shapes_dir = level_dir / "art" / "shapes" / "buildings"
        mat_path = shapes_dir / "main.materials.json"
        write_building_materials(mat_path, "test_lvl", tex_size=64, atlas_size=256)

        discovered = _discover_extra_material_files(level_dir)
        assert discovered == [mat_path]
        doc = json.loads(mat_path.read_text(encoding="utf-8"))
        prefix = "/levels/test_lvl/"
        for entry in doc.values():
            for val in entry["Stages"][0].values():
                if isinstance(val, str) and val.startswith(prefix):
                    assert (level_dir / val.removeprefix(prefix)).is_file(), val
        assert isinstance(ValidationReport(level_dir=level_dir), ValidationReport)

    def test_default_resolution_synthesis_builds_cleanly(self, tmp_path: Path) -> None:
        shapes = tmp_path / "full_res"
        written = write_building_textures(shapes)
        assert len(written) >= 30
        assert _decode_png(shapes / "t_bld_atlas_facade_b.color.png").shape == (2048, 2048, 3)
        assert _decode_png(shapes / "t_bld_atlas_strips_b.color.png").shape == (2048, 2048, 3)
        assert _decode_png(shapes / "t_bld_atlas_fence_b.color.png").shape == (2048, 1024, 3)
        assert _decode_png(shapes / "t_bld_brick_industrial_b.color.png").shape == (512, 512, 3)

    def test_softened_plinth_po2_diamonds_open_fence_cutouts_and_cyrillic_shop_signs(self, tmp_path: Path) -> None:
        shapes = tmp_path / "russian_city_tex"
        write_building_textures(shapes, tex_size=128, atlas_size=512)

        # 1. Softened weathered concrete plaster plinth (not heavy dark prison blocks)
        plinth = _decode_png(shapes / "t_bld_plinth_stone_b.color.png").astype(np.float32)
        assert 105.0 <= float(np.mean(plinth)) <= 165.0
        x_seam = float(np.mean(np.abs(plinth[:, 0] - plinth[:, -1])))
        assert x_seam < 20.0

        # 2. Fence bands: PO-2 is solid with faceted diamond contrast; wrought/yard/hedge have binary cutout gaps
        fence_alb = _decode_png(shapes / "t_bld_atlas_fence_b.color.png").astype(np.float32)
        fence_o = _decode_png(shapes / "t_bld_atlas_fence_o.data.png")
        fh = fence_o.shape[0]

        def _band_slice(key: str) -> tuple[int, int]:
            reg = get_atlas_region(key)
            # v=0 is bottom of texture, v=1 is top (row 0)
            r0 = max(0, int(round((1.0 - reg.v1) * fh)))
            r1 = min(fh, int(round((1.0 - reg.v0) * fh)))
            return r0, r1

        po2_r0, po2_r1 = _band_slice("fence_concrete_po2")
        po2_patch = fence_alb[po2_r0:po2_r1]
        assert float(np.std(po2_patch)) > 10.0  # crisp faceted diamond-panel shading
        assert int(np.min(fence_o[po2_r0:po2_r1])) == 255  # solid concrete slab

        for open_key in ("fence_wrought_picket", "fence_yard_railing", "fence_hedge"):
            r0, r1 = _band_slice(open_key)
            sub_o = fence_o[r0:r1]
            assert np.all((sub_o == 0) | (sub_o == 255)), open_key
            frac_solid = float(np.mean(sub_o == 255))
            assert 0.15 < frac_solid < 0.92, f"{open_key} cutout fraction out of range: {frac_solid:.3f}"

        # 3. Cyrillic shop fascia signboards have distinct colorful palettes & crisp text contrast
        fac_alb = _decode_png(shapes / "t_bld_atlas_facade_b.color.png").astype(np.float32)
        aw = fac_alb.shape[1]
        ah = fac_alb.shape[0]
        sign_means: list[tuple[float, float, float]] = []
        for skey in ("sign_shop_produkty", "sign_shop_apteka", "sign_shop_avtozapchasti", "sign_shop_pekarnya"):
            reg = get_atlas_region(skey)
            c0, c1 = int(round(reg.u0 * aw)), int(round(reg.u1 * aw))
            r0, r1 = int(round((1.0 - reg.v1) * ah)), int(round((1.0 - reg.v0) * ah))
            patch = fac_alb[r0:r1, c0:c1]
            assert float(np.std(patch)) > 18.0, f"{skey} lacks crisp lettering/border contrast"
            sign_means.append(tuple(float(np.mean(patch[..., ch])) for ch in range(3)))
        # Ensure palettes differ meaningfully between shops (e.g. green Apteka vs red Produkty vs blue Avtozapchasti)
        assert abs(sign_means[0][0] - sign_means[1][0]) > 25.0 or abs(sign_means[1][1] - sign_means[2][1]) > 25.0

    def test_atlas_stage0_single_layer_emissive_contract(self, tmp_path: Path) -> None:
        shapes_dir = tmp_path / "art" / "shapes" / "buildings"
        mat_path = shapes_dir / "main.materials.json"
        write_building_materials(mat_path, "test_em", tex_size=64, atlas_size=256)
        doc = json.loads(mat_path.read_text(encoding="utf-8"))
        prefix = "/levels/test_em/"
        for key in ("bld_atlas_facade", "bld_atlas_strips"):
            s0, s1 = doc[key]["Stages"][0], doc[key]["Stages"][1]
            assert s0["emissive"] is True
            assert s0["instanceEmissive"] is True
            assert "instanceBaseColor" not in s0
            assert s0["emissiveFactor"] == [1.0, 0.9, 0.72]
            assert s0["emissiveIntensityNits"] == pytest.approx(950.0)
            assert (tmp_path / s0["emissiveMap"].removeprefix(prefix)).is_file()
            assert s1 == {}

    def test_facade_albedo_clamped_and_diverse_roofs_present(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.materials import ALL_BUILDING_MATERIALS

        shapes = tmp_path / "art" / "shapes" / "buildings"
        extended_roofs = ("bld_roof_metal_blue", "bld_roof_graphite", "bld_roof_terracotta")
        for rkey in extended_roofs:
            assert rkey in ALL_BUILDING_MATERIALS

        facade_keys = (
            "bld_plaster_civic",
            "bld_concrete_panel",
            "bld_brick_industrial",
            "bld_brick_khrushchevka",
            "bld_brick_residential",
        )
        write_building_textures(shapes, tex_size=64, atlas_size=256, materials=(*facade_keys, *extended_roofs))
        for fkey in facade_keys:
            spec = ALL_BUILDING_MATERIALS[fkey]
            alb = _decode_png(shapes / f"{spec.texture_stem}_b.color.png").astype(np.float32) / 255.0
            assert float(np.max(alb)) <= 0.75, f"{fkey} albedo too bright: {float(np.max(alb)):.3f}"
        for rkey in extended_roofs:
            spec = ALL_BUILDING_MATERIALS[rkey]
            assert (shapes / f"{spec.texture_stem}_b.color.png").is_file()

    def test_church_plaster_and_muted_russian_roof_palette(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.materials import (
            ALL_BUILDING_MATERIALS,
            EXTENDED_ARCHITECTURAL_MATERIALS,
        )

        # Dedicated smooth whitewashed plaster lives outside core 20 BUILDING_MATERIALS
        assert len(BUILDING_MATERIALS) == 20
        assert "bld_church_plaster" not in BUILDING_MATERIALS
        assert "bld_church_plaster" in EXTENDED_ARCHITECTURAL_MATERIALS
        assert "bld_church_plaster" in ALL_BUILDING_MATERIALS

        roof_keys = (
            "bld_roof_terracotta",
            "bld_roof_metal_green",
            "bld_roof_metal_blue",
            "bld_roof_metal_red",
        )
        shapes = tmp_path / "church_roofs"
        write_building_textures(shapes, tex_size=128, atlas_size=256, materials=("bld_church_plaster", *roof_keys))

        # Verify church plaster is warm whitewash, low-contrast/smooth, and high-roughness matte
        cp_spec = ALL_BUILDING_MATERIALS["bld_church_plaster"]
        cp_alb = _decode_png(shapes / f"{cp_spec.texture_stem}_b.color.png").astype(np.float32)
        cp_rgh = _decode_png(shapes / f"{cp_spec.relief_stem}_r.data.png").astype(np.float32) / 255.0
        cp_mean = np.mean(cp_alb, axis=(0, 1))
        assert 208.0 <= float(cp_mean[0]) <= 224.0
        assert 204.0 <= float(cp_mean[1]) <= 220.0
        assert 195.0 <= float(cp_mean[2]) <= 212.0
        assert float(np.std(cp_alb)) < 8.0, "Church whitewash should be smooth with no window/stripe contrast"
        assert 0.78 <= float(np.mean(cp_rgh)) <= 0.90

        # Verify roof palette is muted weathered Russian tones (no neon/plastic saturation)
        for rkey in roof_keys:
            spec = ALL_BUILDING_MATERIALS[rkey]
            alb = _decode_png(shapes / f"{spec.texture_stem}_b.color.png").astype(np.float32)
            cmax = np.max(alb, axis=-1)
            cmin = np.min(alb, axis=-1)
            sat = np.where(cmax > 1.0, (cmax - cmin) / cmax, 0.0)
            mean_sat = float(np.mean(sat))
            assert mean_sat < 0.45, f"{rkey} too saturated: {mean_sat:.3f}"
            mean_rgb = np.mean(alb, axis=(0, 1))
            assert 45.0 <= float(np.mean(mean_rgb)) <= 120.0, f"{rkey} unexpected luminance: {mean_rgb}"


class TestPhotoPBR3DWindowsAndRetail:
    def test_pbr_arch_materials_v15_and_beamng_vfs_paths_exist(self, tmp_path: Path) -> None:
        import zipfile
        from ivanovo2beam.buildings.materials import PBR_ARCH_MATERIALS

        doc = build_building_materials_json("vs_test")
        assert len(PBR_ARCH_MATERIALS) >= 18

        # Collect VFS paths from BeamNG 0.41 content/assets/materials/*.zip if installed
        vfs_root = Path(r"F:\SteamLibrary\steamapps\common\BeamNG.drive\content\assets\materials")
        known_vfs: set[str] | None = None
        if vfs_root.is_dir():
            known_vfs = set()
            for zname in ("tileable.zip", "trim.zip", "atlas.zip"):
                zp = vfs_root / zname
                if zp.is_file():
                    with zipfile.ZipFile(zp, "r") as zf:
                        for name in zf.namelist():
                            known_vfs.add("/" + name.replace("\\", "/"))

        for key, spec in PBR_ARCH_MATERIALS.items():
            assert key in doc, f"missing {key} in main.materials.json"
            entry = doc[key]
            assert entry["version"] == 1.5
            s0 = entry["Stages"][0]
            # Physically calibrated sRGB wall albedo (never blown-out 0.95+ pure white)
            bcf = s0["baseColorFactor"]
            assert max(bcf[:3]) <= 0.82, f"{key} too bright: {bcf}"
            if known_vfs is not None:
                for slot in ("baseColorMap", "normalMap", "roughnessMap", "ambientOcclusionMap", "metallicMap", "opacityMap"):
                    if slot in s0:
                        assert s0[slot] in known_vfs, f"{key}.{slot} missing in BeamNG zips: {s0[slot]}"

    def test_glass_interiors_reflective_and_soft_night_glow_no_whiteout(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.materials import GLASS_INTERIOR_LIT_CELLS, GLASS_RESIDENTIAL_CELL_COUNT

        shapes = tmp_path / "art" / "shapes" / "buildings"
        mat_path = shapes / "main.materials.json"
        write_building_materials(mat_path, "vs_glass", tex_size=64, atlas_size=256)
        doc = json.loads(mat_path.read_text(encoding="utf-8"))

        entry = doc["bld_glass_interiors"]
        assert entry["dynamicCubemap"] is True
        s0 = entry["Stages"][0]
        assert s0["emissive"] is True
        assert s0["instanceEmissive"] is True
        assert "instanceBaseColor" not in s0
        assert s0["emissiveIntensityNits"] <= 150.0  # NEVER blinding 950-nit Minecraft sea lanterns!

        # Only 18-28% of residential apartments lit (3 / 12 = 25%)
        res_lit = [i for i in GLASS_INTERIOR_LIT_CELLS if i < GLASS_RESIDENTIAL_CELL_COUNT]
        assert 0.18 <= (len(res_lit) / GLASS_RESIDENTIAL_CELL_COUNT) <= 0.28

        rgh = _decode_png(shapes / "t_bld_glass_interiors_r.data.png").astype(np.float32) / 255.0
        assert float(np.median(rgh)) < 0.12, "glass must be reflective (low roughness)"

        em = _decode_png(shapes / "t_bld_glass_interiors_e.color.png")
        assert int(np.min(em)) == 0
        assert 90 <= int(np.max(em)) <= 175, f"glass emissive must be soft warm glow, got max={int(np.max(em))}"

    def test_lod0_constructivist_has_3d_recessed_windows_plaque_and_storefronts(self, tmp_path: Path) -> None:
        from ivanovo2beam.buildings.footprints import BuildingFootprint
        from ivanovo2beam.buildings.grammar import classify_building_grammar
        from ivanovo2beam.buildings.materials import write_address_plaque_atlas, write_shop_signs_v2_atlas
        from ivanovo2beam.buildings.mesh import build_procedural_building_mesh

        ring = np.array(
            [[-15.0, -7.0], [15.0, -7.0], [15.0, 7.0], [-15.0, 7.0], [-15.0, -7.0]],
            dtype=np.float64,
        )
        fp = BuildingFootprint(
            88559633,
            ring,
            "commercial",
            18.0,
            6.0,
            "Огонёк",
            420.0,
            "levels",
            tags={
                "building:architecture": "constructivism",
                "addr:street": "Шереметевский проспект",
                "addr:housenumber": "1",
                "heritage": "6",
                "amenity": "restaurant",
            },
        )
        gram = classify_building_grammar(fp)
        assert gram.pbr_wall_material == "bld_pbr_plaster_grey"
        assert gram.pbr_frame_style == "dark"
        assert gram.addr_street == "Шереметевский проспект"
        assert gram.addr_housenumber == "1"

        mesh = build_procedural_building_mesh(ring, grammar=gram, height_m=18.0, lod=0, plaque_slot_idx=0, shop_sign_slot_idx=0)
        mats = set(mesh.unique_materials())
        assert "bld_pbr_plaster_grey" in mats
        assert "bld_pbr_plinth_dark" in mats
        assert "bld_pbr_frame_dark" in mats
        assert "bld_glass_interiors" in mats
        assert "bld_shop_signs_v2" in mats
        assert "bld_plaque_atlas" in mats

        # Verify glass panes are ACTUALLY 3D recessed >= 0.18 m behind outer wall plane (y = -7.0 / +7.0)
        glass_ys = [
            abs(mesh.positions[vi][1])
            for tri, mat in zip(mesh.triangles, mesh.triangle_materials)
            if mat == "bld_glass_interiors"
            for vi, _ni in tri
        ]
        assert glass_ys and max(glass_ys) <= 7.0 - 0.18, f"Expected >=0.18m recessed glass, got max |y|={max(glass_ys):.3f}"

        # Dynamic OSM enamel plaque & modern retail fascia sign atlases render cleanly
        p_files = write_address_plaque_atlas(tmp_path, [("Шереметевский проспект", "1")], atlas_size=512)
        s_files = write_shop_signs_v2_atlas(tmp_path, ["ОГОНЁК", "КОФЕЙНЯ"], atlas_size=512)
        assert len(p_files) == 4 and all(p.is_file() for p in p_files)
        assert len(s_files) == 4 and all(p.is_file() for p in s_files)
