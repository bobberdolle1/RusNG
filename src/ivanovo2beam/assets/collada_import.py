"""Pure-Python COLLADA 1.4.1 / 1.5.0 importer producing canonical :class:`ExternalAssetIR`.

Normalizes ``<up_axis>`` (``Y_UP``, ``Z_UP``, ``X_UP``) and ``<unit meter>``
to canonical Z-up metres, applies nested scene-node transforms, resolves
materials/textures from ``<library_materials>`` / ``<library_effects>`` /
``<library_images>``, and separates ``Colmesh*`` nodes into ``collision_submeshes``.
"""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from ivanovo2beam.assets.ir import (
    ExternalAssetIR,
    MaterialIR,
    MeshSubPartIR,
    transform_normals_y_up_to_z_up,
    transform_positions_y_up_to_z_up,
)


class ColladaImportError(ValueError):
    """Raised when a COLLADA ``.dae`` document is invalid or unsupported."""


def _local_tag(elem: ET.Element) -> str:
    tag = elem.tag
    return tag.split("}", 1)[1] if "}" in tag else tag


def _find_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in elem if _local_tag(c) == name]


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for c in elem:
        if _local_tag(c) == name:
            return c
    return None


def _find_all(elem: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in elem.iter() if _local_tag(c) == name]


def _sanitize_id(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
    return slug or "dae_mat"


def _resolve_image_ref(dae_dir: Path, raw_uri: str) -> Path | None:
    uri = raw_uri.strip()
    if not uri:
        return None
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        p = Path(unquote(parsed.path.lstrip("/") if len(parsed.path) > 2 and parsed.path[2] == ":" else parsed.path))
        return p
    norm = unquote(uri).replace("\\", "/")
    cand = (dae_dir / norm).resolve()
    if cand.is_file():
        return cand
    base = Path(norm).name
    for probe in (dae_dir / base, dae_dir / "textures" / base, dae_dir.parent / "textures" / base):
        if probe.is_file():
            return probe.resolve()
    return dae_dir / norm


def _node_local_matrix(node: ET.Element) -> np.ndarray:
    """Compose all COLLADA transform elements on ``node`` into a 4x4 matrix."""
    mat = np.eye(4, dtype=np.float64)
    for child in node:
        tag = _local_tag(child)
        vals = [float(t) for t in (child.text or "").split()]
        if tag == "matrix" and len(vals) == 16:
            m = np.asarray(vals, dtype=np.float64).reshape((4, 4))
            mat = mat @ m
        elif tag == "translate" and len(vals) >= 3:
            t = np.eye(4, dtype=np.float64)
            t[:3, 3] = vals[:3]
            mat = mat @ t
        elif tag == "scale" and len(vals) >= 3:
            s = np.eye(4, dtype=np.float64)
            s[0, 0], s[1, 1], s[2, 2] = vals[0], vals[1], vals[2]
            mat = mat @ s
        elif tag == "rotate" and len(vals) >= 4:
            ax, ay, az, deg = vals[0], vals[1], vals[2], vals[3]
            alen = math.sqrt(ax * ax + ay * ay + az * az)
            if alen > 1e-12:
                ux, uy, uz = ax / alen, ay / alen, az / alen
                rad = math.radians(deg)
                c, s = math.cos(rad), math.sin(rad)
                oc = 1.0 - c
                r = np.array(
                    [
                        [c + ux * ux * oc, ux * uy * oc - uz * s, ux * uz * oc + uy * s, 0.0],
                        [uy * ux * oc + uz * s, c + uy * uy * oc, uy * uz * oc - ux * s, 0.0],
                        [uz * ux * oc - uy * s, uz * uy * oc + ux * s, c + uz * uz * oc, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                mat = mat @ r
    return mat


def _parse_materials_and_effects(
    root: ET.Element,
    dae_dir: Path,
    *,
    emissive_lit_suffix: str,
) -> dict[str, MaterialIR]:
    images: dict[str, Path] = {}
    for lib_img in _find_children(root, "library_images"):
        for img in _find_children(lib_img, "image"):
            iid = img.attrib.get("id", "")
            init_from = _find_child(img, "init_from")
            if iid and init_from is not None and init_from.text:
                resolved = _resolve_image_ref(dae_dir, init_from.text)
                if resolved is not None:
                    images[iid] = resolved

    effects: dict[str, dict[str, Any]] = {}
    for lib_eff in _find_children(root, "library_effects"):
        for eff in _find_children(lib_eff, "effect"):
            eid = eff.attrib.get("id", "")
            if not eid:
                continue
            samplers: dict[str, str] = {}
            surfaces: dict[str, str] = {}
            for np_elem in _find_all(eff, "newparam"):
                sid = np_elem.attrib.get("sid", "")
                surf = _find_child(np_elem, "surface")
                if surf is not None:
                    inf = _find_child(surf, "init_from")
                    if inf is not None and inf.text:
                        surfaces[sid] = inf.text.strip()
                samp = _find_child(np_elem, "sampler2D")
                if samp is not None:
                    src = _find_child(samp, "source")
                    if src is not None and src.text:
                        samplers[sid] = src.text.strip()

            def _resolve_tex(tex_elem: ET.Element | None) -> Path | None:
                if tex_elem is None:
                    return None
                tex_id = tex_elem.attrib.get("texture", "")
                if tex_id in images:
                    return images[tex_id]
                surf_id = samplers.get(tex_id, tex_id)
                img_id = surfaces.get(surf_id, surf_id)
                return images.get(img_id)

            diffuse_color = (0.75, 0.75, 0.75, 1.0)
            emissive_color = (0.0, 0.0, 0.0)
            albedo_path: Path | None = None
            lit_path: Path | None = None
            normal_path: Path | None = None

            for shader_tag in ("lambert", "phong", "blinn", "constant"):
                for sh in _find_all(eff, shader_tag):
                    diff = _find_child(sh, "diffuse")
                    if diff is not None:
                        tex = _find_child(diff, "texture")
                        if tex is not None:
                            albedo_path = _resolve_tex(tex)
                        col = _find_child(diff, "color")
                        if col is not None and col.text:
                            vals = [float(x) for x in col.text.split()]
                            if len(vals) >= 3:
                                diffuse_color = (vals[0], vals[1], vals[2], vals[3] if len(vals) > 3 else 1.0)
                    emis = _find_child(sh, "emission")
                    if emis is not None:
                        etex = _find_child(emis, "texture")
                        if etex is not None:
                            lit_path = _resolve_tex(etex)
                        ecol = _find_child(emis, "color")
                        if ecol is not None and ecol.text:
                            vals = [float(x) for x in ecol.text.split()]
                            if len(vals) >= 3:
                                emissive_color = (vals[0], vals[1], vals[2])

            for bump in _find_all(eff, "bump"):
                btex = _find_child(bump, "texture")
                if btex is not None:
                    normal_path = _resolve_tex(btex)

            if lit_path is None and albedo_path is not None and emissive_lit_suffix:
                lit_cand = albedo_path.with_name(f"{albedo_path.stem}{emissive_lit_suffix}{albedo_path.suffix}")
                if lit_cand.is_file():
                    lit_path = lit_cand

            effects[eid] = {
                "albedo_path": albedo_path,
                "lit_path": lit_path,
                "normal_path": normal_path,
                "diffuse_color": diffuse_color,
                "emissive_color": (1.0, 1.0, 1.0) if lit_path is not None else emissive_color,
            }

    materials: dict[str, MaterialIR] = {}
    for lib_mat in _find_children(root, "library_materials"):
        for mat in _find_children(lib_mat, "material"):
            mid = mat.attrib.get("id", "") or mat.attrib.get("name", "")
            mname = mat.attrib.get("name", "") or mid
            inst_eff = _find_child(mat, "instance_effect")
            eff_url = inst_eff.attrib.get("url", "").lstrip("#") if inst_eff is not None else ""
            edata = effects.get(eff_url, {})
            mat_ir = MaterialIR(
                name=mname,
                albedo_path=edata.get("albedo_path"),
                lit_emissive_path=edata.get("lit_path"),
                normal_path=edata.get("normal_path"),
                base_color_factor=edata.get("diffuse_color", (0.75, 0.75, 0.75, 1.0)),
                emissive_factor=edata.get("emissive_color", (0.0, 0.0, 0.0)),
                ac_shader="ksPerPixelNM" if edata.get("normal_path") else "ksPerPixel",
            )
            if mid:
                materials[mid] = mat_ir
            if mname:
                materials[mname] = mat_ir
    return materials


def _parse_float_sources(mesh_elem: ET.Element) -> tuple[dict[str, np.ndarray], dict[str, dict[str, str]]]:
    sources: dict[str, np.ndarray] = {}
    for src in _find_children(mesh_elem, "source"):
        sid = src.attrib.get("id", "")
        fa = _find_child(src, "float_array")
        if not sid or fa is None:
            continue
        tech = _find_child(src, "technique_common")
        acc = _find_child(tech, "accessor") if tech is not None else None
        stride = int(acc.attrib.get("stride", "3")) if acc is not None else 3
        vals = np.fromstring(fa.text or "", dtype=np.float64, sep=" ")
        if stride > 0 and vals.size >= stride:
            rows = vals.size // stride
            sources[sid] = vals[: rows * stride].reshape((rows, stride))
        else:
            sources[sid] = np.zeros((0, max(1, stride)), dtype=np.float64)

    vertices_map: dict[str, dict[str, str]] = {}
    for verts in _find_children(mesh_elem, "vertices"):
        vid = verts.attrib.get("id", "")
        vmap: dict[str, str] = {}
        for inp in _find_children(verts, "input"):
            sem = inp.attrib.get("semantic", "")
            src_ref = inp.attrib.get("source", "").lstrip("#")
            if sem and src_ref:
                vmap[sem] = src_ref
        if vid:
            vertices_map[vid] = vmap
    return sources, vertices_map


def _parse_primitive_block(
    prim: ET.Element,
    sources: dict[str, np.ndarray],
    vertices_map: dict[str, dict[str, str]],
    *,
    is_polylist: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None:
    inputs = _find_children(prim, "input")
    if not inputs:
        return None
    offsets: list[int] = []
    pos_src_id = ""
    norm_src_id = ""
    uv_src_id = ""
    pos_off = norm_off = uv_off = -1

    for inp in inputs:
        sem = inp.attrib.get("semantic", "")
        src_ref = inp.attrib.get("source", "").lstrip("#")
        off = int(inp.attrib.get("offset", "0"))
        offsets.append(off)
        if sem == "VERTEX":
            vmap = vertices_map.get(src_ref, {})
            pos_src_id = vmap.get("POSITION", src_ref)
            pos_off = off
            if "NORMAL" in vmap and norm_off < 0:
                norm_src_id = vmap["NORMAL"]
                norm_off = off
            if "TEXCOORD" in vmap and uv_off < 0:
                uv_src_id = vmap["TEXCOORD"]
                uv_off = off
        elif sem == "POSITION":
            pos_src_id = src_ref
            pos_off = off
        elif sem == "NORMAL" and norm_off < 0:
            norm_src_id = src_ref
            norm_off = off
        elif sem == "TEXCOORD" and uv_off < 0:
            uv_src_id = src_ref
            uv_off = off

    if pos_off < 0 or pos_src_id not in sources:
        return None
    stride = max(offsets) + 1
    p_elem = _find_child(prim, "p")
    if p_elem is None or not p_elem.text:
        return None
    p_vals = np.fromstring(p_elem.text, dtype=np.int64, sep=" ")
    if p_vals.size < 3 * stride:
        return None

    pos_arr = sources[pos_src_id][:, :3]
    norm_arr = sources[norm_src_id][:, :3] if norm_src_id in sources else None
    uv_arr = sources[uv_src_id][:, :2] if uv_src_id in sources else None

    if is_polylist:
        vc_elem = _find_child(prim, "vcount")
        if vc_elem is None or not vc_elem.text:
            return None
        vcounts = [int(x) for x in vc_elem.text.split()]
        tri_tuples: list[tuple[int, int, int]] = []
        cursor = 0
        for vc in vcounts:
            if cursor + vc * stride > p_vals.size:
                break
            poly_corners = [tuple(int(p_vals[cursor + i * stride + k]) for k in range(stride)) for i in range(vc)]
            cursor += vc * stride
            for i in range(1, vc - 1):
                c0, c1, c2 = poly_corners[0], poly_corners[i], poly_corners[i + 1]
                tri_tuples.extend([c0, c1, c2])  # type: ignore[arg-type]
        if not tri_tuples:
            return None
        corner_rows = np.asarray(tri_tuples, dtype=np.int64)
    else:
        usable = (p_vals.size // (3 * stride)) * (3 * stride)
        corner_rows = p_vals[:usable].reshape((-1, stride))

    # Deduplicate (pos_idx, norm_idx, uv_idx)
    n_corners = corner_rows.shape[0]
    p_idx = corner_rows[:, pos_off]
    n_idx = corner_rows[:, norm_off] if norm_off >= 0 else np.zeros(n_corners, dtype=np.int64)
    u_idx = corner_rows[:, uv_off] if uv_off >= 0 else np.zeros(n_corners, dtype=np.int64)

    keys = np.column_stack((p_idx, n_idx, u_idx))
    uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
    tri_indices = inv.reshape((-1, 3)).astype(np.int32)

    valid_tri = (
        (tri_indices[:, 0] != tri_indices[:, 1])
        & (tri_indices[:, 1] != tri_indices[:, 2])
        & (tri_indices[:, 2] != tri_indices[:, 0])
    )
    tri_indices = tri_indices[valid_tri]
    if tri_indices.shape[0] == 0:
        return None

    out_pos = pos_arr[np.clip(uniq_keys[:, 0], 0, len(pos_arr) - 1)]
    if norm_arr is not None and len(norm_arr) > 0:
        out_norm = norm_arr[np.clip(uniq_keys[:, 1], 0, len(norm_arr) - 1)]
    else:
        out_norm = np.tile(np.array([0.0, 0.0, 1.0]), (len(uniq_keys), 1))
    if uv_arr is not None and len(uv_arr) > 0:
        out_uv = uv_arr[np.clip(uniq_keys[:, 2], 0, len(uv_arr) - 1)]
    else:
        out_uv = np.zeros((len(uniq_keys), 2), dtype=np.float64)

    mat_sym = prim.attrib.get("material", "default")
    return out_pos, out_norm, out_uv, tri_indices, mat_sym


def parse_collada_dae(
    path: str | Path,
    *,
    asset_id: str | None = None,
    emissive_lit_suffix: str = "_LIT",
) -> ExternalAssetIR:
    """Import a COLLADA 1.4.1 / 1.5.0 ``.dae`` file into canonical :class:`ExternalAssetIR`."""
    dae_path = Path(path)
    if not dae_path.is_file():
        raise FileNotFoundError(f"COLLADA file not found: {dae_path}")

    raw_bytes = dae_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise ColladaImportError(f"{dae_path}: malformed XML: {exc}") from exc

    aid = asset_id or _sanitize_id(dae_path.stem)
    up_axis = "Y_UP"
    unit_meter = 1.0
    asset_elem = _find_child(root, "asset")
    if asset_elem is not None:
        up_elem = _find_child(asset_elem, "up_axis")
        if up_elem is not None and up_elem.text:
            up_axis = up_elem.text.strip().upper()
        unit_elem = _find_child(asset_elem, "unit")
        if unit_elem is not None and "meter" in unit_elem.attrib:
            unit_meter = float(unit_elem.attrib["meter"])

    mat_table = _parse_materials_and_effects(
        root, dae_path.parent, emissive_lit_suffix=emissive_lit_suffix
    )

    geometries: dict[str, ET.Element] = {}
    for lib_geom in _find_children(root, "library_geometries"):
        for geom in _find_children(lib_geom, "geometry"):
            gid = geom.attrib.get("id", "")
            if gid:
                geometries[gid] = geom

    # Walk visual scenes to collect (geometry_id, world_4x4, symbol_map, node_name)
    instances: list[tuple[str, np.ndarray, dict[str, str], str]] = []

    def _walk_node(node: ET.Element, parent_mat: np.ndarray) -> None:
        nname = node.attrib.get("name", "") or node.attrib.get("id", "")
        local_mat = parent_mat @ _node_local_matrix(node)
        if nname.lower().startswith("nulldetail"):
            return
        for inst in _find_children(node, "instance_geometry"):
            g_url = inst.attrib.get("url", "").lstrip("#")
            sym_map: dict[str, str] = {}
            bind = _find_child(inst, "bind_material")
            if bind is not None:
                for im in _find_all(bind, "instance_material"):
                    sym = im.attrib.get("symbol", "")
                    tgt = im.attrib.get("target", "").lstrip("#")
                    if sym and tgt:
                        sym_map[sym] = tgt
            if g_url in geometries:
                instances.append((g_url, local_mat, sym_map, nname))
        for child_node in _find_children(node, "node"):
            _walk_node(child_node, local_mat)

    for lib_vs in _find_children(root, "library_visual_scenes"):
        for vs in _find_children(lib_vs, "visual_scene"):
            for top_node in _find_children(vs, "node"):
                _walk_node(top_node, np.eye(4, dtype=np.float64))

    if not instances:
        # Fallback if no visual_scene: instantiate all geometries with identity
        for gid in geometries:
            instances.append((gid, np.eye(4, dtype=np.float64), {}, gid))

    # If multiple detail_* LOD nodes exist, keep only highest detail LOD for visual import
    detail_re = re.compile(r"^detail_.*_(\d+)$", re.IGNORECASE)
    detail_nums = []
    for _, _, _, nname in instances:
        m = detail_re.match(nname)
        if m:
            detail_nums.append(int(m.group(1)))
    max_detail_px = max(detail_nums) if detail_nums else None

    visual_subs: list[MeshSubPartIR] = []
    col_subs: list[MeshSubPartIR] = []
    used_materials: dict[str, MaterialIR] = {}

    for inst_idx, (gid, xform, sym_map, nname) in enumerate(instances):
        m = detail_re.match(nname)
        if max_detail_px is not None and m is not None and int(m.group(1)) < max_detail_px:
            continue
        is_col = "colmesh" in nname.lower() or "colmesh" in gid.lower()
        geom = geometries[gid]
        mesh_elem = _find_child(geom, "mesh")
        if mesh_elem is None:
            continue
        sources, vertices_map = _parse_float_sources(mesh_elem)
        norm_xform = np.linalg.inv(xform[:3, :3]).T if abs(np.linalg.det(xform[:3, :3])) > 1e-12 else np.eye(3)

        prim_blocks: list[tuple[ET.Element, bool]] = [
            (el, False) for el in _find_children(mesh_elem, "triangles")
        ] + [(el, True) for el in _find_children(mesh_elem, "polylist")]

        for p_i, (prim, is_poly) in enumerate(prim_blocks):
            parsed = _parse_primitive_block(prim, sources, vertices_map, is_polylist=is_poly)
            if parsed is None:
                continue
            raw_pos, raw_norm, raw_uv, tri_idx, mat_sym = parsed
            hom = np.column_stack((raw_pos, np.ones(raw_pos.shape[0], dtype=np.float64)))
            pos_world = (hom @ xform.T)[:, :3] * unit_meter
            norm_world = raw_norm @ norm_xform.T

            if up_axis == "Y_UP":
                pos_zup = transform_positions_y_up_to_z_up(pos_world)
                norm_zup = transform_normals_y_up_to_z_up(norm_world)
            elif up_axis == "X_UP":
                pos_zup = np.column_stack((-pos_world[:, 2], pos_world[:, 1], pos_world[:, 0]))
                norm_zup = np.column_stack((-norm_world[:, 2], norm_world[:, 1], norm_world[:, 0]))
            else:
                pos_zup = pos_world
                lens = np.linalg.norm(norm_world, axis=-1, keepdims=True)
                norm_zup = np.where(lens > 1e-12, norm_world / np.where(lens > 1e-12, lens, 1.0), norm_world)

            if is_col:
                col_subs.append(
                    MeshSubPartIR(
                        name=f"{aid}_col_{inst_idx}_{p_i}",
                        material_name="colmesh",
                        positions=pos_zup,
                        normals=norm_zup,
                        uvs=raw_uv,
                        indices=tri_idx,
                        is_collision=True,
                    )
                )
                continue

            resolved_mat_id = sym_map.get(mat_sym, mat_sym)
            src_mat = mat_table.get(resolved_mat_id) or mat_table.get(mat_sym)
            mat_name = _sanitize_id(f"{aid}_{src_mat.name if src_mat else resolved_mat_id}")
            if mat_name not in used_materials:
                if src_mat is not None:
                    used_materials[mat_name] = MaterialIR(
                        name=mat_name,
                        albedo_path=src_mat.albedo_path,
                        lit_emissive_path=src_mat.lit_emissive_path,
                        normal_path=src_mat.normal_path,
                        base_color_factor=src_mat.base_color_factor,
                        emissive_factor=src_mat.emissive_factor,
                        ac_shader=src_mat.ac_shader,
                    )
                else:
                    used_materials[mat_name] = MaterialIR(name=mat_name)

            visual_subs.append(
                MeshSubPartIR(
                    name=f"{aid}_{inst_idx}_{p_i}",
                    material_name=mat_name,
                    positions=pos_zup,
                    normals=norm_zup,
                    uvs=raw_uv,
                    indices=tri_idx,
                    is_collision=False,
                )
            )

    if not visual_subs:
        raise ColladaImportError(f"{dae_path}: no visual triangle geometry found")

    ir = ExternalAssetIR(
        asset_id=aid,
        source_path=dae_path,
        source_format="dae",
        source_sha256=sha256,
        up_axis_source=up_axis,
        materials=used_materials,
        submeshes=visual_subs,
        collision_submeshes=col_subs,
        metadata={"unit_meter": unit_meter, "instance_count": len(instances)},
    )
    ir.recompute_bounds()
    return ir
