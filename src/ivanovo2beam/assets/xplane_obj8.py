"""Pure-Python X-Plane OBJ8 (``I 800 OBJ``) and DSF text placement importer.

Parses X-Plane 8..12 ``.obj`` meshes (``VT``, ``IDX``, ``IDX10``, ``TRIS``,
``TEXTURE``, ``TEXTURE_LIT``, ``TEXTURE_NORMAL``, ``TEXTURE_DRAPED``,
``ATTR_LOD``, ``ATTR_draw_disable``, ``ATTR_hard``, ``ATTR_no_cull``,
``ATTR_no_blend``, ``LIGHTS``/``VLIGHT``) and converts Y-up geometry to canonical
Z-up :class:`ExternalAssetIR` using the ``det = +1`` transform
``(x, y, z)_OBJ8 -> (x, -z, y)_Z_up``.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ivanovo2beam.assets.ir import (
    ExternalAssetIR,
    MaterialIR,
    MeshSubPartIR,
    transform_normals_y_up_to_z_up,
    transform_positions_y_up_to_z_up,
)


class XPlaneObj8Error(ValueError):
    """Raised when an X-Plane OBJ8 or DSF text file cannot be parsed."""


@dataclass(frozen=True, slots=True)
class DsfObjectPlacement:
    """One ``OBJECT`` placement entry parsed from a text DSF file."""

    def_index: int
    resource_path: str
    lon_deg: float
    lat_deg: float
    heading_cw_deg: float


def _resolve_texture_ref(obj_dir: Path, raw_ref: str) -> Path | None:
    cleaned = raw_ref.strip().strip('"').strip("'")
    if not cleaned:
        return None
    norm = cleaned.replace("\\", "/")
    candidate = (obj_dir / norm).resolve()
    if candidate.is_file():
        return candidate
    # Fallback: try basename in same directory or sibling textures/
    base = Path(norm).name
    for probe in (obj_dir / base, obj_dir.parent / "textures" / base):
        if probe.is_file():
            return probe.resolve()
    # Keep unresolved path for diagnostics/manifest tracking
    return obj_dir / norm


def _sanitize_mat_name(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
    return slug or "obj8_mat"


def parse_xplane_obj8(
    path: str | Path,
    *,
    asset_id: str | None = None,
    emissive_lit_suffix: str = "_LIT",
) -> ExternalAssetIR:
    """Parse an X-Plane OBJ8 ``.obj`` file into canonical :class:`ExternalAssetIR`."""
    obj_path = Path(path)
    if not obj_path.is_file():
        raise FileNotFoundError(f"X-Plane OBJ8 file not found: {obj_path}")

    raw_bytes = obj_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    # Validate header: I/A 800 OBJ
    header_tokens: list[str] = []
    body_start = 0
    for idx_line, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        header_tokens.append(s.split()[0])
        if len(header_tokens) == 3:
            body_start = idx_line + 1
            break
    if len(header_tokens) < 3 or header_tokens[0] not in {"I", "A"} or header_tokens[1] != "800" or header_tokens[2] != "OBJ":
        raise XPlaneObj8Error(f"{obj_path}: expected X-Plane OBJ8 header (I/A 800 OBJ), got {header_tokens!r}")

    aid = asset_id or _sanitize_mat_name(obj_path.stem)
    obj_dir = obj_path.parent

    tex_albedo: Path | None = None
    tex_draped: Path | None = None
    tex_lit: Path | None = None
    tex_normal: Path | None = None

    vt_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    indices: list[int] = []

    # State machine
    draw_disable = False
    hard = False
    double_sided = False
    alpha_test = False
    alpha_ref = 128
    lod_range: tuple[float, float] | None = None
    lights: list[dict[str, Any]] = []

    tris_blocks: list[tuple[int, int, bool, bool, bool, tuple[float, float] | None]] = []

    for line in lines[body_start:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        cmd = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "VT":
            vals = rest.split()
            if len(vals) >= 8:
                vt_rows.append(
                    (
                        float(vals[0]),
                        float(vals[1]),
                        float(vals[2]),
                        float(vals[3]),
                        float(vals[4]),
                        float(vals[5]),
                        float(vals[6]),
                        float(vals[7]),
                    )
                )
        elif cmd in {"IDX10", "IDX"}:
            for tok in rest.split():
                indices.append(int(tok))
        elif cmd == "TRIS":
            toks = rest.split()
            if len(toks) >= 2:
                offset = int(toks[0])
                count = int(toks[1])
                if count >= 3:
                    tris_blocks.append((offset, count, draw_disable, double_sided, alpha_test, lod_range))
        elif cmd == "TEXTURE":
            resolved = _resolve_texture_ref(obj_dir, rest)
            if resolved is not None:
                tex_albedo = resolved
        elif cmd == "TEXTURE_DRAPED":
            resolved = _resolve_texture_ref(obj_dir, rest)
            if resolved is not None:
                tex_draped = resolved
        elif cmd == "TEXTURE_LIT":
            resolved = _resolve_texture_ref(obj_dir, rest)
            if resolved is not None:
                tex_lit = resolved
        elif cmd == "TEXTURE_NORMAL":
            resolved = _resolve_texture_ref(obj_dir, rest)
            if resolved is not None:
                tex_normal = resolved
        elif cmd == "ATTR_draw_disable":
            draw_disable = True
        elif cmd == "ATTR_draw_enable":
            draw_disable = False
        elif cmd == "ATTR_hard":
            hard = True
        elif cmd == "ATTR_no_hard":
            hard = False
        elif cmd == "ATTR_no_cull":
            double_sided = True
        elif cmd == "ATTR_cull":
            double_sided = False
        elif cmd in {"ATTR_no_blend", "GLOBAL_no_blend"}:
            alpha_test = True
            if rest:
                try:
                    alpha_ref = max(0, min(255, round(float(rest.split()[0]) * 255.0)))
                except ValueError:
                    pass
        elif cmd == "ATTR_blend":
            alpha_test = False
        elif cmd == "ATTR_LOD":
            toks = rest.split()
            if len(toks) >= 2:
                lod_range = (float(toks[0]), float(toks[1]))
        elif cmd in {"VLIGHT", "LIGHTS", "LIGHT_NAMED"}:
            lights.append({"cmd": cmd, "args": rest})

    if not vt_rows or not tris_blocks:
        raise XPlaneObj8Error(f"{obj_path}: OBJ8 contains no VT vertices or TRIS geometry")

    vt_arr = np.asarray(vt_rows, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int32)
    pos_zup = transform_positions_y_up_to_z_up(vt_arr[:, 0:3])
    norm_zup = transform_normals_y_up_to_z_up(vt_arr[:, 3:6])
    uvs = vt_arr[:, 6:8].copy()

    eff_albedo = tex_albedo or tex_draped
    if tex_lit is None and eff_albedo is not None and emissive_lit_suffix:
        lit_cand = eff_albedo.with_name(f"{eff_albedo.stem}{emissive_lit_suffix}{eff_albedo.suffix}")
        if lit_cand.is_file():
            tex_lit = lit_cand

    base_mat_name = _sanitize_mat_name(f"{aid}_{eff_albedo.stem}" if eff_albedo else f"{aid}_mat")
    materials: dict[str, MaterialIR] = {}

    # Filter visual blocks to primary LOD if multiple ATTR_LOD bands exist
    visual_lods = [blk[5] for blk in tris_blocks if not blk[2] and blk[5] is not None]
    min_lod_near = min((lr[0] for lr in visual_lods), default=None)

    visual_subs: list[MeshSubPartIR] = []
    col_subs: list[MeshSubPartIR] = []

    for b_idx, (offset, count, is_draw_disabled, is_ds, is_at, lr) in enumerate(tris_blocks):
        if not is_draw_disabled and min_lod_near is not None and lr is not None and lr[0] > min_lod_near + 1e-3:
            # Skip secondary coarse OBJ8 ATTR_LOD blocks; our pipeline builds clean Torque3D LODs
            continue
        end = min(offset + count, len(idx_arr))
        usable = ((end - offset) // 3) * 3
        if usable < 3:
            continue
        tri_idx = idx_arr[offset : offset + usable].reshape((-1, 3))
        valid_tri = (
            (tri_idx[:, 0] >= 0)
            & (tri_idx[:, 1] >= 0)
            & (tri_idx[:, 2] >= 0)
            & (tri_idx[:, 0] < len(pos_zup))
            & (tri_idx[:, 1] < len(pos_zup))
            & (tri_idx[:, 2] < len(pos_zup))
            & (tri_idx[:, 0] != tri_idx[:, 1])
            & (tri_idx[:, 1] != tri_idx[:, 2])
            & (tri_idx[:, 2] != tri_idx[:, 0])
        )
        tri_idx = tri_idx[valid_tri]
        if tri_idx.shape[0] == 0:
            continue

        # Re-index local slice compactly
        used_verts, compact_inv = np.unique(tri_idx.ravel(), return_inverse=True)
        local_idx = compact_inv.reshape((-1, 3)).astype(np.int32)
        local_pos = pos_zup[used_verts]
        local_norm = norm_zup[used_verts]
        local_uv = uvs[used_verts]

        if is_draw_disabled:
            col_subs.append(
                MeshSubPartIR(
                    name=f"{aid}_col_{b_idx}",
                    material_name="colmesh",
                    positions=local_pos,
                    normals=local_norm,
                    uvs=local_uv,
                    indices=local_idx,
                    is_collision=True,
                )
            )
            continue

        mat_key = f"{base_mat_name}_cutout" if is_at else base_mat_name
        if mat_key not in materials:
            materials[mat_key] = MaterialIR(
                name=mat_key,
                albedo_path=eff_albedo,
                lit_emissive_path=tex_lit,
                normal_path=tex_normal,
                emissive_factor=(1.0, 1.0, 1.0) if tex_lit is not None else (0.0, 0.0, 0.0),
                alpha_test=is_at,
                alpha_ref=alpha_ref,
                double_sided=is_ds,
                ac_shader="ksPerPixelAT" if is_at else ("ksPerPixelNM" if tex_normal else "ksPerPixel"),
            )

        visual_subs.append(
            MeshSubPartIR(
                name=f"{aid}_tris_{b_idx}",
                material_name=mat_key,
                positions=local_pos,
                normals=local_norm,
                uvs=local_uv,
                indices=local_idx,
                is_collision=False,
                double_sided=is_ds,
                lod_min_m=lr[0] if lr else None,
                lod_max_m=lr[1] if lr else None,
            )
        )

    # Real-world exporter quirk (e.g. UUBI terminal.obj): all TRIS follow ATTR_draw_disable
    # even though TEXTURE / TEXTURE_LIT are declared. Promote to visual if visual_subs is empty.
    if not visual_subs and col_subs:
        if base_mat_name not in materials:
            materials[base_mat_name] = MaterialIR(
                name=base_mat_name,
                albedo_path=eff_albedo,
                lit_emissive_path=tex_lit,
                normal_path=tex_normal,
                emissive_factor=(1.0, 1.0, 1.0) if tex_lit is not None else (0.0, 0.0, 0.0),
                alpha_test=False,
                alpha_ref=alpha_ref,
                double_sided=False,
                ac_shader="ksPerPixelNM" if tex_normal else "ksPerPixel",
            )
        for sub in col_subs:
            sub.is_collision = False
            sub.material_name = base_mat_name
            visual_subs.append(sub)
        col_subs = []

    ir = ExternalAssetIR(
        asset_id=aid,
        source_path=obj_path,
        source_format="xplane_obj8",
        source_sha256=sha256,
        up_axis_source="Y_UP",
        materials=materials,
        submeshes=visual_subs,
        collision_submeshes=col_subs,
        metadata={
            "vt_count": len(vt_rows),
            "tris_blocks": len(tris_blocks),
            "hard_flag": hard,
            "lights": lights,
        },
    )
    ir.recompute_bounds()
    return ir


def parse_dsf_placements(path: str | Path) -> list[DsfObjectPlacement]:
    """Parse ``OBJECT_DEF`` and ``OBJECT`` lines from a text DSF file (e.g. ``+56+040.txt``)."""
    dsf_path = Path(path)
    if not dsf_path.is_file():
        raise FileNotFoundError(f"DSF text file not found: {dsf_path}")

    defs: list[str] = []
    placements: list[DsfObjectPlacement] = []
    for line in dsf_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        cmd = parts[0]
        if cmd == "OBJECT_DEF" and len(parts) >= 2:
            defs.append(" ".join(parts[1:]))
        elif cmd == "OBJECT" and len(parts) >= 5:
            idx = int(parts[1])
            lon = float(parts[2])
            lat = float(parts[3])
            hdg = float(parts[4])
            res_path = defs[idx] if 0 <= idx < len(defs) else f"def_{idx}"
            placements.append(
                DsfObjectPlacement(
                    def_index=idx,
                    resource_path=res_path,
                    lon_deg=lon,
                    lat_deg=lat,
                    heading_cw_deg=hdg,
                )
            )
    return placements
