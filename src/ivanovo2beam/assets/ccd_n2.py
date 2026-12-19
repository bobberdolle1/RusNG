"""Clean-room City Car Driving ``.n2`` (nTcl) & ``.nvx2`` (``2XVN``) importer.

Reads Nebula2/Mangalore ``.nvx2`` binary meshes and plain-text ``.n2`` nTcl
scene-graph scripts directly from an optional local CCD installation (never
requiring proprietary CCD files in git or CI). Converts Y-up geometry into
canonical Z-up :class:`ExternalAssetIR` with ``det = +1``
(``(x, y, z)_CCD -> (x, -z, y)_Z_up``) and flips DirectX top-origin UVs
``(u, 1.0 - v)`` to OpenGL bottom-origin convention.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ivanovo2beam.assets.ir import (
    ExternalAssetIR,
    MaterialIR,
    MeshSubPartIR,
    quat_y_up_to_z_up,
    transform_normals_y_up_to_z_up,
    transform_positions_y_up_to_z_up,
)

NVX2_MAGIC = b"2XVN"
NVX2_HEADER_STRUCT = struct.Struct("<4s6i")
NVX2_GROUP_STRUCT = struct.Struct("<6i")

_NVX2_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("position", 3),
    ("normal", 3),
    ("uv0", 2),
    ("uv1", 2),
    ("uv2", 2),
    ("uv3", 2),
    ("color", 4),
    ("tangent", 3),
    ("binormal", 3),
    ("weights", 4),
    ("joints", 4),
    ("uv4", 2),
    ("uv5", 2),
    ("uv6", 2),
    ("uv7", 2),
)

_NTCL_TOKEN_RE = re.compile(
    r"""
      "(?:[^"\\]|\\.)*"
    | \{[^{}]*\}
    | \S+
    """,
    re.VERBOSE,
)

# Dummy/placeholder texture basenames bound by CCD exporters when a map slot is unused.
_DUMMY_TEXTURE_RE = re.compile(
    r"^no_(?:bump|emissive|emission|normal|spec|specular|mask|gloss)(?:_|\b|\.)",
    re.IGNORECASE,
)

# Common CCD shader alias groups (lowercased, stripped of path & extension).
CCD_LUMINESCENT_SHADERS: frozenset[str] = frozenset(
    {"solidluminescent", "trafficlightlamp", "luminescent", "traffic_light"}
)
CCD_BILLBOARD_HELPER_SHADERS: frozenset[str] = frozenset(
    {"trafficlight_billboard", "stolb_bilboard", "lampstandlight"}
)
CCD_FOLIAGE_SHADERS: frozenset[str] = frozenset({"treeleaf", "leaf", "foliage"})
CCD_ALPHA_TEST_SHADERS: frozenset[str] = frozenset(
    {"static_atest", "flora_atest", "treeleaf", "leaf", "foliage"}
)
CCD_BUILDING_SHADERS: frozenset[str] = frozenset(
    {"building", "buildinglighted", "universal", "house"}
)

#: BeamNG 0.41 translucent blend enum (``"Lerp"`` reads back as ``None``).
BEAMNG_TRANSLUCENT_BLEND_OP = "LerpAlpha"


def normalize_ccd_shader_name(raw_shader: str | None) -> str:
    """Normalize a CCD shader reference (e.g. ``shaders:Building.fx`` -> ``building``)."""
    if not raw_shader:
        return ""
    s = raw_shader.strip().replace("\\", "/")
    if ":" in s:
        s = s.rsplit(":", 1)[-1]
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    low = s.lower()
    if low.endswith(".fx"):
        low = low[:-3]
    return low


def is_dummy_ccd_texture(ref_or_path: str | Path | None) -> bool:
    """Return True if ``ref_or_path`` is a CCD dummy placeholder texture.

    Matches names like ``no_bump.JPG``, ``no_bump.tga.dds``, ``no_emissive.jpg``.
    """
    if ref_or_path is None:
        return False
    raw = str(ref_or_path).strip().replace("\\", "/")
    if not raw:
        return False
    name = raw.rsplit("/", 1)[-1]
    if ":" in name:
        name = name.rsplit(":", 1)[-1]
    return bool(_DUMMY_TEXTURE_RE.match(name))


def normalize_mat_diffuse(
    vec: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Normalize CCD ``MatDiffuse`` from ``0..255`` to ``0..1`` when any channel > 1.0."""
    if any(c > 1.0 for c in vec):
        return tuple(max(0.0, min(1.0, float(c) / 255.0)) for c in vec)  # type: ignore[return-value]
    return (float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]))


def normalize_beamng_blend_op(op: str) -> str:
    """Enforce BeamNG 0.41 blend enum compliance (``Lerp`` -> ``LerpAlpha``)."""
    if op.strip().lower() == "lerp":
        return BEAMNG_TRANSLUCENT_BLEND_OP
    return op


def mat3_to_column_major(mat3: Any) -> list[float]:
    """Flatten a 3x3 matrix to column-major order for BeamNG ``rotationMatrix`` notes/helpers.

    Note:
        BeamNG ``items.level.json`` stores ``rotationMatrix`` in column-major layout
        ``[m00, m10, m20, m01, m11, m21, m02, m12, m22]``.
    """
    arr = np.asarray(mat3, dtype=np.float64).reshape((3, 3))
    return [float(arr[r, c]) for c in range(3) for r in range(3)]


class CcdFormatError(ValueError):
    """Raised when a CCD ``.nvx2`` or ``.n2`` file is malformed or unsupported."""


@dataclass(frozen=True, slots=True)
class Nvx2Group:
    """One sub-mesh partition in an NVX2 file."""

    vertex_first: int
    vertex_count: int
    triangle_first: int
    triangle_count: int
    edge_first: int
    edge_count: int


@dataclass(slots=True)
class Nvx2Data:
    """Decoded NVX2 vertex and triangle arrays."""

    layout: dict[str, tuple[int, int]]
    groups: list[Nvx2Group]
    vertices: np.ndarray  # float32 (num_vertices, vertex_width)
    triangles: np.ndarray  # int32 (num_triangles, 3)


def _decode_vertex_layout(vertex_components: int, vertex_width: int) -> dict[str, tuple[int, int]]:
    if vertex_components & ~0x7FFF:
        raise CcdFormatError(f"unsupported NVX2 vertex component mask {vertex_components:#x}")
    layout: dict[str, tuple[int, int]] = {}
    offset = 0
    for bit, (name, width) in enumerate(_NVX2_COMPONENTS):
        if vertex_components & (1 << bit):
            layout[name] = (offset, width)
            offset += width
    if offset != vertex_width or "position" not in layout:
        raise CcdFormatError(
            f"NVX2 layout {vertex_components:#x} sums to {offset} words, header declares {vertex_width}"
        )
    return layout


def load_nvx2(path: str | Path) -> Nvx2Data:
    """Decode a Nebula2 ``.nvx2`` binary mesh file."""
    nvx_path = Path(path)
    if not nvx_path.is_file():
        raise FileNotFoundError(f"NVX2 file not found: {nvx_path}")
    blob = nvx_path.read_bytes()
    if len(blob) < NVX2_HEADER_STRUCT.size:
        raise CcdFormatError(f"{nvx_path}: truncated NVX2 header")

    magic, num_groups, num_verts, vert_width, num_tris, _num_edges, vert_comp = (
        NVX2_HEADER_STRUCT.unpack_from(blob, 0)
    )
    if magic != NVX2_MAGIC:
        raise CcdFormatError(f"{nvx_path}: bad NVX2 magic {magic!r}")
    if num_groups < 0 or num_verts < 0 or vert_width <= 0 or num_tris < 0:
        raise CcdFormatError(f"{nvx_path}: negative or invalid header counts")

    layout = _decode_vertex_layout(vert_comp, vert_width)
    group_offset = NVX2_HEADER_STRUCT.size
    vert_offset = group_offset + num_groups * NVX2_GROUP_STRUCT.size
    vert_bytes = num_verts * vert_width * 4
    idx_offset = vert_offset + vert_bytes
    if idx_offset > len(blob):
        raise CcdFormatError(f"{nvx_path}: file smaller than declared vertex block")

    groups: list[Nvx2Group] = []
    for gi in range(num_groups):
        vf, vc, tf, tc, ef, ec = NVX2_GROUP_STRUCT.unpack_from(
            blob, group_offset + gi * NVX2_GROUP_STRUCT.size
        )
        groups.append(Nvx2Group(vf, vc, tf, tc, ef, ec))

    verts = np.frombuffer(blob, dtype="<f4", count=num_verts * vert_width, offset=vert_offset).reshape(
        (num_verts, vert_width)
    )

    rem = len(blob) - idx_offset
    if num_tris == 0:
        tris = np.zeros((0, 3), dtype=np.int32)
    else:
        chosen_dtype: str | None = None
        for stride, dt in ((4, "<u4"), (2, "<u2")):
            expected = num_tris * 3 * stride
            if rem == expected:
                probe = np.frombuffer(blob, dtype=dt, count=num_tris * 3, offset=idx_offset).reshape(
                    (num_tris, 3)
                )
                ok = True
                for g in groups:
                    if g.triangle_count == 0:
                        continue
                    sl = probe[g.triangle_first : g.triangle_first + g.triangle_count]
                    if sl.size and (int(sl.min()) < g.vertex_first or int(sl.max()) >= g.vertex_first + g.vertex_count):
                        ok = False
                        break
                if ok:
                    chosen_dtype = dt
                    break
        if chosen_dtype is None:
            # Fallback if group bounds are non-strict or trailing padding exists
            if rem >= num_tris * 12:
                chosen_dtype = "<u4"
            elif rem >= num_tris * 6:
                chosen_dtype = "<u2"
            else:
                raise CcdFormatError(f"{nvx_path}: truncated index block ({rem} bytes for {num_tris} tris)")
        tris = np.frombuffer(blob, dtype=chosen_dtype, count=num_tris * 3, offset=idx_offset).reshape(
            (num_tris, 3)
        ).astype(np.int32)

    return Nvx2Data(layout=layout, groups=groups, vertices=verts.copy(), triangles=tris)


@dataclass(slots=True)
class N2Node:
    """One node parsed from a CCD ``.n2`` nTcl script."""

    name: str
    cls: str
    parent: N2Node | None = None
    children: list[N2Node] = field(default_factory=list)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    mesh: str | None = None
    group_index: int | None = None
    shader: str | None = None
    textures: dict[str, str] = field(default_factory=dict)
    vectors: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    floats: dict[str, float] = field(default_factory=dict)
    ints: dict[str, int] = field(default_factory=dict)

    def walk(self):
        yield self
        for ch in self.children:
            yield from ch.walk()


def parse_n2_script(text: str, *, source_name: str = "<n2>") -> N2Node:
    """Parse a plain-text CCD ``.n2`` nTcl script into a tree of :class:`N2Node`."""
    root = N2Node(name="__root__", cls="ntransformnode")
    current = root
    nodes_by_name: dict[str, N2Node] = {"__root__": root}

    tokens: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        for m in _NTCL_TOKEN_RE.finditer(s):
            tok = m.group(0)
            if tok.startswith('"'):
                tok = tok[1:-1].replace('\\"', '"').replace("\\\\", "\\")
            elif tok.startswith("{"):
                tok = tok[1:-1]
            tokens.append(tok)

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "new" and i + 2 < len(tokens):
            cls_name, obj_name = tokens[i + 1], tokens[i + 2]
            child = N2Node(name=obj_name, cls=cls_name, parent=current)
            current.children.append(child)
            nodes_by_name[obj_name] = child
            current = child
            i += 3
        elif tok == "sel" and i + 1 < len(tokens):
            target = tokens[i + 1]
            if target == "..":
                current = current.parent or root
            else:
                if target not in nodes_by_name:
                    raise CcdFormatError(f"{source_name}: unknown node in 'sel {target}'")
                current = nodes_by_name[target]
            i += 2
        elif tok.startswith("."):
            cmd = tok[1:]
            args: list[str] = []
            j = i + 1
            while j < len(tokens) and tokens[j] not in {"new", "sel"} and not tokens[j].startswith("."):
                args.append(tokens[j])
                j += 1
            if cmd == "setmesh" and args:
                current.mesh = args[0]
            elif cmd == "setgroupindex" and args:
                current.group_index = int(args[0])
            elif cmd == "setshader" and args:
                current.shader = args[0]
            elif cmd == "settexture" and len(args) >= 2:
                current.textures[args[0]] = args[1]
            elif cmd == "setvector" and len(args) >= 5:
                current.vectors[args[0]] = (
                    float(args[1]),
                    float(args[2]),
                    float(args[3]),
                    float(args[4]),
                )
            elif cmd == "setfloat" and len(args) >= 2:
                with contextlib.suppress(ValueError):
                    current.floats[args[0]] = float(args[1])
            elif cmd == "setint" and len(args) >= 2:
                with contextlib.suppress(ValueError):
                    current.ints[args[0]] = int(float(args[1]))
            elif cmd == "setposition" and len(args) >= 3:
                current.position = (float(args[0]), float(args[1]), float(args[2]))
            elif cmd == "setquat" and len(args) >= 4:
                current.rotation = (float(args[0]), float(args[1]), float(args[2]), float(args[3]))
            elif cmd == "setscale" and len(args) >= 3:
                current.scale = (float(args[0]), float(args[1]), float(args[2]))
            i = j
        else:
            i += 1
    return root


def _find_case_insensitive_file(candidate: Path) -> Path | None:
    """Return existing file matching ``candidate`` name case-insensitively."""
    if candidate.is_file():
        return candidate
    parent = candidate.parent
    if not parent.is_dir():
        return None
    target_low = candidate.name.lower()
    try:
        for child in parent.iterdir():
            if child.name.lower() == target_low and child.is_file():
                return child
    except OSError:
        return None
    return None


def _apply_season_override(path: Path, season: str | None) -> Path:
    """Return ``(season)_<name>`` sibling texture if it exists."""
    if not season:
        return path
    s_low = season.strip().lower()
    if not s_low or s_low == "summer":
        return path
    seasonal_cand = path.with_name(f"({s_low})_{path.name}")
    found = _find_case_insensitive_file(seasonal_cand)
    return found if found is not None else path


def _resolve_ccd_virtual_path(
    raw_ref: str,
    *,
    base_dir: Path,
    ccd_root: Path | None,
    season: str | None = None,
) -> Path:
    ref = raw_ref.strip().replace("\\", "/")
    if ref.startswith("home:"):
        rel = ref[5:].lstrip("/")
        if ccd_root is not None:
            # Handle whether ccd_root points to .../City Car Driving or .../export
            for root_cand in (ccd_root, ccd_root.parent):
                p = (root_cand / rel).resolve()
                if p.is_file():
                    return p
        return (base_dir / rel).resolve()
    if ref.startswith("textures:"):
        rel = ref[9:].lstrip("/")
        if ccd_root is not None:
            for root_cand in (
                ccd_root / "texturesdds",
                ccd_root / "export" / "texturesdds",
                ccd_root / "textures",
                ccd_root,
            ):
                p = (root_cand / rel).resolve()
                if p.is_file():
                    return _apply_season_override(p, season)
                # CCD preserves original extension before appending .dds
                # (e.g. stolbik.tga -> stolbik.tga.dds).
                appended_dds = Path(f"{p}.dds")
                found = _find_case_insensitive_file(appended_dds)
                if found is not None:
                    return _apply_season_override(found, season)
                # Fallback to replaced suffix only if appended .dds does not exist.
                if p.suffix.lower() != ".dds":
                    replaced_dds = p.with_suffix(".dds")
                    found = _find_case_insensitive_file(replaced_dds)
                    if found is not None:
                        return _apply_season_override(found, season)
        return (base_dir / rel).resolve()
    cand = (base_dir / ref).resolve()
    if cand.is_file():
        return _apply_season_override(cand, season)
    if ccd_root is not None:
        return _apply_season_override((ccd_root / ref).resolve(), season)
    return cand


def _quat_to_rot3(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def parse_ccd_n2(
    path: str | Path,
    *,
    asset_id: str | None = None,
    ccd_root: Path | None = None,
    emissive_lit_suffix: str = "_LIT",
    season: str | None = None,
    skip_billboard_helpers: bool = False,
) -> ExternalAssetIR:
    """Import a CCD ``.n2`` scene graph and its ``.nvx2`` mesh into :class:`ExternalAssetIR`."""
    n2_path = Path(path)
    if not n2_path.is_file():
        raise FileNotFoundError(f"CCD .n2 file not found: {n2_path}")

    raw_bytes = n2_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    tree = parse_n2_script(raw_bytes.decode("utf-8", errors="replace"), source_name=str(n2_path))

    # Infer CCD root from .../export/gfxlib/... if not passed explicitly
    inferred_root = ccd_root
    if inferred_root is None:
        parts = [p.lower() for p in n2_path.parts]
        if "export" in parts:
            idx_exp = parts.index("export")
            inferred_root = Path(*n2_path.parts[: idx_exp + 1])

    aid = asset_id or re.sub(r"[^A-Za-z0-9_]+", "_", n2_path.stem).strip("_") or "ccd_asset"
    nvx_cache: dict[Path, Nvx2Data] = {}
    submeshes: list[MeshSubPartIR] = []
    materials: dict[str, MaterialIR] = {}
    light_anchors: list[dict[str, Any]] = []

    def _walk_accum(
        node: N2Node,
        parent_pos_zup: np.ndarray,
        parent_rot_zup: np.ndarray,
        parent_scale_zup: np.ndarray,
    ) -> None:
        p_zup = np.asarray(
            [node.position[0], -node.position[2], node.position[1]], dtype=np.float64
        )
        q_zup = quat_y_up_to_z_up(node.rotation)
        r_local = _quat_to_rot3(q_zup)
        s_zup = np.asarray([node.scale[0], node.scale[2], node.scale[1]], dtype=np.float64)

        w_pos = parent_pos_zup + parent_rot_zup @ (p_zup * parent_scale_zup)
        w_rot = parent_rot_zup @ r_local
        w_scale = parent_scale_zup * s_zup

        if node.mesh:
            mesh_path = _resolve_ccd_virtual_path(
                node.mesh, base_dir=n2_path.parent, ccd_root=inferred_root
            )
            if mesh_path not in nvx_cache:
                nvx_cache[mesh_path] = load_nvx2(mesh_path)
            nvx = nvx_cache[mesh_path]
            gi = node.group_index if node.group_index is not None else 0
            if 0 <= gi < len(nvx.groups):
                grp = nvx.groups[gi]
                pos_off, _ = nvx.layout["position"]
                v_slice = nvx.vertices[grp.vertex_first : grp.vertex_first + grp.vertex_count]
                pos_yup = v_slice[:, pos_off : pos_off + 3].astype(np.float64)
                pos_zup = transform_positions_y_up_to_z_up(pos_yup)
                pos_world = (pos_zup * w_scale) @ w_rot.T + w_pos

                if "normal" in nvx.layout:
                    n_off, _ = nvx.layout["normal"]
                    norm_yup = v_slice[:, n_off : n_off + 3].astype(np.float64)
                    norm_zup = transform_normals_y_up_to_z_up(norm_yup)
                    norm_world = norm_zup @ w_rot.T
                else:
                    norm_world = np.tile(np.array([0.0, 0.0, 1.0]), (pos_world.shape[0], 1))

                if "uv0" in nvx.layout:
                    u_off, _ = nvx.layout["uv0"]
                    uvs = v_slice[:, u_off : u_off + 2].astype(np.float64)
                    # CCD DirectX top-origin V -> canonical OpenGL bottom-origin V
                    uvs[:, 1] = 1.0 - uvs[:, 1]
                else:
                    uvs = np.zeros((pos_world.shape[0], 2), dtype=np.float64)

                tri_idx = (
                    nvx.triangles[grp.triangle_first : grp.triangle_first + grp.triangle_count]
                    - grp.vertex_first
                ).astype(np.int32)

                shader_norm = normalize_ccd_shader_name(node.shader)
                is_billboard = shader_norm in CCD_BILLBOARD_HELPER_SHADERS
                if is_billboard and pos_world.shape[0] > 0:
                    centroid = pos_world.mean(axis=0)
                    light_anchors.append(
                        {
                            "name": node.name,
                            "shader": shader_norm,
                            "position": [
                                float(centroid[0]),
                                float(centroid[1]),
                                float(centroid[2]),
                            ],
                        }
                    )
                    if skip_billboard_helpers:
                        for ch in node.children:
                            _walk_accum(ch, w_pos, w_rot, w_scale)
                        return

                diff_ref = node.textures.get("DiffMap0")
                norm_ref = node.textures.get("BumpMap0")
                bump_scale = node.floats.get("BumpScale")
                if norm_ref and (is_dummy_ccd_texture(norm_ref) or bump_scale == 0.0):
                    norm_ref = None

                emit_ref = (
                    node.textures.get("EmissiveMap")
                    or node.textures.get("MaskMap")
                    or node.textures.get("DiffMap2")
                )
                if emit_ref and is_dummy_ccd_texture(emit_ref):
                    emit_ref = None

                is_foliage = shader_norm in CCD_FOLIAGE_SHADERS
                if is_foliage:
                    emit_ref = None

                albedo_p = (
                    _resolve_ccd_virtual_path(
                        diff_ref, base_dir=n2_path.parent, ccd_root=inferred_root, season=season
                    )
                    if diff_ref and not is_dummy_ccd_texture(diff_ref)
                    else None
                )
                normal_p = (
                    _resolve_ccd_virtual_path(
                        norm_ref, base_dir=n2_path.parent, ccd_root=inferred_root, season=season
                    )
                    if norm_ref
                    else None
                )
                lit_p = (
                    _resolve_ccd_virtual_path(
                        emit_ref, base_dir=n2_path.parent, ccd_root=inferred_root, season=season
                    )
                    if emit_ref
                    else None
                )
                if lit_p is not None and is_dummy_ccd_texture(lit_p):
                    lit_p = None
                if normal_p is not None and is_dummy_ccd_texture(normal_p):
                    normal_p = None

                if (
                    lit_p is None
                    and not is_foliage
                    and albedo_p is not None
                    and emissive_lit_suffix
                ):
                    cand_lit = albedo_p.with_name(
                        f"{albedo_p.stem}{emissive_lit_suffix}{albedo_p.suffix}"
                    )
                    if cand_lit.is_file():
                        lit_p = cand_lit

                mat_slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{aid}_{node.name}").strip("_")
                is_lum = (not is_foliage) and (shader_norm in CCD_LUMINESCENT_SHADERS)
                raw_diff_col = node.vectors.get("MatDiffuse", (1.0, 1.0, 1.0, 1.0))
                diff_col = normalize_mat_diffuse(raw_diff_col)
                emit_col = (
                    (0.0, 0.0, 0.0)
                    if is_foliage
                    else ((1.0, 1.0, 1.0) if (is_lum or lit_p is not None) else (0.0, 0.0, 0.0))
                )
                alpha_test = (
                    node.ints.get("AlphaTestEnable", 0) == 1
                    or shader_norm in CCD_ALPHA_TEST_SHADERS
                )
                alpha_ref = int(max(0, min(255, node.ints.get("AlphaRef", 128))))
                double_sided = node.ints.get("CullMode") == 1

                if mat_slug not in materials:
                    materials[mat_slug] = MaterialIR(
                        name=mat_slug,
                        albedo_path=albedo_p,
                        lit_emissive_path=(
                            None
                            if is_foliage
                            else (lit_p if lit_p is not None else (albedo_p if is_lum else None))
                        ),
                        normal_path=normal_p,
                        base_color_factor=diff_col,
                        emissive_factor=emit_col,
                        alpha_test=alpha_test,
                        alpha_ref=alpha_ref,
                        double_sided=double_sided,
                        ac_shader="ksPerPixelNM" if normal_p else "ksPerPixel",
                    )

                submeshes.append(
                    MeshSubPartIR(
                        name=f"{aid}_{node.name}",
                        material_name=mat_slug,
                        positions=pos_world,
                        normals=norm_world,
                        uvs=uvs,
                        indices=tri_idx,
                        is_collision=False,
                        double_sided=double_sided,
                    )
                )

        for ch in node.children:
            _walk_accum(ch, w_pos, w_rot, w_scale)

    _walk_accum(
        tree,
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        np.ones(3, dtype=np.float64),
    )
    if not submeshes:
        raise CcdFormatError(f"{n2_path}: no mesh subparts resolved from .n2/.nvx2")

    ir = ExternalAssetIR(
        asset_id=aid,
        source_path=n2_path,
        source_format="ccd_n2",
        source_sha256=sha256,
        up_axis_source="Y_UP",
        materials=materials,
        submeshes=submeshes,
        metadata={
            "nvx2_files": [str(p) for p in nvx_cache],
            "light_anchors": light_anchors,
            "season": season or "summer",
        },
    )
    ir.recompute_bounds()
    return ir
