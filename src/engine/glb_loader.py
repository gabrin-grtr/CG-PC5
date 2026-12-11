"""Cargador y exportador ligero glTF 2.0 binario (.glb) con soporte de skinning y texturas RGBA."""

from __future__ import annotations
from dataclasses import dataclass
import io
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GlbModelData:
    """Datos geométricos, pesos esqueléticos opcionales y textura RGBA de un archivo .glb."""

    vertices: np.ndarray               # (N, 3) float32 (triángulos expandidos para compatibilidad)
    normals: np.ndarray                # (N, 3) float32
    uvs: np.ndarray                    # (N, 2) float32
    rgba_texture: np.ndarray | None    # (H, W, 4) uint8
    bone_indices: np.ndarray | None = None  # (N, 4) float32 opcional
    bone_weights: np.ndarray | None = None  # (N, 4) float32 opcional


_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _quat_to_mat3(q: list[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float32).reshape(4, 4).T
    m = np.eye(4, dtype=np.float32)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m[:3, :3] = np.diag([float(sx), float(sy), float(sz)]).astype(np.float32)
    if "rotation" in node:
        r = _quat_to_mat3(node["rotation"])
        m[:3, :3] = r @ m[:3, :3]
    if "translation" in node:
        tx, ty, tz = node["translation"]
        m[:3, 3] = [float(tx), float(ty), float(tz)]
    return m


def _read_accessor(gltf: dict, bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]]).newbyteorder("<")
    comp_count = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    stride = bv.get("byteStride")
    item_bytes = dtype.itemsize * comp_count
    if stride and stride > item_bytes:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=byte_offset)
        raw = raw.reshape(count, stride)[:, :item_bytes]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape(count, comp_count)
    else:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * comp_count, offset=byte_offset)
        if comp_count > 1:
            arr = arr.reshape(count, comp_count)
    if acc.get("normalized", False) and np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
    return arr.astype(np.float32 if np.issubdtype(dtype, np.floating) or acc.get("normalized") else dtype)


def _extract_texture_rgba(gltf: dict, bin_chunk: bytes, mat_idx: int | None) -> np.ndarray | None:
    images = gltf.get("images", [])
    if not images:
        return None
    img_idx = 0
    if mat_idx is not None and 0 <= mat_idx < len(gltf.get("materials", [])):
        mat = gltf["materials"][mat_idx]
        pbr = mat.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture")
        if bct and "index" in bct:
            tex = gltf.get("textures", [])[bct["index"]]
            img_idx = int(tex.get("source", 0))
    if img_idx >= len(images):
        return None
    img_def = images[img_idx]
    if "bufferView" not in img_def:
        return None
    bv = gltf["bufferViews"][img_def["bufferView"]]
    offset = int(bv.get("byteOffset", 0))
    length = int(bv["byteLength"])
    raw_bytes = bin_chunk[offset : offset + length]
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
    return np.ascontiguousarray(rgba[::-1])


def load_glb(path: str | Path) -> GlbModelData:
    """Lee un archivo .glb y devuelve triángulos (V, N, UV), pesos opcionales y textura RGBA."""
    data = Path(path).read_bytes()
    magic, version, _total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Archivo .glb inválido: {path}")

    pos = 12
    gltf: dict | None = None
    bin_chunk = b""
    while pos < len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk_bytes = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf = json.loads(chunk_bytes.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunk = chunk_bytes

    if gltf is None:
        raise ValueError(f"El archivo .glb no contiene bloque JSON: {path}")

    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    root_nodes = scenes[gltf.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))

    world_mats: dict[int, np.ndarray] = {}

    def _walk(node_idx: int, parent_m: np.ndarray) -> None:
        node = nodes[node_idx]
        wm = parent_m @ _node_local_matrix(node)
        world_mats[node_idx] = wm
        for ch in node.get("children", []):
            _walk(ch, wm)

    ident = np.eye(4, dtype=np.float32)
    for rn in root_nodes:
        _walk(rn, ident)

    all_v, all_n, all_uv = [], [], []
    all_bi, all_bw = [], []
    has_skin = False
    chosen_mat: int | None = None

    for n_idx, wm in world_mats.items():
        node = nodes[n_idx]
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        rot_scale = wm[:3, :3]
        try:
            norm_mat = np.linalg.inv(rot_scale).T.astype(np.float32)
        except np.linalg.LinAlgError:
            norm_mat = np.eye(3, dtype=np.float32)

        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            attrs = prim["attributes"]
            if "POSITION" not in attrs:
                continue
            if chosen_mat is None and "material" in prim:
                chosen_mat = int(prim["material"])

            pos_arr = _read_accessor(gltf, bin_chunk, attrs["POSITION"]).astype(np.float32)
            if "NORMAL" in attrs:
                nrm_arr = _read_accessor(gltf, bin_chunk, attrs["NORMAL"]).astype(np.float32)
            else:
                nrm_arr = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(pos_arr), 1))
            if "TEXCOORD_0" in attrs:
                uv_arr = _read_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"]).astype(np.float32)
                uv_arr = np.column_stack([uv_arr[:, 0], 1.0 - uv_arr[:, 1]]).astype(np.float32)
            else:
                uv_arr = np.zeros((len(pos_arr), 2), dtype=np.float32)

            if "indices" in prim:
                idx_arr = _read_accessor(gltf, bin_chunk, prim["indices"]).astype(np.int64).ravel()
            else:
                idx_arr = np.arange(len(pos_arr), dtype=np.int64)

            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                has_skin = True
                j_arr = _read_accessor(gltf, bin_chunk, attrs["JOINTS_0"]).astype(np.float32)
                w_arr = _read_accessor(gltf, bin_chunk, attrs["WEIGHTS_0"]).astype(np.float32)
                all_bi.append(j_arr[idx_arr])
                all_bw.append(w_arr[idx_arr])

            v_tri = pos_arr[idx_arr]
            v_world = (v_tri @ rot_scale.T) + wm[:3, 3]
            n_tri = nrm_arr[idx_arr] @ norm_mat.T
            n_len = np.linalg.norm(n_tri, axis=1, keepdims=True)
            n_tri = np.divide(n_tri, np.maximum(n_len, 1e-6))

            all_v.append(v_world.astype(np.float32))
            all_n.append(n_tri.astype(np.float32))
            all_uv.append(uv_arr[idx_arr].astype(np.float32))

    if not all_v:
        raise ValueError(f"El archivo .glb no contiene mallas triangulares: {path}")

    rgba = _extract_texture_rgba(gltf, bin_chunk, chosen_mat)
    return GlbModelData(
        vertices=np.vstack(all_v).astype(np.float32),
        normals=np.vstack(all_n).astype(np.float32),
        uvs=np.vstack(all_uv).astype(np.float32),
        rgba_texture=rgba,
        bone_indices=np.vstack(all_bi).astype(np.float32) if has_skin and all_bi else None,
        bone_weights=np.vstack(all_bw).astype(np.float32) if has_skin and all_bw else None,
    )


def export_skinned_glb(
    output_path: str | Path,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    bone_indices: np.ndarray | None = None,
    bone_weights: np.ndarray | None = None,
    rgba_texture: np.ndarray | None = None,
) -> None:
    """Exporta una malla indexada (con JOINTS_0/WEIGHTS_0 y textura PNG embebida) a glTF 2.0 .glb."""
    pos_f = np.ascontiguousarray(positions, dtype=np.float32)
    nrm_f = np.ascontiguousarray(normals, dtype=np.float32)
    # Convertir UV OpenGL (abajo-izquierda) a convención glTF (arriba-izquierda)
    uv_gltf = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]]).astype(np.float32)
    uv_f = np.ascontiguousarray(uv_gltf, dtype=np.float32)
    idx_u32 = np.ascontiguousarray(indices, dtype=np.uint32)

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    chunks: list[bytes] = []
    bvs: list[dict] = []
    accs: list[dict] = []
    offset = 0

    def _push_view(raw: bytes, target: int | None) -> int:
        nonlocal offset
        bv_id = len(bvs)
        entry: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        bvs.append(entry)
        padded = pad4(raw)
        chunks.append(padded)
        offset += len(padded)
        return bv_id

    bv_pos = _push_view(pos_f.tobytes(), 34962)
    accs.append({
        "bufferView": bv_pos,
        "componentType": 5126,
        "count": int(len(pos_f)),
        "type": "VEC3",
        "min": pos_f.min(axis=0).tolist(),
        "max": pos_f.max(axis=0).tolist(),
    })

    bv_nrm = _push_view(nrm_f.tobytes(), 34962)
    accs.append({"bufferView": bv_nrm, "componentType": 5126, "count": int(len(nrm_f)), "type": "VEC3"})

    bv_uv = _push_view(uv_f.tobytes(), 34962)
    accs.append({"bufferView": bv_uv, "componentType": 5126, "count": int(len(uv_f)), "type": "VEC2"})

    bv_idx = _push_view(idx_u32.tobytes(), 34963)
    accs.append({"bufferView": bv_idx, "componentType": 5125, "count": int(len(idx_u32)), "type": "SCALAR"})

    prim_attrs: dict[str, int] = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    if bone_indices is not None and bone_weights is not None:
        j_u16 = np.ascontiguousarray(np.clip(np.rint(bone_indices), 0, 255).astype(np.uint16))
        w_f32 = np.ascontiguousarray(bone_weights, dtype=np.float32)
        bv_j = _push_view(j_u16.tobytes(), 34962)
        prim_attrs["JOINTS_0"] = len(accs)
        accs.append({"bufferView": bv_j, "componentType": 5123, "count": int(len(j_u16)), "type": "VEC4"})

        bv_w = _push_view(w_f32.tobytes(), 34962)
        prim_attrs["WEIGHTS_0"] = len(accs)
        accs.append({"bufferView": bv_w, "componentType": 5126, "count": int(len(w_f32)), "type": "VEC4"})

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "GraficaGameJam-ManifoldRig"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": prim_attrs, "indices": 3, "mode": 4}]}],
        "bufferViews": bvs,
        "accessors": accs,
    }

    if rgba_texture is not None:
        flipped = np.ascontiguousarray(rgba_texture[::-1])
        buf = io.BytesIO()
        Image.fromarray(flipped, mode="RGBA").save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        bv_img = _push_view(png_bytes, None)
        gltf["meshes"][0]["primitives"][0]["material"] = 0
        gltf["materials"] = [{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.1,
                "roughnessFactor": 0.8,
            }
        }]
        gltf["textures"] = [{"source": 0}]
        gltf["images"] = [{"bufferView": bv_img, "mimeType": "image/png"}]

    bin_blob = b"".join(chunks)
    gltf["buffers"] = [{"byteLength": len(bin_blob)}]

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    if len(jbytes) % 4:
        jbytes += b" " * (4 - (len(jbytes) % 4))
    total = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
    out = (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jbytes), 0x4E4F534A)
        + jbytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(out)


def split_humanoid_parts(
    gdata: GlbModelData,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]]:
    """Compatibilidad con pruebas heredadas de partición aproximada de un .glb humanoide."""
    v = gdata.vertices.reshape(-1, 3, 3)
    n = gdata.normals.reshape(-1, 3, 3)
    uv = gdata.uvs.reshape(-1, 3, 2)
    centroids = v.mean(axis=1)
    cx = centroids[:, 0]
    cy = centroids[:, 1]

    max_x = max(float(np.max(np.abs(gdata.vertices[:, 0]))), 0.30)
    shoulder_x = max(0.18, min(0.27, max_x * 0.34))

    masks = {
        "head": (cy >= 1.38) & (np.abs(cx) < shoulder_x),
        "arm_l": (cx <= -shoulder_x) & (cy >= 0.72),
        "arm_r": (cx >= shoulder_x) & (cy >= 0.72),
        "leg_l": (cy < 0.80) & (cx <= 0.0),
        "leg_r": (cy < 0.80) & (cx > 0.0),
    }
    used = np.zeros(len(centroids), dtype=bool)
    for m in masks.values():
        used |= m
    masks["torso"] = ~used

    pivots = {
        "torso": (0.0, 0.80, 0.0),
        "head": (0.0, 1.38, 0.0),
        "arm_l": (-shoulder_x, 1.32, 0.0),
        "arm_r": (shoulder_x, 1.32, 0.0),
        "leg_l": (-0.10, 0.80, 0.0),
        "leg_r": (0.10, 0.80, 0.0),
    }

    parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]] = {}
    for name, mask in masks.items():
        if not np.any(mask):
            continue
        pv = pivots[name]
        pv_arr = np.array(pv, dtype=np.float32)
        pv_v = (v[mask].reshape(-1, 3) - pv_arr).astype(np.float32)
        parts[name] = (
            pv_v,
            n[mask].reshape(-1, 3).astype(np.float32),
            uv[mask].reshape(-1, 2).astype(np.float32),
            pv,
        )
    return parts
