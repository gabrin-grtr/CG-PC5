"""Optimizador y decimador de modelos .glb a conteo poligonal estilo Rakion / Left 4 Dead (~3,500 tris)."""

from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image


_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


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
    return arr.astype(np.float32 if np.issubdtype(dtype, np.floating) else dtype)


def decimate_triangles(
    verts: np.ndarray,
    norms: np.ndarray,
    uvs: np.ndarray,
    target_tris: int = 3500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce triángulos mediante agrupación espacial adaptativa manteniendo UVs y normales."""
    tri_count = len(verts) // 3
    if tri_count <= target_tris or tri_count == 0:
        return verts.astype(np.float32), norms.astype(np.float32), uvs.astype(np.float32)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    extent = float(np.max(vmax - vmin))
    if extent < 1e-5:
        return verts, norms, uvs

    # Búsqueda binaria del tamaño de celda que logra <= target_tris
    lo, hi = extent / 512.0, extent / 6.0
    best = (verts, norms, uvs)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        cells = np.floor((verts - vmin) / mid).astype(np.int64)
        # Separar islas/costuras UV (buckets de 1/16) para no promediar UVs opuestas
        uv_cells = np.floor(np.clip(uvs, 0.0, 0.9999) * 16.0).astype(np.int64)
        keys = (
            cells[:, 0] * 1_000_000_007
            + cells[:, 1] * 1_000_003
            + cells[:, 2] * 4_099
            + uv_cells[:, 0] * 31
            + uv_cells[:, 1]
        )
        uniq_keys, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
        tri_inv = inv.reshape(-1, 3)
        keep = (tri_inv[:, 0] != tri_inv[:, 1]) & (tri_inv[:, 1] != tri_inv[:, 2]) & (tri_inv[:, 0] != tri_inv[:, 2])
        kept_tris = int(keep.sum())

        if kept_tris <= target_tris and kept_tris >= max(12, target_tris // 3):
            # Promediar posición y normal por celda, pero conservar UV exacta del vértice representativo
            n_cells = len(uniq_keys)
            counts = np.bincount(inv, minlength=n_cells).astype(np.float32)[:, None]
            c_v = np.zeros((n_cells, 3), dtype=np.float32)
            c_n = np.zeros((n_cells, 3), dtype=np.float32)
            np.add.at(c_v, inv, verts)
            np.add.at(c_n, inv, norms)
            c_v /= np.maximum(counts, 1.0)
            c_uv = uvs[first_idx].astype(np.float32)
            n_len = np.linalg.norm(c_n, axis=1, keepdims=True)
            c_n = np.divide(c_n, np.maximum(n_len, 1e-6))

            flat_idx = tri_inv[keep].ravel()
            best = (c_v[flat_idx], c_n[flat_idx], c_uv[flat_idx])
            hi = mid
        elif kept_tris > target_tris:
            lo = mid
        else:
            hi = mid

    return best[0].astype(np.float32), best[1].astype(np.float32), best[2].astype(np.float32)


def optimize_glb_file(
    input_path: str | Path,
    output_path: str | Path,
    target_tris: int = 3500,
    target_height: float = 1.75,
    max_tex_size: int = 512,
) -> tuple[int, int]:
    """Optimiza un .glb a bajo poligonaje (~3,500 tris) y textura compacta. Devuelve (tris_antes, tris_después)."""
    data = Path(input_path).read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Archivo .glb inválido: {input_path}")

    pos = 12
    gltf: dict = {}
    bin_chunk = b""
    while pos < len(data):
        clen, ctype = struct.unpack_from("<II", data, pos)
        pos += 8
        cbytes = data[pos : pos + clen]
        pos += clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(cbytes.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_chunk = cbytes

    vs, ns, uvs = [], [], []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            p = _read_accessor(gltf, bin_chunk, attrs["POSITION"]).astype(np.float32)
            n = _read_accessor(gltf, bin_chunk, attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else np.tile([0.0, 1.0, 0.0], (len(p), 1)).astype(np.float32)
            uv = _read_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else np.zeros((len(p), 2), dtype=np.float32)
            idx = _read_accessor(gltf, bin_chunk, prim["indices"]).astype(np.int64).ravel() if "indices" in prim else np.arange(len(p), dtype=np.int64)
            vs.append(p[idx])
            ns.append(n[idx])
            uvs.append(uv[idx])

    v_all = np.vstack(vs).astype(np.float32)
    n_all = np.vstack(ns).astype(np.float32)
    uv_all = np.vstack(uvs).astype(np.float32)
    tris_before = len(v_all) // 3

    # Normalizar altura y apoyar base en Y=0
    vmin, vmax = v_all.min(axis=0), v_all.max(axis=0)
    h = max(float(vmax[1] - vmin[1]), 1e-4)
    sc = target_height / h
    cx, cz = (vmin[0] + vmax[0]) * 0.5, (vmin[2] + vmax[2]) * 0.5
    v_all = (v_all - np.array([cx, vmin[1], cz], dtype=np.float32)) * sc

    v_dec, n_dec, uv_dec = decimate_triangles(v_all, n_all, uv_all, target_tris=target_tris)
    tris_after = len(v_dec) // 3

    # Extraer y comprimir textura embebida
    img_bytes = b""
    mime = "image/jpeg"
    images = gltf.get("images", [])
    if images and "bufferView" in images[0]:
        bv = gltf["bufferViews"][images[0]["bufferView"]]
        raw_img = bin_chunk[int(bv.get("byteOffset", 0)) : int(bv.get("byteOffset", 0)) + int(bv["byteLength"])]
        with Image.open(io.BytesIO(raw_img)) as im:
            im = im.convert("RGB")
            im.thumbnail((max_tex_size, max_tex_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            img_bytes = buf.getvalue()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    b_pos = pad4(v_dec.tobytes())
    b_nrm = pad4(n_dec.tobytes())
    b_uv = pad4(uv_dec.tobytes())
    b_img = pad4(img_bytes)
    new_bin = b_pos + b_nrm + b_uv + b_img

    cnt = int(len(v_dec))
    new_gltf: dict = {
        "asset": {"version": "2.0", "generator": "GraficaGameJam-Optimizer"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "mode": 4}]}],
        "buffers": [{"byteLength": len(new_bin)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_dec.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": len(b_pos), "byteLength": len(n_dec.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": len(b_pos) + len(b_nrm), "byteLength": len(uv_dec.tobytes()), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": cnt, "type": "VEC3", "min": v_dec.min(axis=0).tolist(), "max": v_dec.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": cnt, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": cnt, "type": "VEC2"},
        ],
    }
    if img_bytes:
        new_gltf["meshes"][0]["primitives"][0]["material"] = 0
        new_gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.05, "roughnessFactor": 0.85}}]
        new_gltf["textures"] = [{"source": 0}]
        new_gltf["images"] = [{"bufferView": 3, "mimeType": mime}]
        new_gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(b_pos) + len(b_nrm) + len(b_uv), "byteLength": len(img_bytes)})

    jbytes = json.dumps(new_gltf, separators=(",", ":")).encode("utf-8")
    if len(jbytes) % 4:
        jbytes += b" " * (4 - (len(jbytes) % 4))
    total = 12 + 8 + len(jbytes) + 8 + len(new_bin)
    out = struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes + struct.pack("<II", len(new_bin), 0x004E4942) + new_bin
    Path(output_path).write_bytes(out)
    return tris_before, tris_after


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduce polígonos de .glb a nivel Rakion/L4D (~3,500 tris).")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tris", type=int, default=3500)
    parser.add_argument("--height", type=float, default=1.75)
    args = parser.parse_args()
    before, after = optimize_glb_file(args.input, args.output, target_tris=args.tris, target_height=args.height)
    print(f"Optimizado {args.input.name} -> {args.output.name}: {before:,} -> {after:,} triángulos")


if __name__ == "__main__":
    main()
