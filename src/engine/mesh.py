"""Gestión de mallas 3D (VAO/VBO/EBO), mallas esqueléticas en GPU y primitivas."""

from __future__ import annotations
import ctypes
import math
from pathlib import Path
import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_DYNAMIC_DRAW,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FALSE,
    GL_FLOAT,
    GL_STATIC_DRAW,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDrawArrays,
    glDrawElements,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glVertexAttribPointer,
)


def ctypes_offset(offset_bytes: int):
    return ctypes.c_void_p(offset_bytes)


class Mesh:
    """Almacena un VAO/VBO (y EBO opcional) con posiciones, normales y coordenadas UV."""

    def __init__(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray | None = None,
        dynamic: bool = False,
    ) -> None:
        self.vertex_count = int(len(vertices))
        self.index_count = int(len(indices)) if indices is not None else 0
        usage = GL_DYNAMIC_DRAW if dynamic else GL_STATIC_DRAW
        data = np.hstack([vertices, normals, uvs]).astype(np.float32)

        self.vao = int(glGenVertexArrays(1))
        self.vbo = int(glGenBuffers(1))
        self.ebo = int(glGenBuffers(1)) if indices is not None else 0

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, usage)

        if indices is not None:
            idx_u32 = np.ascontiguousarray(indices, dtype=np.uint32)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx_u32.nbytes, idx_u32, usage)

        stride = 8 * 4  # 3 pos + 3 normal + 2 uv (float32)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, None)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes_offset(3 * 4))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes_offset(6 * 4))

        glBindVertexArray(0)

    def update_buffers(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray | None = None,
    ) -> None:
        """Actualiza un VBO dinámico (por ejemplo, estelas curvas de corte)."""
        self.vertex_count = int(len(vertices))
        data = np.hstack([vertices, normals, uvs]).astype(np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
        if indices is not None and self.ebo:
            self.index_count = int(len(indices))
            idx_u32 = np.ascontiguousarray(indices, dtype=np.uint32)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx_u32.nbytes, idx_u32, GL_DYNAMIC_DRAW)

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        if self.ebo and self.index_count > 0:
            glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        elif self.vertex_count > 0:
            glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)

    def dispose(self) -> None:
        if self.ebo:
            glDeleteBuffers(1, [self.ebo])
            self.ebo = 0
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0


class SkinnedGpuMesh:
    """Malla orgánica continua con VBO/EBO estáticos en GPU y 4 huesos por vértice."""

    def __init__(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        bone_indices: np.ndarray,
        bone_weights: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.bind_verts = np.ascontiguousarray(positions, dtype=np.float32)
        self.bind_norms = np.ascontiguousarray(normals, dtype=np.float32)
        self.uvs = np.ascontiguousarray(uvs, dtype=np.float32)
        self.bone_indices = np.ascontiguousarray(bone_indices, dtype=np.float32)
        self.bone_weights = np.ascontiguousarray(bone_weights, dtype=np.float32)
        self.indices = np.ascontiguousarray(indices, dtype=np.uint32)
        self.vertex_count = int(len(self.bind_verts))
        self.index_count = int(len(self.indices))

        self.vao = 0
        self.vbo = 0
        self.ebo = 0

    def _ensure_gpu_buffers(self) -> None:
        if self.vao != 0:
            return
        interleaved = np.hstack(
            [self.bind_verts, self.bind_norms, self.uvs, self.bone_indices, self.bone_weights]
        ).astype(np.float32)

        self.vao = int(glGenVertexArrays(1))
        self.vbo = int(glGenBuffers(1))
        self.ebo = int(glGenBuffers(1))

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, GL_STATIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)

        stride = 16 * 4  # 3 pos + 3 norm + 2 uv + 4 joints + 4 weights = 64 bytes
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, None)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes_offset(3 * 4))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes_offset(6 * 4))
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, stride, ctypes_offset(8 * 4))
        glEnableVertexAttribArray(4)
        glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, stride, ctypes_offset(12 * 4))

        glBindVertexArray(0)

    def evaluate_cpu(self, bone_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evalúa el skinning de 4 huesos en CPU (útil para pruebas unitarias sin contexto GL)."""
        idx = np.clip(np.rint(self.bone_indices).astype(np.int32), 0, len(bone_mats) - 1)
        w = self.bone_weights
        v = self.bind_verts
        n = self.bind_norms

        out_v = np.zeros_like(v, dtype=np.float32)
        out_n = np.zeros_like(n, dtype=np.float32)
        for slot in range(4):
            wk = w[:, slot : slot + 1]
            mk = bone_mats[idx[:, slot]]
            vk = np.einsum("nij,nj->ni", mk[:, :3, :3], v) + mk[:, :3, 3]
            nk = np.einsum("nij,nj->ni", mk[:, :3, :3], n)
            out_v += vk * wk
            out_n += nk * wk
        nlen = np.linalg.norm(out_n, axis=1, keepdims=True)
        out_n = np.divide(out_n, np.maximum(nlen, 1e-6)).astype(np.float32)
        return out_v, out_n

    def draw_skinned(self, shader, bone_mats: np.ndarray, model_mat: np.ndarray) -> None:
        """Envía matrices óseas al vertex shader y dibuja con EBO estático en una sola llamada."""
        self._ensure_gpu_buffers()
        shader.set_int("use_skinning", 1)
        shader.set_mat4("model_mat", model_mat)
        shader.set_mat4_array("bone_mats[0]", bone_mats)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        shader.set_int("use_skinning", 0)

    def dispose(self) -> None:
        if self.ebo:
            glDeleteBuffers(1, [self.ebo])
            self.ebo = 0
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0


def create_box_mesh() -> Mesh:
    """Crea un cubo unitario centrado en el origen (lado 1.0)."""
    faces = [
        ((-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5), (0.0, 0.0, 1.0)),
        ((0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.0, 0.0, -1.0)),
        ((-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5), (-1.0, 0.0, 0.0)),
        ((0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (1.0, 0.0, 0.0)),
        ((-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (0.0, 1.0, 0.0)),
        ((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5), (0.0, -1.0, 0.0)),
    ]
    verts, norms, uvs = [], [], []
    quad_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for p0, p1, p2, p3, n in faces:
        for idx in (0, 1, 2, 0, 2, 3):
            verts.append((p0, p1, p2, p3)[idx])
            norms.append(n)
            uvs.append(quad_uvs[idx])
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def create_pyramid_mesh() -> Mesh:
    """Crea una pirámide cuadrangular unitaria."""
    apex = (0.0, 0.5, 0.0)
    base = [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (-0.5, -0.5, -0.5)]
    verts, norms, uvs = [], [], []

    for i in range(4):
        p0 = base[i]
        p1 = base[(i + 1) % 4]
        v1 = np.array(p1) - np.array(p0)
        v2 = np.array(apex) - np.array(p0)
        n = np.cross(v1, v2)
        norm_len = np.linalg.norm(n)
        n_unit = tuple((n / norm_len).tolist()) if norm_len > 1e-6 else (0.0, 1.0, 0.0)
        for pt, uv in ((p0, (0.0, 0.0)), (p1, (1.0, 0.0)), (apex, (0.5, 1.0))):
            verts.append(pt)
            norms.append(n_unit)
            uvs.append(uv)

    for idx in (0, 3, 2, 0, 2, 1):
        verts.append(base[idx])
        norms.append((0.0, -1.0, 0.0))
        uvs.append((0.0, 0.0))

    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def create_cylinder_mesh(segments: int = 24) -> Mesh:
    """Crea un cilindro/disco unitario centrado en el origen (diámetro 1.0, altura 1.0)."""
    verts, norms, uvs = [], [], []
    r = 0.5
    for i in range(segments):
        a0 = (2.0 * math.pi * i) / segments
        a1 = (2.0 * math.pi * (i + 1)) / segments
        x0, z0 = math.cos(a0) * r, math.sin(a0) * r
        x1, z1 = math.cos(a1) * r, math.sin(a1) * r

        verts.extend([(0.0, 0.5, 0.0), (x1, 0.5, z1), (x0, 0.5, z0)])
        norms.extend([(0.0, 1.0, 0.0)] * 3)
        uvs.extend([(0.5, 0.5), (0.5 + x1, 0.5 + z1), (0.5 + x0, 0.5 + z0)])

        verts.extend([(0.0, -0.5, 0.0), (x0, -0.5, z0), (x1, -0.5, z1)])
        norms.extend([(0.0, -1.0, 0.0)] * 3)
        uvs.extend([(0.5, 0.5), (0.5 + x0, 0.5 + z0), (0.5 + x1, 0.5 + z1)])

        nx0, nz0 = math.cos(a0), math.sin(a0)
        nx1, nz1 = math.cos(a1), math.sin(a1)
        p0b, p1b = (x0, -0.5, z0), (x1, -0.5, z1)
        p0t, p1t = (x0, 0.5, z0), (x1, 0.5, z1)
        verts.extend([p0b, p1b, p1t, p0b, p1t, p0t])
        norms.extend([(nx0, 0.0, nz0), (nx1, 0.0, nz1), (nx1, 0.0, nz1), (nx0, 0.0, nz0), (nx1, 0.0, nz1), (nx0, 0.0, nz0)])
        uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def create_uv_sphere_mesh(stacks: int = 12, slices: int = 18, radius: float = 0.5) -> Mesh:
    """Crea una esfera UV suave centrada en el origen con winding CCW exterior."""
    verts, norms, uvs = [], [], []
    for i in range(stacks):
        p0 = -math.pi * 0.5 + math.pi * (i / stacks)
        p1 = -math.pi * 0.5 + math.pi * ((i + 1) / stacks)
        v0, v1 = i / stacks, (i + 1) / stacks
        for j in range(slices):
            u0, u1 = j / slices, (j + 1) / slices
            t0, t1 = 2.0 * math.pi * u0, 2.0 * math.pi * u1
            pts, nrms, q_uv = [], [], []
            for ph, th, uu, vv in ((p0, t0, u0, v0), (p0, t1, u1, v0), (p1, t1, u1, v1), (p1, t0, u0, v1)):
                nx = math.cos(ph) * math.cos(th)
                ny = math.sin(ph)
                nz = -math.cos(ph) * math.sin(th)
                pts.append((radius * nx, radius * ny, radius * nz))
                nrms.append((nx, ny, nz))
                q_uv.append((uu, vv))
            for idx in (0, 1, 2, 0, 2, 3):
                verts.append(pts[idx])
                norms.append(nrms[idx])
                uvs.append(q_uv[idx])
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def create_torus_ring_mesh(
    major_r: float = 0.5,
    minor_r: float = 0.08,
    major_segs: int = 28,
    minor_segs: int = 8,
) -> Mesh:
    """Crea un anillo toroidal continuo en el plano XZ (ideal para ondas sísmicas y auras)."""
    verts, norms, uvs = [], [], []
    for i in range(major_segs):
        u0, u1 = i / major_segs, (i + 1) / major_segs
        a0, a1 = 2.0 * math.pi * u0, 2.0 * math.pi * u1
        ca0, sa0 = math.cos(a0), math.sin(a0)
        ca1, sa1 = math.cos(a1), math.sin(a1)
        for j in range(minor_segs):
            v0, v1 = j / minor_segs, (j + 1) / minor_segs
            b0, b1 = 2.0 * math.pi * v0, 2.0 * math.pi * v1
            pts, nrms, q_uv = [], [], []
            for ca, sa, b, uu, vv in (
                (ca0, sa0, b0, u0, v0),
                (ca1, sa1, b0, u1, v0),
                (ca1, sa1, b1, u1, v1),
                (ca0, sa0, b1, u0, v1),
            ):
                cb, sb = math.cos(b), math.sin(b)
                r = major_r + minor_r * cb
                pts.append((r * ca, minor_r * sb, -r * sa))
                nrms.append((cb * ca, sb, -cb * sa))
                q_uv.append((uu, vv))
            for idx in (0, 1, 2, 0, 2, 3):
                verts.append(pts[idx])
                norms.append(nrms[idx])
                uvs.append(q_uv[idx])
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def load_obj_mesh(path: Path) -> Mesh:
    """Carga un archivo .obj triangular (v, vt, vn, f) compatible con los recursos del curso."""
    raw_v: list[tuple[float, float, float]] = []
    raw_vt: list[tuple[float, float]] = []
    raw_vn: list[tuple[float, float, float]] = []
    verts, norms, uvs = [], [], []

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()[1:4]
            raw_v.append((float(parts[0]), float(parts[1]), float(parts[2])))
        elif line.startswith("vt "):
            parts = line.split()[1:3]
            raw_vt.append((float(parts[0]), float(parts[1])))
        elif line.startswith("vn "):
            parts = line.split()[1:4]
            raw_vn.append((float(parts[0]), float(parts[1]), float(parts[2])))
        elif line.startswith("f "):
            tokens = line.split()[1:]
            for i in range(1, len(tokens) - 1):
                for tok in (tokens[0], tokens[i], tokens[i + 1]):
                    indices = tok.split("/")
                    vi = int(indices[0]) - 1
                    verts.append(raw_v[vi])
                    if len(indices) > 1 and indices[1]:
                        uvs.append(raw_vt[int(indices[1]) - 1])
                    else:
                        uvs.append((0.0, 0.0))
                    if len(indices) > 2 and indices[2]:
                        norms.append(raw_vn[int(indices[2]) - 1])
                    else:
                        norms.append((0.0, 1.0, 0.0))

    return Mesh(
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
    )


def create_skydome_mesh(radius: float = 170.0, stacks: int = 24, slices: int = 48) -> Mesh:
    """Crea una bóveda esférica equirectangular 360°."""
    verts, norms, uvs = [], [], []
    phi_min = -math.pi * 0.5
    phi_max = math.pi * 0.5
    for i in range(stacks):
        phi0 = phi_min + (phi_max - phi_min) * (i / stacks)
        phi1 = phi_min + (phi_max - phi_min) * ((i + 1) / stacks)
        v0 = (phi0 / math.pi) + 0.5
        v1 = (phi1 / math.pi) + 0.5
        for j in range(slices):
            u0 = j / slices
            u1 = (j + 1) / slices
            th0 = 2.0 * math.pi * u0
            th1 = 2.0 * math.pi * u1
            pts, nrms, uv_pts = [], [], []
            for ph, th, uu, vv in (
                (phi0, th0, u0, v0),
                (phi1, th0, u0, v1),
                (phi1, th1, u1, v1),
                (phi0, th1, u1, v0),
            ):
                nx = math.cos(ph) * math.cos(th)
                ny = math.sin(ph)
                nz = math.cos(ph) * math.sin(th)
                pts.append((radius * nx, radius * ny, radius * nz))
                nrms.append((-nx, -ny, -nz))
                uv_pts.append((uu, vv))
            for idx in (0, 2, 1, 0, 3, 2):
                verts.append(pts[idx])
                norms.append(nrms[idx])
                uvs.append(uv_pts[idx])

    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def create_panorama_cylinder_mesh(
    radius: float,
    y_bot: float,
    y_top: float,
    uv_rep: float = 3.0,
    slices: int = 72,
) -> Mesh:
    """Crea una banda cilíndrica panorámica para montañas verdes y nubes reales."""
    verts, norms, uvs = [], [], []
    for i in range(slices):
        f0 = i / slices
        f1 = (i + 1) / slices
        a0 = 2.0 * math.pi * f0
        a1 = 2.0 * math.pi * f1
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p0b = (radius * c0, y_bot, radius * s0)
        p1b = (radius * c1, y_bot, radius * s1)
        p1t = (radius * c1, y_top, radius * s1)
        p0t = (radius * c0, y_top, radius * s0)
        nrm = (-c0, 0.0, -s0)
        u0, u1 = f0 * uv_rep, f1 * uv_rep
        pts = (p0b, p1b, p1t, p0t)
        uv_q = ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))
        for idx in (0, 2, 1, 0, 3, 2):
            verts.append(pts[idx])
            norms.append(nrm)
            uvs.append(uv_q[idx])

    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))
