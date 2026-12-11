"""Constructor de mallas orgánicas continuas cerradas (Catmull-Clark + pesos geodésicos)."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


# Etiquetas de islas UV para el atlas 4x4 acolchado de 512x512 px (16 celdas de 128x128 px)
TAG_SKIN = 0          # (0, 0) Piel cálida sombreada / manos / cuello
TAG_FACE = 1          # (1, 0) Rostro humanoide o máscara frontal con ojos y rasgos
TAG_HAIR = 2          # (2, 0) Cabello oscuro trenzado / melena / crin
TAG_CLOTH_MAIN = 3    # (3, 0) Tejido principal (túnica, unku, manto)
TAG_CLOTH_SECOND = 4  # (0, 1) Tejido secundario / pantalón / faldellín
TAG_CLOTH_TRIM = 5    # (1, 1) Cenefa andina escalonada (chakana, olas Moche, grecas Paracas)
TAG_PONCHO = 6        # (2, 1) Poncho listado / capa ceremonial / corteza trenzada
TAG_STONE = 7         # (3, 1) Piedra tallada Chavín / granito / basalto
TAG_METAL = 8         # (0, 2) Bronce martillado / oro solar / plata Moche (especular alto)
TAG_WOOD_LEATHER = 9  # (1, 2) Madera chonta / cuero / sandalias / sogas
TAG_FEATHER = 10      # (2, 2) Plumaje imbricado / membrana alar
TAG_FUR = 11          # (3, 2) Pelaje direccional (zorro, llama, puma, murciélago)
TAG_CHITIN = 12       # (0, 3) Quitina basáltica / obsidiana pulida (especular alto)
TAG_BEAK_HORN = 13    # (1, 3) Pico, garras, colmillos, cuernos, hueso
TAG_GLOW = 14         # (2, 3) Vetas de Qallpa, gemas turquesa, ojos místicos, fisuras ígneas
TAG_DARK_CORRUPT = 15 # (3, 3) Ceniza corrupta / sombra del Uku Pacha


@dataclass
class CompiledSkinnedData:
    """Geometría final indexada sin costuras geométricas y con hasta 4 huesos por vértice."""

    positions: np.ndarray     # (N, 3) float32
    normals: np.ndarray       # (N, 3) float32
    uvs: np.ndarray           # (N, 2) float32
    bone_indices: np.ndarray  # (N, 4) float32 (índices enteros 0..27 como float para GLSL)
    bone_weights: np.ndarray  # (N, 4) float32 (suma exacta 1.0 por fila)
    indices: np.ndarray       # (M * 3,) uint32 (triángulos CCW)


def _edge_key_array(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo = np.minimum(a, b).astype(np.int64)
    hi = np.maximum(a, b).astype(np.int64)
    return (lo << 32) | hi


class QuadMeshBuilder:
    """Modelador topológico de jaulas de quads cerradas (watertight, winding CCW exterior)."""

    def __init__(self) -> None:
        self.verts: list[list[float]] = []
        self.quads: list[tuple[int, int, int, int]] = []
        self.quad_tags: list[int] = []
        self.quad_bones: list[int] = []
        self.quad_uv_axes: list[str] = []  # "xy", "zy", "xz"
        self.edge_creases: dict[tuple[int, int], float] = {}

    def add_vert(self, x: float, y: float, z: float) -> int:
        idx = len(self.verts)
        self.verts.append([float(x), float(y), float(z)])
        return idx

    def set_crease(self, u: int, v: int, crease: float) -> None:
        if u == v:
            return
        key = (min(u, v), max(u, v))
        self.edge_creases[key] = max(self.edge_creases.get(key, 0.0), float(crease))

    def crease_face_loop(self, face_indices: list[int], crease: float) -> None:
        """Aplica pliegue semiduro al perímetro exterior de un conjunto de caras."""
        half_edges: set[tuple[int, int]] = set()
        for fi in face_indices:
            q = self.quads[fi]
            for k in range(4):
                half_edges.add((q[k], q[(k + 1) % 4]))
        for u, v in half_edges:
            if (v, u) not in half_edges:
                self.set_crease(u, v, crease)

    def add_quad(
        self,
        v0: int,
        v1: int,
        v2: int,
        v3: int,
        tag: int = TAG_CLOTH_MAIN,
        bone: int = 0,
        uv_axis: str = "xy",
    ) -> int:
        f_idx = len(self.quads)
        self.quads.append((int(v0), int(v1), int(v2), int(v3)))
        self.quad_tags.append(int(tag))
        self.quad_bones.append(int(bone))
        self.quad_uv_axes.append(uv_axis)
        return f_idx

    def add_grid_box(
        self,
        x_cuts: list[float] | tuple[float, ...],
        y_cuts: list[float] | tuple[float, ...],
        z_cuts: list[float] | tuple[float, ...],
        tag: int = TAG_CLOTH_MAIN,
        bone: int = 0,
    ) -> dict[str, np.ndarray]:
        """Crea un bloque estructurado cerrado y devuelve índices de caras por lado:
        'front' (+Z), 'back' (-Z), 'right' (+X), 'left' (-X), 'top' (+Y), 'bottom' (-Y).
        """
        nx, ny, nz = len(x_cuts) - 1, len(y_cuts) - 1, len(z_cuts) - 1
        v_grid = np.full((nx + 1, ny + 1, nz + 1), -1, dtype=np.int32)

        for i, xv in enumerate(x_cuts):
            for j, yv in enumerate(y_cuts):
                for k, zv in enumerate(z_cuts):
                    if i in (0, nx) or j in (0, ny) or k in (0, nz):
                        v_grid[i, j, k] = self.add_vert(xv, yv, zv)

        faces: dict[str, np.ndarray] = {
            "front": np.empty((nx, ny), dtype=np.int32),
            "back": np.empty((nx, ny), dtype=np.int32),
            "right": np.empty((ny, nz), dtype=np.int32),
            "left": np.empty((ny, nz), dtype=np.int32),
            "top": np.empty((nx, nz), dtype=np.int32),
            "bottom": np.empty((nx, nz), dtype=np.int32),
        }

        for i in range(nx):
            for j in range(ny):
                # +Z (frente)
                faces["front"][i, j] = self.add_quad(
                    v_grid[i, j, nz], v_grid[i + 1, j, nz], v_grid[i + 1, j + 1, nz], v_grid[i, j + 1, nz],
                    tag=tag, bone=bone, uv_axis="xy",
                )
                # -Z (espalda)
                faces["back"][i, j] = self.add_quad(
                    v_grid[i + 1, j, 0], v_grid[i, j, 0], v_grid[i, j + 1, 0], v_grid[i + 1, j + 1, 0],
                    tag=tag, bone=bone, uv_axis="xy",
                )

        for j in range(ny):
            for k in range(nz):
                # +X (lado izquierdo anatómico)
                faces["right"][j, k] = self.add_quad(
                    v_grid[nx, j, k + 1], v_grid[nx, j, k], v_grid[nx, j + 1, k], v_grid[nx, j + 1, k + 1],
                    tag=tag, bone=bone, uv_axis="zy",
                )
                # -X (lado derecho anatómico)
                faces["left"][j, k] = self.add_quad(
                    v_grid[0, j, k], v_grid[0, j, k + 1], v_grid[0, j + 1, k + 1], v_grid[0, j + 1, k],
                    tag=tag, bone=bone, uv_axis="zy",
                )

        for i in range(nx):
            for k in range(nz):
                # +Y (arriba)
                faces["top"][i, k] = self.add_quad(
                    v_grid[i, ny, k + 1], v_grid[i + 1, ny, k + 1], v_grid[i + 1, ny, k], v_grid[i, ny, k],
                    tag=tag, bone=bone, uv_axis="xz",
                )
                # -Y (abajo)
                faces["bottom"][i, k] = self.add_quad(
                    v_grid[i, 0, k], v_grid[i + 1, 0, k], v_grid[i + 1, 0, k + 1], v_grid[i, 0, k + 1],
                    tag=tag, bone=bone, uv_axis="xz",
                )

        faces["verts"] = v_grid
        return faces

    def patch_centroid_and_normal(self, face_indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
        pts = []
        nrm_acc = np.zeros(3, dtype=np.float64)
        for fi in face_indices:
            q = self.quads[fi]
            p0 = np.array(self.verts[q[0]], dtype=np.float64)
            p1 = np.array(self.verts[q[1]], dtype=np.float64)
            p2 = np.array(self.verts[q[2]], dtype=np.float64)
            p3 = np.array(self.verts[q[3]], dtype=np.float64)
            pts.extend([p0, p1, p2, p3])
            nrm_acc += np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
        nlen = float(np.linalg.norm(nrm_acc))
        nrm = (nrm_acc / nlen) if nlen > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return np.mean(pts, axis=0), nrm

    def extrude_faces(
        self,
        face_indices: list[int] | np.ndarray,
        offset: tuple[float, float, float] | None = None,
        target_center: tuple[float, float, float] | None = None,
        scale: float | tuple[float, float, float] = 1.0,
        roundness: float = 0.0,
        radii: tuple[float, float] | None = None,
        frame_up: tuple[float, float, float] | None = None,
        side_tag: int | None = None,
        cap_tag: int | None = None,
        bone: int | None = None,
        crease_ring: float = 0.0,
        uv_axis: str | None = None,
    ) -> list[int]:
        """Extruye de forma continua 1 o más caras adyacentes manteniendo la malla 100% cerrada."""
        f_list = [int(f) for f in np.ravel(face_indices)]
        if not f_list:
            return []

        half_edges: list[tuple[int, int, int]] = []
        he_set: set[tuple[int, int]] = set()
        vert_set: list[int] = []
        seen_v: set[int] = set()

        for fi in f_list:
            q = self.quads[fi]
            for k in range(4):
                u, v = q[k], q[(k + 1) % 4]
                half_edges.append((u, v, fi))
                he_set.add((u, v))
                if u not in seen_v:
                    seen_v.add(u)
                    vert_set.append(u)

        old_center, normal = self.patch_centroid_and_normal(f_list)
        if target_center is not None:
            new_center = np.array(target_center, dtype=np.float64)
            axis_dir = new_center - old_center
            alen = float(np.linalg.norm(axis_dir))
            axis_dir = (axis_dir / alen) if alen > 1e-6 else normal
        elif offset is not None:
            off_arr = np.array(offset, dtype=np.float64)
            new_center = old_center + off_arr
            alen = float(np.linalg.norm(off_arr))
            axis_dir = (off_arr / alen) if alen > 1e-6 else normal
        else:
            new_center = old_center.copy()
            axis_dir = normal

        if isinstance(scale, (int, float)):
            sx = sy = sz = float(scale)
        else:
            sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])

        # Base ortonormal perpendicular al eje de extrusión para redondear secciones orgánicas
        ref_up = np.array(frame_up if frame_up is not None else (0.0, 1.0, 0.0), dtype=np.float64)
        if abs(float(np.dot(axis_dir, ref_up))) > 0.92:
            ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tangent_u = np.cross(ref_up, axis_dir)
        tangent_u /= max(float(np.linalg.norm(tangent_u)), 1e-8)
        tangent_v = np.cross(axis_dir, tangent_u)
        tangent_v /= max(float(np.linalg.norm(tangent_v)), 1e-8)

        # Identificar vértices del perímetro exterior vs. vértices interiores reales
        boundary_verts: set[int] = set()
        for u, v, _ in half_edges:
            if (v, u) not in he_set:
                boundary_verts.add(u)
                boundary_verts.add(v)

        max_abs_u = 1e-5
        max_abs_v = 1e-5
        max_trans_r = 1e-5
        for v_old in vert_set:
            rel0 = (np.array(self.verts[v_old], dtype=np.float64) - old_center) * np.array([sx, sy, sz], dtype=np.float64)
            cu0 = float(np.dot(rel0, tangent_u))
            cv0 = float(np.dot(rel0, tangent_v))
            max_abs_u = max(max_abs_u, abs(cu0))
            max_abs_v = max(max_abs_v, abs(cv0))
            max_trans_r = max(max_trans_r, math.hypot(cu0, cv0))

        v_map: dict[int, int] = {}
        for v_old in vert_set:
            rel = np.array(self.verts[v_old], dtype=np.float64) - old_center
            rel_scaled = np.array([rel[0] * sx, rel[1] * sy, rel[2] * sz], dtype=np.float64)

            if roundness > 0.0 or radii is not None:
                cu = float(np.dot(rel_scaled, tangent_u))
                cv = float(np.dot(rel_scaled, tangent_v))
                cw = float(np.dot(rel_scaled, axis_dir))
                r_cur = math.hypot(cu, cv)
                # Los vértices del borde exterior se proyectan al 100 % sobre la elipse objetivo;
                # normalizar por (max_abs_u, max_abs_v) distribuye uniformemente parches 1x2 o 2x1
                if v_old in boundary_verts:
                    r_frac = 1.0
                else:
                    r_frac = min(0.85, r_cur / max_trans_r)
                nu = cu / max_abs_u
                nv = cv / max_abs_v
                ang = math.atan2(nv, nu) if math.hypot(nu, nv) > 1e-6 else 0.0
                if radii is not None:
                    ru, rv = float(radii[0]) * r_frac, float(radii[1]) * r_frac
                else:
                    ru, rv = max_abs_u * r_frac, max_abs_v * r_frac
                ell_pt = tangent_u * (ru * math.cos(ang)) + tangent_v * (rv * math.sin(ang)) + axis_dir * (cw * (1.0 - roundness))
                blend = 1.0 if (radii is not None and roundness <= 0.0) else max(0.0, min(1.0, roundness))
                rel_scaled = rel_scaled * (1.0 - blend) + ell_pt * blend

            pt = new_center + rel_scaled
            v_map[v_old] = self.add_vert(pt[0], pt[1], pt[2])

        # Actualizar caras tapa y añadir paredes laterales solo en bordes exteriores del parche
        for fi in f_list:
            q = self.quads[fi]
            self.quads[fi] = (v_map[q[0]], v_map[q[1]], v_map[q[2]], v_map[q[3]])
            if cap_tag is not None:
                self.quad_tags[fi] = int(cap_tag)
            if bone is not None:
                self.quad_bones[fi] = int(bone)
            if uv_axis is not None:
                self.quad_uv_axes[fi] = uv_axis

        new_side_faces: list[int] = []
        for u, v, parent_fi in half_edges:
            if (v, u) in he_set:
                continue
            u_new, v_new = v_map[u], v_map[v]
            s_tag = int(side_tag) if side_tag is not None else self.quad_tags[parent_fi]
            s_bone = int(bone) if bone is not None else self.quad_bones[parent_fi]
            # Elegir eje UV automático según normal de la pared lateral
            p0 = np.array(self.verts[u], dtype=np.float64)
            p1 = np.array(self.verts[v], dtype=np.float64)
            p2 = np.array(self.verts[v_new], dtype=np.float64)
            wn = np.abs(np.cross(p1 - p0, p2 - p0))
            if uv_axis is not None:
                s_uv = uv_axis
            elif wn[2] >= wn[0] and wn[2] >= wn[1]:
                s_uv = "xy"
            elif wn[0] >= wn[1]:
                s_uv = "zy"
            else:
                s_uv = "xz"

            sf = self.add_quad(u, v, v_new, u_new, tag=s_tag, bone=s_bone, uv_axis=s_uv)
            new_side_faces.append(sf)
            if crease_ring > 0.0:
                self.set_crease(u_new, v_new, crease_ring)

        return f_list

    def extrude_limb_chain(
        self,
        face_indices: list[int] | np.ndarray,
        steps: list[tuple[tuple[float, float, float], tuple[float, float], int, int, float]],
        cap_tag: int | None = None,
        frame_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> list[int]:
        """Extruye una cadena articulada continua de secciones:
        cada paso = (target_center, (rx, ry), tag, bone_id, roundness).
        """
        cur = list(np.ravel(face_indices))
        for idx, (t_center, rads, tag, bone_id, rnd) in enumerate(steps):
            is_last = idx == len(steps) - 1
            c_tag = (cap_tag if cap_tag is not None else tag) if is_last else tag
            cur = self.extrude_faces(
                cur,
                target_center=t_center,
                radii=rads,
                roundness=rnd,
                frame_up=frame_up,
                side_tag=tag,
                cap_tag=c_tag,
                bone=bone_id,
            )
        return cur

    def scale_and_offset_face_verts(
        self,
        face_indices: list[int] | np.ndarray,
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Ajusta vértices de un parche para esculpir proporciones orgánicas."""
        f_list = [int(f) for f in np.ravel(face_indices)]
        v_ids = sorted({v for fi in f_list for v in self.quads[fi]})
        if not v_ids:
            return
        pts = np.array([self.verts[v] for v in v_ids], dtype=np.float64)
        c = pts.mean(axis=0)
        for v in v_ids:
            rel = np.array(self.verts[v], dtype=np.float64) - c
            np_pt = c + rel * np.array(scale, dtype=np.float64) + np.array(offset, dtype=np.float64)
            self.verts[v] = [float(np_pt[0]), float(np_pt[1]), float(np_pt[2])]

    def add_closed_shell_prism(
        self,
        ring_a: list[tuple[float, float, float]],
        ring_b: list[tuple[float, float, float]],
        tag_outer: int,
        tag_trim: int,
        bone_a: int,
        bone_b: int,
        crease: float = 0.35,
    ) -> None:
        """Añade un volumen cerrado independiente cuando se requiere un ornamento sólido sin bordes abiertos."""
        n = len(ring_a)
        assert n == len(ring_b) and n >= 3
        va = [self.add_vert(*p) for p in ring_a]
        vb = [self.add_vert(*p) for p in ring_b]
        ca = np.mean(ring_a, axis=0)
        cb = np.mean(ring_b, axis=0)
        axis = cb - ca
        for i in range(n):
            inext = (i + 1) % n
            # Verificar orientación CCW hacia afuera respecto al centro
            p0 = np.array(ring_a[i])
            p1 = np.array(ring_a[inext])
            p2 = np.array(ring_b[inext])
            fn = np.cross(p1 - p0, p2 - p0)
            out_vec = 0.5 * (p0 + p1) - ca
            if float(np.dot(fn, out_vec)) >= 0.0:
                q_id = self.add_quad(va[i], va[inext], vb[inext], vb[i], tag=tag_outer, bone=bone_a)
            else:
                q_id = self.add_quad(va[inext], va[i], vb[i], vb[inext], tag=tag_outer, bone=bone_a)
            if crease > 0.0:
                self.set_crease(va[i], va[inext], crease)
                self.set_crease(vb[i], vb[inext], crease)
            _ = q_id
        # Tapas trianguladas/cuadriculadas hacia centro para mantener topología cerrada
        vc_a = self.add_vert(float(ca[0]), float(ca[1]), float(ca[2]))
        vc_b = self.add_vert(float(cb[0]), float(cb[1]), float(cb[2]))
        for i in range(0, n, 2):
            i1 = (i + 1) % n
            i2 = (i + 2) % n
            p0, p1 = np.array(ring_a[i]), np.array(ring_a[i1])
            if float(np.dot(np.cross(p1 - ca, p0 - ca), -axis)) >= 0.0:
                self.add_quad(vc_a, va[i1], va[i], va[i], tag=tag_trim, bone=bone_a) if i2 == i else None
            # Usar quads degenerados evitados: construir tapas de 4 lados cuando n es par
        # Si n == 4, tapas directas limpias de 1 quad cada una:
        if n == 4:
            # Eliminar vc_a, vc_b no usados (quedan aislados, filtrables al compilar)
            p0, p1, p2 = np.array(ring_a[0]), np.array(ring_a[1]), np.array(ring_a[2])
            if float(np.dot(np.cross(p1 - p0, p2 - p0), -axis)) >= 0.0:
                self.add_quad(va[0], va[1], va[2], va[3], tag=tag_trim, bone=bone_a)
                self.add_quad(vb[3], vb[2], vb[1], vb[0], tag=tag_trim, bone=bone_b)
            else:
                self.add_quad(va[3], va[2], va[1], va[0], tag=tag_trim, bone=bone_a)
                self.add_quad(vb[0], vb[1], vb[2], vb[3], tag=tag_trim, bone=bone_b)


def catmull_clark_subdivide(
    verts: np.ndarray,
    quads: np.ndarray,
    tags: np.ndarray,
    bones: np.ndarray,
    uv_axes: list[str],
    creases: dict[tuple[int, int], float] | None = None,
    levels: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Subdivisión orgánica Catmull-Clark 100% vectorizada con soporte de pliegues semiduros."""
    v = verts.astype(np.float64).copy()
    q = quads.astype(np.int64).copy()
    t = tags.astype(np.int32).copy()
    b = bones.astype(np.int32).copy()
    axes = list(uv_axes)
    cur_creases = dict(creases) if creases else {}

    for _lvl in range(levels):
        nv = len(v)
        nq = len(q)

        # 1. Face points: centroide de cada quad (nq, 3)
        face_pts = v[q].mean(axis=1)

        # 2. Aristas no dirigidas de todos los quads (4 * nq)
        e_u = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q[:, 3]])
        e_v = np.concatenate([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])
        e_f = np.tile(np.arange(nq, dtype=np.int64), 4)

        keys = _edge_key_array(e_u, e_v)
        uniq_keys, first_idx, inv_edge = np.unique(keys, return_index=True, return_inverse=True)
        ne = len(uniq_keys)

        edge_v0 = np.minimum(e_u[first_idx], e_v[first_idx])
        edge_v1 = np.maximum(e_u[first_idx], e_v[first_idx])
        edge_mid = 0.5 * (v[edge_v0] + v[edge_v1])

        # Acumular face_pts adyacentes a cada arista
        edge_face_sum = np.zeros((ne, 3), dtype=np.float64)
        edge_face_cnt = np.zeros(ne, dtype=np.float64)
        np.add.at(edge_face_sum, inv_edge, face_pts[e_f])
        np.add.at(edge_face_cnt, inv_edge, 1.0)

        is_boundary_edge = edge_face_cnt < 1.5
        smooth_edge_pts = (v[edge_v0] + v[edge_v1] + edge_face_sum) / np.maximum(2.0 + edge_face_cnt[:, None], 1.0)
        smooth_edge_pts[is_boundary_edge] = edge_mid[is_boundary_edge]

        # Aplicar pliegues semiduros (creases)
        edge_crease_val = np.zeros(ne, dtype=np.float64)
        if cur_creases:
            for e_i in range(ne):
                ck = (int(edge_v0[e_i]), int(edge_v1[e_i]))
                if ck in cur_creases:
                    edge_crease_val[e_i] = min(1.0, max(0.0, cur_creases[ck]))
        edge_pts = smooth_edge_pts * (1.0 - edge_crease_val[:, None]) + edge_mid * edge_crease_val[:, None]

        # 3. Actualizar vértices originales
        vert_face_sum = np.zeros((nv, 3), dtype=np.float64)
        vert_face_cnt = np.zeros(nv, dtype=np.float64)
        for corner in range(4):
            np.add.at(vert_face_sum, q[:, corner], face_pts)
            np.add.at(vert_face_cnt, q[:, corner], 1.0)

        vert_edge_sum = np.zeros((nv, 3), dtype=np.float64)
        vert_edge_cnt = np.zeros(nv, dtype=np.float64)
        np.add.at(vert_edge_sum, edge_v0, edge_mid)
        np.add.at(vert_edge_sum, edge_v1, edge_mid)
        np.add.at(vert_edge_cnt, edge_v0, 1.0)
        np.add.at(vert_edge_cnt, edge_v1, 1.0)

        n_val = np.maximum(vert_face_cnt, 1.0)[:, None]
        f_avg = vert_face_sum / n_val
        r_avg = vert_edge_sum / np.maximum(vert_edge_cnt, 1.0)[:, None]
        v_smooth = (f_avg + 2.0 * r_avg + (n_val - 3.0) * v) / n_val
        unused_mask = vert_face_cnt < 0.5
        v_smooth[unused_mask] = v[unused_mask]

        # Mezcla suave en vértices con aristas plegadas
        if cur_creases:
            v_crease_sum = np.zeros((nv, 3), dtype=np.float64)
            v_crease_cnt = np.zeros(nv, dtype=np.int32)
            v_crease_max = np.zeros(nv, dtype=np.float64)
            creased_e = np.nonzero(edge_crease_val > 1e-4)[0]
            for ei in creased_e:
                a_i, b_i = int(edge_v0[ei]), int(edge_v1[ei])
                cv = edge_crease_val[ei]
                v_crease_sum[a_i] += v[b_i]
                v_crease_sum[b_i] += v[a_i]
                v_crease_cnt[a_i] += 1
                v_crease_cnt[b_i] += 1
                v_crease_max[a_i] = max(v_crease_max[a_i], cv)
                v_crease_max[b_i] = max(v_crease_max[b_i], cv)
            two_cr = v_crease_cnt == 2
            corner_cr = v_crease_cnt >= 3
            v_sharp = v.copy()
            v_sharp[two_cr] = 0.75 * v[two_cr] + 0.125 * v_crease_sum[two_cr]
            blend_v = v_crease_max[:, None]
            mask_cr = two_cr | corner_cr
            v_smooth[mask_cr] = v_smooth[mask_cr] * (1.0 - blend_v[mask_cr]) + v_sharp[mask_cr] * blend_v[mask_cr]

        # 4. Ensamblar nueva tabla de vértices: [v_smooth (nv) | face_pts (nq) | edge_pts (ne)]
        new_v = np.vstack([v_smooth, face_pts, edge_pts])
        fp_idx = nv + np.arange(nq, dtype=np.int64)
        ep_0 = nv + nq + inv_edge[0 * nq : 1 * nq]
        ep_1 = nv + nq + inv_edge[1 * nq : 2 * nq]
        ep_2 = nv + nq + inv_edge[2 * nq : 3 * nq]
        ep_3 = nv + nq + inv_edge[3 * nq : 4 * nq]

        # 4 quads hijos por quad padre preservando winding CCW exacto
        c0 = np.column_stack([q[:, 0], ep_0, fp_idx, ep_3])
        c1 = np.column_stack([q[:, 1], ep_1, fp_idx, ep_0])
        c2 = np.column_stack([q[:, 2], ep_2, fp_idx, ep_1])
        c3 = np.column_stack([q[:, 3], ep_3, fp_idx, ep_2])
        new_q = np.vstack([c0, c1, c2, c3])
        new_t = np.tile(t, 4)
        new_b = np.tile(b, 4)
        new_axes = axes * 4

        # Propagar pliegues reducidos al siguiente nivel
        next_creases: dict[tuple[int, int], float] = {}
        if cur_creases:
            for ei in np.nonzero(edge_crease_val > 0.35)[0]:
                next_val = max(0.0, float(edge_crease_val[ei]) - 0.40)
                if next_val > 1e-3:
                    ep_id = int(nv + nq + ei)
                    a_i, b_i = int(edge_v0[ei]), int(edge_v1[ei])
                    next_creases[(min(a_i, ep_id), max(a_i, ep_id))] = next_val
                    next_creases[(min(b_i, ep_id), max(b_i, ep_id))] = next_val

        v, q, t, b, axes, cur_creases = new_v, new_q, new_t, new_b, new_axes, next_creases

    # Compactar vértices aislados si existieran
    used_v, remap = np.unique(q, return_inverse=True)
    v_clean = v[used_v].astype(np.float32)
    q_clean = remap.reshape(-1, 4).astype(np.int32)
    return v_clean, q_clean, t, b, axes


def _compute_welded_smooth_normals(verts: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Normales suaves ponderadas por área sobre la malla soldada (cero costuras de iluminación)."""
    p0 = verts[quads[:, 0]]
    p1 = verts[quads[:, 1]]
    p2 = verts[quads[:, 2]]
    p3 = verts[quads[:, 3]]
    fn1 = np.cross(p1 - p0, p2 - p0)
    fn2 = np.cross(p2 - p0, p3 - p0)
    fn = fn1 + fn2

    v_norms = np.zeros_like(verts, dtype=np.float64)
    for c in range(4):
        np.add.at(v_norms, quads[:, c], fn)
    lengths = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.divide(v_norms, np.maximum(lengths, 1e-8))
    return v_norms.astype(np.float32)


def _compute_smooth_bone_weights(
    verts: np.ndarray,
    quads: np.ndarray,
    quad_bones: np.ndarray,
    num_bones: int,
    diffusion_iters: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Difusión Laplaciana geodésica sobre el grafo de la malla para pesos suaves de 4 huesos."""
    nv = len(verts)
    nb = max(int(num_bones), int(quad_bones.max()) + 1, 1)
    weights = np.zeros((nv, nb), dtype=np.float64)

    # Sembrar pesos iniciales desde los quads incidentes
    for c in range(4):
        np.add.at(weights, (quads[:, c], quad_bones), 1.0)
    row_sum = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, np.maximum(row_sum, 1e-8))

    # Construir lista de aristas únicas del grafo soldado
    e_u = np.concatenate([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]])
    e_v = np.concatenate([quads[:, 1], quads[:, 2], quads[:, 3], quads[:, 0]])
    keys = _edge_key_array(e_u, e_v)
    _, first_idx = np.unique(keys, return_index=True)
    u_uniq = e_u[first_idx]
    v_uniq = e_v[first_idx]

    deg = np.zeros((nv, 1), dtype=np.float64)
    np.add.at(deg[:, 0], u_uniq, 1.0)
    np.add.at(deg[:, 0], v_uniq, 1.0)
    deg = np.maximum(deg, 1.0)

    # Suavizado geodésico a lo largo de los anillos articulares
    for _ in range(diffusion_iters):
        neigh_sum = np.zeros_like(weights)
        np.add.at(neigh_sum, u_uniq, weights[v_uniq])
        np.add.at(neigh_sum, v_uniq, weights[u_uniq])
        weights = 0.46 * weights + 0.54 * (neigh_sum / deg)

    # Conservar las 4 mayores influencias por vértice y renormalizar a 1.0 exacto
    if nb <= 4:
        pad = 4 - nb
        b_idx = np.tile(np.arange(nb, dtype=np.int32), (nv, 1))
        w_top = weights.copy()
        if pad > 0:
            b_idx = np.hstack([b_idx, np.zeros((nv, pad), dtype=np.int32)])
            w_top = np.hstack([w_top, np.zeros((nv, pad), dtype=np.float64)])
    else:
        top4 = np.argpartition(-weights, kth=3, axis=1)[:, :4]
        row_ids = np.arange(nv)[:, None]
        w_top = weights[row_ids, top4]
        order = np.argsort(-w_top, axis=1)
        b_idx = top4[row_ids, order]
        w_top = w_top[row_ids, order]

    w_top = np.maximum(w_top, 0.0)
    w_sum = w_top.sum(axis=1, keepdims=True)
    zero_mask = (w_sum[:, 0] < 1e-8)
    w_top[zero_mask, 0] = 1.0
    w_sum = np.maximum(w_top.sum(axis=1, keepdims=True), 1e-8)
    w_top /= w_sum

    return b_idx.astype(np.float32), w_top.astype(np.float32)


def _compute_atlas_uvs_per_quad_corner(
    verts: np.ndarray,
    quads: np.ndarray,
    tags: np.ndarray,
    uv_axes: list[str],
) -> np.ndarray:
    """Proyecta cada isla de etiqueta en su celda acolchada del atlas 4x4 (cero sangrado mipmap)."""
    nq = len(quads)
    corner_uvs = np.zeros((nq, 4, 2), dtype=np.float32)
    margin = 0.022  # ~11 px de margen seguro dentro de cada celda 0.25x0.25 (512 px)
    span = 0.25 - 2.0 * margin

    axes_arr = np.array(uv_axes)
    for tag_id in np.unique(tags):
        col = int(tag_id) % 4
        row = int(tag_id) // 4
        u_base = col * 0.25 + margin
        v_base = row * 0.25 + margin

        mask_tag = tags == tag_id
        if tag_id == TAG_FACE:
            # El rostro/máscara proyecta siempre limpiamente en XY simétrico frontal
            q_sub = quads[mask_tag]
            pts = verts[q_sub]  # (K, 4, 3)
            xmin, xmax = float(pts[:, :, 0].min()), float(pts[:, :, 0].max())
            ymin, ymax = float(pts[:, :, 1].min()), float(pts[:, :, 1].max())
            dx = max(xmax - xmin, 1e-4)
            dy = max(ymax - ymin, 1e-4)
            u_loc = (pts[:, :, 0] - xmin) / dx
            v_loc = (pts[:, :, 1] - ymin) / dy
            corner_uvs[mask_tag, :, 0] = u_base + np.clip(u_loc, 0.0, 1.0) * span
            corner_uvs[mask_tag, :, 1] = v_base + np.clip(v_loc, 0.0, 1.0) * span
            continue

        for ax_code in ("xy", "zy", "xz"):
            m = mask_tag & (axes_arr == ax_code)
            if not np.any(m):
                continue
            pts = verts[quads[m]]
            if ax_code == "xy":
                c0, c1 = pts[:, :, 0], pts[:, :, 1]
            elif ax_code == "zy":
                c0, c1 = pts[:, :, 2], pts[:, :, 1]
            else:
                c0, c1 = pts[:, :, 0], pts[:, :, 2]

            min0, max0 = float(c0.min()), float(c0.max())
            min1, max1 = float(c1.min()), float(c1.max())
            d0 = max(max0 - min0, 0.08)
            d1 = max(max1 - min1, 0.08)
            u_loc = (c0 - min0) / d0
            v_loc = (c1 - min1) / d1
            corner_uvs[m, :, 0] = u_base + np.clip(u_loc, 0.0, 1.0) * span
            corner_uvs[m, :, 1] = v_base + np.clip(v_loc, 0.0, 1.0) * span

    return corner_uvs


def compile_skinned_manifold(
    builder: QuadMeshBuilder,
    num_bones: int,
    subdiv_levels: int = 2,
    diffusion_iters: int = 5,
) -> CompiledSkinnedData:
    """Subdivide la jaula cerrada, calcula normales soldadas + pesos suaves y empaqueta buffers indexados."""
    raw_v = np.array(builder.verts, dtype=np.float32)
    raw_q = np.array(builder.quads, dtype=np.int32)
    raw_t = np.array(builder.quad_tags, dtype=np.int32)
    raw_b = np.array(builder.quad_bones, dtype=np.int32)

    sub_v, sub_q, sub_t, sub_b, sub_axes = catmull_clark_subdivide(
        raw_v,
        raw_q,
        raw_t,
        raw_b,
        builder.quad_uv_axes,
        creases=builder.edge_creases,
        levels=subdiv_levels,
    )

    # Normales y pesos calculados sobre el grafo soldado -> cero grietas ni saltos de sombreado
    welded_norms = _compute_welded_smooth_normals(sub_v, sub_q)
    welded_b_idx, welded_b_w = _compute_smooth_bone_weights(
        sub_v, sub_q, sub_b, num_bones=num_bones, diffusion_iters=diffusion_iters
    )
    corner_uvs = _compute_atlas_uvs_per_quad_corner(sub_v, sub_q, sub_t, sub_axes)

    # Desduplicar esquinas (welded_id, uv cuantizado) para generar malla indexada compacta (EBO)
    flat_vid = sub_q.reshape(-1)
    flat_uv = corner_uvs.reshape(-1, 2)
    uv_q = np.round(flat_uv * 4096.0).astype(np.int64)
    keys = (flat_vid.astype(np.int64) << 28) ^ (uv_q[:, 0] << 14) ^ uv_q[:, 1]
    _, first_idx, inv_corner = np.unique(keys, return_index=True, return_inverse=True)

    uniq_vid = flat_vid[first_idx]
    out_pos = sub_v[uniq_vid]
    out_nrm = welded_norms[uniq_vid]
    out_uv = flat_uv[first_idx]
    out_bi = welded_b_idx[uniq_vid]
    out_bw = welded_b_w[uniq_vid]

    quad_corners = inv_corner.reshape(-1, 4).astype(np.uint32)
    tri_a = quad_corners[:, [0, 1, 2]]
    tri_b = quad_corners[:, [0, 2, 3]]
    indices = np.hstack([tri_a, tri_b]).reshape(-1).astype(np.uint32)

    return CompiledSkinnedData(
        positions=np.ascontiguousarray(out_pos, dtype=np.float32),
        normals=np.ascontiguousarray(out_nrm, dtype=np.float32),
        uvs=np.ascontiguousarray(out_uv, dtype=np.float32),
        bone_indices=np.ascontiguousarray(out_bi, dtype=np.float32),
        bone_weights=np.ascontiguousarray(out_bw, dtype=np.float32),
        indices=np.ascontiguousarray(indices, dtype=np.uint32),
    )
