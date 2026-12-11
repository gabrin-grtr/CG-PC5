"""Motor de colisión por triángulos con grilla espacial XZ, cápsula deslizante y raycast 3D."""

from __future__ import annotations
import math
import numpy as np


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Devuelve el punto más cercano del triángulo (a, b, c) al punto p (algoritmo de Ericson)."""
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-8)
        return a + ab * v

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-8)
        return a + ac * w

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-8)
        return b + (c - b) * w

    denom = 1.0 / max(va + vb + vc, 1e-8)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


def _point_in_triangle_xz_expanded(x: float, z: float, a: np.ndarray, b: np.ndarray, c: np.ndarray, margin: float) -> bool:
    """Comprueba si (x, z) cae dentro del triángulo XZ o a distancia <= margin de sus bordes."""
    ax, az = float(a[0]), float(a[2])
    bx, bz = float(b[0]), float(b[2])
    cx, cz = float(c[0]), float(c[2])

    # Prueba bariocéntrica estándar en XZ
    v0x, v0z = cx - ax, cz - az
    v1x, v1z = bx - ax, bz - az
    v2x, v2z = x - ax, z - az
    dot00 = v0x * v0x + v0z * v0z
    dot01 = v0x * v1x + v0z * v1z
    dot02 = v0x * v2x + v0z * v2z
    dot11 = v1x * v1x + v1z * v1z
    dot12 = v1x * v2x + v1z * v2z
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) > 1e-8:
        inv = 1.0 / denom
        u = (dot11 * dot02 - dot01 * dot12) * inv
        v = (dot00 * dot12 - dot01 * dot02) * inv
        if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4:
            return True

    if margin <= 0.0:
        return False

    # Comprobar distancia a cada arista en XZ para bordes de rampas/plataformas
    m_sq = margin * margin
    for p0x, p0z, p1x, p1z in ((ax, az, bx, bz), (bx, bz, cx, cz), (cx, cz, ax, az)):
        ex, ez = p1x - p0x, p1z - p0z
        len_sq = ex * ex + ez * ez
        t = 0.0 if len_sq < 1e-8 else max(0.0, min(1.0, ((x - p0x) * ex + (z - p0z) * ez) / len_sq))
        dx = x - (p0x + ex * t)
        dz = z - (p0z + ez * t)
        if dx * dx + dz * dz <= m_sq:
            return True
    return False


class TriangleSpatialGrid:
    """Índice espacial XZ sobre triángulos para suelo continuo, paredes deslizantes y raycast 3D."""

    def __init__(self, triangles: np.ndarray, cell_size: float = 4.0, walkable_ny: float = 0.62) -> None:
        """Recibe un arreglo (N, 3, 3) de vértices en sentido CCW (normal hacia afuera/arriba)."""
        if len(triangles) == 0:
            self.triangles = np.zeros((0, 3, 3), dtype=np.float32)
            self.normals = np.zeros((0, 3), dtype=np.float32)
            self.tri_min = np.zeros((0, 3), dtype=np.float32)
            self.tri_max = np.zeros((0, 3), dtype=np.float32)
        else:
            tris = np.asarray(triangles, dtype=np.float32)
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            raw_n = np.cross(e1, e2)
            lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
            valid = lens[:, 0] > 1e-6
            self.triangles = tris[valid]
            self.normals = (raw_n[valid] / lens[valid]).astype(np.float32)
            self.tri_min = np.min(self.triangles, axis=1)
            self.tri_max = np.max(self.triangles, axis=1)

        self.cell_size = max(1.0, float(cell_size))
        self.walkable_ny = float(walkable_ny)
        self._cells: dict[tuple[int, int], list[int]] = {}
        self._build_grid()

    def _build_grid(self) -> None:
        cs = self.cell_size
        for idx in range(len(self.triangles)):
            ix0 = math.floor(float(self.tri_min[idx, 0]) / cs)
            ix1 = math.floor(float(self.tri_max[idx, 0]) / cs)
            iz0 = math.floor(float(self.tri_min[idx, 2]) / cs)
            iz1 = math.floor(float(self.tri_max[idx, 2]) / cs)
            for ix in range(ix0, ix1 + 1):
                for iz in range(iz0, iz1 + 1):
                    self._cells.setdefault((ix, iz), []).append(idx)

    def query_aabb_xz(self, min_x: float, max_x: float, min_z: float, max_z: float) -> list[int]:
        """Devuelve índices únicos de triángulos cuya celda solapa el rectángulo XZ."""
        cs = self.cell_size
        ix0 = math.floor(min_x / cs)
        ix1 = math.floor(max_x / cs)
        iz0 = math.floor(min_z / cs)
        iz1 = math.floor(max_z / cs)
        if ix0 == ix1 and iz0 == iz1:
            return self._cells.get((ix0, iz0), [])
        seen: set[int] = set()
        for ix in range(ix0, ix1 + 1):
            for iz in range(iz0, iz1 + 1):
                bucket = self._cells.get((ix, iz))
                if bucket:
                    seen.update(bucket)
        return list(seen)

    def floor_height_at(self, x: float, y: float, z: float, radius: float = 0.45, step_height: float = 0.65) -> float:
        """Devuelve la altura transitable más alta bajo (x, y, z), soportando rampas, pisos y cauces hundidos."""
        best_y: float | None = None
        r_margin = radius * 0.55
        candidates = self.query_aabb_xz(x - r_margin, x + r_margin, z - r_margin, z + r_margin)
        for tid in candidates:
            ny = float(self.normals[tid, 1])
            if ny < self.walkable_ny:
                continue
            if float(self.tri_min[tid, 1]) > y + step_height:
                continue
            tri = self.triangles[tid]
            if not _point_in_triangle_xz_expanded(x, z, tri[0], tri[1], tri[2], r_margin):
                continue
            # Plano del triángulo: n . (P - v0) = 0 -> py = v0.y - (nx*(x - v0.x) + nz*(z - v0.z)) / ny
            v0 = tri[0]
            nx, nz = float(self.normals[tid, 0]), float(self.normals[tid, 2])
            tri_y = float(v0[1]) - (nx * (x - float(v0[0])) + nz * (z - float(v0[2]))) / ny
            tri_y = max(float(self.tri_min[tid, 1]), min(float(self.tri_max[tid, 1]), tri_y))
            if y >= tri_y - step_height:
                if best_y is None or tri_y > best_y:
                    best_y = tri_y
        return 0.0 if best_y is None else best_y

    def ceiling_height_at(self, x: float, y: float, z: float, radius: float = 0.35) -> float | None:
        """Devuelve la altura del techo más bajo sobre los pies (y) o None si está a cielo abierto."""
        best_ceil: float | None = None
        r_margin = radius * 0.45
        candidates = self.query_aabb_xz(x - r_margin, x + r_margin, z - r_margin, z + r_margin)
        for tid in candidates:
            ny = float(self.normals[tid, 1])
            if ny > -self.walkable_ny:
                continue
            if float(self.tri_max[tid, 1]) <= y + 0.1:
                continue
            tri = self.triangles[tid]
            if not _point_in_triangle_xz_expanded(x, z, tri[0], tri[1], tri[2], r_margin):
                continue
            v0 = tri[0]
            nx, nz = float(self.normals[tid, 0]), float(self.normals[tid, 2])
            tri_y = float(v0[1]) - (nx * (x - float(v0[0])) + nz * (z - float(v0[2]))) / ny
            if tri_y > y + 0.1 and (best_ceil is None or tri_y < best_ceil):
                best_ceil = tri_y
        return best_ceil

    def resolve_capsule_horizontal(
        self,
        x: float,
        y: float,
        z: float,
        radius: float = 0.5,
        height: float = 1.6,
        step_height: float = 0.58,
    ) -> tuple[float, float]:
        """Desliza una cápsula vertical contra triángulos de muro/borde sin enganches."""
        candidates = self.query_aabb_xz(x - radius - 0.25, x + radius + 0.25, z - radius - 0.25, z + radius + 0.25)
        if not candidates:
            return x, z

        # Tres alturas de muestreo dentro de la cápsula (pies+step, torso, cabeza)
        sample_ys = (
            y + max(step_height, radius * 0.8),
            y + height * 0.55,
            y + max(step_height + 0.1, height - radius * 0.5),
        )
        r_sq = radius * radius

        for _ in range(2):
            for tid in candidates:
                ny = float(self.normals[tid, 1])
                # Ignorar suelos caminables y techos planos por encima del personaje
                if ny >= self.walkable_ny or ny <= -self.walkable_ny:
                    continue
                if float(self.tri_max[tid, 1]) <= y + step_height or float(self.tri_min[tid, 1]) >= y + height - 0.05:
                    continue

                tri = self.triangles[tid]
                a, b, c = tri[0], tri[1], tri[2]
                for sy in sample_ys:
                    p = np.array([x, sy, z], dtype=np.float32)
                    closest = _closest_point_on_triangle(p, a, b, c)
                    dx = x - float(closest[0])
                    dy = sy - float(closest[1])
                    dz = z - float(closest[2])
                    dist_sq = dx * dx + dy * dy + dz * dz
                    if dist_sq >= r_sq:
                        continue
                    horiz_sq = dx * dx + dz * dz
                    if horiz_sq > 1e-8:
                        horiz = math.sqrt(horiz_sq)
                        # Proyección horizontal para no empujar verticalmente contra muros
                        need = math.sqrt(max(0.0, r_sq - dy * dy))
                        if need > horiz:
                            push = need - horiz
                            x += (dx / horiz) * push
                            z += (dz / horiz) * push
                    else:
                        # Centro alineado con el borde: empujar siguiendo la normal horizontal del triángulo
                        hnx, hnz = float(self.normals[tid, 0]), float(self.normals[tid, 2])
                        hnorm = math.hypot(hnx, hnz)
                        if hnorm > 1e-5:
                            x += (hnx / hnorm) * (radius * 0.5)
                            z += (hnz / hnorm) * (radius * 0.5)
        return x, z

    def raycast(self, origin: np.ndarray, direction: np.ndarray, max_dist: float = 50.0) -> float | None:
        """Intersección Möller–Trumbore vectorizada con recorrido DDA de celdas; devuelve t mínimo o None."""
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])

        # Recorrido rápido por las celdas XZ que cruza el rayo (DDA en grilla)
        cs = self.cell_size
        steps = max(1, int(math.ceil(max_dist / (cs * 0.5))))
        seen: set[int] = set()
        last_cell: tuple[int, int] | None = None
        for i in range(steps + 1):
            t_s = (max_dist * i) / steps
            ix = math.floor((ox + dx * t_s) / cs)
            iz = math.floor((oz + dz * t_s) / cs)
            cell = (ix, iz)
            if cell != last_cell:
                last_cell = cell
                bucket = self._cells.get(cell)
                if bucket:
                    seen.update(bucket)
        if not seen:
            return None

        c_idx = np.fromiter(seen, dtype=np.int32, count=len(seen))
        # Filtro rápido por altura Y del rayo antes de Möller–Trumbore
        y_lo = min(oy, oy + dy * max_dist) - 0.1
        y_hi = max(oy, oy + dy * max_dist) + 0.1
        y_mask = (self.tri_max[c_idx, 1] >= y_lo) & (self.tri_min[c_idx, 1] <= y_hi)
        c_idx = c_idx[y_mask]
        if len(c_idx) == 0:
            return None

        tris = self.triangles[c_idx]
        v0 = tris[:, 0]
        e1 = tris[:, 1] - v0
        e2 = tris[:, 2] - v0

        # h = cross(dir, e2) vectorizado sin sobrecarga de np.cross
        hx = dy * e2[:, 2] - dz * e2[:, 1]
        hy = dz * e2[:, 0] - dx * e2[:, 2]
        hz = dx * e2[:, 1] - dy * e2[:, 0]
        a = e1[:, 0] * hx + e1[:, 1] * hy + e1[:, 2] * hz

        valid = np.abs(a) > 1e-6
        if not np.any(valid):
            return None
        v0 = v0[valid]
        e1 = e1[valid]
        e2 = e2[valid]
        hx, hy, hz = hx[valid], hy[valid], hz[valid]
        f = 1.0 / a[valid]

        sx = ox - v0[:, 0]
        sy = oy - v0[:, 1]
        sz = oz - v0[:, 2]
        u = f * (sx * hx + sy * hy + sz * hz)
        m_u = (u >= 0.0) & (u <= 1.0)
        if not np.any(m_u):
            return None
        e1, e2, f, u = e1[m_u], e2[m_u], f[m_u], u[m_u]
        sx, sy, sz = sx[m_u], sy[m_u], sz[m_u]

        # q = cross(s, e1)
        qx = sy * e1[:, 2] - sz * e1[:, 1]
        qy = sz * e1[:, 0] - sx * e1[:, 2]
        qz = sx * e1[:, 1] - sy * e1[:, 0]
        v = f * (dx * qx + dy * qy + dz * qz)
        m_v = (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(m_v):
            return None

        t = f[m_v] * (e2[m_v, 0] * qx[m_v] + e2[m_v, 1] * qy[m_v] + e2[m_v, 2] * qz[m_v])
        hits = t[(t > 1e-4) & (t <= max_dist)]
        if len(hits) == 0:
            return None
        return float(hits.min())

    def has_line_of_sight(self, p0: np.ndarray, p1: np.ndarray) -> bool:
        """Devuelve True si el segmento 3D entre p0 y p1 no choca con ningún triángulo."""
        diff = p1 - p0
        dist = float(np.linalg.norm(diff))
        if dist < 1e-4:
            return True
        hit_t = self.raycast(p0, diff / dist, max_dist=dist - 0.05)
        return hit_t is None
