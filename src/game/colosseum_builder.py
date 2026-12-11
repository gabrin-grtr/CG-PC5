"""Generador paramétrico orgánico del Templo-Coliseo: canales excavados, parkour exterior->interior y winding exacto."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from src.engine.collision_mesh import TriangleSpatialGrid
from .nav_graph import NavGraph


@dataclass(frozen=True)
class WaterArc:
    """Cauce de agua curvo (anillo/sector radial) para el mapa orgánico."""

    r_inner: float
    r_outer: float
    angle_min_deg: float
    angle_max_deg: float
    kind: str  # "healing" | "contaminated"
    rate_per_sec: float

    def contains_xz(self, x: float, z: float) -> bool:
        r = math.hypot(x, z)
        if r < self.r_inner or r > self.r_outer:
            return False
        if (self.angle_max_deg - self.angle_min_deg) >= 359.9:
            return True
        ang = math.degrees(math.atan2(z, x)) % 360.0
        a0 = self.angle_min_deg % 360.0
        a1 = self.angle_max_deg % 360.0
        if a0 <= a1:
            return a0 <= ang <= a1
        return ang >= a0 or ang <= a1


def _arc_segments(a0_deg: float, a1_deg: float, step_deg: float = 3.0) -> int:
    """Calcula segmentos uniformes (~3° por cara) para que arcos y anillos coincidan sin huecos."""
    return max(3, int(round(abs(a1_deg - a0_deg) / step_deg)))


class _GeometryBuilder:
    """Construye triángulos agrupados por material con UVs triplanares y winding verificado."""

    def __init__(self, uv_scale: float = 0.22) -> None:
        self.uv_scale = uv_scale
        self.submeshes: dict[str, dict[str, list]] = {}
        self.solid_tris: list[list[tuple[float, float, float]]] = []
        self.foliage_cards: list[tuple[str, tuple[float, float, float], float, float, float]] = []

    def _bucket(self, mat: str) -> dict[str, list]:
        if mat not in self.submeshes:
            self.submeshes[mat] = {"verts": [], "norms": [], "uvs": []}
        return self.submeshes[mat]

    def _tri_uv(self, p: tuple[float, float, float], n: tuple[float, float, float]) -> tuple[float, float]:
        s = self.uv_scale
        ax, ay, az = abs(n[0]), abs(n[1]), abs(n[2])
        if ay >= ax and ay >= az:
            return (p[0] * s, p[2] * s)
        if ax >= az:
            return (p[2] * s, p[1] * s)
        return (p[0] * s, p[1] * s)

    def add_tri(
        self,
        mat: str,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
        outward_hint: tuple[float, float, float] | None = None,
        solid: bool = True,
    ) -> None:
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        vc = np.array(c, dtype=np.float32)
        n = np.cross(vb - va, vc - va)
        nlen = float(np.linalg.norm(n))
        if nlen < 1e-6:
            return
        if outward_hint is not None and float(np.dot(n, np.array(outward_hint, dtype=np.float32))) < 0.0:
            b, c = c, b
            n = -n
        nu = (float(n[0] / nlen), float(n[1] / nlen), float(n[2] / nlen))
        bkt = self._bucket(mat)
        for pt in (a, b, c):
            bkt["verts"].append(pt)
            bkt["norms"].append(nu)
            bkt["uvs"].append(self._tri_uv(pt, nu))
        if solid:
            self.solid_tris.append([a, b, c])

    def add_tri_uv(
        self,
        mat: str,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
        uva: tuple[float, float],
        uvb: tuple[float, float],
        uvc: tuple[float, float],
        outward_hint: tuple[float, float, float] | None = None,
        solid: bool = True,
    ) -> None:
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        vc = np.array(c, dtype=np.float32)
        n = np.cross(vb - va, vc - va)
        nlen = float(np.linalg.norm(n))
        if nlen < 1e-6:
            return
        if outward_hint is not None and float(np.dot(n, np.array(outward_hint, dtype=np.float32))) < 0.0:
            b, c = c, b
            uvb, uvc = uvc, uvb
            n = -n
        nu = (float(n[0] / nlen), float(n[1] / nlen), float(n[2] / nlen))
        bkt = self._bucket(mat)
        for pt, uv in ((a, uva), (b, uvb), (c, uvc)):
            bkt["verts"].append(pt)
            bkt["norms"].append(nu)
            bkt["uvs"].append(uv)
        if solid:
            self.solid_tris.append([a, b, c])

    def add_quad_uv(
        self,
        mat: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        uv0: tuple[float, float],
        uv1: tuple[float, float],
        uv2: tuple[float, float],
        uv3: tuple[float, float],
        outward_hint: tuple[float, float, float],
        solid: bool = True,
    ) -> None:
        self.add_tri_uv(mat, p0, p1, p2, uv0, uv1, uv2, outward_hint=outward_hint, solid=solid)
        self.add_tri_uv(mat, p0, p2, p3, uv0, uv2, uv3, outward_hint=outward_hint, solid=solid)

    def add_quad(
        self,
        mat: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        outward_hint: tuple[float, float, float],
        solid: bool = True,
    ) -> None:
        self.add_tri(mat, p0, p1, p2, outward_hint=outward_hint, solid=solid)
        self.add_tri(mat, p0, p2, p3, outward_hint=outward_hint, solid=solid)

    def add_beam(
        self,
        mat: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        half_w: float = 0.08,
        solid: bool = False,
    ) -> None:
        """Crea un tirante/cadena 3D sólido de 6 caras conectando exactamente p0 y p1."""
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        axis = v1 - v0
        alen = float(np.linalg.norm(axis))
        if alen < 1e-4:
            return
        fwd = axis / alen
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(fwd[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, ref)
        right = (right / max(float(np.linalg.norm(right)), 1e-5)) * half_w
        up = np.cross(right, fwd)
        up = (up / max(float(np.linalg.norm(up)), 1e-5)) * half_w

        def pt(base: np.ndarray, sx: float, sy: float) -> tuple[float, float, float]:
            p = base + right * sx + up * sy
            return (float(p[0]), float(p[1]), float(p[2]))

        a0, a1, a2, a3 = pt(v0, -1, -1), pt(v0, 1, -1), pt(v0, 1, 1), pt(v0, -1, 1)
        b0, b1, b2, b3 = pt(v1, -1, -1), pt(v1, 1, -1), pt(v1, 1, 1), pt(v1, -1, 1)

        r_hint = (float(right[0]), float(right[1]), float(right[2]))
        u_hint = (float(up[0]), float(up[1]), float(up[2]))
        f_hint = (float(fwd[0]), float(fwd[1]), float(fwd[2]))
        self.add_quad(mat, a0, a1, b1, b0, (-u_hint[0], -u_hint[1], -u_hint[2]), solid=solid)
        self.add_quad(mat, a1, a2, b2, b1, r_hint, solid=solid)
        self.add_quad(mat, a2, a3, b3, b2, u_hint, solid=solid)
        self.add_quad(mat, a3, a0, b0, b3, (-r_hint[0], -r_hint[1], -r_hint[2]), solid=solid)
        self.add_quad(mat, a0, a3, a2, a1, (-f_hint[0], -f_hint[1], -f_hint[2]), solid=solid)
        self.add_quad(mat, b0, b1, b2, b3, f_hint, solid=solid)

    def add_prism_box(
        self,
        mat: str,
        cx: float,
        cy: float,
        cz: float,
        half_w: float,
        half_h: float,
        half_d: float,
        yaw_rad: float = 0.0,
        top_taper: float = 1.0,
        solid: bool = True,
    ) -> None:
        """Añade un bloque arquitectónico biselado con normales exteriores exactas al rotar."""
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)

        def rot(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (cx + lx * c + lz * s, cy + ly, cz - lx * s + lz * c)

        hw_t, hd_t = half_w * top_taper, half_d * top_taper
        b0 = rot(-half_w, -half_h, -half_d)
        b1 = rot(half_w, -half_h, -half_d)
        b2 = rot(half_w, -half_h, half_d)
        b3 = rot(-half_w, -half_h, half_d)
        t0 = rot(-hw_t, half_h, -hd_t)
        t1 = rot(hw_t, half_h, -hd_t)
        t2 = rot(hw_t, half_h, hd_t)
        t3 = rot(-hw_t, half_h, hd_t)

        s_uv = self.uv_scale
        u_w, u_d, u_h = half_w * 2.0 * s_uv, half_d * 2.0 * s_uv, half_h * 2.0 * s_uv
        self.add_quad_uv(mat, t0, t1, t2, t3, (0.0, 0.0), (u_w, 0.0), (u_w, u_d), (0.0, u_d), (0.0, 1.0, 0.0), solid=solid)
        self.add_quad_uv(mat, b0, b3, b2, b1, (0.0, 0.0), (0.0, u_d), (u_w, u_d), (u_w, 0.0), (0.0, -1.0, 0.0), solid=solid)
        self.add_quad_uv(mat, b0, b1, t1, t0, (0.0, 0.0), (u_w, 0.0), (u_w, u_h), (0.0, u_h), (-s, 0.0, -c), solid=solid)
        self.add_quad_uv(mat, b1, b2, t2, t1, (0.0, 0.0), (u_d, 0.0), (u_d, u_h), (0.0, u_h), (c, 0.0, -s), solid=solid)
        self.add_quad_uv(mat, b2, b3, t3, t2, (0.0, 0.0), (u_w, 0.0), (u_w, u_h), (0.0, u_h), (s, 0.0, c), solid=solid)
        self.add_quad_uv(mat, b3, b0, t0, t3, (0.0, 0.0), (u_d, 0.0), (u_d, u_h), (0.0, u_h), (-c, 0.0, s), solid=solid)

    def add_beveled_pillar(
        self,
        mat: str,
        cx: float,
        y_bot: float,
        y_top: float,
        cz: float,
        radius: float,
        yaw_rad: float = 0.0,
    ) -> None:
        """Columna ceremonial andina con zócalo, fuste trapezoidal y capitel."""
        h = y_top - y_bot
        self.add_prism_box(mat, cx, y_bot + 0.16, cz, radius * 1.22, 0.16, radius * 1.22, yaw_rad=yaw_rad, top_taper=0.92)
        self.add_prism_box(mat, cx, y_bot + h * 0.5, cz, radius, max(0.2, h * 0.5 - 0.24), radius, yaw_rad=yaw_rad, top_taper=0.90)
        self.add_prism_box(mat, cx, y_top - 0.16, cz, radius * 1.12, 0.16, radius * 1.12, yaw_rad=yaw_rad, top_taper=1.08)

    def add_chain_suspended_platform(
        self,
        cx: float,
        y_top: float,
        cz: float,
        radius: float = 1.75,
        sky_y: float = 13.8,
        yaw_rad: float = 0.0,
    ) -> None:
        """Plataforma circular de parkour colgada de dos en dos (en V) desde gran altura."""
        segs = 24
        y_bot = y_top - 0.30
        bevel = 0.14
        for i in range(segs):
            a0 = (2.0 * math.pi * i) / segs
            a1 = (2.0 * math.pi * (i + 1)) / segs
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            mid_a = (a0 + a1) * 0.5
            mc, ms = math.cos(mid_a), math.sin(mid_a)

            t0 = (cx + radius * c0, y_top, cz + radius * s0)
            t1 = (cx + radius * c1, y_top, cz + radius * s1)
            b0 = (cx + (radius - bevel) * c0, y_bot, cz + (radius - bevel) * s0)
            b1 = (cx + (radius - bevel) * c1, y_bot, cz + (radius - bevel) * s1)
            self.add_tri("terrace", (cx, y_top, cz), t0, t1, outward_hint=(0.0, 1.0, 0.0))
            self.add_tri("wall", (cx, y_bot, cz), b1, b0, outward_hint=(0.0, -1.0, 0.0))
            self.add_quad("wall", b0, b1, t1, t0, (mc, -0.25, ms))

        c, s = math.cos(yaw_rad), math.sin(yaw_rad)

        def rim(lx: float, lz: float) -> tuple[float, float, float]:
            return (cx + lx * c + lz * s, y_top - 0.05, cz - lx * s + lz * c)

        r_off = radius * 0.68
        fl = rim(-r_off, -r_off)
        fr = rim(r_off, -r_off)
        bl = rim(-r_off, r_off)
        br = rim(r_off, r_off)

        # Cadenas metálicas de dos en dos subiendo hacia el cielo infinito (48 u)
        anc_l = (cx - r_off * c, sky_y, cz + r_off * s)
        anc_r = (cx + r_off * c, sky_y, cz - r_off * s)
        self.add_beam("metal", fl, anc_l, half_w=0.06, solid=False)
        self.add_beam("metal", bl, anc_l, half_w=0.06, solid=False)
        self.add_beam("metal", fr, anc_r, half_w=0.06, solid=False)
        self.add_beam("metal", br, anc_r, half_w=0.06, solid=False)

    def _add_tapered_cylinder(
        self,
        mat: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        segs: int = 8,
        solid: bool = True,
    ) -> None:
        """Cilindro cónico orgánico orientado de p0 a p1 (para troncos y ramas reales)."""
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        axis = v1 - v0
        alen = float(np.linalg.norm(axis))
        if alen < 1e-4:
            return
        fwd = axis / alen
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(fwd[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u_ax = np.cross(fwd, ref)
        u_ax = u_ax / max(float(np.linalg.norm(u_ax)), 1e-5)
        v_ax = np.cross(u_ax, fwd)
        v_ax = v_ax / max(float(np.linalg.norm(v_ax)), 1e-5)
        s_uv = self.uv_scale
        for i in range(segs):
            a0 = (2.0 * math.pi * i) / segs
            a1 = (2.0 * math.pi * (i + 1)) / segs
            d0 = u_ax * math.cos(a0) + v_ax * math.sin(a0)
            d1 = u_ax * math.cos(a1) + v_ax * math.sin(a1)
            q00 = tuple((v0 + d0 * r0).tolist())
            q10 = tuple((v0 + d1 * r0).tolist())
            q01 = tuple((v1 + d0 * r1).tolist())
            q11 = tuple((v1 + d1 * r1).tolist())
            dm = (d0 + d1) * 0.5
            hint = (float(dm[0]), float(dm[1]), float(dm[2]))
            u0_uv, u1_uv = (i / segs) * (2.0 * math.pi * r0 * s_uv), ((i + 1) / segs) * (2.0 * math.pi * r0 * s_uv)
            self.add_quad_uv(mat, q00, q10, q11, q01, (u0_uv, 0.0), (u1_uv, 0.0), (u1_uv, alen * s_uv), (u0_uv, alen * s_uv), hint, solid=solid)

    def _add_organic_sphere(
        self,
        mat: str,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        lat_rings: int = 5,
        lon_segs: int = 10,
        seed: float = 0.0,
        solid: bool = False,
    ) -> None:
        """Esfera orgánica subdividida con leve variación natural (para copas y arbustos)."""
        def spt(lat_i: int, lon_j: int) -> tuple[float, float, float]:
            phi = -0.5 * math.pi + math.pi * (lat_i / lat_rings)
            theta = (2.0 * math.pi * lon_j) / lon_segs
            cp, sp = math.cos(phi), math.sin(phi)
            ct, st = math.cos(theta), math.sin(theta)
            jit = 1.0 + 0.14 * math.sin(theta * 3.0 + seed) * math.cos(phi * 2.0 - seed)
            return (cx + rx * cp * ct * jit, cy + ry * sp * jit, cz + rz * cp * st * jit)

        for i in range(lat_rings):
            v0, v1 = i / lat_rings, (i + 1) / lat_rings
            for j in range(lon_segs):
                u0, u1 = j / lon_segs, (j + 1) / lon_segs
                p00 = spt(i, j)
                p10 = spt(i, j + 1)
                p01 = spt(i + 1, j)
                p11 = spt(i + 1, j + 1)
                mx = (p00[0] + p10[0] + p01[0] + p11[0]) * 0.25 - cx
                my = (p00[1] + p10[1] + p01[1] + p11[1]) * 0.25 - cy
                mz = (p00[2] + p10[2] + p01[2] + p11[2]) * 0.25 - cz
                hint = (mx, my, mz)
                if i == 0:
                    self.add_tri_uv(mat, p00, p11, p01, (u0, v0), (u1, v1), (u0, v1), outward_hint=hint, solid=solid)
                elif i == lat_rings - 1:
                    self.add_tri_uv(mat, p00, p10, p11, (u0, v0), (u1, v0), (u1, v1), outward_hint=hint, solid=solid)
                else:
                    self.add_quad_uv(mat, p00, p10, p11, p01, (u0, v0), (u1, v0), (u1, v1), (u0, v1), hint, solid=solid)

    def _add_crossed_foliage(self, mat: str, cx: float, cy: float, cz: float, width: float, height: float, seed: float = 0.0) -> None:
        """Arreglo 3D de 3 planos 2D cruzados a 120° para volumen realista de hojas e ichhu."""
        hw = width * 0.5
        hh = height * 0.5
        for k in range(3):
            ang = seed + k * (math.pi / 3.0)
            dx, dz = math.cos(ang) * hw, math.sin(ang) * hw
            nx, nz = -math.sin(ang), math.cos(ang)
            p0 = (cx - dx, cy - hh, cz - dz)
            p1 = (cx + dx, cy - hh, cz + dz)
            p2 = (cx + dx, cy + hh, cz + dz)
            p3 = (cx - dx, cy + hh, cz - dz)
            self.add_quad_uv(mat, p0, p1, p2, p3, (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (nx, 0.35, nz), solid=False)

    def add_tree(self, cx: float, y_base: float, cz: float, height: float = 11.2, seed: float = 0.0, variant: int = 0) -> None:
        """Árbol andino monumental y asimétrico (3 variantes) con copa 5x más voluminosa en planos cruzados a 120°."""
        lean_x = math.cos(seed) * (0.95 if variant == 1 else 0.55)
        lean_z = math.sin(seed) * (0.95 if variant == 1 else 0.55)
        trunk_h = height * (0.48 if variant == 1 else 0.54)
        top_x, top_y, top_z = cx + lean_x, y_base + trunk_h, cz + lean_z
        self._add_tapered_cylinder("bark", (cx, y_base, cz), (top_x, top_y, top_z), r0=0.66, r1=0.35, segs=8, solid=True)

        branch_count = 5 if variant == 2 else (4 if variant == 0 else 3)
        spread = 3.8 if variant == 1 else (3.3 if variant == 0 else 2.9)
        for b_idx in range(branch_count):
            ba = seed + b_idx * (2.0 * math.pi / branch_count) + (0.38 if b_idx % 2 else -0.28)
            b_len = spread * (0.82 + 0.36 * ((b_idx + variant) % 3) / 2.0)
            bx = top_x + math.cos(ba) * b_len
            bz = top_z + math.sin(ba) * b_len
            by = top_y + (1.6 + 0.85 * ((b_idx + variant) % 3))
            start_y = top_y - (0.95 if (variant == 1 and b_idx == 0) else 0.35)
            self._add_tapered_cylinder("bark", (top_x, start_y, top_z), (bx, by, bz), r0=0.28, r1=0.13, segs=6, solid=False)
            for k in range(14):
                ang_off = ba + k * 0.85
                dist_off = 0.55 + (k % 4) * 0.68
                oy = -0.2 + (k // 4) * 0.85 + (k % 2) * 0.35
                self._add_crossed_foliage(
                    "leaf_cluster",
                    bx + math.cos(ang_off) * dist_off,
                    by + oy,
                    bz + math.sin(ang_off) * dist_off,
                    2.60,
                    2.35,
                    seed=ba + k * 0.7,
                )

        # Copa superior 4x más densa y alta (múltiples capas de racimos pequeños)
        for layer in range(4):
            ly = top_y + 2.2 + layer * 1.15
            layer_r = 3.1 - layer * 0.45
            n_ring = 8 - layer
            for j in range(n_ring):
                ca = seed + layer * 0.6 + j * (2.0 * math.pi / n_ring)
                cr = layer_r * (0.55 + 0.45 * ((j + layer) % 2))
                self._add_crossed_foliage(
                    "leaf_cluster",
                    top_x + math.cos(ca) * cr,
                    ly + ((j % 3) - 1) * 0.35,
                    top_z + math.sin(ca) * cr,
                    2.70,
                    2.45,
                    seed=ca + layer,
                )
        self._add_crossed_foliage("leaf_cluster", top_x, top_y + 6.3, top_z, 2.55, 2.35, seed=seed + 2.1)

    def add_bush(self, cx: float, y_base: float, cz: float, radius: float = 1.45, seed: float = 0.0) -> None:
        """Arbusto orgánico con arreglos cruzados a 120°."""
        self._add_crossed_foliage("leaf_cluster", cx, y_base + radius * 0.55, cz, radius * 1.7, radius * 1.25, seed=seed)
        self._add_crossed_foliage("leaf_cluster", cx + math.cos(seed) * radius * 0.5, y_base + radius * 0.42, cz + math.sin(seed) * radius * 0.5, radius * 1.3, radius * 1.0, seed=seed + 1.1)

    def add_ichhu(self, cx: float, y_base: float, cz: float, height: float = 1.65, seed: float = 0.0) -> None:
        """Mata de ichu andino con raíces abajo en 3 planos cruzados a 120°."""
        self._add_crossed_foliage("ichhu", cx, y_base + height * 0.48, cz, height * 1.25, height, seed=seed)
        self._add_crossed_foliage("ichhu", cx + math.cos(seed) * 0.55, y_base + height * 0.40, cz + math.sin(seed) * 0.55, height * 0.95, height * 0.82, seed=seed + 0.8)

    def add_ring_sector(
        self,
        mat: str,
        r_in: float,
        r_out: float,
        y_bot: float,
        y_top: float,
        a0_deg: float,
        a1_deg: float,
        segments: int | None = None,
        bevel_in: float = 0.0,
        bevel_out: float = 0.0,
        cap_start: bool = True,
        cap_end: bool = True,
        solid: bool = True,
    ) -> None:
        """Sector anular de alta resolución angular sin triángulos degenerados."""
        segs = segments if segments is not None else _arc_segments(a0_deg, a1_deg)
        full_circle = abs((a1_deg - a0_deg) - 360.0) < 1e-3
        for i in range(segs):
            t0 = math.radians(a0_deg + (a1_deg - a0_deg) * (i / segs))
            t1 = math.radians(a0_deg + (a1_deg - a0_deg) * ((i + 1) / segs))
            c0, s0 = math.cos(t0), math.sin(t0)
            c1, s1 = math.cos(t1), math.sin(t1)
            mid_a = (t0 + t1) * 0.5
            mc, ms = math.cos(mid_a), math.sin(mid_a)

            bo0 = (r_out * c0, y_bot, r_out * s0)
            bo1 = (r_out * c1, y_bot, r_out * s1)
            to0 = ((r_out - bevel_out) * c0, y_top, (r_out - bevel_out) * s0)
            to1 = ((r_out - bevel_out) * c1, y_top, (r_out - bevel_out) * s1)

            s_uv = self.uv_scale
            r_mid = max(0.5, (r_in + r_out) * 0.5)
            u0 = r_mid * t0 * s_uv
            u1 = r_mid * t1 * s_uv
            v_in = r_in * s_uv
            v_out = r_out * s_uv
            vy0 = y_bot * s_uv
            vy1 = y_top * s_uv

            if r_in <= 0.05:
                tc = (0.0, y_top, 0.0)
                bc = (0.0, y_bot, 0.0)
                self.add_tri(mat, tc, to0, to1, outward_hint=(0.0, 1.0, 0.0), solid=solid)
                if y_bot > 0.05:
                    self.add_tri(mat, bc, bo1, bo0, outward_hint=(0.0, -1.0, 0.0), solid=solid)
                self.add_quad_uv(mat, bo0, bo1, to1, to0, (u0, vy0), (u1, vy0), (u1, vy1), (u0, vy1), (mc, 0.2, ms), solid=solid)
                continue

            bi0 = (r_in * c0, y_bot, r_in * s0)
            bi1 = (r_in * c1, y_bot, r_in * s1)
            ti0 = ((r_in + bevel_in) * c0, y_top, (r_in + bevel_in) * s0)
            ti1 = ((r_in + bevel_in) * c1, y_top, (r_in + bevel_in) * s1)

            # UVs polares: las hiladas de ladrillo/piedra giran siguiendo la curva de las gradas
            self.add_quad_uv(mat, ti0, to0, to1, ti1, (u0, v_in), (u0, v_out), (u1, v_out), (u1, v_in), (0.0, 1.0, 0.0), solid=solid)
            if y_bot > 0.05:
                self.add_quad_uv(mat, bi0, bi1, bo1, bo0, (u0, v_in), (u1, v_in), (u1, v_out), (u0, v_out), (0.0, -1.0, 0.0), solid=solid)
            self.add_quad_uv(mat, bi0, ti0, ti1, bi1, (u0, vy0), (u0, vy1), (u1, vy1), (u1, vy0), (-mc, 0.2, -ms), solid=solid)
            self.add_quad_uv(mat, bo0, bo1, to1, to0, (u0, vy0), (u1, vy0), (u1, vy1), (u0, vy1), (mc, 0.2, ms), solid=solid)

            if cap_start and not full_circle and i == 0:
                self.add_quad_uv(mat, bi0, bo0, to0, ti0, (v_in, vy0), (v_out, vy0), (v_out, vy1), (v_in, vy1), (s0, 0.0, -c0), solid=solid)
            if cap_end and not full_circle and i == segs - 1:
                self.add_quad_uv(mat, bo1, bi1, ti1, to1, (v_out, vy0), (v_in, vy0), (v_in, vy1), (v_out, vy1), (-s1, 0.0, c1), solid=solid)

    def add_arc_ramp(
        self,
        mat: str,
        r_low: float,
        y_low: float,
        r_high: float,
        y_high: float,
        a0_deg: float,
        a1_deg: float,
        segments: int | None = None,
        thickness: float = 0.50,
        solid_wedge: bool = True,
        base_y: float = 0.0,
    ) -> None:
        """Rampa curva en arco radial (cuña densa hasta base_y o losa calibrada sin huecos)."""
        segs = segments if segments is not None else _arc_segments(a0_deg, a1_deg)
        for i in range(segs):
            t0 = math.radians(a0_deg + (a1_deg - a0_deg) * (i / segs))
            t1 = math.radians(a0_deg + (a1_deg - a0_deg) * ((i + 1) / segs))
            c0, s0 = math.cos(t0), math.sin(t0)
            c1, s1 = math.cos(t1), math.sin(t1)
            mid_a = (t0 + t1) * 0.5
            mc, ms = math.cos(mid_a), math.sin(mid_a)

            l0 = (r_low * c0, y_low, r_low * s0)
            l1 = (r_low * c1, y_low, r_low * s1)
            h0 = (r_high * c0, y_high, r_high * s0)
            h1 = (r_high * c1, y_high, r_high * s1)

            yb_low = base_y if solid_wedge else max(-0.25, y_low - thickness)
            yb_high = base_y if solid_wedge else max(-0.25, y_high - thickness)
            bl0 = (r_low * c0, yb_low, r_low * s0)
            bl1 = (r_low * c1, yb_low, r_low * s1)
            bh0 = (r_high * c0, yb_high, r_high * s0)
            bh1 = (r_high * c1, yb_high, r_high * s1)

            slope_len = math.hypot(r_high - r_low, y_high - y_low) * self.uv_scale
            arc_u0 = (r_low + r_high) * 0.5 * t0 * self.uv_scale
            arc_u1 = (r_low + r_high) * 0.5 * t1 * self.uv_scale
            self.add_quad_uv(mat, l0, l1, h1, h0, (arc_u0, 0.0), (arc_u1, 0.0), (arc_u1, slope_len), (arc_u0, slope_len), (0.0, 1.0, 0.0))
            self.add_quad(mat, bl0, bh0, bh1, bl1, (0.0, -1.0, 0.0))

            r_sign = 1.0 if r_low > r_high else -1.0
            if i == 0:
                self.add_quad(mat, bl0, bh0, h0, l0, (s0, 0.0, -c0))
            if i == segs - 1:
                self.add_quad(mat, bh1, bl1, l1, h1, (-s1, 0.0, c1))
            if not solid_wedge or abs(y_low - yb_low) > 0.02:
                self.add_quad(mat, bl0, bl1, l1, l0, (mc * r_sign, 0.0, ms * r_sign))
            self.add_quad(mat, bh1, bh0, h0, h1, (-mc * r_sign, 0.0, -ms * r_sign))

    def add_circumferential_ramp(
        self,
        mat: str,
        r_in: float,
        r_out: float,
        a_low_deg: float,
        y_low: float,
        a_high_deg: float,
        y_high: float,
        segments: int | None = None,
        solid_wedge: bool = True,
        base_y: float = 0.0,
    ) -> None:
        """Rampa curva tangencial en cuña sólida hasta el suelo sin sobresalientes."""
        segs = segments if segments is not None else _arc_segments(a_low_deg, a_high_deg)
        ang_sign = 1.0 if a_high_deg >= a_low_deg else -1.0
        for i in range(segs):
            f0 = i / segs
            f1 = (i + 1) / segs
            t0 = math.radians(a_low_deg + (a_high_deg - a_low_deg) * f0)
            t1 = math.radians(a_low_deg + (a_high_deg - a_low_deg) * f1)
            y0 = y_low + (y_high - y_low) * f0
            y1 = y_low + (y_high - y_low) * f1
            c0, s0 = math.cos(t0), math.sin(t0)
            c1, s1 = math.cos(t1), math.sin(t1)
            mid_a = (t0 + t1) * 0.5
            mc, ms = math.cos(mid_a), math.sin(mid_a)

            ti0 = (r_in * c0, y0, r_in * s0)
            to0 = (r_out * c0, y0, r_out * s0)
            ti1 = (r_in * c1, y1, r_in * s1)
            to1 = (r_out * c1, y1, r_out * s1)

            yb0 = base_y if solid_wedge else max(-0.25, y0 - 0.50)
            yb1 = base_y if solid_wedge else max(-0.25, y1 - 0.50)
            bi0 = (r_in * c0, yb0, r_in * s0)
            bo0 = (r_out * c0, yb0, r_out * s0)
            bi1 = (r_in * c1, yb1, r_in * s1)
            bo1 = (r_out * c1, yb1, r_out * s1)

            s_uv = self.uv_scale
            r_mid = (r_in + r_out) * 0.5
            u_in, u_out = r_in * s_uv, r_out * s_uv
            v0 = r_mid * t0 * s_uv
            v1 = r_mid * t1 * s_uv
            self.add_quad_uv(mat, ti0, to0, to1, ti1, (u_in, v0), (u_out, v0), (u_out, v1), (u_in, v1), (0.0, 1.0, 0.0))
            self.add_quad_uv(mat, bi0, bi1, bo1, bo0, (u_in, v0), (u_in, v1), (u_out, v1), (u_out, v0), (0.0, -1.0, 0.0))
            self.add_quad_uv(mat, bi0, ti0, ti1, bi1, (v0, yb0 * s_uv), (v0, y0 * s_uv), (v1, y1 * s_uv), (v1, yb1 * s_uv), (-mc, 0.0, -ms))
            self.add_quad_uv(mat, bo0, bo1, to1, to0, (v0, yb0 * s_uv), (v1, yb1 * s_uv), (v1, y1 * s_uv), (v0, y0 * s_uv), (mc, 0.0, ms))
            if i == 0:
                self.add_quad(mat, bi0, bo0, to0, ti0, (s0 * ang_sign, 0.0, -c0 * ang_sign))
            if i == segs - 1:
                self.add_quad(mat, bo1, bi1, ti1, to1, (-s1 * ang_sign, 0.0, c1 * ang_sign))

    def add_tree_planter(self, cx: float, y_base: float, cz: float, radius: float = 2.65) -> None:
        """Cerco circular de piedra con tierra fértil y pasto alrededor de la base de un árbol."""
        r_in = radius - 0.45
        r_out = radius
        y_curb = y_base + 0.34
        y_soil = y_base + 0.22
        segs = 16
        s_uv = self.uv_scale
        center = (cx, y_soil, cz)
        c_uv = (cx * s_uv, cz * s_uv)
        for i in range(segs):
            a0 = 2.0 * math.pi * (i / segs)
            a1 = 2.0 * math.pi * ((i + 1) / segs)
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            mid_a = (a0 + a1) * 0.5
            mc, ms = math.cos(mid_a), math.sin(mid_a)

            bi0 = (cx + r_in * c0, y_base, cz + r_in * s0)
            bi1 = (cx + r_in * c1, y_base, cz + r_in * s1)
            ti0 = (cx + r_in * c0, y_curb, cz + r_in * s0)
            ti1 = (cx + r_in * c1, y_curb, cz + r_in * s1)
            bo0 = (cx + r_out * c0, y_base, cz + r_out * s0)
            bo1 = (cx + r_out * c1, y_base, cz + r_out * s1)
            to0 = (cx + r_out * c0, y_curb, cz + r_out * s0)
            to1 = (cx + r_out * c1, y_curb, cz + r_out * s1)

            u_arc0 = r_out * a0 * s_uv
            u_arc1 = r_out * a1 * s_uv
            v_curb = (y_curb - y_base) * s_uv
            self.add_quad_uv("wall", ti0, ti1, to1, to0, (u_arc0, 0.0), (u_arc1, 0.0), (u_arc1, 0.45 * s_uv), (u_arc0, 0.45 * s_uv), (0.0, 1.0, 0.0))
            self.add_quad_uv("wall", bo0, to0, to1, bo1, (u_arc0, 0.0), (u_arc0, v_curb), (u_arc1, v_curb), (u_arc1, 0.0), (mc, 0.0, ms))
            self.add_quad_uv("wall", bi0, bi1, ti1, ti0, (u_arc0, 0.0), (u_arc1, 0.0), (u_arc1, v_curb), (u_arc0, v_curb), (-mc, 0.0, -ms))

            g0 = (cx + (r_in + 0.05) * c0, y_soil, cz + (r_in + 0.05) * s0)
            g1 = (cx + (r_in + 0.05) * c1, y_soil, cz + (r_in + 0.05) * s1)
            self.add_tri_uv(
                "grass",
                center,
                g1,
                g0,
                c_uv,
                (g1[0] * s_uv, g1[2] * s_uv),
                (g0[0] * s_uv, g0[2] * s_uv),
                (0.0, 1.0, 0.0),
            )

    def build_numpy_submeshes(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for mat, bkt in self.submeshes.items():
            out[mat] = (
                np.array(bkt["verts"], dtype=np.float32),
                np.array(bkt["norms"], dtype=np.float32),
                np.array(bkt["uvs"], dtype=np.float32),
            )
        return out


def _is_in_arc(ang_deg: float, a0: float, a1: float) -> bool:
    a = ang_deg % 360.0
    s0 = a0 % 360.0
    s1 = a1 % 360.0
    if s0 <= s1:
        return s0 <= a <= s1
    return a >= s0 or a <= s1


def build_colosseum_arena() -> tuple[
    TriangleSpatialGrid,
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    list[WaterArc],
    NavGraph,
    list[tuple[str, tuple[float, float, float], float, float, float]],
]:
    """Construye el Templo-Coliseo: canales excavados sin tocarse, parkour exterior->interior y muros."""
    gb = _GeometryBuilder(uv_scale=0.22)
    water_arcs: list[WaterArc] = []

    # 1. Canales excavados sin interrumpir rampas principales (45°, 135°, 225°, 315°):
    #    - Agua purificadora escasa: 4 pozas cortas en r = 12.2..14.4 (33°..57°, etc.)
    #    - Agua contaminada abundante DESFASADA 45°: 4 arcos anchos en r = 21.5..26.0 centrados en 0°, 90°, 180°, 270°
    heal_arcs = [(33.0, 57.0), (123.0, 147.0), (213.0, 237.0), (303.0, 327.0)]
    toxic_arcs = [(62.0, 118.0), (152.0, 208.0), (242.0, 298.0), (332.0, 388.0)]
    rings = [0.0, 8.8, 12.0, 12.2, 14.4, 14.6, 21.2, 21.5, 26.0, 26.3, 31.5, 42.5, 52.0]
    segs = 120

    def ground_y(r: float, ang_deg: float) -> float:
        # Lecho excavado de agua purificadora (solo dentro de 12.2..14.4)
        if 12.18 <= r <= 14.42:
            for a0, a1 in heal_arcs:
                if _is_in_arc(ang_deg, a0 + 1.5, a1 - 1.5):
                    return -0.45
        # Lecho excavado de agua contaminada (solo dentro de 21.5..26.0)
        if 21.48 <= r <= 26.02:
            for a0, a1 in toxic_arcs:
                if _is_in_arc(ang_deg, a0 + 1.5, a1 - 1.5):
                    return -0.48
        if 16.0 <= r <= 20.5 or 27.2 <= r <= 30.2:
            rad = math.radians(ang_deg)
            return 0.06 * math.sin(rad * 8.0) + 0.04 * math.cos(r * 0.7)
        return 0.0

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(segs):
            ang0 = (360.0 * s) / segs
            ang1 = (360.0 * (s + 1)) / segs
            a0, a1 = math.radians(ang0), math.radians(ang1)
            p00 = (r0 * math.cos(a0), ground_y(r0, ang0), r0 * math.sin(a0))
            p10 = (r1 * math.cos(a0), ground_y(r1, ang0), r1 * math.sin(a0))
            p11 = (r1 * math.cos(a1), ground_y(r1, ang1), r1 * math.sin(a1))
            p01 = (r0 * math.cos(a1), ground_y(r0, ang1), r0 * math.sin(a1))
            if r0 < 0.01:
                gb.add_tri("ground", (0.0, 0.0, 0.0), p11, p10, outward_hint=(0.0, 1.0, 0.0))
            else:
                gb.add_quad("ground", p00, p10, p11, p01, (0.0, 1.0, 0.0))

    # Muro perimetral del Coliseo (r = 51.8..54.0, y = 0..7.8)
    gb.add_ring_sector("wall", 51.8, 54.0, 0.0, 7.8, 0.0, 360.0, segments=120, bevel_in=0.5)

    # 2. Gran Altar Central (núcleo r=0..8.8 a y=1.6 + 4 rampas cardinales + taludes intermedios)
    gb.add_ring_sector("altar", 0.0, 8.8, 0.0, 1.6, 0.0, 360.0)
    for cardinal in (0.0, 90.0, 180.0, 270.0):
        gb.add_arc_ramp("ramp", r_low=12.0, y_low=0.0, r_high=8.7, y_high=1.6, a0_deg=cardinal - 11.0, a1_deg=cardinal + 11.0)
        gb.add_ring_sector("altar", 8.8, 10.2, 0.0, 1.6, cardinal + 11.0, cardinal + 79.0, bevel_out=0.8)

    # Zócalo del Lanzón + aro metálico de bronce + 4 pilares ceremoniales biselados sobre el Altar
    gb.add_ring_sector("altar", 0.0, 2.1, 1.6, 1.88, 0.0, 360.0, bevel_out=0.22)
    gb.add_ring_sector("metal", 2.1, 2.45, 1.6, 1.72, 0.0, 360.0)
    gb.add_prism_box("altar", 0.0, 2.38, 0.0, 0.70, 0.50, 0.70, top_taper=0.84)
    for sx in (-4.6, 4.6):
        for sz in (-4.6, 4.6):
            gb.add_beveled_pillar("wall", sx, 1.6, 4.5, sz, radius=0.68, yaw_rad=0.785)
            # Antorcha/brasero ceremonial sobre cada pilar del Altar Central (y = 4.5..5.05)
            gb.add_beam("wood", (sx, 4.50, sz), (sx, 4.92, sz), half_w=0.09, solid=False)
            gb.add_prism_box("metal", sx, 4.95, sz, 0.36, 0.18, 0.36, top_taper=1.35, solid=False)

    # 3. Agua purificadora y contaminada como láminas hundidas DENTRO de su cauce (por debajo de y = 0.0)
    for a0, a1 in heal_arcs:
        gb.add_ring_sector("water_heal", 12.22, 14.38, -0.22, -0.18, a0 + 1.5, a1 - 1.5, solid=False)
        water_arcs.append(WaterArc(12.2, 14.4, a0 + 1.0, a1 - 1.0, "healing", 4.0))

    for a0, a1 in toxic_arcs:
        gb.add_ring_sector("water_toxic", 21.52, 25.98, -0.24, -0.18, a0 + 1.5, a1 - 1.5, solid=False)
        water_arcs.append(WaterArc(21.5, 26.0, a0 + 1.0, a1 - 1.0, "contaminated", 10.0))

    # 4. Muros tácticos curvos y estelas en tierra firme (entre canales, sin bloquear rampas)
    for idx in range(8):
        rad = math.radians(22.5 + idx * 45.0)
        px, pz = math.cos(rad) * 18.2, math.sin(rad) * 18.2
        gb.add_beveled_pillar("wall", px, 0.0, 2.7, pz, radius=0.72, yaw_rad=rad)
        # Antorcha/brasero sobre cada pilar táctico de la arena (y = 2.7..3.25)
        gb.add_beam("wood", (px, 2.70, pz), (px, 3.12, pz), half_w=0.09, solid=False)
        gb.add_prism_box("metal", px, 3.15, pz, 0.34, 0.18, 0.34, top_taper=1.35, solid=False)
    for cardinal in (0.0, 90.0, 180.0, 270.0):
        gb.add_ring_sector("wall", 19.6, 20.6, 0.0, 1.85, cardinal - 15.0, cardinal - 6.0, bevel_in=0.15, bevel_out=0.15)
        gb.add_ring_sector("wall", 19.6, 20.6, 0.0, 1.85, cardinal + 6.0, cardinal + 15.0, bevel_in=0.15, bevel_out=0.15)

    # 5. Anillo exterior (r = 31.5..42.5) + Balcones salientes con barandas de madera y techos de paja (ichhu)
    for cardinal in (0.0, 90.0, 180.0, 270.0):
        gb.add_ring_sector("terrace", 31.5, 42.5, 3.5, 4.0, cardinal - 18.0, cardinal + 18.0)
        gb.add_ring_sector("wood", 28.5, 31.8, 3.5, 4.0, cardinal - 11.0, cardinal + 11.0, bevel_in=0.2)
        gb.add_ring_sector("wood", 28.5, 29.1, 4.0, 4.75, cardinal - 11.0, cardinal - 4.0)
        gb.add_ring_sector("wood", 28.5, 29.1, 4.0, 4.75, cardinal + 4.0, cardinal + 11.0)
        # Pérgola con techo de paja andina (ichhu) sobre el mirador del balcón
        gb.add_ring_sector("thatch", 28.6, 33.2, 6.9, 7.25, cardinal - 10.0, cardinal + 10.0, bevel_in=0.3, bevel_out=0.3)
        for p_off in (-8.5, 8.5):
            pr_p = math.radians(cardinal + p_off)
            gb.add_beveled_pillar("wood", math.cos(pr_p) * 30.2, 4.0, 6.9, math.sin(pr_p) * 30.2, radius=0.22, yaw_rad=pr_p)

        gb.add_ring_sector("wall", 31.5, 32.8, 3.1, 3.5, cardinal - 12.0, cardinal + 12.0)
        # Jambas curvas exactas desde ±12° hasta ±18° unidas sin huecos a la cuña lateral
        gb.add_ring_sector("wall", 31.5, 33.4, 0.0, 3.5, cardinal + 12.0, cardinal + 18.0)
        gb.add_ring_sector("wall", 31.5, 33.4, 0.0, 3.5, cardinal - 18.0, cardinal - 12.0)
        for pil_off in (-7.5, 7.5):
            pr = math.radians(cardinal + pil_off)
            gb.add_beveled_pillar("wall", math.cos(pr) * 37.5, 0.0, 3.5, math.sin(pr) * 37.5, radius=0.68, yaw_rad=pr)

        # Antorchas físicas empotradas en la pared trasera interior de cada cuarto techado (r = 41.8..42.5)
        for t_off in (-4.5, 4.5):
            tr = math.radians(cardinal + t_off)
            tc, ts = math.cos(tr), math.sin(tr)
            gb.add_beam("metal", (tc * 42.5, 2.05, ts * 42.5), (tc * 41.75, 2.25, ts * 41.75), half_w=0.055, solid=False)
            gb.add_beam("wood", (tc * 41.82, 1.95, ts * 41.82), (tc * 41.68, 2.48, ts * 41.68), half_w=0.065, solid=False)
            gb.add_prism_box("metal", tc * 41.68, 2.48, ts * 41.68, 0.22, 0.14, 0.22, top_taper=1.25)

        # Transición lateral dividida en 3 tercios (r = 31.5..42.5):
        # - Tercio interior (31.5..35.1) y exterior (38.9..42.5): suben 2.0 -> 4.0 hacia el techo/balcón
        # - Tercio medio (35.1..38.9): rampa invertida que baja 2.0 -> 0.0 directo al cuarto techado inferior
        for sign in (1.0, -1.0):
            a_ter = cardinal + sign * 27.0
            a_chm = cardinal + sign * 18.0
            gb.add_circumferential_ramp("ramp", 31.5, 35.1, a_ter, 2.0, a_chm, 4.0)
            gb.add_circumferential_ramp("ramp", 35.1, 38.9, a_ter, 2.0, a_chm, 0.0)
            gb.add_circumferential_ramp("ramp", 38.9, 42.5, a_ter, 2.0, a_chm, 4.0)

        gb.add_ring_sector("terrace", 31.5, 42.5, 0.0, 2.0, cardinal + 27.0, cardinal + 38.0, bevel_in=0.4)
        gb.add_ring_sector("terrace", 31.5, 42.5, 0.0, 2.0, cardinal + 38.0, cardinal + 52.0)
        gb.add_ring_sector("terrace", 31.5, 42.5, 0.0, 2.0, cardinal + 52.0, cardinal + 63.0, bevel_in=0.4)
        gb.add_arc_ramp("ramp", r_low=25.8, y_low=0.0, r_high=31.7, y_high=2.0, a0_deg=cardinal + 38.0, a1_deg=cardinal + 52.0)

    # 6. Corona superior continua (r = 42.5..51.8, y = 4.8) con bloques grandes de roca (wall) y rampas calibradas
    for cardinal in (0.0, 90.0, 180.0, 270.0):
        gb.add_ring_sector("wall", 42.5, 51.8, 0.0, 4.8, cardinal - 10.0, cardinal + 10.0)
        gb.add_arc_ramp("ramp", r_low=39.2, y_low=4.0, r_high=42.8, y_high=4.8, a0_deg=cardinal - 10.0, a1_deg=cardinal + 10.0, solid_wedge=True, base_y=3.5)
        gb.add_ring_sector("wall", 42.5, 51.8, 0.0, 4.8, cardinal + 10.0, cardinal + 37.0, bevel_in=0.45)
        gb.add_ring_sector("wall", 42.5, 51.8, 0.0, 4.8, cardinal + 37.0, cardinal + 53.0)
        gb.add_arc_ramp("ramp", r_low=36.0, y_low=2.0, r_high=42.8, y_high=4.8, a0_deg=cardinal + 37.0, a1_deg=cardinal + 53.0, solid_wedge=True, base_y=0.0)
        gb.add_ring_sector("wall", 42.5, 51.8, 0.0, 4.8, cardinal + 53.0, cardinal + 80.0, bevel_in=0.45)

    # 7. Solo 2 plataformas flotantes circulares (cadenas suben al cielo infinito: 48.0 u):
    for p_ang in (22.5, 202.5):
        pr = math.radians(p_ang)
        gb.add_chain_suspended_platform(math.cos(pr) * 25.0, 3.35, math.sin(pr) * 25.0, radius=1.75, sky_y=48.0, yaw_rad=pr)

    # 7b. Árboles monumentales asimétricos (3 modelos) con cercos de piedra/pasto en la corona externa
    for idx in range(8):
        ang_t = math.radians(22.5 + idx * 45.0)
        tx = math.cos(ang_t) * 48.8
        tz = math.sin(ang_t) * 48.8
        gb.add_tree_planter(tx, 4.8, tz, radius=2.65)
        gb.add_tree(tx, 4.8, tz, height=10.6 + (idx % 3) * 1.1, seed=ang_t, variant=idx % 3)

    for idx in range(28):
        ang_v = math.radians(idx * (360.0 / 28.0) + 5.0)
        # Pastito e ichhu en anillo verde interior (r = 15.6..18.4)
        r_in_v = 15.6 + (idx % 3) * 1.1
        gb.add_ichhu(math.cos(ang_v) * r_in_v, 0.0, math.sin(ang_v) * r_in_v, height=1.15 + (idx % 3) * 0.25, seed=ang_v)
        if idx % 2 == 0:
            gb.add_bush(math.cos(ang_v + 0.08) * 16.8, 0.0, math.sin(ang_v + 0.08) * 16.8, radius=1.05, seed=ang_v)
        # Pastito e ichhu en anillo verde exterior (r = 27.0..30.2, evitando el centro exacto de las rampas 45°)
        if abs(((math.degrees(ang_v) - 45.0) % 90.0) - 45.0) < 34.0:
            r_out_v = 27.2 + (idx % 3) * 1.05
            gb.add_ichhu(math.cos(ang_v) * r_out_v, 0.0, math.sin(ang_v) * r_out_v, height=1.35 + (idx % 2) * 0.30, seed=ang_v + 1.4)
            if idx % 3 == 0:
                gb.add_bush(math.cos(ang_v - 0.06) * 28.6, 0.0, math.sin(ang_v - 0.06) * 28.6, radius=1.15, seed=ang_v + 0.7)

    # 8. Grafo de navegación (NavGraph) conectado en todos los niveles
    nav = NavGraph()
    altar_center = nav.add_node((0.0, 1.6, 0.0), kind="altar")
    ring_nodes: list[int] = []
    room_nodes: list[int] = []
    roof_nodes: list[int] = []
    crown_nodes: list[int] = []

    for i, ang in enumerate((0.0, 90.0, 180.0, 270.0)):
        r_rad = math.radians(ang)
        cx, cz = math.cos(r_rad), math.sin(r_rad)
        ae = nav.add_node((cx * 8.4, 1.6, cz * 8.4), kind="ramp")
        rn = nav.add_node((cx * 16.5, 0.0, cz * 16.5), kind="ground")
        rm = nav.add_node((cx * 36.5, 0.0, cz * 36.5), kind="room")
        rf = nav.add_node((cx * 37.5, 4.0, cz * 37.5), kind="terrace")
        cr = nav.add_node((cx * 48.0, 4.8, cz * 48.0), kind="terrace")
        nav.connect(altar_center, ae)
        nav.connect(ae, rn)
        nav.connect(rn, rm)
        nav.connect(rf, cr)
        ring_nodes.append(rn)
        room_nodes.append(rm)
        roof_nodes.append(rf)
        crown_nodes.append(cr)

    for i, diag in enumerate((45.0, 135.0, 225.0, 315.0)):
        d_rad = math.radians(diag)
        dx, dz = math.cos(d_rad), math.sin(d_rad)
        mid = nav.add_node((dx * 19.0, 0.0, dz * 19.0), kind="ground")
        ter = nav.add_node((dx * 34.0, 2.0, dz * 34.0), kind="terrace")
        dcr = nav.add_node((dx * 48.5, 4.8, dz * 48.5), kind="terrace")
        nav.connect(mid, ter)
        nav.connect(ter, dcr)
        nav.connect(mid, ring_nodes[i])
        nav.connect(mid, ring_nodes[(i + 1) % 4])
        nav.connect(mid, room_nodes[i])
        nav.connect(mid, room_nodes[(i + 1) % 4])
        nav.connect(ter, roof_nodes[i])
        nav.connect(ter, roof_nodes[(i + 1) % 4])
        nav.connect(dcr, crown_nodes[i])
        nav.connect(dcr, crown_nodes[(i + 1) % 4])

    for i in range(4):
        nav.connect(ring_nodes[i], ring_nodes[(i + 1) % 4])

    tris_np = np.array(gb.solid_tris, dtype=np.float32)
    grid = TriangleSpatialGrid(tris_np, cell_size=4.5, walkable_ny=0.62)
    submeshes = gb.build_numpy_submeshes()
    return grid, submeshes, water_arcs, nav, gb.foliage_cards


def generate_colosseum_shadow_map(size: int = 512) -> np.ndarray:
    """Precalcula el mapa 2D de sombras estáticas (R: bajas/pilares, G: altas/árboles/pérgolas)."""
    z_idx, x_idx = np.mgrid[0:size, 0:size]
    x = ((x_idx + 0.5) / float(size) - 0.5) * 112.0
    z = ((z_idx + 0.5) / float(size) - 0.5) * 112.0
    vis_low = np.ones((size, size), dtype=np.float32)
    vis_high = np.ones((size, size), dtype=np.float32)

    # Dirección solar (-0.45, -1.0, -0.35): la sombra se proyecta en (+0.45*h, +0.35*h)
    sx_step, sz_step = 0.45, 0.35

    def cast_circle(target: np.ndarray, cx: float, cz: float, radius: float, h: float, darkness: float) -> None:
        ox = cx + sx_step * h
        oz = cz + sz_step * h
        d = np.sqrt((x - ox) ** 2 + (z - oz) ** 2)
        m = np.clip((d - radius * 0.65) / max(radius * 0.55, 0.3), 0.0, 1.0)
        target[:] = np.minimum(target, darkness + (1.0 - darkness) * m)

    # 1. Sombras altas: 8 árboles monumentales (tronco + copa amplia sobre corona y grada)
    for idx in range(8):
        ang_t = math.radians(22.5 + idx * 45.0)
        tx, tz = math.cos(ang_t) * 48.8, math.sin(ang_t) * 48.8
        cast_circle(vis_high, tx, tz, radius=3.6, h=4.5, darkness=0.52)
        cast_circle(vis_high, tx, tz, radius=1.1, h=1.0, darkness=0.48)

    # 2. Sombras de pilares: Altar y tácticos en nivel bajo; pilares de balcón solo debajo de y=3.5
    for sx in (-4.6, 4.6):
        for sz in (-4.6, 4.6):
            cast_circle(vis_low, sx, sz, radius=0.95, h=2.6, darkness=0.52)
    for idx in range(8):
        rad = math.radians(22.5 + idx * 45.0)
        cast_circle(vis_low, math.cos(rad) * 18.2, math.sin(rad) * 18.2, radius=1.05, h=2.2, darkness=0.54)
    for cardinal in (0.0, 90.0, 180.0, 270.0):
        for p_off in (-7.5, 7.5):
            pr = math.radians(cardinal + p_off)
            cast_circle(vis_low, math.cos(pr) * 37.5, math.sin(pr) * 37.5, radius=0.95, h=2.5, darkness=0.54)

    # 3. Sombra proyectada por los 8 muros tácticos curvos (r = 19.6..20.6, h = 1.85)
    xp = x - sx_step * 1.4
    zp = z - sz_step * 1.4
    rp = np.hypot(xp, zp)
    angp = np.mod(np.degrees(np.arctan2(zp, xp)), 90.0)
    in_tact = (rp >= 19.4) & (rp <= 20.8) & (angp >= 5.5) & (angp <= 15.5) | (rp >= 19.4) & (rp <= 20.8) & (angp >= 74.5) & (angp <= 84.5)
    vis_low[in_tact] = np.minimum(vis_low[in_tact], 0.56)

    # 4. Sombra suave de las pérgolas de paja sobre los balcones (r = 28.6..33.2, cardinal ±10°)
    xp_p = x - sx_step * 2.4
    zp_p = z - sz_step * 2.4
    rp_p = np.hypot(xp_p, zp_p)
    angp_p = np.mod(np.degrees(np.arctan2(zp_p, xp_p)), 90.0)
    card_p = np.minimum(angp_p, 90.0 - angp_p)
    in_pergola = (rp_p >= 28.5) & (rp_p <= 33.3) & (card_p <= 10.5)
    vis_high[in_pergola] = np.minimum(vis_high[in_pergola], 0.60)

    # 5. Sombra direccional del borde del Altar Central (r = 8.8..10.2) y de la corona externa (r = 42.5..52.0)
    xp_a = x - sx_step * 1.2
    zp_a = z - sz_step * 1.2
    rp_a = np.hypot(xp_a, zp_a)
    in_altar_rim = (rp_a <= 10.4) & (np.hypot(x, z) > 9.6)
    vis_low[in_altar_rim] = np.minimum(vis_low[in_altar_rim], 0.62)

    xp_c = x - sx_step * 2.0
    zp_c = z - sz_step * 2.0
    rp_c = np.hypot(xp_c, zp_c)
    in_crown_edge = (rp_c >= 42.5) & (np.hypot(x, z) < 42.5)
    vis_high[in_crown_edge] = np.minimum(vis_high[in_crown_edge], 0.60)

    # Suavizado 3x3 doble para bordes de sombra naturales
    for _ in range(2):
        vis_low = (
            vis_low
            + np.roll(vis_low, 1, axis=0)
            + np.roll(vis_low, -1, axis=0)
            + np.roll(vis_low, 1, axis=1)
            + np.roll(vis_low, -1, axis=1)
        ) / 5.0
        vis_high = (
            vis_high
            + np.roll(vis_high, 1, axis=0)
            + np.roll(vis_high, -1, axis=0)
            + np.roll(vis_high, 1, axis=1)
            + np.roll(vis_high, -1, axis=1)
        ) / 5.0

    r_u8 = np.clip(vis_low * 255.0, 0, 255).astype(np.uint8)
    g_u8 = np.clip(vis_high * 255.0, 0, 255).astype(np.uint8)
    return np.stack([r_u8, g_u8, g_u8, np.full_like(r_u8, 255)], axis=-1)
