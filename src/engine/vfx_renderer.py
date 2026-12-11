"""Renderizador dedicado de efectos visuales 3D: estelas curvas, proyectiles, zonas, rayos, escudos y Almas."""

from __future__ import annotations
import math
import numpy as np
from OpenGL.GL import (
    GL_BLEND,
    GL_CULL_FACE,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    glBlendFunc,
    glDepthMask,
    glDisable,
    glEnable,
    glIsEnabled,
)

from .math3d import compose_model_mat4
from .mesh import Mesh, create_cylinder_mesh, create_pyramid_mesh, create_torus_ring_mesh, create_uv_sphere_mesh


def _create_curved_slash_arc_mesh(segments: int = 18, arc_rad: float = math.pi * 0.92, r_in: float = 0.55, r_out: float = 1.0) -> Mesh:
    """Cinta curva en el plano XZ centrada en +Z (ang = -arc/2 .. +arc/2) para tajos fluidos."""
    verts, norms, uvs = [], [], []
    for i in range(segments):
        u0, u1 = i / segments, (i + 1) / segments
        a0 = -arc_rad * 0.5 + arc_rad * u0
        a1 = -arc_rad * 0.5 + arc_rad * u1
        s0, c0 = math.sin(a0), math.cos(a0)
        s1, c1 = math.sin(a1), math.cos(a1)
        # Curvatura sutil de espesor en Y para que también sea legible de canto
        camber0 = 0.05 * math.sin(u0 * math.pi)
        camber1 = 0.05 * math.sin(u1 * math.pi)
        p00 = (s0 * r_in, -camber0, c0 * r_in)
        p01 = (s0 * r_out, camber0, c0 * r_out)
        p11 = (s1 * r_out, camber1, c1 * r_out)
        p10 = (s1 * r_in, -camber1, c1 * r_in)
        for pt, uv in (
            (p00, (u0, 0.0)), (p01, (u0, 1.0)), (p11, (u1, 1.0)),
            (p00, (u0, 0.0)), (p11, (u1, 1.0)), (p10, (u1, 0.0)),
        ):
            verts.append(pt)
            norms.append((0.0, 1.0, 0.0))
            uvs.append(uv)
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def _create_dart_projectile_mesh() -> Mesh:
    """Dardo aerodinámico emplumado orientado a lo largo de +Y (compatible con pitch de proyectil)."""
    verts, norms, uvs = [], [], []
    segs = 8
    rings = [
        (-0.45, 0.045),  # Plumas traseras
        (-0.22, 0.014),  # Asta fina
        (0.28, 0.018),   # Cuello
        (0.52, 0.002),   # Punta aguda
    ]
    for ri in range(len(rings) - 1):
        y0, r0 = rings[ri]
        y1, r1 = rings[ri + 1]
        for j in range(segs):
            a0, a1 = 2.0 * math.pi * j / segs, 2.0 * math.pi * (j + 1) / segs
            c0, s0 = math.cos(a0), -math.sin(a0)
            c1, s1 = math.cos(a1), -math.sin(a1)
            p00, p10 = (r0 * c0, y0, r0 * s0), (r0 * c1, y0, r0 * s1)
            p11, p01 = (r1 * c1, y1, r1 * s1), (r1 * c0, y1, r1 * s0)
            for pt, nrm in ((p00, (c0, 0.1, s0)), (p10, (c1, 0.1, s1)), (p11, (c1, 0.1, s1)), (p00, (c0, 0.1, s0)), (p11, (c1, 0.1, s1)), (p01, (c0, 0.1, s0))):
                verts.append(pt)
                norms.append(nrm)
                uvs.append((0.5, (y0 + 0.5)))
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def _create_root_tendril_mesh() -> Mesh:
    """Raíz orgánica retorcida emergiendo desde Y=0 hasta Y=1.0."""
    verts, norms, uvs = [], [], []
    segs = 7
    rings = [
        (0.00, 0.00, 0.00, 0.16),
        (0.28, 0.06, 0.03, 0.11),
        (0.58, -0.05, 0.08, 0.075),
        (0.85, 0.04, 0.02, 0.042),
        (1.05, 0.08, -0.03, 0.008),
    ]
    for i in range(len(rings) - 1):
        y0, x0, z0, r0 = rings[i]
        y1, x1, z1, r1 = rings[i + 1]
        for j in range(segs):
            a0, a1 = 2.0 * math.pi * j / segs, 2.0 * math.pi * (j + 1) / segs
            c0, s0 = math.cos(a0), -math.sin(a0)
            c1, s1 = math.cos(a1), -math.sin(a1)
            p00 = (x0 + r0 * c0, y0, z0 + r0 * s0)
            p10 = (x0 + r0 * c1, y0, z0 + r0 * s1)
            p11 = (x1 + r1 * c1, y1, z1 + r1 * s1)
            p01 = (x1 + r1 * c0, y1, z1 + r1 * s0)
            for pt, nrm in ((p00, (c0, 0.2, s0)), (p10, (c1, 0.2, s1)), (p11, (c1, 0.2, s1)), (p00, (c0, 0.2, s0)), (p11, (c1, 0.2, s1)), (p01, (c0, 0.2, s0))):
                verts.append(pt)
                norms.append(nrm)
                uvs.append((j / segs, y0))
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def _create_lightning_bolt_mesh() -> Mesh:
    """Columna quebrada en zigzag desde Y=0 (impacto) hasta Y=1.0 (cielo) para rayos de Hanan Pacha."""
    verts, norms, uvs = [], [], []
    segs = 6
    nodes = [
        (0.00, 0.00, 0.00, 0.14),
        (0.18, 0.16, -0.10, 0.11),
        (0.38, -0.18, 0.14, 0.10),
        (0.58, 0.20, 0.08, 0.09),
        (0.78, -0.12, -0.14, 0.08),
        (1.00, 0.00, 0.00, 0.12),
    ]
    for i in range(len(nodes) - 1):
        y0, x0, z0, r0 = nodes[i]
        y1, x1, z1, r1 = nodes[i + 1]
        for j in range(segs):
            a0, a1 = 2.0 * math.pi * j / segs, 2.0 * math.pi * (j + 1) / segs
            c0, s0 = math.cos(a0), -math.sin(a0)
            c1, s1 = math.cos(a1), -math.sin(a1)
            p00 = (x0 + r0 * c0, y0, z0 + r0 * s0)
            p10 = (x0 + r0 * c1, y0, z0 + r0 * s1)
            p11 = (x1 + r1 * c1, y1, z1 + r1 * s1)
            p01 = (x1 + r1 * c0, y1, z1 + r1 * s0)
            for pt in (p00, p10, p11, p00, p11, p01):
                verts.append(pt)
                norms.append((0.0, 1.0, 0.0))
                uvs.append((0.5, y0))
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


def _create_chakana_glyph_mesh() -> Mesh:
    """Cruz escalonada andina 3D para representar las Almas del Imperio y escudos rituales."""
    verts, norms, uvs = [], [], []
    bars = [
        (0.0, 0.0, 0.12, 0.34, 0.04),
        (0.0, 0.0, 0.34, 0.12, 0.04),
        (0.0, 0.0, 0.23, 0.23, 0.04),
    ]
    for cx, cy, hx, hy, hz in bars:
        pts = [
            (cx - hx, cy - hy, hz), (cx + hx, cy - hy, hz), (cx + hx, cy + hy, hz), (cx - hx, cy + hy, hz),
            (cx - hx, cy - hy, -hz), (cx + hx, cy - hy, -hz), (cx + hx, cy + hy, -hz), (cx - hx, cy + hy, -hz),
        ]
        faces = [
            (0, 1, 2, 3, (0, 0, 1)), (5, 4, 7, 6, (0, 0, -1)),
            (4, 0, 3, 7, (-1, 0, 0)), (1, 5, 6, 2, (1, 0, 0)),
            (3, 2, 6, 7, (0, 1, 0)), (4, 5, 1, 0, (0, -1, 0)),
        ]
        for a, b_i, c, d, n in faces:
            for k in (a, b_i, c, a, c, d):
                verts.append(pts[k])
                norms.append(n)
                uvs.append((0.5, 0.5))
    return Mesh(np.array(verts, dtype=np.float32), np.array(norms, dtype=np.float32), np.array(uvs, dtype=np.float32))


SOUL_MARK_COLORS: dict[str, tuple[float, float, float]] = {
    "Sierra": (0.98, 0.74, 0.24),  # Alma de los Andes: dorado pétreo
    "Mar": (0.20, 0.90, 0.98),     # Alma del Océano: turquesa luminoso
    "Costa": (1.00, 0.84, 0.32),   # Alma del Desierto: ámbar solar
    "Selva": (0.24, 0.95, 0.48),   # Alma de los Bosques: verde esmeralda
}


class CombatVfxRenderer:
    """Gestiona y dibuja todos los efectos visuales elementales sincronizados en pase traslúcido/aditivo."""

    def __init__(self, shader, textures) -> None:
        self.shader = shader
        self.textures = textures
        self.arc_wide = _create_curved_slash_arc_mesh(segments=20, arc_rad=math.pi * 1.05, r_in=0.52, r_out=1.0)
        self.arc_full = _create_curved_slash_arc_mesh(segments=28, arc_rad=math.pi * 1.88, r_in=0.56, r_out=1.0)
        self.dart = _create_dart_projectile_mesh()
        self.sphere = create_uv_sphere_mesh(stacks=10, slices=16, radius=0.5)
        self.torus = create_torus_ring_mesh(major_r=0.5, minor_r=0.045, major_segs=32, minor_segs=8)
        self.cylinder = create_cylinder_mesh(segments=24)
        self.pyramid = create_pyramid_mesh()
        self.root_tendril = _create_root_tendril_mesh()
        self.lightning_bolt = _create_lightning_bolt_mesh()
        self.chakana = _create_chakana_glyph_mesh()

    def _draw(
        self,
        mesh: Mesh,
        pos: tuple[float, float, float],
        scale: tuple[float, float, float],
        color: tuple[float, float, float],
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        em_col: tuple[float, float, float] | None = None,
        em_str: float = 0.85,
    ) -> None:
        m = compose_model_mat4(pos, yaw_rad=yaw, scale=scale, pitch_rad=pitch, roll_rad=roll)
        self.shader.set_mat4("model_mat", m)
        self.shader.set_vec3("base_color", color)
        self.shader.set_vec3("emissive_color", em_col if em_col is not None else color)
        self.shader.set_float("emissive_strength", em_str)
        mesh.draw()

    def draw_player_slash_and_auras(self, player, weapon_mat: np.ndarray, now: float) -> None:
        """Dibuja estelas curvas sincronizadas con el golpe, escudo de granito y orbes de carga."""
        px, py, pz = float(player.position[0]), float(player.position[1]), float(player.position[2])
        yaw = float(player.yaw_rad)
        col = player.profile.color
        name = player.profile.name

        cull_was = glIsEnabled(GL_CULL_FACE)
        if cull_was:
            glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glDepthMask(False)

        # 1. Escudo de Granito activo (Sierra): 4 placas talladas orbitando + anillo protector
        if player.shield_hp > 0.0:
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            self.shader.set_float("unlit", 0.0)
            self.shader.set_float("opacity", 0.90)
            for i in range(4):
                ang = now * 2.4 + i * (math.pi * 0.5)
                ox, oz = math.sin(ang) * 0.78, math.cos(ang) * 0.78
                self._draw(
                    self.chakana,
                    (px + ox, py + 0.98 + 0.06 * math.sin(now * 5.0 + i), pz + oz),
                    (0.48, 0.58, 0.48),
                    (0.76, 0.62, 0.36),
                    yaw=ang,
                    em_col=(0.95, 0.72, 0.25),
                    em_str=0.28,
                )
            self.shader.set_float("unlit", 1.0)
            self.shader.set_float("opacity", 0.28)
            self._draw(self.torus, (px, py + 0.85, pz), (1.60, 0.8, 1.60), (0.95, 0.74, 0.28), yaw=now * 1.5, em_str=0.65)

        # 2. Auras de armado / canalización (Mar, Selva, Sierra)
        if player.mar_charging:
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            self.shader.set_float("unlit", 1.0)
            ratio = min(1.0, player.mar_charge_time / 0.68)
            orb_col = (0.24, 0.96, 0.68) if ratio >= 1.0 else (0.18, 0.82, 1.0)
            self.shader.set_float("opacity", 0.65)
            for sign in (-1.0, 1.0):
                ang = now * 5.5 + (0.0 if sign < 0 else math.pi)
                r_o = 0.48 - 0.12 * ratio
                ox_m, oy_m, oz_m = px + math.cos(ang) * r_o, py + 1.36 + 0.06 * math.sin(now * 7.0), pz + math.sin(ang) * r_o
                sc_m = 0.11 + 0.07 * ratio
                self._draw(self.sphere, (ox_m, oy_m, oz_m), (sc_m, sc_m, sc_m), orb_col, em_str=0.80)
                self._draw(self.torus, (ox_m, oy_m, oz_m), (sc_m * 2.2, 0.8, sc_m * 2.2), (0.35, 0.98, 1.0), yaw=now * 8.0, pitch=0.7, em_str=0.75)
        elif player.bow_charging:
            # Foco esmeralda sutil concentrándose en la punta de la cerbatana
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            self.shader.set_float("unlit", 1.0)
            ratio = min(1.0, player.bow_charge_time / 0.62)
            muzzle = weapon_mat @ np.array([0.0, 1.24, 0.0, 1.0], dtype=np.float32)
            self.shader.set_float("opacity", 0.62)
            sc_b = 0.045 + 0.055 * ratio
            self._draw(self.sphere, (float(muzzle[0]), float(muzzle[1]), float(muzzle[2])), (sc_b, sc_b, sc_b), (0.22, 0.94, 0.48), em_str=0.75)
            self._draw(self.torus, (float(muzzle[0]), float(muzzle[1]), float(muzzle[2])), (sc_b * 2.4, 0.8, sc_b * 2.4), (0.32, 1.0, 0.60), yaw=now * 9.0, pitch=0.8, em_str=0.68)
        elif player.special_charging:
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            self.shader.set_float("unlit", 1.0)
            ratio = min(1.0, player.special_charge_time / max(player.special_charge_duration, 0.1))
            self.shader.set_float("opacity", 0.36 * ratio + 0.12)
            self._draw(
                self.torus,
                (px, py + 0.08, pz),
                (1.35 + 1.0 * ratio, 0.9, 1.35 + 1.0 * ratio),
                col,
                yaw=now * 3.5,
                em_str=0.78,
            )
            tip = weapon_mat @ np.array([0.0, 0.92, 0.0, 1.0], dtype=np.float32)
            sc_s = 0.14 * ratio + 0.06
            self._draw(self.sphere, (float(tip[0]), float(tip[1]), float(tip[2])), (sc_s, sc_s, sc_s), col, em_str=0.82)

        # 3. Estelas curvas de ataque sincronizadas exactamente con la ventana activa del golpe
        if player.attack_flash_timer > 0.0:
            prog = 1.0 - max(0.0, min(1.0, player.attack_flash_timer / max(player.attack_anim_duration, 0.05)))
            kind = player.attack_anim_kind
            if kind not in ("idle", "ranged_cast"):
                self._draw_synced_slash_ribbon(kind, prog, px, py, pz, yaw, col, name)

        self.shader.set_int("use_texture", 0)
        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("opacity", 1.0)
        self.shader.set_float("fresnel_rim", 0.0)
        glDepthMask(True)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_BLEND)
        if cull_was:
            glEnable(GL_CULL_FACE)

    def _draw_synced_slash_ribbon(
        self,
        kind: str,
        prog: float,
        px: float,
        py: float,
        pz: float,
        yaw: float,
        col: tuple[float, float, float],
        region_name: str,
    ) -> None:
        # La estela nace al arrancar el corte real (prog >= 0.08) y se desvanece suavemente al recuperar
        if prog < 0.07 or prog > 0.92:
            return
        alpha = math.sin(min(1.0, (prog - 0.07) / 0.85) * math.pi)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        self.textures.bind("slash_trail", unit=0)
        self.shader.set_int("use_texture", 1)
        self.shader.set_float("unlit", 1.0)
        self.shader.set_float("opacity", 0.88 * alpha)

        fx, fz = math.sin(yaw), math.cos(yaw)
        reach = 2.55 if region_name == "Sierra" else (2.05 if region_name in ("Costa", "Selva") else 2.35)
        bright_col = (min(1.0, col[0] * 0.65 + 0.45), min(1.0, col[1] * 0.65 + 0.42), min(1.0, col[2] * 0.65 + 0.30))

        if kind == "slash_lr":
            sweep_yaw = yaw - 0.55 + 1.15 * min(1.0, prog / 0.55)
            self._draw(self.arc_wide, (px, py + 1.02, pz), (reach, 1.0, reach), bright_col, yaw=sweep_yaw, roll=0.14, em_col=col, em_str=1.05)
        elif kind == "slash_rl":
            sweep_yaw = yaw + 0.55 - 1.15 * min(1.0, prog / 0.55)
            self._draw(self.arc_wide, (px, py + 1.04, pz), (-reach, 1.0, reach), bright_col, yaw=sweep_yaw, roll=-0.16, em_col=col, em_str=1.05)
        elif kind == "diagonal_dive":
            # Remate de 3.er golpe o corte diagonal aéreo: gran medialuna cruzada de 300°
            sweep_yaw = yaw - 0.85 + 1.95 * min(1.0, prog / 0.60)
            self._draw(self.arc_full, (px, py + 1.00, pz), (reach * 1.12, 1.0, reach * 1.12), bright_col, yaw=sweep_yaw, roll=0.58, em_col=col, em_str=1.15)
        elif kind in ("vertical_slam", "dash_heavy_slam"):
            # Golpe vertical descendente: la estela cruza el plano vertical y al tocar suelo abre corona
            if prog >= 0.14:
                self._draw(
                    self.arc_wide,
                    (px + fx * 0.35, py + 1.05, pz + fz * 0.35),
                    (reach, 1.0, reach),
                    bright_col,
                    yaw=yaw,
                    roll=math.pi * 0.48,
                    em_col=col,
                    em_str=1.15,
                )
            if prog >= 0.28:
                r_imp = reach * (0.55 + 0.75 * prog)
                self.shader.set_int("use_texture", 0)
                self._draw(self.torus, (px + fx * 1.35, py + 0.08, pz + fz * 1.35), (r_imp, 1.2, r_imp), col, em_str=1.0)
        elif kind == "linear_thrust":
            # Estocada perforante con anillos sónicos cónicos a lo largo de +Z
            self.shader.set_int("use_texture", 0)
            dist_t = 1.0 + 1.8 * min(1.0, prog * 1.6)
            self._draw(
                self.dart,
                (px + fx * dist_t, py + 0.98, pz + fz * dist_t),
                (0.55, 2.4, 0.55),
                bright_col,
                yaw=yaw,
                pitch=math.pi * 0.5,
                em_col=col,
                em_str=1.15,
            )
            self._draw(
                self.torus,
                (px + fx * (dist_t * 0.65), py + 0.98, pz + fz * (dist_t * 0.65)),
                (0.95, 1.0, 0.95),
                col,
                yaw=yaw,
                pitch=math.pi * 0.5,
                em_str=0.95,
            )
        elif kind in ("low_sweep", "tidal_sweep"):
            sign = 1.0 if kind == "low_sweep" else -1.0
            sweep_yaw = yaw + sign * (-0.75 + 1.55 * min(1.0, prog / 0.55))
            self._draw(
                self.arc_full,
                (px, py + 0.24, pz),
                (reach * 1.28 * sign, 1.2, reach * 1.28),
                bright_col,
                yaw=sweep_yaw,
                roll=0.06 * sign,
                em_col=col,
                em_str=1.10,
            )
        elif kind == "spin_whirlwind":
            # Doble vórtice helicoidal de arena/viento en 360°
            spin_a = yaw + prog * 4.5 * math.pi
            self._draw(self.arc_full, (px, py + 0.72, pz), (3.4, 1.4, 3.4), bright_col, yaw=spin_a, roll=0.18, em_col=col, em_str=1.15)
            self._draw(self.arc_full, (px, py + 1.12, pz), (-2.9, 1.4, 2.9), col, yaw=spin_a + 1.6, roll=-0.18, em_col=col, em_str=1.0)
        elif kind in ("cone_wave", "tidal_wave"):
            # Oleaje / ráfaga frontal expansiva en abanico curvo
            r_w = 1.6 + 3.4 * prog
            self._draw(self.arc_wide, (px, py + 0.45, pz), (r_w, 1.8, r_w), bright_col, yaw=yaw, em_col=col, em_str=1.15)
            self._draw(self.arc_wide, (px, py + 0.85, pz), (r_w * 0.82, 1.5, r_w * 0.82), col, yaw=yaw, em_col=col, em_str=0.95)
        elif kind in ("granite_slam", "area_slam"):
            # Impacto sísmico radial al aterrizar el mazo/báculo en el piso
            if prog >= 0.15:
                self.shader.set_int("use_texture", 0)
                r_s = 1.6 + 4.8 * min(1.0, (prog - 0.15) / 0.75)
                self._draw(self.torus, (px, py + 0.10, pz), (r_s, 1.8, r_s), bright_col, yaw=yaw + prog * 2.0, em_col=col, em_str=1.1)
                for k in range(6):
                    ang = yaw + k * (math.pi / 3.0)
                    cr_h = (0.35 + 0.85 * math.sin(min(1.0, (prog - 0.15) / 0.75) * math.pi))
                    self._draw(
                        self.pyramid,
                        (px + math.sin(ang) * (r_s * 0.44), py + cr_h * 0.45, pz + math.cos(ang) * (r_s * 0.44)),
                        (0.32, cr_h, 0.32),
                        col,
                        yaw=ang,
                        em_str=0.90,
                    )

    def draw_creature_soul_marks_and_telegraphs(self, creatures: list, now: float) -> None:
        """Dibuja las Almas del Imperio activas sobre enemigos y destellos de impacto/curación."""
        marked = [c for c in creatures if getattr(c, "active_mark", None) in SOUL_MARK_COLORS and c.alive]
        if not marked:
            return
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(False)
        self.shader.set_float("unlit", 1.0)
        self.shader.set_float("opacity", 0.85)
        for c in marked:
            m_col = SOUL_MARK_COLORS[c.active_mark]
            cx, cy, cz = float(c.position[0]), float(c.position[1]), float(c.position[2])
            top_y = cy + float(c.scale[1]) + 0.42 + 0.08 * math.sin(now * 4.5 + id(c) % 7)
            self._draw(self.chakana, (cx, top_y, cz), (0.62, 0.62, 0.62), m_col, yaw=now * 2.8, em_str=1.05)
            self._draw(self.torus, (cx, cy + 0.08, cz), (c.radius * 2.1, 0.8, c.radius * 2.1), m_col, yaw=-now * 2.0, em_str=0.80)
        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("opacity", 1.0)
        glDepthMask(True)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_BLEND)

    def draw_projectiles(self, projectiles: list, spear_mesh: Mesh, now: float) -> None:
        """Dibuja cada proyectil con su propio modelo 3D (lanza, dardo, esfera de agua, pluma, fuego, hielo, etc.)."""
        if not projectiles:
            return
        for p in projectiles:
            px, py, pz = float(p.position[0]), float(p.position[1]), float(p.position[2])
            vx, vy, vz = float(p.velocity[0]), float(p.velocity[1]), float(p.velocity[2])
            horiz = math.hypot(vx, vz)
            yaw = math.atan2(vx, vz) if horiz > 1e-4 else 0.0
            pitch = (math.pi * 0.5) - math.atan2(vy, max(horiz, 1e-4))
            kind = getattr(p, "proj_kind", "normal")

            if p.is_roots_seed:
                # Semilla viva amazónica con hojas orbitando
                self._draw(self.sphere, (px, py, pz), (0.36, 0.44, 0.36), (0.26, 0.88, 0.42), yaw=now * 5.0, em_str=0.95)
                self._draw(self.torus, (px, py, pz), (0.62, 0.7, 0.62), (0.40, 1.0, 0.58), yaw=now * 7.0, roll=0.7, em_str=0.9)
            elif p.from_player and p.explodes_on_ttl and p.gravity >= 9.0:
                # Esfera de agua viva de Mar (translúcida con anillo acuático)
                glEnable(GL_BLEND)
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                self.shader.set_float("unlit", 1.0)
                self.shader.set_float("fresnel_rim", 0.85)
                self.shader.set_float("opacity", 0.78)
                puls = 0.52 + 0.07 * math.sin(now * 14.0)
                self._draw(self.sphere, (px, py, pz), (puls, puls, puls), (0.18, 0.78, 0.96), em_col=(0.45, 0.96, 1.0), em_str=0.9)
                self.shader.set_float("fresnel_rim", 0.0)
                self.shader.set_float("opacity", 1.0)
                self.shader.set_float("unlit", 0.0)
                glDisable(GL_BLEND)
            elif p.homing_target is not None:
                # Orbes perseguidores de maldición oceánica (Mar)
                self._draw(self.sphere, (px, py, pz), (0.34, 0.34, 0.34), (0.20, 0.94, 1.0), em_str=1.05)
                self._draw(self.torus, (px, py, pz), (0.58, 0.8, 0.58), (0.35, 0.98, 0.88), yaw=now * 9.0, pitch=0.8, em_str=0.95)
            elif p.from_player and p.gravity >= 9.5 and not p.explodes_on_ttl:
                # Lanza pesada arrojadiza real de Sierra
                self.textures.bind("weapon_atlas", unit=0)
                self.shader.set_int("use_texture", 1)
                self.shader.set_float("pbr_atlas_mode", 1.0)
                self._draw(spear_mesh, (px, py, pz), (1.05, 1.05, 1.05), (1.0, 1.0, 1.0), yaw=yaw, pitch=pitch, em_col=p.color, em_str=0.25)
                self.shader.set_float("pbr_atlas_mode", 0.0)
                self.shader.set_int("use_texture", 0)
            elif p.from_player and p.gravity < 2.5:
                # Dardo de cerbatana de Selva o pluma luminosa del Cóndor
                is_heavy_dart = p.damage >= 25.0
                sc_len = 1.65 if is_heavy_dart else 1.05
                self._draw(self.dart, (px, py, pz), (0.85, sc_len, 0.85), p.color, yaw=yaw, pitch=pitch, em_str=1.1 if is_heavy_dart else 0.8)
                if is_heavy_dart:
                    self._draw(self.torus, (px, py, pz), (0.48, 0.8, 0.48), (0.45, 1.0, 0.68), yaw=yaw, pitch=pitch, em_str=1.0)
            elif p.explodes_on_ttl:
                # Bola ígnea solar de la Llama aliada
                self._draw(self.sphere, (px, py, pz), (0.48, 0.48, 0.48), (1.0, 0.58, 0.18), em_col=(1.0, 0.78, 0.25), em_str=1.1)
                self._draw(self.torus, (px, py, pz), (0.72, 1.0, 0.72), (1.0, 0.40, 0.12), yaw=now * 8.0, roll=0.9, em_str=0.95)
            elif kind == "fire":
                self._draw(self.sphere, (px, py, pz), (0.48, 0.48, 0.65), (1.0, 0.45, 0.12), yaw=yaw, em_col=(1.0, 0.70, 0.20), em_str=1.15)
            elif kind == "ice":
                self._draw(self.pyramid, (px, py, pz), (0.38, 0.88, 0.38), (0.48, 0.92, 1.0), yaw=yaw, pitch=pitch, em_str=1.05)
            elif kind == "wind":
                self._draw(self.torus, (px, py, pz), (0.82, 1.4, 0.82), (0.78, 0.98, 0.88), yaw=now * 14.0, roll=0.35, em_str=1.0)
            elif kind == "heavy_curse":
                self._draw(self.sphere, (px, py, pz), (0.56, 0.56, 0.56), (0.62, 0.16, 0.88), em_col=(0.88, 0.28, 1.0), em_str=1.15)
                self._draw(self.torus, (px, py, pz), (0.86, 1.0, 0.86), (0.85, 0.24, 1.0), yaw=-now * 7.0, pitch=0.6, em_str=0.95)
            elif not p.from_player and p.gravity == 0.0:
                # Dardo sónico del Ch'iñi Corrupto o descarga oscura
                self._draw(self.torus, (px, py, pz), (0.52, 0.9, 0.52), p.color, yaw=yaw, pitch=pitch, em_str=0.95)
                self._draw(self.dart, (px, py, pz), (0.7, 0.9, 0.7), p.color, yaw=yaw, pitch=pitch, em_str=0.85)
            else:
                # Piedra de honda (Wayna/Costa) o roca parabólica enemiga
                self._draw(self.sphere, (px, py, pz), (p.radius * 1.45,) * 3, p.color, yaw=now * 8.0, em_str=0.65)

    def draw_ground_zones(self, ground_zones: list, now: float) -> None:
        """Dibuja Raíces Vivas 3D, nubes volumétricas de veneno y zonas de fuego solar."""
        if not ground_zones:
            return
        cull_was = glIsEnabled(GL_CULL_FACE)
        if cull_was:
            glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glDepthMask(False)

        for gz in ground_zones:
            cx, cy, cz = float(gz.center[0]), float(gz.center[1]), float(gz.center[2])
            kind = getattr(gz, "kind", "roots")
            r = float(gz.radius)
            fade = min(1.0, float(gz.ttl) / 0.45)

            if kind == "roots":
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                self.shader.set_float("unlit", 1.0)
                self.shader.set_float("opacity", 0.42 * fade)
                self._draw(self.cylinder, (cx, cy + 0.04, cz), (r * 2.0, 0.05, r * 2.0), (0.14, 0.58, 0.28), em_str=0.55)
                self.shader.set_float("opacity", 0.92 * fade)
                self.shader.set_float("unlit", 0.0)
                # 8 raíces orgánicas retorcidas brotando de la tierra
                for i in range(8):
                    ang = (2.0 * math.pi * i) / 8.0
                    dist_r = r * (0.45 if i % 2 == 0 else 0.78)
                    sway = 0.08 * math.sin(now * 3.5 + i)
                    rh = (0.95 + 0.35 * (i % 2)) * fade
                    self._draw(
                        self.root_tendril,
                        (cx + math.sin(ang) * dist_r, cy, cz + math.cos(ang) * dist_r),
                        (1.1, rh, 1.1),
                        (0.28, 0.52, 0.22),
                        yaw=ang + sway,
                        em_col=(0.24, 0.92, 0.46),
                        em_str=0.48,
                    )
            elif kind == "poison":
                # Nube volumétrica de veneno de Uku Pacha con anillos y volutas ascendentes
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                self.shader.set_float("unlit", 1.0)
                self.shader.set_float("opacity", 0.36 * fade)
                self._draw(self.cylinder, (cx, cy + 0.05, cz), (r * 2.0, 0.07, r * 2.0), (0.48, 0.12, 0.62), em_str=0.65)
                self.shader.set_float("fresnel_rim", 0.65)
                self.shader.set_float("opacity", 0.26 * fade)
                self._draw(self.sphere, (cx, cy + 0.6, cz), (r * 1.85, 2.8, r * 1.85), (0.52, 0.14, 0.68), em_str=0.75)
                self.shader.set_float("fresnel_rim", 0.0)
                self.shader.set_float("opacity", 0.28 * fade)
                for i in range(8):
                    ang = now * 0.95 + i * (math.pi * 0.25)
                    pr = r * (0.35 + 0.42 * ((i % 3) / 2.0))
                    ph = 0.35 + ((now * 1.3 + i * 0.42) % 1.8)
                    ps = 0.36 + 0.16 * math.sin(now * 3.0 + i)
                    p_col = (0.42, 0.82, 0.34) if i % 2 == 0 else (0.56, 0.22, 0.74)
                    self._draw(self.sphere, (cx + math.cos(ang) * pr, cy + ph, cz + math.sin(ang) * pr), (ps, ps * 0.72, ps), p_col, em_str=0.65)
            else:
                # Zona ígnea / tormenta de Hanan Pacha
                glBlendFunc(GL_SRC_ALPHA, GL_ONE)
                self.shader.set_float("unlit", 1.0)
                self.shader.set_float("opacity", 0.52 * fade)
                self._draw(self.torus, (cx, cy + 0.08, cz), (r * 2.0, 1.2, r * 2.0), gz.color, yaw=now * 3.0, em_str=1.0)
                for i in range(6):
                    ang = now * 2.2 + i * (math.pi / 3.0)
                    fh = (0.55 + 0.35 * math.sin(now * 11.0 + i * 1.7)) * fade
                    self._draw(
                        self.pyramid,
                        (cx + math.cos(ang) * (r * 0.55), cy + fh * 0.5, cz + math.sin(ang) * (r * 0.55)),
                        (0.42, fh, 0.42),
                        gz.color,
                        yaw=ang,
                        em_str=1.05,
                    )

        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("opacity", 1.0)
        self.shader.set_float("fresnel_rim", 0.0)
        glDepthMask(True)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_BLEND)
        if cull_was:
            glEnable(GL_CULL_FACE)

    def draw_shockwaves_and_lightning(self, shockwaves: list, active_boss, now: float) -> None:
        """Dibuja ondas sísmicas continuas a su altura real Y y columnas de rayos celestiales."""
        has_pending_bolts = active_boss is not None and active_boss.alive and bool(getattr(active_boss, "pending_lightning_positions", None))
        if not shockwaves and not has_pending_bolts:
            return

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(False)
        self.shader.set_float("unlit", 1.0)

        for sw in shockwaves:
            sx, sy, sz = float(sw.center[0]), float(sw.center[1]), float(sw.center[2])
            prog = min(1.0, float(sw.radius) / max(float(sw.max_radius), 0.1))
            fade = 1.0 - prog * 0.65
            self.shader.set_float("opacity", 0.86 * fade)
            diam = float(sw.radius) * 2.0
            self._draw(self.torus, (sx, sy + 0.12, sz), (diam, 1.6, diam), sw.color, yaw=now * 1.8, em_str=1.05)

            # Si es un impacto reciente de rayo celeste (Hanan Pacha), dibuja columna de relámpago cielo->tierra
            is_lightning_color = sw.color[0] > 0.85 and sw.color[1] > 0.70 and float(sw.max_radius) == 5.6
            if is_lightning_color and prog < 0.36:
                bolt_fade = 1.0 - (prog / 0.36)
                self.shader.set_float("opacity", 0.95 * bolt_fade)
                self._draw(
                    self.lightning_bolt,
                    (sx, sy, sz),
                    (1.2, 13.5, 1.2),
                    (1.0, 0.96, 0.65),
                    yaw=now * 19.0,
                    em_col=(0.65, 0.92, 1.0),
                    em_str=1.35,
                )

        # Telegrafía en el suelo de los rayos escalonados pendientes de Hanan Pacha
        if has_pending_bolts:
            for idx_b, lpos in enumerate(active_boss.pending_lightning_positions):
                lx, ly, lz = float(lpos[0]), float(lpos[1]), float(lpos[2])
                self.shader.set_float("opacity", 0.72)
                puls = 2.4 + 0.45 * math.sin(now * 16.0 + idx_b)
                self._draw(self.torus, (lx, ly + 0.08, lz), (puls, 1.0, puls), (1.0, 0.85, 0.30), yaw=now * 4.0, em_str=1.1)
                self._draw(self.chakana, (lx, ly + 0.10, lz), (1.4, 1.4, 1.4), (0.55, 0.92, 1.0), pitch=math.pi * 0.5, yaw=now * 3.0, em_str=1.0)

        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("opacity", 1.0)
        glDepthMask(True)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_BLEND)

    def dispose(self) -> None:
        for m in (
            self.arc_wide,
            self.arc_full,
            self.dart,
            self.sphere,
            self.torus,
            self.cylinder,
            self.pyramid,
            self.root_tendril,
            self.lightning_bolt,
            self.chakana,
        ):
            m.dispose()
