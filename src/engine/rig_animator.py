"""Motor de animación esquelética jerárquica orgánica y sincronizada para los 21 personajes."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .character_meshes import (
    BONE_ARM_L,
    BONE_ARM_R,
    BONE_EXTRA,
    BONE_FORE_L,
    BONE_FORE_R,
    BONE_HAND_L,
    BONE_HAND_R,
    BONE_HEAD,
    BONE_PELVIS,
    BONE_SHIN_L,
    BONE_SHIN_R,
    BONE_THIGH_L,
    BONE_THIGH_R,
    BONE_TORSO,
    BTL_ABDOMEN,
    BTL_BL1,
    BTL_BL2,
    BTL_BR1,
    BTL_BR2,
    BTL_FL1,
    BTL_FL2,
    BTL_FR1,
    BTL_FR2,
    BTL_HEAD_HORN,
    BTL_ML1,
    BTL_ML2,
    BTL_MR1,
    BTL_MR2,
    BTL_THORAX,
    FLY_BODY,
    FLY_CREST,
    FLY_HEAD,
    FLY_LEG_L,
    FLY_LEG_R,
    FLY_TAIL,
    FLY_WING_L1,
    FLY_WING_L2,
    FLY_WING_R1,
    FLY_WING_R2,
    FRD_BASE,
    FRD_CROWN,
    FRD_MANTLE,
    FRD_MID,
    HANAN_ARM_L,
    HANAN_ARM_R,
    HANAN_FORE_L,
    HANAN_FORE_R,
    HANAN_HEAD,
    HANAN_PELVIS,
    HANAN_TORSO,
    HANAN_WING_LL1,
    HANAN_WING_LL2,
    HANAN_WING_LR1,
    HANAN_WING_LR2,
    HANAN_WING_UL1,
    HANAN_WING_UL2,
    HANAN_WING_UR1,
    HANAN_WING_UR2,
    NUM_BEETLE_BONES,
    NUM_FARDO_BONES,
    NUM_FLYER_BONES,
    NUM_HANAN_BONES,
    NUM_HUMANOID_BONES,
    NUM_QUAD_BONES,
    QUAD_BL_LOWER,
    QUAD_BL_UPPER,
    QUAD_BR_LOWER,
    QUAD_BR_UPPER,
    QUAD_FL_LOWER,
    QUAD_FL_UPPER,
    QUAD_FR_LOWER,
    QUAD_FR_UPPER,
    QUAD_HEAD,
    QUAD_JAW,
    QUAD_NECK,
    QUAD_PELVIS,
    QUAD_SPINE,
    QUAD_TAIL_1,
    QUAD_TAIL_2,
    get_rigged_entity_model,
)
from .math3d import compose_model_mat4


@dataclass
class SkinnedRenderPose:
    """Resultado completo de pose esquelética para dibujado en GPU y acople de armas/efectos."""

    entity_key: str
    model_mat: np.ndarray
    skin_mats: np.ndarray
    weapon_mat: np.ndarray | None = None
    holster_mat: np.ndarray | None = None
    offhand_mat: np.ndarray | None = None


def _trs_mat4(
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
) -> np.ndarray:
    """Matriz local TRS (T * Ry * Rx * Rz)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    m = np.empty((4, 4), dtype=np.float32)
    m[0, 0] = cy * cr + sy * sp * sr
    m[0, 1] = -cy * sr + sy * sp * cr
    m[0, 2] = sy * cp
    m[1, 0] = cp * sr
    m[1, 1] = cp * cr
    m[1, 2] = -sp
    m[2, 0] = -sy * cr + cy * sp * sr
    m[2, 1] = sy * sr + cy * sp * cr
    m[2, 2] = cy * cp

    m[0, 3] = float(pos[0])
    m[1, 3] = float(pos[1])
    m[2, 3] = float(pos[2])
    m[3, 0] = 0.0
    m[3, 1] = 0.0
    m[3, 2] = 0.0
    m[3, 3] = 1.0
    return m


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _child_bone_mat(
    parent_mat: np.ndarray,
    pivots: tuple[tuple[float, float, float], ...],
    parent_idx: int,
    bone_idx: int,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    extra_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    pb = pivots[parent_idx]
    cb = pivots[bone_idx]
    rel = (cb[0] - pb[0] + extra_pos[0], cb[1] - pb[1] + extra_pos[1], cb[2] - pb[2] + extra_pos[2])
    return parent_mat @ _trs_mat4(rel, pitch=pitch, yaw=yaw, roll=roll)


def _finalize_skin_mats(
    local_mats: list[np.ndarray],
    pivots: tuple[tuple[float, float, float], ...],
) -> np.ndarray:
    n = len(local_mats)
    out = np.empty((n, 4, 4), dtype=np.float32)
    for i in range(n):
        bp = pivots[i]
        out[i] = local_mats[i] @ _trs_mat4((-bp[0], -bp[1], -bp[2]))
    return out


_PLAYER_POSE_CACHE: dict[int, dict[str, float]] = {}


def clear_pose_cache() -> None:
    """Limpia la caché de interpolación de poses entre sesiones o reinicios."""
    _PLAYER_POSE_CACHE.clear()


def _chaski_attack_keyframe(
    kind: str,
    prog: float,
    region: str,
    is_ranged_mode: bool,
    grounded: bool,
) -> dict[str, float]:
    """Curvas cinemáticas con anticipación, impacto sincronizado y follow-through."""
    # Curva ágil con anticipación breve (0..0.11), látigo de impacto (0.11..0.42) y recuperación (0.42..1.0)
    if prog < 0.11:
        coil_strike = -0.32 * _smoothstep(prog / 0.11)
    elif prog < 0.42:
        coil_strike = -0.32 + 1.32 * _smoothstep((prog - 0.11) / 0.31)
    else:
        coil_strike = 1.0 - 0.22 * _smoothstep((prog - 0.42) / 0.58)

    # Curva post-armado (para especiales que ya completaron sus 0.55 s de windup en special_charging):
    # arranca arriba en prog=0 y azota de inmediato en prog=0..0.22 sincronizado con la onda/semilla
    release_smash = _smoothstep(min(1.0, prog / 0.22))
    recov = _smoothstep(max(0.0, (prog - 0.55) / 0.45))

    out = {
        "pelvis_y": 0.0,
        "pelvis_pitch": 0.0,
        "torso_pitch": 0.0,
        "torso_yaw": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
        "arm_r_p": -0.30,
        "arm_r_y": 0.0,
        "arm_r_r": -0.10,
        "fore_r_p": -0.40,
        "hand_r_p": 0.0,
        "arm_l_p": -0.25,
        "arm_l_y": 0.0,
        "arm_l_r": 0.10,
        "fore_l_p": -0.45,
        "thigh_r_p": 0.10,
        "knee_r_p": 0.16,
        "thigh_l_p": -0.14,
        "knee_l_p": 0.22,
        "weapon_p": 1.48,
        "weapon_y": 0.0,
        "weapon_r": 0.0,
    }

    if kind == "slash_lr":
        # Golpe 1 de combo: tajo horizontal fluido de derecha (-X) hacia izquierda (+X)
        s = coil_strike
        out["pelvis_y"] = -0.06 * max(0.0, s)
        out["torso_yaw"] = -0.52 + 1.18 * s
        out["torso_pitch"] = 0.18 * max(0.0, s)
        out["head_yaw"] = -out["torso_yaw"] * 0.45
        out["arm_r_p"] = -1.28 - 0.12 * s
        out["arm_r_y"] = -0.78 + 1.72 * s
        out["arm_r_r"] = -0.35 + 0.65 * max(0.0, s)
        out["fore_r_p"] = -0.55 + 0.35 * max(0.0, s)
        out["arm_l_p"] = -0.45 + 0.35 * max(0.0, s)
        out["arm_l_r"] = 0.28
        out["thigh_l_p"] = -0.38 * max(0.0, s)
        out["knee_l_p"] = 0.48 * max(0.0, s)
        out["thigh_r_p"] = 0.28 * max(0.0, s)
        out["weapon_p"] = 1.55
        out["weapon_r"] = -1.25

    elif kind == "slash_rl":
        # Golpe 2 de combo: revés fluido invertido de izquierda (+X) hacia derecha (-X)
        s = coil_strike
        out["pelvis_y"] = -0.07 * max(0.0, s)
        out["torso_yaw"] = 0.56 - 1.22 * s
        out["torso_pitch"] = 0.16 * max(0.0, s)
        out["head_yaw"] = -out["torso_yaw"] * 0.45
        out["arm_r_p"] = -1.34
        out["arm_r_y"] = 0.88 - 1.82 * s
        out["arm_r_r"] = 0.42 - 0.78 * max(0.0, s)
        out["fore_r_p"] = -0.62 + 0.42 * max(0.0, s)
        out["arm_l_p"] = -0.60
        out["arm_l_r"] = 0.32
        out["thigh_r_p"] = -0.40 * max(0.0, s)
        out["knee_r_p"] = 0.50 * max(0.0, s)
        out["thigh_l_p"] = 0.28 * max(0.0, s)
        out["weapon_p"] = 1.55
        out["weapon_r"] = 1.25

    elif kind == "diagonal_dive":
        if grounded:
            # Golpe 3 de combo en tierra: remate circular de 360° con peso (coherente con full_circle=True)
            spin = _smoothstep(min(1.0, prog / 0.68))
            out["pelvis_y"] = -0.12 * math.sin(spin * math.pi)
            out["torso_yaw"] = -0.45 + (2.0 * math.pi + 0.35) * spin
            out["torso_pitch"] = 0.24 * math.sin(spin * math.pi)
            out["arm_r_p"] = -1.42
            out["arm_r_r"] = -0.55
            out["fore_r_p"] = -0.22
            out["arm_l_p"] = -1.15
            out["arm_l_r"] = 0.55
            out["thigh_l_p"] = -0.45 * math.sin(spin * math.pi)
            out["knee_l_p"] = 0.62 * math.sin(spin * math.pi)
            out["weapon_p"] = 1.58
            out["weapon_r"] = -1.10
        else:
            # Corte diagonal aéreo a 45° (Costa)
            s = coil_strike
            out["torso_yaw"] = -0.50 + 1.15 * s
            out["torso_pitch"] = 0.32 * max(0.0, s)
            out["arm_r_p"] = -2.25 + 1.65 * max(0.0, s)
            out["arm_r_y"] = -0.48 + 1.05 * s
            out["fore_r_p"] = -0.30
            out["weapon_p"] = 1.52
            out["weapon_r"] = -0.68

    elif kind == "granite_slam":
        # Sierra suelta el Escudo de Granito tras completar special_charging: baja el Tumi al suelo de inmediato
        s = release_smash
        out["pelvis_y"] = 0.05 * (1.0 - s) - 0.24 * s * (1.0 - 0.4 * recov)
        out["torso_pitch"] = -0.28 * (1.0 - s) + 0.52 * s * (1.0 - 0.35 * recov)
        out["arm_r_p"] = -2.65 + 2.15 * s - 0.35 * recov
        out["arm_r_r"] = 0.18
        out["fore_r_p"] = -0.45 + 0.20 * s
        out["arm_l_p"] = -2.55 + 2.05 * s - 0.35 * recov
        out["arm_l_r"] = -0.22
        out["fore_l_p"] = -0.45 + 0.20 * s
        out["thigh_l_p"] = -0.68 * s
        out["knee_l_p"] = 0.92 * s
        out["thigh_r_p"] = 0.38 * s
        out["knee_r_p"] = 0.48 * s
        out["weapon_p"] = 1.45

    elif kind in ("vertical_slam", "area_slam", "dash_heavy_slam"):
        # Salto con aplastamiento o Doble W + Clic der.: salto corto/elevación veloz -> golpe demoledor a dos manos
        if prog < 0.16:
            u = _smoothstep(prog / 0.16)
            hop = 0.16 * u if kind == "dash_heavy_slam" else 0.04 * u
            out["pelvis_y"] = hop
            out["torso_pitch"] = -0.24 * u
            out["arm_r_p"] = -1.20 - 1.40 * u
            out["arm_l_p"] = -1.10 - 1.35 * u
            out["arm_r_r"], out["arm_l_r"] = 0.16, -0.16
            out["fore_r_p"], out["fore_l_p"] = -0.55, -0.55
        else:
            d = _smoothstep(min(1.0, (prog - 0.16) / 0.24))
            r = _smoothstep(max(0.0, (prog - 0.55) / 0.45))
            out["pelvis_y"] = 0.16 * (1.0 - d) - 0.20 * d * (1.0 - 0.4 * r)
            out["torso_pitch"] = -0.24 + 0.72 * d - 0.20 * r
            out["arm_r_p"] = -2.60 + 2.05 * d - 0.25 * r
            out["arm_l_p"] = -2.45 + 1.95 * d - 0.25 * r
            out["arm_r_r"], out["arm_l_r"] = 0.16, -0.16
            out["fore_r_p"], out["fore_l_p"] = -0.30, -0.35
            out["thigh_l_p"] = -0.60 * d
            out["knee_l_p"] = 0.82 * d
            out["thigh_r_p"] = 0.36 * d
            out["knee_r_p"] = 0.42 * d
        out["weapon_p"] = 1.48

    elif kind == "linear_thrust":
        # Doble W + Clic izq. (Wayna/Sierra) o remate de Costa: estocada lineal profunda con hombro adelantado
        s = coil_strike
        out["pelvis_y"] = -0.14 * max(0.0, s)
        out["torso_pitch"] = 0.38 * max(0.0, s)
        out["torso_yaw"] = 0.48 * max(0.0, s) - 0.18
        out["head_yaw"] = -out["torso_yaw"] * 0.65
        out["arm_r_p"] = -0.65 - 0.92 * max(0.0, s)
        out["fore_r_p"] = -1.05 + 0.92 * max(0.0, s)
        out["arm_l_p"] = 0.42 * max(0.0, s)
        out["arm_l_r"] = 0.30
        out["thigh_r_p"] = -0.68 * max(0.0, s)
        out["knee_r_p"] = 0.82 * max(0.0, s)
        out["thigh_l_p"] = 0.52 * max(0.0, s)
        out["knee_l_p"] = 0.22
        out["weapon_p"] = 1.58

    elif kind in ("low_sweep", "tidal_sweep"):
        # Deslizamiento rasante (Costa) o pulso acuático a ras de piso (Mar) en Doble W + Clic izq.
        s = _smoothstep(min(1.0, prog / 0.38))
        sign = 1.0 if kind == "low_sweep" else -1.0
        out["pelvis_y"] = -0.32 * math.sin(min(1.0, prog * 1.15) * math.pi * 0.85)
        out["torso_pitch"] = 0.48 * s
        out["torso_yaw"] = sign * (-0.75 + 1.65 * s)
        out["head_yaw"] = -out["torso_yaw"] * 0.5
        out["arm_r_p"] = -0.95
        out["arm_r_y"] = sign * (-0.85 + 1.75 * s)
        out["arm_r_r"] = -0.45
        out["fore_r_p"] = -0.25
        out["thigh_l_p"] = -0.88 * s
        out["knee_l_p"] = 1.18 * s
        out["thigh_r_p"] = 0.58 * s
        out["knee_r_p"] = 0.25
        out["weapon_p"] = 1.55
        out["weapon_r"] = -1.20 * sign

    elif kind == "tidal_wave":
        # Mar suelta Oleaje Purificador tras completar armado: barre el báculo convocando la ola frontal
        s = release_smash
        out["pelvis_y"] = -0.10 * s
        out["torso_yaw"] = -0.68 + 1.38 * s
        out["torso_pitch"] = 0.26 * s
        out["arm_r_p"] = -1.42
        out["arm_r_y"] = -0.82 + 1.68 * s
        out["arm_l_p"] = -1.35 + 0.25 * recov
        out["arm_l_y"] = -0.45 + 0.95 * s
        out["thigh_l_p"] = -0.45 * s
        out["knee_l_p"] = 0.58 * s
        out["weapon_p"] = 1.38
        out["weapon_r"] = -0.95

    elif kind == "cone_wave":
        # Especial instantáneo de Wayna: golpe expansivo de viento/tierra
        s = coil_strike
        out["pelvis_y"] = -0.12 * max(0.0, s)
        out["torso_yaw"] = -0.65 + 1.35 * s
        out["torso_pitch"] = 0.28 * max(0.0, s)
        out["arm_r_p"] = -1.38
        out["arm_r_y"] = -0.85 + 1.75 * s
        out["arm_l_p"] = -1.15
        out["arm_l_r"] = 0.35
        out["thigh_l_p"] = -0.46 * max(0.0, s)
        out["knee_l_p"] = 0.58 * max(0.0, s)
        out["weapon_p"] = 1.42
        out["weapon_r"] = -1.05

    elif kind == "spin_whirlwind":
        # Torbellino de Arena de Costa: giro completo de todo el cuerpo en postura acrobática
        arc = math.sin(prog * math.pi)
        out["pelvis_y"] = 0.14 * arc
        out["torso_yaw"] = 0.22
        out["torso_pitch"] = 0.24
        out["arm_r_p"] = -1.22
        out["arm_r_r"] = -0.85
        out["fore_r_p"] = -0.18
        out["arm_l_p"] = -1.22
        out["arm_l_r"] = 0.85
        out["fore_l_p"] = -0.18
        out["thigh_r_p"] = -0.48
        out["knee_r_p"] = 0.82
        out["thigh_l_p"] = 0.32
        out["knee_l_p"] = 0.44
        out["weapon_p"] = 1.48
        out["weapon_r"] = -1.30

    elif kind == "ranged_cast":
        s = release_smash
        if region == "Selva" and is_ranged_mode:
            # Soplido firme con la cerbatana en los labios sostenida a dos manos
            Recoil = math.sin(min(1.0, prog * 2.2) * math.pi) * 0.08
            out["torso_pitch"] = 0.06 - Recoil
            out["arm_r_p"] = -1.52 + Recoil
            out["arm_r_r"] = 0.46
            out["fore_r_p"] = -1.22
            out["arm_l_p"] = -1.42 + Recoil
            out["arm_l_r"] = -0.36
            out["fore_l_p"] = -0.88
            out["weapon_p"] = 1.57
        elif region == "Sierra" and is_ranged_mode:
            # Lanzamiento atlético de jabalina/lanza pesada por encima del hombro
            out["torso_yaw"] = -0.58 + 1.18 * s
            out["torso_pitch"] = -0.18 + 0.52 * s
            out["arm_r_p"] = -2.35 + 1.35 * s
            out["fore_r_p"] = -0.65 + 0.55 * s
            out["arm_l_p"] = -0.85 + 1.15 * s
            out["thigh_l_p"] = -0.48 * s
            out["knee_l_p"] = 0.58 * s
            out["weapon_p"] = 1.55
        elif region == "Mar" and is_ranged_mode:
            # Impulso fluido de palmas/caracola lanzando esfera u orbes de agua
            out["torso_pitch"] = 0.18 * s
            out["torso_yaw"] = -0.25 + 0.55 * s
            out["arm_r_p"] = -1.15 - 0.42 * s
            out["fore_r_p"] = -0.85 + 0.68 * s
            out["arm_l_p"] = -1.10 - 0.35 * s
            out["fore_l_p"] = -0.75 + 0.55 * s
            out["weapon_p"] = 1.25
        else:
            # Giro centrífugo de Warak'a (Wayna/Costa) o lanzamiento de semilla (Selva primaria)
            out["torso_yaw"] = -0.55 + 1.15 * s
            out["torso_pitch"] = 0.24 * s
            out["arm_r_p"] = -2.25 + 1.35 * s
            out["arm_r_r"] = -0.28
            out["fore_r_p"] = -0.35
            out["arm_l_p"] = -0.55 + 0.65 * s
            out["weapon_p"] = 1.45

    elif kind == "roots_bloom":
        p_wave = math.sin(prog * math.pi)
        out["pelvis_y"] = -0.20 * p_wave
        out["torso_pitch"] = 0.38 * p_wave
        out["arm_r_p"] = -1.75 + 1.15 * release_smash
        out["arm_l_p"] = -1.75 + 1.15 * release_smash
        out["thigh_l_p"] = -0.42 * p_wave
        out["knee_l_p"] = 0.62 * p_wave
        out["weapon_p"] = 1.35

    return out


def compute_chaski_pose(player, now: float) -> SkinnedRenderPose:
    """Calcula la pose completa de 14 huesos en GPU + matrices exactas de arma en mano, funda y mano secundaria."""
    px, py, pz = float(player.position[0]), float(player.position[1]), float(player.position[2])
    yaw = float(player.yaw_rad)
    name = player.profile.name
    rig = get_rigged_entity_model(name)
    pivs = rig.bind_pivots
    dt = float(getattr(player, "last_dt", 0.016))
    ranged = bool(player.use_ranged_weapon)

    kv_speed = math.hypot(float(player.knockback_vel_xz[0]), float(player.knockback_vel_xz[1]))

    # 1. Postura base (stance) diferenciada según Chaski y según arma activa ([Q])
    target: dict[str, float] = {
        "pelvis_y": 0.0,
        "pelvis_pitch": 0.0,
        "pelvis_roll": 0.0,
        "torso_pitch": 0.03,
        "torso_yaw": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
        "arm_r_p": -0.18,
        "arm_r_y": 0.0,
        "arm_r_r": -0.08,
        "fore_r_p": -0.36,
        "hand_r_p": 0.0,
        "arm_l_p": -0.14,
        "arm_l_y": 0.0,
        "arm_l_r": 0.08,
        "fore_l_p": -0.32,
        "thigh_r_p": 0.04,
        "thigh_r_r": 0.0,
        "knee_r_p": 0.08,
        "thigh_l_p": -0.04,
        "thigh_l_r": 0.0,
        "knee_l_p": 0.08,
        "extra_p": 0.0,
        "extra_y": 0.0,
        "weapon_p": 1.35,
        "weapon_y": 0.0,
        "weapon_r": 0.0,
    }

    breath = math.sin(now * 2.5)
    if ranged:
        if name == "Selva":
            # Sacha sostiene la cerbatana lista frente al pecho
            target["torso_yaw"] = -0.22
            target["head_yaw"] = 0.22
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -0.95, 0.28, -0.95
            target["arm_l_p"], target["arm_l_r"], target["fore_l_p"] = -1.05, -0.28, -0.78
            target["weapon_p"], target["weapon_y"] = 1.38, 0.18
        elif name == "Sierra":
            # Amaru-Rumi porta la lanza pesada alzada sobre el hombro derecho lista para arrojar
            target["torso_yaw"] = -0.24
            target["head_yaw"] = 0.24
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -1.65, -0.14, -0.85
            target["arm_l_p"], target["fore_l_p"] = -0.55, -0.55
            target["weapon_p"] = 1.62
        elif name == "Mar":
            # Yaku canaliza la caracola Pututu frente al plexo con mano izquierda abierta al agua
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -0.78, 0.18, -0.78
            target["arm_l_p"], target["arm_l_r"], target["fore_l_p"] = -0.72 + 0.06 * breath, -0.16, -0.68
            target["weapon_p"] = 1.15
        else:
            # Wayna y Costa sostienen la honda warak'a con balanceo pendular ligero
            swing_idle = 0.14 * math.sin(now * 4.2)
            target["arm_r_p"] = -0.35 + swing_idle
            target["arm_r_r"] = -0.16
            target["fore_r_p"] = -0.42
            target["arm_l_p"], target["fore_l_p"] = -0.48, -0.52
            target["weapon_p"] = 0.85
    else:
        if name == "Sierra":
            target["pelvis_y"] = -0.03 + 0.012 * breath
            target["torso_yaw"] = -0.18
            target["head_yaw"] = 0.18
            target["arm_r_p"], target["fore_r_p"] = -0.45, -0.58
            target["arm_l_p"], target["fore_l_p"] = -0.38, -0.52
            target["weapon_p"] = 1.22
        elif name == "Costa":
            target["pelvis_y"] = -0.05 + 0.015 * breath
            target["torso_pitch"] = 0.10
            target["torso_yaw"] = -0.22
            target["head_yaw"] = 0.22
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -0.32, -0.18, -0.55
            target["arm_l_p"], target["arm_l_r"], target["fore_l_p"] = -0.42, 0.18, -0.62
            target["thigh_l_p"], target["knee_l_p"] = -0.14, 0.24
            target["thigh_r_p"], target["knee_r_p"] = 0.10, 0.18
            target["weapon_p"] = 1.42
        elif name == "Mar":
            target["pelvis_y"] = 0.014 * breath
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -0.58, -0.10, -0.65
            target["arm_l_p"], target["fore_l_p"] = -0.32, -0.48
            target["weapon_p"] = 0.45  # Báculo ceremonial erguido en reposo
        else:
            target["pelvis_y"] = 0.014 * breath
            target["arm_r_p"], target["fore_r_p"] = -0.28 - 0.04 * breath, -0.46
            target["arm_l_p"], target["fore_l_p"] = -0.22 + 0.04 * breath, -0.38
            target["weapon_p"] = 1.28

    lock_special_pose = (not player.alive) or bool(getattr(player, "victory_pose", False))

    # 2. Locomoción direccional (avance, sprint doble W, strafe lateral, retroceso), salto/caída y estados
    if not player.alive:
        # Caída de rodillas sin giros ni rotaciones bruscas al morir
        target["pelvis_y"] = -0.44
        target["pelvis_pitch"] = 0.28
        target["pelvis_roll"] = 0.04
        target["torso_pitch"] = 0.48
        target["torso_yaw"] = 0.0
        target["head_pitch"] = 0.56
        target["thigh_r_p"], target["knee_r_p"] = -1.22, 2.15
        target["thigh_l_p"], target["knee_l_p"] = -0.92, 1.85
        target["arm_r_p"], target["fore_r_p"] = 0.25, -0.35
        target["arm_l_p"], target["fore_l_p"] = 0.32, -0.40
        target["weapon_p"] = 1.65
    elif getattr(player, "victory_pose", False):
        # Señal de victoria: brazo y arma alzados en vertical con leve inclinación lateral hacia la cabeza/izquierda
        target["pelvis_y"] = 0.015 * breath
        target["torso_pitch"] = -0.02
        target["head_pitch"] = -0.08
        if name == "Sierra":
            target["arm_r_p"], target["fore_r_p"], target["arm_r_r"] = -2.74 - 0.03 * breath, -0.30, 0.22
            target["arm_l_p"], target["fore_l_p"], target["arm_l_r"] = -0.26, -0.58, 0.24
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 3.04, 0.40, 0.0
        elif name == "Costa":
            target["arm_r_p"], target["fore_r_p"], target["arm_r_r"] = -2.72 - 0.03 * breath, -0.30, 0.22
            target["arm_l_p"], target["fore_l_p"], target["arm_l_r"] = -2.62 - 0.03 * breath, -0.32, -0.22
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 3.04, 0.40, 0.0
        elif name == "Selva":
            target["arm_r_p"], target["fore_r_p"], target["arm_r_r"] = -2.74 - 0.03 * breath, -0.28, 0.20
            target["arm_l_p"], target["fore_l_p"], target["arm_l_r"] = -0.30, -0.55, 0.20
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 3.04, 0.38, 0.0
        elif name == "Mar":
            target["arm_r_p"], target["fore_r_p"], target["arm_r_r"] = -2.74 - 0.03 * breath, -0.28, 0.22
            target["arm_l_p"], target["fore_l_p"], target["arm_l_r"] = -2.54 - 0.03 * breath, -0.34, -0.22
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 3.04, 0.40, 0.0
        else:  # Wayna
            target["arm_r_p"], target["fore_r_p"], target["arm_r_r"] = -2.74 - 0.03 * breath, -0.28, 0.22
            target["arm_l_p"], target["fore_l_p"], target["arm_l_r"] = -0.24, -0.52, 0.20
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 3.04, 0.40, 0.0
    elif player.is_knocked_down:
        target["pelvis_y"] = -0.62
        target["pelvis_pitch"] = 1.46
        target["thigh_l_p"], target["knee_l_p"] = -0.18, 0.30
        target["thigh_r_p"], target["knee_r_p"] = 0.10, 0.22
        target["arm_r_p"], target["arm_l_p"] = -0.45, -0.35
    elif kv_speed > 1.5 and not player.guarding:
        target["pelvis_pitch"] = -0.28
        target["torso_pitch"] = -0.18
        target["arm_r_p"], target["arm_l_p"] = -0.75, -0.75
    elif not player.grounded:
        vy = float(player.velocity_y)
        # Diferenciar impulso de salto (vy > 2), ápice y caída libre (vy < -2)
        air_t = max(-1.0, min(1.0, vy / 8.5))
        target["pelvis_y"] = 0.05
        target["torso_pitch"] = 0.12 - 0.18 * air_t
        target["thigh_l_p"] = -0.68 if air_t > 0.0 else -0.42
        target["knee_l_p"] = 0.98 if air_t > 0.0 else 0.72
        target["thigh_r_p"] = 0.32 if air_t > 0.0 else -0.22
        target["knee_r_p"] = 0.42 if air_t > 0.0 else 0.58
        if not ranged:
            target["arm_l_p"], target["arm_l_r"] = -0.75 + 0.25 * air_t, 0.38
            target["arm_r_p"], target["arm_r_r"] = -0.65 + 0.25 * air_t, -0.32
        target["extra_p"] = 0.48 - 0.35 * air_t
    elif player.is_moving:
        mz = float(getattr(player, "move_local_z", 1.0))
        mx = float(getattr(player, "move_local_x", 0.0))
        sprint = bool(getattr(player, "is_sprinting", False)) or player.in_double_advance
        # Ciclo invertido al retroceder para que los pies den pasos reales hacia atrás
        dir_sign = -1.0 if mz < -0.18 else 1.0
        w = player.walk_cycle * dir_sign
        s_l = math.sin(w)
        s_r = -s_l
        amp = 0.86 if sprint else (0.48 if mz < -0.18 else 0.66)

        target["pelvis_y"] = (-0.05 if sprint else -0.02) + abs(s_l) * (0.068 if sprint else 0.045)
        target["pelvis_pitch"] = 0.24 if sprint else (-0.06 if mz < -0.18 else 0.08)
        target["pelvis_roll"] = -mx * 0.12
        target["torso_pitch"] = 0.18 if sprint else 0.04
        target["torso_yaw"] = s_l * (0.20 if sprint else 0.12) - mx * 0.22
        target["head_yaw"] = -target["torso_yaw"] * 0.65
        target["head_pitch"] = -(target["pelvis_pitch"] + target["torso_pitch"]) * 0.55

        # Piernas con flexión real de rodilla en fase de recobro y abducción lateral en strafe
        target["thigh_l_p"] = -s_l * amp
        target["thigh_r_p"] = -s_r * amp
        target["thigh_l_r"] = mx * 0.26 * max(0.0, s_l)
        target["thigh_r_r"] = mx * 0.26 * max(0.0, s_r)
        target["knee_l_p"] = max(0.08, (-s_l * dir_sign) * 0.82 + 0.28)
        target["knee_r_p"] = max(0.08, (-s_r * dir_sign) * 0.82 + 0.28)

        # Balanceo de brazos (salvo si lleva cerbatana o lanza apuntada en modo Q)
        if not ranged:
            arm_amp = 0.78 if sprint else 0.52
            target["arm_l_p"] = -0.15 + s_l * arm_amp
            target["arm_r_p"] = -0.22 - s_l * arm_amp * (0.55 if name == "Mar" else 0.90)
            target["fore_l_p"] = -0.55 - max(0.0, -s_l) * 0.45
            target["fore_r_p"] = -0.55 - max(0.0, s_l) * 0.40
            if sprint:
                target["weapon_p"] = 1.68
        target["extra_p"] = (0.52 if sprint else 0.24) + 0.14 * abs(s_l)

    # Amortiguación elástica de aterrizaje
    land_t = float(getattr(player, "landing_timer", 0.0))
    if land_t > 0.0 and player.grounded and not player.is_knocked_down:
        k_land = math.sin((land_t / 0.16) * math.pi)
        target["pelvis_y"] -= 0.14 * k_land
        target["torso_pitch"] += 0.16 * k_land
        target["thigh_l_p"] -= 0.28 * k_land
        target["knee_l_p"] += 0.48 * k_land
        target["thigh_r_p"] -= 0.28 * k_land
        target["knee_r_p"] += 0.48 * k_land

    # Reacción de impacto o exposición post-ataque
    if not lock_special_pose and player.hit_flash_timer > 0.0 and not player.is_knocked_down:
        target["torso_pitch"] -= 0.26
        target["pelvis_roll"] += 0.16 * math.sin(now * 38.0)
    elif not lock_special_pose and player.is_exposed and player.attack_flash_timer <= 0.0 and not player.is_knocked_down:
        target["pelvis_y"] -= 0.08
        target["torso_pitch"] += 0.24

    # 3. Cambio visual de arma [Q]: mano va a la espalda/cintura y desenvaina la nueva arma
    swap_t = float(getattr(player, "weapon_swap_timer", 0.0))
    if not lock_special_pose and swap_t > 0.0 and not player.is_knocked_down:
        sp = 1.0 - (swap_t / 0.22)
        reach_back = math.sin(sp * math.pi)
        target["torso_yaw"] = -0.35 * reach_back
        target["arm_r_p"] = -2.05 * reach_back + target["arm_r_p"] * (1.0 - reach_back)
        target["arm_r_r"] = 0.25 * reach_back
        target["fore_r_p"] = -1.25 * reach_back - 0.35 * (1.0 - reach_back)

    # 4. Guardia / cobertura natural con [Shift]: arma paralela y al frente del torso + vibración al retener golpe
    if not lock_special_pose and player.guarding and not player.is_knocked_down:
        target["pelvis_y"] = -0.08
        target["torso_pitch"] = 0.10
        target["torso_yaw"] = 0.0
        target["head_yaw"] = 0.0
        target["thigh_l_p"], target["knee_l_p"] = -0.26, 0.44
        target["thigh_r_p"], target["knee_r_p"] = 0.20, 0.34
        target["arm_r_p"] = -0.82
        target["arm_r_y"] = 0.55
        target["arm_r_r"] = -0.12
        target["fore_r_p"] = -1.12
        target["arm_l_p"] = -0.82
        target["arm_l_y"] = -0.55
        target["arm_l_r"] = 0.12
        target["fore_l_p"] = -1.05
        target["weapon_p"] = 2.12
        target["weapon_y"] = 1.07
        target["weapon_r"] = 0.0  # Arma paralela al pecho (plano X-Y) justo frente al torso
        blk_t = float(getattr(player, "guard_block_timer", 0.0))
        if blk_t > 0.0:
            k_blk = blk_t / 0.22
            vib = math.sin(now * 68.0) * k_blk
            target["torso_pitch"] += 0.14 * k_blk
            target["pelvis_roll"] += 0.06 * vib
            target["arm_r_p"] += 0.12 * vib
            target["weapon_r"] += 0.10 * vib

    # 5. Estados de armado/carga diferenciados por región (¡cero poses de arquero genéricas!)
    if not lock_special_pose and not player.is_knocked_down:
        if player.bow_charging:
            # Selva (Q): lleva la cerbatana directamente a sus labios con ambas manos e inspira Qallpa
            c_r = _smoothstep(min(1.0, player.bow_charge_time / 0.62))
            target["torso_yaw"] = 0.0
            target["torso_pitch"] = -0.04 * c_r
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -1.52, 0.46, -1.24
            target["arm_l_p"], target["arm_l_r"], target["fore_l_p"] = -1.42, -0.36, -0.88
            target["weapon_p"], target["weapon_y"], target["weapon_r"] = 1.57, 0.0, 0.0
        elif player.mar_charging:
            # Mar (Q): canalización mística con ambas palmas alzadas concentrando los dos orbes
            c_r = _smoothstep(min(1.0, player.mar_charge_time / 0.68))
            target["torso_pitch"] = -0.08 * c_r
            target["arm_r_p"], target["arm_r_r"], target["fore_r_p"] = -1.35 - 0.25 * c_r, -0.18, -0.65
            target["arm_l_p"], target["arm_l_r"], target["fore_l_p"] = -1.35 - 0.25 * c_r, 0.18, -0.65
            target["weapon_p"] = 1.10
        elif player.special_charging:
            c_r = _smoothstep(min(1.0, player.special_charge_time / max(player.special_charge_duration, 0.1)))
            tremor = 0.03 * math.sin(now * 34.0) * c_r
            if name == "Sierra":
                # Amaru-Rumi ancla pies en tierra y alza el gran Tumi a dos manos sobre su cabeza
                target["pelvis_y"] = -0.12 * c_r
                target["torso_pitch"] = -0.28 * c_r
                target["arm_r_p"] = -0.65 - 2.00 * c_r + tremor
                target["arm_r_r"] = 0.18
                target["fore_r_p"] = -0.45
                target["arm_l_p"] = -0.60 - 1.95 * c_r - tremor
                target["arm_l_r"] = -0.20
                target["fore_l_p"] = -0.45
                target["thigh_l_p"], target["knee_l_p"] = -0.35 * c_r, 0.52 * c_r
                target["thigh_r_p"], target["knee_r_p"] = 0.25 * c_r, 0.38 * c_r
                target["weapon_p"] = 1.45
            elif name == "Mar":
                # Yaku gira el torso y eleva el báculo de Mama Cocha convocando la marea detrás suyo
                target["pelvis_y"] = -0.08 * c_r
                target["torso_yaw"] = -0.68 * c_r
                target["torso_pitch"] = -0.14 * c_r
                target["arm_r_p"], target["arm_r_y"] = -1.45 * c_r - 0.35, -0.82 * c_r
                target["arm_l_p"] = -1.25 * c_r - 0.25
                target["weapon_p"], target["weapon_r"] = 1.38, -0.95 * c_r
            else:
                # Selva arma la Semilla de Raíces Vivas echando el brazo derecho atrás
                target["pelvis_y"] = -0.14 * c_r
                target["torso_yaw"] = -0.58 * c_r
                target["arm_r_p"] = -2.15 * c_r - 0.25
                target["fore_r_p"] = -0.45
                target["arm_l_p"] = -0.95 * c_r
                target["thigh_l_p"], target["knee_l_p"] = -0.38 * c_r, 0.55 * c_r

    # 6. Fase activa de ataque sincronizada con el arma y la ventana de impacto
    if not lock_special_pose and player.attack_flash_timer > 0.0 and not player.is_knocked_down:
        dur = max(float(getattr(player, "attack_anim_duration", 0.28)), 0.05)
        prog = 1.0 - max(0.0, min(1.0, player.attack_flash_timer / dur))
        kf = _chaski_attack_keyframe(player.attack_anim_kind, prog, name, ranged, bool(player.grounded))
        target["pelvis_y"] += kf["pelvis_y"]
        target["torso_pitch"] = kf["torso_pitch"]
        target["torso_yaw"] = kf["torso_yaw"]
        target["head_yaw"] = kf["head_yaw"]
        target["arm_r_p"] = kf["arm_r_p"]
        target["arm_r_y"] = kf["arm_r_y"]
        target["arm_r_r"] = kf["arm_r_r"]
        target["fore_r_p"] = kf["fore_r_p"]
        target["arm_l_p"] = kf["arm_l_p"]
        target["arm_l_y"] = kf["arm_l_y"]
        target["arm_l_r"] = kf["arm_l_r"]
        target["fore_l_p"] = kf["fore_l_p"]
        target["weapon_p"] = kf["weapon_p"]
        target["weapon_y"] = kf["weapon_y"]
        target["weapon_r"] = kf["weapon_r"]
        if not player.is_moving or player.lunge_timer > 0.0:
            target["thigh_r_p"] = kf["thigh_r_p"]
            target["knee_r_p"] = kf["knee_r_p"]
            target["thigh_l_p"] = kf["thigh_l_p"]
            target["knee_l_p"] = kf["knee_l_p"]
        target["extra_p"] = max(target["extra_p"], 0.42)

    # 7. Interpolación exponencial independiente de FPS
    pid = id(player)
    prev = _PLAYER_POSE_CACHE.get(pid)
    if prev is None or abs(target["torso_yaw"] - prev.get("torso_yaw", 0.0)) > 2.8:
        pose = dict(target)
    else:
        rate = 34.0 if player.attack_flash_timer > 0.0 else 18.0
        alpha = 1.0 - math.exp(-rate * dt)
        pose = {k: prev[k] + (target[k] - prev[k]) * alpha for k in target}
    _PLAYER_POSE_CACHE[pid] = pose

    # 8. Ensamblar cadena cinemática local exacta sobre los pivotes de bind pose
    spin_yaw = 0.0
    if not lock_special_pose and player.attack_flash_timer > 0.0 and getattr(player, "attack_anim_kind", "") == "spin_whirlwind":
        spin_dur = max(float(getattr(player, "attack_anim_duration", 0.42)), 0.05)
        spin_prog = 1.0 - max(0.0, min(1.0, player.attack_flash_timer / spin_dur))
        spin_yaw = spin_prog * 4.0 * math.pi
    yaw_eff = yaw + spin_yaw + (now * 12.0 if not lock_special_pose and kv_speed > 1.5 and not player.is_knocked_down and not player.guarding else 0.0)
    model_mat = compose_model_mat4((px, py, pz), yaw_rad=yaw_eff, scale=(1.0, 1.0, 1.0))

    p0 = pivs[BONE_PELVIS]
    l_pelvis = _trs_mat4(
        (p0[0], p0[1] + pose["pelvis_y"], p0[2]),
        pitch=pose["pelvis_pitch"],
        roll=pose["pelvis_roll"],
    )
    l_torso = _child_bone_mat(l_pelvis, pivs, BONE_PELVIS, BONE_TORSO, pitch=pose["torso_pitch"], yaw=pose["torso_yaw"])
    l_head = _child_bone_mat(l_torso, pivs, BONE_TORSO, BONE_HEAD, pitch=pose["head_pitch"], yaw=pose["head_yaw"])

    l_arm_l = _child_bone_mat(l_torso, pivs, BONE_TORSO, BONE_ARM_L, pitch=pose["arm_l_p"], yaw=pose["arm_l_y"], roll=pose["arm_l_r"])
    l_fore_l = _child_bone_mat(l_arm_l, pivs, BONE_ARM_L, BONE_FORE_L, pitch=pose["fore_l_p"])
    l_hand_l = _child_bone_mat(l_fore_l, pivs, BONE_FORE_L, BONE_HAND_L)

    l_arm_r = _child_bone_mat(l_torso, pivs, BONE_TORSO, BONE_ARM_R, pitch=pose["arm_r_p"], yaw=pose["arm_r_y"], roll=pose["arm_r_r"])
    l_fore_r = _child_bone_mat(l_arm_r, pivs, BONE_ARM_R, BONE_FORE_R, pitch=pose["fore_r_p"])
    l_hand_r = _child_bone_mat(l_fore_r, pivs, BONE_FORE_R, BONE_HAND_R, pitch=pose["hand_r_p"])

    l_thigh_l = _child_bone_mat(l_pelvis, pivs, BONE_PELVIS, BONE_THIGH_L, pitch=pose["thigh_l_p"], roll=pose["thigh_l_r"])
    l_shin_l = _child_bone_mat(l_thigh_l, pivs, BONE_THIGH_L, BONE_SHIN_L, pitch=pose["knee_l_p"])

    l_thigh_r = _child_bone_mat(l_pelvis, pivs, BONE_PELVIS, BONE_THIGH_R, pitch=pose["thigh_r_p"], roll=pose["thigh_r_r"])
    l_shin_r = _child_bone_mat(l_thigh_r, pivs, BONE_THIGH_R, BONE_SHIN_R, pitch=pose["knee_r_p"])

    extra_parent = l_head if name == "Costa" else (l_pelvis if name == "Mar" else l_torso)
    extra_p_id = BONE_HEAD if name == "Costa" else (BONE_PELVIS if name == "Mar" else BONE_TORSO)
    l_extra = _child_bone_mat(extra_parent, pivs, extra_p_id, BONE_EXTRA, pitch=pose["extra_p"], yaw=pose["extra_y"])

    local_mats = [
        l_pelvis, l_torso, l_head, l_arm_l, l_fore_l, l_arm_r, l_fore_r,
        l_thigh_l, l_shin_l, l_thigh_r, l_shin_r, l_hand_l, l_hand_r, l_extra,
    ]
    skin_mats = _finalize_skin_mats(local_mats, pivs)

    # Socket del arma activa (en Selva modo Q al cargar/disparar se alinea con la boca)
    if name == "Selva" and ranged and (player.bow_charging or (player.attack_flash_timer > 0.0 and player.attack_anim_kind == "ranged_cast")):
        _, mouth_off = rig.sockets["mouth"]
        w_local = l_head @ _trs_mat4(mouth_off, pitch=1.57)
    else:
        _, hr_off = rig.sockets["hand_r"]
        w_local = l_hand_r @ _trs_mat4(hr_off, pitch=pose["weapon_p"], yaw=pose["weapon_y"], roll=pose["weapon_r"])
    weapon_mat = model_mat @ w_local

    # Arma inactiva enfundada visible en la espalda o cadera para continuidad visual al pulsar [Q]
    if name in ("Costa", "Selva") and ranged:
        _, hip_off = rig.sockets["hip_holster"]
        holster_mat = model_mat @ (l_pelvis @ _trs_mat4(hip_off, pitch=2.35, roll=0.25))
    else:
        _, back_off = rig.sockets["back_holster"]
        holster_mat = model_mat @ (l_torso @ _trs_mat4(back_off, pitch=0.18, roll=0.68))

    # Daga secundaria en mano izquierda para Costa en combate cuerpo a cuerpo
    offhand_mat = None
    if name == "Costa" and not ranged:
        _, hl_off = rig.sockets["hand_l"]
        offhand_mat = model_mat @ (l_hand_l @ _trs_mat4(hl_off, pitch=-1.45, roll=0.25))

    return SkinnedRenderPose(name, model_mat, skin_mats, weapon_mat=weapon_mat, holster_mat=holster_mat, offhand_mat=offhand_mat)


def compute_chaski_skin_bones(player, now: float) -> tuple[np.ndarray, np.ndarray]:
    """Compatibilidad directa devolviendo matrices esqueléticas en espacio mundo y arma."""
    pose = compute_chaski_pose(player, now)
    world_skin = np.einsum("ij,njk->nik", pose.model_mat, pose.skin_mats).astype(np.float32)
    return world_skin, pose.weapon_mat


def compute_chaski_transforms(player, now: float) -> dict[str, np.ndarray]:
    """Devuelve diccionario de 12 matrices 4x4 del esqueleto para pruebas unitarias."""
    world_skin, w_weapon = compute_chaski_skin_bones(player, now)
    names = (
        "pelvis", "torso", "head", "upper_arm_l", "forearm_l",
        "upper_arm_r", "forearm_r", "thigh_l", "shin_l", "thigh_r", "shin_r",
    )
    out = {k: world_skin[i] for i, k in enumerate(names)}
    out["weapon"] = w_weapon
    return out


# ==============================================================================
# Animador esquelético de las 12 criaturas (5 aliadas + 7 enemigas + bots)
# ==============================================================================
_CREATURE_VIS_SCALE: dict[str, float] = {
    "guardian": 1.18,
    "condor": 1.06,
    "colibri": 0.83,
    "zorro": 1.30,
    "llama": 1.35,
    "murmullo": 0.73,
    "warrior": 1.00,
    "priest": 1.03,
    "chini": 0.93,
    "hawk": 1.10,
    "beetle": 1.44,
    "fardo": 1.25,
    "dummy": 1.06,
}


def compute_creature_pose(
    c,
    now: float,
    sp_y: float = 0.0,
    sp_yaw: float = 0.0,
    sp_scale: tuple[float, float, float] | None = None,
) -> SkinnedRenderPose:
    """Calcula la pose orgánica continua en GPU para cualquiera de las 12 criaturas."""
    cx, cy, cz = float(c.position[0]), float(c.position[1]), float(c.position[2])
    phase = (id(c) % 19) * 0.37
    kind = c.kind if c.kind in _CREATURE_VIS_SCALE else "dummy"
    rig = get_rigged_entity_model(kind)
    pivs = rig.bind_pivots

    kb_speed = math.hypot(float(c.velocity_xz[0]), float(c.velocity_xz[1]))
    yaw = float(c.yaw_rad) + sp_yaw + (now * 13.0 if kb_speed > 1.2 and not c.is_large and not c.is_knocked_down else 0.0)

    base_vis = _CREATURE_VIS_SCALE.get(kind, 1.06)
    if kind == "dummy":
        base_vis = float(c.scale[1]) / 1.70
    if sp_scale is not None:
        sx_f = float(sp_scale[0]) / max(float(c.scale[0]), 1e-4)
        sy_f = float(sp_scale[1]) / max(float(c.scale[1]), 1e-4)
        sz_f = float(sp_scale[2]) / max(float(c.scale[2]), 1e-4)
        vis_scale = (base_vis * sx_f, base_vis * sy_f, base_vis * sz_f)
    else:
        vis_scale = (base_vis, base_vis, base_vis)

    windup = float(getattr(c, "attack_windup_timer", 0.0))
    windup_dur = max(float(getattr(c, "attack_windup_duration", 0.45)), 0.1)
    w_prog = 1.0 - max(0.0, min(1.0, windup / windup_dur)) if windup > 0.0 else 0.0

    atk_flash = float(getattr(c, "attack_flash_timer", 0.0))
    atk_dur = max(float(getattr(c, "attack_anim_duration", 0.36)), 0.08)
    s_prog = 1.0 - max(0.0, min(1.0, atk_flash / atk_dur)) if atk_flash > 0.0 else 0.0
    strike_w = math.sin(min(1.0, s_prog * 1.35) * math.pi) if atk_flash > 0.0 else 0.0

    moving = bool(getattr(c, "is_moving", False)) or kb_speed > 0.35
    w_cyc = float(getattr(c, "walk_cycle", 0.0)) + phase
    diving = bool(getattr(c, "diving", False))

    root_pitch = 0.0
    root_roll = 0.0
    y_root = cy + sp_y
    if c.is_knocked_down:
        root_pitch = 1.42
        y_root = cy + 0.14
    elif c.is_stunned:
        root_pitch = 0.32
        root_roll = 0.24 * math.sin(now * 15.0 + phase)
    elif diving:
        root_pitch = 0.82
    if c.hit_flash_timer > 0.0:
        root_roll += 0.18 * math.sin(now * 36.0 + phase)

    # 1. Fardo Funerario (respiración ominosa, torsión y convulsión al invocar/pulsar)
    if rig.archetype == "fardo":
        sway = 0.06 * math.sin(now * 2.2 + phase)
        swell = 1.0 + 0.14 * strike_w + (0.08 * math.sin(now * 14.0) if windup > 0.0 else 0.025 * math.sin(now * 2.8 + phase))
        model_mat = compose_model_mat4((cx, y_root, cz), yaw_rad=yaw, scale=(vis_scale[0] * swell, vis_scale[1], vis_scale[2] * swell), pitch_rad=root_pitch, roll_rad=root_roll)
        l0 = _trs_mat4(pivs[FRD_BASE])
        l1 = _child_bone_mat(l0, pivs, FRD_BASE, FRD_MID, pitch=sway + 0.18 * strike_w, yaw=0.14 * math.sin(now * 1.7 + phase))
        l2 = _child_bone_mat(l1, pivs, FRD_MID, FRD_CROWN, pitch=-sway * 1.4 - 0.22 * strike_w, roll=sway)
        l3 = _child_bone_mat(l0, pivs, FRD_BASE, FRD_MANTLE)
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats([l0, l1, l2, l3], pivs))

    # 2. Voladores y Quiróptero (Cóndor, Colibrí, Halcón, Ch'iñi)
    if rig.archetype == "flyer":
        bob = 0.20 * math.sin(now * 4.4 + phase) if not c.is_knocked_down else 0.0
        model_mat = compose_model_mat4((cx, y_root + 0.28 + bob, cz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_pitch, roll_rad=root_roll)
        freq = 24.0 if kind == "colibri" else (12.5 if kind == "chini" else 7.6)
        if c.is_knocked_down:
            fl1, fl2 = 0.12, 0.08
        elif diving:
            fl1, fl2 = -0.58, -0.48  # Alas plegadas en flecha durante la picada del Halcón
        elif windup > 0.0:
            fl1 = 0.72 * _smoothstep(w_prog) + 0.12 * math.sin(now * 20.0)
            fl2 = 0.55 * _smoothstep(w_prog)
        elif atk_flash > 0.0:
            fl1 = -0.62 * strike_w
            fl2 = -0.52 * strike_w
        else:
            fl1 = 0.58 * math.sin(now * freq + phase)
            fl2 = 0.62 * math.sin(now * freq + phase - 0.65)

        l_body = _trs_mat4(pivs[FLY_BODY], pitch=-0.22 * w_prog + 0.28 * strike_w)
        l_head = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_HEAD, pitch=0.18 * w_prog - 0.20 * strike_w)
        l_tail = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_TAIL, pitch=0.14 * math.sin(now * 5.0 + phase) - 0.25 * strike_w)
        l_wr1 = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_WING_R1, roll=-fl1, yaw=0.12 * strike_w)
        l_wr2 = _child_bone_mat(l_wr1, pivs, FLY_WING_R1, FLY_WING_R2, roll=-fl2 * 0.82)
        l_wl1 = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_WING_L1, roll=fl1, yaw=-0.12 * strike_w)
        l_wl2 = _child_bone_mat(l_wl1, pivs, FLY_WING_L1, FLY_WING_L2, roll=fl2 * 0.82)
        l_lr = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_LEG_R, pitch=0.35 - 0.55 * strike_w)
        l_ll = _child_bone_mat(l_body, pivs, FLY_BODY, FLY_LEG_L, pitch=0.35 - 0.55 * strike_w)
        l_cr = _child_bone_mat(l_head, pivs, FLY_HEAD, FLY_CREST, pitch=-0.15 * strike_w)
        mats = [l_body, l_head, l_tail, l_wr1, l_wr2, l_wl1, l_wl2, l_lr, l_ll, l_cr]
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats, pivs))

    # 3. Escarabajo de Basalto (marcha hexápoda en trípode alterno + raspado y cornada)
    if rig.archetype == "beetle":
        model_mat = compose_model_mat4((cx, y_root, cz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_pitch, roll_rad=root_roll)
        gait = math.sin(w_cyc * 1.4) * 0.42 if moving else 0.0
        scrape = 0.55 * math.sin(now * 22.0) if windup > 0.0 else 0.0
        horn_pitch = 0.35 * _smoothstep(w_prog) - 0.78 * strike_w  # Baja el cuerno y lo levanta en embestida

        abd_p = pivs[BTL_ABDOMEN]
        l_abd = _trs_mat4((abd_p[0], abd_p[1] - 0.04 * _smoothstep(w_prog), abd_p[2]))
        l_tho = _child_bone_mat(l_abd, pivs, BTL_ABDOMEN, BTL_THORAX, pitch=0.14 * _smoothstep(w_prog) - 0.22 * strike_w)
        l_hd = _child_bone_mat(l_tho, pivs, BTL_THORAX, BTL_HEAD_HORN, pitch=horn_pitch)

        # Trípode A: FR + ML + BR (gait); Trípode B: FL + MR + BL (-gait)
        l_fr1 = _child_bone_mat(l_tho, pivs, BTL_THORAX, BTL_FR1, pitch=-(gait + scrape), roll=-max(0.0, gait) * 0.25)
        l_fr2 = _child_bone_mat(l_fr1, pivs, BTL_FR1, BTL_FR2, roll=0.18)
        l_fl1 = _child_bone_mat(l_tho, pivs, BTL_THORAX, BTL_FL1, pitch=(gait - scrape), roll=max(0.0, -gait) * 0.25)
        l_fl2 = _child_bone_mat(l_fl1, pivs, BTL_FL1, BTL_FL2, roll=-0.18)
        l_mr1 = _child_bone_mat(l_abd, pivs, BTL_ABDOMEN, BTL_MR1, pitch=gait, roll=-max(0.0, -gait) * 0.25)
        l_mr2 = _child_bone_mat(l_mr1, pivs, BTL_MR1, BTL_MR2)
        l_ml1 = _child_bone_mat(l_abd, pivs, BTL_ABDOMEN, BTL_ML1, pitch=-gait, roll=max(0.0, gait) * 0.25)
        l_ml2 = _child_bone_mat(l_ml1, pivs, BTL_ML1, BTL_ML2)
        l_br1 = _child_bone_mat(l_abd, pivs, BTL_ABDOMEN, BTL_BR1, pitch=-gait)
        l_br2 = _child_bone_mat(l_br1, pivs, BTL_BR1, BTL_BR2)
        l_bl1 = _child_bone_mat(l_abd, pivs, BTL_ABDOMEN, BTL_BL1, pitch=gait)
        l_bl2 = _child_bone_mat(l_bl1, pivs, BTL_BL1, BTL_BL2)
        mats_b = [l_abd, l_tho, l_hd, l_fr1, l_fr2, l_fl1, l_fl2, l_mr1, l_mr2, l_ml1, l_ml2, l_br1, l_br2, l_bl1, l_bl2]
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_b, pivs))

    # 4. Cuadrúpedos aliados (Zorro Andino y Llama Solar)
    if rig.archetype == "quadruped":
        bounce = abs(math.sin(w_cyc)) * 0.05 if (moving and not c.is_knocked_down) else 0.0
        model_mat = compose_model_mat4((cx, y_root + bounce, cz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_pitch, roll_rad=root_roll)
        st = math.sin(w_cyc) * 0.62 if (moving and not c.is_knocked_down) else 0.0
        spine_flex = math.cos(w_cyc) * 0.08 if moving else 0.02 * math.sin(now * 2.6 + phase)

        l_pel = _trs_mat4(pivs[QUAD_PELVIS], pitch=-spine_flex - 0.14 * _smoothstep(w_prog) + 0.18 * strike_w)
        l_spi = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_SPINE, pitch=spine_flex * 1.6 + 0.22 * strike_w)
        l_nck = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_NECK, pitch=-0.24 * _smoothstep(w_prog) + 0.38 * strike_w)
        l_hd = _child_bone_mat(l_nck, pivs, QUAD_NECK, QUAD_HEAD, pitch=0.15 * _smoothstep(w_prog) - 0.12 * strike_w)
        l_jaw = _child_bone_mat(l_hd, pivs, QUAD_HEAD, QUAD_JAW, pitch=0.35 * strike_w)

        l_fr1 = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_FR_UPPER, pitch=-st - 0.45 * strike_w)
        l_fr2 = _child_bone_mat(l_fr1, pivs, QUAD_FR_UPPER, QUAD_FR_LOWER, pitch=max(0.0, st) * 0.55)
        l_fl1 = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_FL_UPPER, pitch=st - 0.45 * strike_w)
        l_fl2 = _child_bone_mat(l_fl1, pivs, QUAD_FL_UPPER, QUAD_FL_LOWER, pitch=max(0.0, -st) * 0.55)
        l_br1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_BR_UPPER, pitch=st + 0.25 * strike_w)
        l_br2 = _child_bone_mat(l_br1, pivs, QUAD_BR_UPPER, QUAD_BR_LOWER, pitch=-max(0.0, -st) * 0.50)
        l_bl1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_BL_UPPER, pitch=-st + 0.25 * strike_w)
        l_bl2 = _child_bone_mat(l_bl1, pivs, QUAD_BL_UPPER, QUAD_BL_LOWER, pitch=-max(0.0, st) * 0.50)

        wag1 = 0.28 * math.sin(now * 6.2 + phase)
        wag2 = 0.34 * math.sin(now * 6.2 + phase - 0.7)
        l_t1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_TAIL_1, pitch=0.18, yaw=wag1)
        l_t2 = _child_bone_mat(l_t1, pivs, QUAD_TAIL_1, QUAD_TAIL_2, yaw=wag2)
        mats_q = [l_pel, l_spi, l_nck, l_hd, l_jaw, l_fr1, l_fr2, l_fl1, l_fl2, l_br1, l_br2, l_bl1, l_bl2, l_t1, l_t2]
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_q, pivs))

    # 5. Bípedos continuos (Guardián, Guerrero Corrupto, Sacerdote de Ceniza, Murmullo, Bot)
    model_mat = compose_model_mat4((cx, y_root, cz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_pitch, roll_rad=root_roll)
    st_b = math.sin(w_cyc) * (0.68 if kind == "murmullo" else 0.54) if (moving and not c.is_knocked_down) else 0.0
    bob_b = abs(st_b) * 0.05

    torso_p = 0.24 if kind == "murmullo" else 0.04
    arm_r_p = -0.22 + st_b * 0.65
    arm_l_p = -0.22 - st_b * 0.65
    fore_r_p, fore_l_p = -0.42, -0.42

    if windup > 0.0:
        u_w = _smoothstep(w_prog)
        torso_p -= 0.26 * u_w
        arm_r_p = -0.35 - 1.95 * u_w
        fore_r_p = -0.65
        arm_l_p = -1.75 * u_w if kind in ("guardian", "priest") else -0.55 * u_w
    elif atk_flash > 0.0:
        torso_p += 0.36 * strike_w
        arm_r_p = -2.20 + 1.85 * _smoothstep(min(1.0, s_prog * 2.2))
        fore_r_p = -0.25
        if kind in ("guardian", "priest"):
            arm_l_p = arm_r_p

    p0 = pivs[BONE_PELVIS]
    l_pel = _trs_mat4((p0[0], p0[1] + bob_b, p0[2]))
    l_tor = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_TORSO, pitch=torso_p, yaw=st_b * 0.16)
    l_hd = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_HEAD, pitch=-torso_p * 0.45)
    l_al = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_ARM_L, pitch=arm_l_p, roll=0.12)
    l_fl = _child_bone_mat(l_al, pivs, BONE_ARM_L, BONE_FORE_L, pitch=fore_l_p)
    l_hl = _child_bone_mat(l_fl, pivs, BONE_FORE_L, BONE_HAND_L)
    l_ar = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_ARM_R, pitch=arm_r_p, roll=-0.12)
    l_fr = _child_bone_mat(l_ar, pivs, BONE_ARM_R, BONE_FORE_R, pitch=fore_r_p)
    l_hr = _child_bone_mat(l_fr, pivs, BONE_FORE_R, BONE_HAND_R)
    l_tl = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_THIGH_L, pitch=-st_b)
    l_sl = _child_bone_mat(l_tl, pivs, BONE_THIGH_L, BONE_SHIN_L, pitch=max(0.08, -st_b * 0.75 + 0.22))
    l_tr = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_THIGH_R, pitch=st_b)
    l_sr = _child_bone_mat(l_tr, pivs, BONE_THIGH_R, BONE_SHIN_R, pitch=max(0.08, st_b * 0.75 + 0.22))
    l_ex = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_EXTRA, pitch=0.18 * abs(st_b))

    mats_h = [l_pel, l_tor, l_hd, l_al, l_fl, l_ar, l_fr, l_tl, l_sl, l_tr, l_sr, l_hl, l_hr, l_ex]
    w_mat = None
    if kind in ("warrior", "priest"):
        _, hr_off = rig.sockets["hand_r"]
        w_p = 0.55 if (kind == "priest" and windup <= 0.0 and atk_flash <= 0.0) else 1.45
        w_mat = model_mat @ (l_hr @ _trs_mat4(hr_off, pitch=w_p))
    return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_h, pivs), weapon_mat=w_mat)


def compute_creature_transforms(
    c,
    now: float,
    sp_y: float = 0.0,
    sp_yaw: float = 0.0,
    sp_scale: tuple[float, float, float] | None = None,
) -> tuple[str, dict[str, np.ndarray]]:
    """Compatibilidad con pruebas unitarias devolviendo tipo morfológico y diccionario 4x4."""
    pose = compute_creature_pose(c, now, sp_y=sp_y, sp_yaw=sp_yaw, sp_scale=sp_scale)
    morph_map = {
        "fardo": "fardo",
        "condor": "flyer",
        "colibri": "flyer",
        "chini": "flyer",
        "hawk": "flyer",
        "zorro": "quad",
        "llama": "quad",
        "beetle": "quad",
    }
    morph = morph_map.get(c.kind, "biped")
    world_skin = np.einsum("ij,njk->nik", pose.model_mat, pose.skin_mats).astype(np.float32)
    out = {f"bone_{i}": world_skin[i] for i in range(len(world_skin))}
    if pose.weapon_mat is not None:
        out["weapon"] = pose.weapon_mat
    return morph, out


# ==============================================================================
# Animador esquelético monumental de los 4 Jefes (Kay, Uku, Hanan y Puma)
# ==============================================================================
def compute_boss_pose(
    boss,
    now: float,
    sp_y: float = 0.0,
    sp_yaw: float = 0.0,
    sp_scale: tuple[float, float, float] | None = None,
) -> SkinnedRenderPose:
    """Calcula la pose orgánica en GPU con anticipación, golpe sincronizado y recuperación para los 4 jefes."""
    bx, by, bz = float(boss.position[0]), float(boss.position[1]), float(boss.position[2])
    yaw = float(boss.yaw_rad) + sp_yaw
    kind = boss.kind if boss.kind in ("kay", "uku", "hanan", "puma") else "kay"
    rig = get_rigged_entity_model(kind)
    pivs = rig.bind_pivots

    vis_map = {"kay": 1.36, "uku": 1.28, "hanan": 1.18, "puma": 2.08}
    base_vis = vis_map[kind]
    if sp_scale is not None:
        sx_f = float(sp_scale[0]) / max(float(boss.scale[0]), 1e-4)
        sy_f = float(sp_scale[1]) / max(float(boss.scale[1]), 1e-4)
        sz_f = float(sp_scale[2]) / max(float(boss.scale[2]), 1e-4)
        vis_scale = (base_vis * sx_f, base_vis * sy_f, base_vis * sz_f)
    else:
        vis_scale = (base_vis, base_vis, base_vis)

    sp_w = float(getattr(boss, "special_windup_timer", 0.0))
    lp_w = float(getattr(boss, "leap_windup_timer", 0.0))
    at_w = float(getattr(boss, "attack_windup_timer", 0.0))
    at_dur = max(float(getattr(boss, "attack_windup_duration", 0.75)), 0.1)
    w_prog = 1.0 - max(0.0, min(1.0, at_w / at_dur)) if at_w > 0.0 else (
        1.0 - max(0.0, min(1.0, sp_w / 1.05)) if sp_w > 0.0 else (1.0 - max(0.0, min(1.0, lp_w / 0.85)) if lp_w > 0.0 else 0.0)
    )

    atk_flash = float(getattr(boss, "attack_flash_timer", 0.0))
    atk_f_dur = max(float(getattr(boss, "attack_anim_duration", 0.45)), 0.1)
    s_prog = 1.0 - max(0.0, min(1.0, atk_flash / atk_f_dur)) if atk_flash > 0.0 else 0.0
    smash_s = _smoothstep(min(1.0, s_prog / 0.26)) if atk_flash > 0.0 else 0.0
    strike_kind = getattr(boss, "attack_anim_kind", "melee")

    staggered = float(getattr(boss, "grounded_stagger_timer", 0.0)) > 0.0
    recovering = float(getattr(boss, "recovery_timer", 0.0)) > 0.0
    moving = bool(getattr(boss, "is_moving", False))
    w_cyc = float(getattr(boss, "walk_cycle", 0.0))

    # Arco visual parabólico real cuando el jefe ejecuta salto aplastante (leap_windup_timer)
    leap_arc_y = 0.0
    if lp_w > 0.0:
        lp_p = 1.0 - max(0.0, min(1.0, lp_w / 0.85))
        if lp_p > 0.35:
            leap_arc_y = math.sin(((lp_p - 0.35) / 0.65) * math.pi) * 3.4

    root_p = 0.28 if staggered else (0.18 if recovering else 0.0)
    root_r = 0.12 * math.sin(now * 10.0) if staggered else 0.0

    # 1. Puma Ancestral: locomoción felina, zarpazo derecho -> zarpazo izquierdo -> pausa y rugido con mandíbula
    if kind == "puma":
        bounce = abs(math.sin(w_cyc)) * 0.07 if moving else 0.0
        model_mat = compose_model_mat4((bx, by + sp_y + bounce + leap_arc_y, bz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_p, roll_rad=root_r)
        st = math.sin(w_cyc) * 0.62 if moving else 0.0

        pel_p = -0.18 * _smoothstep(w_prog) + 0.22 * smash_s + (0.14 if recovering else 0.0)
        spi_p = -0.14 * _smoothstep(w_prog) + 0.26 * smash_s
        jaw_open = 0.55 * _smoothstep(w_prog) if sp_w > 0.0 else (0.48 * smash_s if atk_flash > 0.0 else 0.08 * math.sin(now * 3.2))

        fr_p, fl_p = -st, st
        fr_r, fl_r = 0.0, 0.0
        if at_w > 0.0:
            is_second = getattr(boss, "combo_swipes_left", 2) == 1
            if is_second:
                fl_p, fl_r = -1.55 * _smoothstep(w_prog), 0.35 * _smoothstep(w_prog)
            else:
                fr_p, fr_r = -1.55 * _smoothstep(w_prog), -0.35 * _smoothstep(w_prog)
        elif atk_flash > 0.0:
            if strike_kind == "swipe_r":
                fr_p = -1.55 + 1.85 * smash_s
                fr_r = -0.35 + 0.68 * smash_s
            elif strike_kind == "swipe_l":
                fl_p = -1.55 + 1.85 * smash_s
                fl_r = 0.35 - 0.68 * smash_s
            else:
                fr_p = fl_p = -0.85 + 1.15 * smash_s

        p_pel = pivs[QUAD_PELVIS]
        l_pel = _trs_mat4((p_pel[0], p_pel[1] + (-0.06 if recovering else 0.0), p_pel[2]), pitch=pel_p)
        l_spi = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_SPINE, pitch=spi_p, yaw=0.18 * smash_s * (1.0 if strike_kind == "swipe_r" else -1.0))
        l_nck = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_NECK, pitch=-0.22 * _smoothstep(w_prog) + 0.16 * smash_s)
        l_hd = _child_bone_mat(l_nck, pivs, QUAD_NECK, QUAD_HEAD, pitch=-0.12 * _smoothstep(w_prog))
        l_jaw = _child_bone_mat(l_hd, pivs, QUAD_HEAD, QUAD_JAW, pitch=jaw_open)
        l_fr1 = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_FR_UPPER, pitch=fr_p, roll=fr_r)
        l_fr2 = _child_bone_mat(l_fr1, pivs, QUAD_FR_UPPER, QUAD_FR_LOWER, pitch=max(0.0, st) * 0.55)
        l_fl1 = _child_bone_mat(l_spi, pivs, QUAD_SPINE, QUAD_FL_UPPER, pitch=fl_p, roll=fl_r)
        l_fl2 = _child_bone_mat(l_fl1, pivs, QUAD_FL_UPPER, QUAD_FL_LOWER, pitch=max(0.0, -st) * 0.55)
        l_br1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_BR_UPPER, pitch=st)
        l_br2 = _child_bone_mat(l_br1, pivs, QUAD_BR_UPPER, QUAD_BR_LOWER, pitch=-max(0.0, -st) * 0.48)
        l_bl1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_BL_UPPER, pitch=-st)
        l_bl2 = _child_bone_mat(l_bl1, pivs, QUAD_BL_UPPER, QUAD_BL_LOWER, pitch=-max(0.0, st) * 0.48)
        l_t1 = _child_bone_mat(l_pel, pivs, QUAD_PELVIS, QUAD_TAIL_1, pitch=0.22, yaw=0.38 * math.sin(now * 5.2))
        l_t2 = _child_bone_mat(l_t1, pivs, QUAD_TAIL_1, QUAD_TAIL_2, yaw=0.45 * math.sin(now * 5.2 - 0.8))
        mats_p = [l_pel, l_spi, l_nck, l_hd, l_jaw, l_fr1, l_fr2, l_fl1, l_fl2, l_br1, l_br2, l_bl1, l_bl2, l_t1, l_t2]
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_p, pivs))

    # 2. Hanan Pacha: deidad celeste con 4 alas desfasadas y lanza solar
    if kind == "hanan":
        bob = 0.24 * math.sin(now * 3.4) if not staggered else -0.25
        model_mat = compose_model_mat4((bx, by + sp_y + 0.35 + bob, bz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_p, roll_rad=root_r)
        if staggered:
            fu1, fu2, fl_w = -0.35, -0.25, -0.30
            arm_r_p, arm_l_p = -0.20, -0.20
        elif sp_w > 0.0 or at_w > 0.0:
            u_w = _smoothstep(w_prog)
            fu1 = 0.72 * u_w + 0.12 * math.sin(now * 16.0)
            fu2 = 0.58 * u_w
            fl_w = 0.48 * u_w
            arm_r_p = -0.45 - 1.75 * u_w
            arm_l_p = -0.45 - 1.45 * u_w
        elif atk_flash > 0.0:
            fu1 = 0.65 - 1.15 * smash_s
            fu2 = 0.50 - 0.95 * smash_s
            fl_w = 0.40 - 0.80 * smash_s
            arm_r_p = -2.15 + 1.15 * smash_s
            arm_l_p = -1.75 + 1.05 * smash_s
        else:
            fu1 = 0.48 * math.sin(now * 5.2)
            fu2 = 0.52 * math.sin(now * 5.2 - 0.65)
            fl_w = 0.42 * math.sin(now * 5.2 - 1.15)
            arm_r_p = -0.38 + 0.08 * math.sin(now * 2.8)
            arm_l_p = -0.32 - 0.08 * math.sin(now * 2.8)

        l_pel = _trs_mat4(pivs[HANAN_PELVIS], pitch=0.12 * math.sin(now * 2.6))
        l_tor = _child_bone_mat(l_pel, pivs, HANAN_PELVIS, HANAN_TORSO, pitch=0.18 * smash_s - 0.14 * _smoothstep(w_prog))
        l_hd = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_HEAD)
        l_ar = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_ARM_R, pitch=arm_r_p, roll=-0.16)
        l_fr = _child_bone_mat(l_ar, pivs, HANAN_ARM_R, HANAN_FORE_R, pitch=-0.42)
        l_al = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_ARM_L, pitch=arm_l_p, roll=0.16)
        l_fl = _child_bone_mat(l_al, pivs, HANAN_ARM_L, HANAN_FORE_L, pitch=-0.42)
        l_wur1 = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_WING_UR1, roll=-fu1)
        l_wur2 = _child_bone_mat(l_wur1, pivs, HANAN_WING_UR1, HANAN_WING_UR2, roll=-fu2 * 0.8)
        l_wul1 = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_WING_UL1, roll=fu1)
        l_wul2 = _child_bone_mat(l_wul1, pivs, HANAN_WING_UL1, HANAN_WING_UL2, roll=fu2 * 0.8)
        l_wlr1 = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_WING_LR1, roll=-fl_w)
        l_wlr2 = _child_bone_mat(l_wlr1, pivs, HANAN_WING_LR1, HANAN_WING_LR2, roll=-fl_w * 0.7)
        l_wll1 = _child_bone_mat(l_tor, pivs, HANAN_TORSO, HANAN_WING_LL1, roll=fl_w)
        l_wll2 = _child_bone_mat(l_wll1, pivs, HANAN_WING_LL1, HANAN_WING_LL2, roll=fl_w * 0.7)

        mats_hn = [
            l_pel, l_tor, l_hd, l_ar, l_fr, l_al, l_fl,
            l_wur1, l_wur2, l_wul1, l_wul2, l_wlr1, l_wlr2, l_wll1, l_wll2,
        ]
        _, hr_off = rig.sockets["hand_r"]
        w_mat = model_mat @ (l_fr @ _trs_mat4(hr_off, pitch=1.48))
        return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_hn, pivs), weapon_mat=w_mat)

    # 3. Kay Pacha y Uku Pacha: titanes bípedos con mazo telúrico y cetro-guadaña abisal
    hover = (0.16 + 0.12 * math.sin(now * 3.2)) if kind == "uku" else 0.0
    st_g = math.sin(w_cyc) * (0.32 if kind == "uku" else 0.52) if moving else 0.0
    bob_g = abs(st_g) * 0.05 if kind == "kay" else 0.0
    model_mat = compose_model_mat4((bx, by + sp_y + hover + leap_arc_y, bz), yaw_rad=yaw, scale=vis_scale, pitch_rad=root_p, roll_rad=root_r)

    tor_p, pel_y_off = 0.04, bob_g
    arm_r_p = -0.32 - st_g * 0.55
    arm_l_p = -0.26 + st_g * 0.55
    fore_r_p, fore_l_p = -0.48, -0.45

    if sp_w > 0.0 or lp_w > 0.0 or at_w > 0.0:
        u_w = _smoothstep(w_prog)
        trem = 0.04 * math.sin(now * 28.0) * u_w
        tor_p = -0.28 * u_w
        pel_y_off -= 0.10 * u_w
        arm_r_p = -0.40 - 2.15 * u_w + trem
        arm_l_p = -0.35 - (1.95 * u_w if (sp_w > 0.0 or lp_w > 0.0 or getattr(boss, "next_attack_breaks_guard", False)) else 0.85 * u_w)
    elif atk_flash > 0.0:
        # El mazo/cetro azota con fuerza en el instante exacto en que se crea la onda o proyectil
        tor_p = -0.24 + 0.68 * smash_s
        pel_y_off = -0.18 * smash_s
        arm_r_p = -2.50 + 2.05 * smash_s
        arm_l_p = -2.20 + 1.85 * smash_s
        fore_r_p = -0.28

    p0 = pivs[BONE_PELVIS]
    l_pel = _trs_mat4((p0[0], p0[1] + pel_y_off, p0[2]))
    l_tor = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_TORSO, pitch=tor_p, yaw=st_g * 0.14)
    l_hd = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_HEAD, pitch=-tor_p * 0.45)
    l_al = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_ARM_L, pitch=arm_l_p, roll=0.14)
    l_fl = _child_bone_mat(l_al, pivs, BONE_ARM_L, BONE_FORE_L, pitch=fore_l_p)
    l_hl = _child_bone_mat(l_fl, pivs, BONE_FORE_L, BONE_HAND_L)
    l_ar = _child_bone_mat(l_tor, pivs, BONE_TORSO, BONE_ARM_R, pitch=arm_r_p, roll=-0.14)
    l_fr = _child_bone_mat(l_ar, pivs, BONE_ARM_R, BONE_FORE_R, pitch=fore_r_p)
    l_hr = _child_bone_mat(l_fr, pivs, BONE_FORE_R, BONE_HAND_R)
    l_tl = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_THIGH_L, pitch=-st_g - 0.35 * smash_s)
    l_sl = _child_bone_mat(l_tl, pivs, BONE_THIGH_L, BONE_SHIN_L, pitch=max(0.08, -st_g * 0.7 + 0.18 + 0.45 * smash_s))
    l_tr = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_THIGH_R, pitch=st_g + 0.20 * smash_s)
    l_sr = _child_bone_mat(l_tr, pivs, BONE_THIGH_R, BONE_SHIN_R, pitch=max(0.08, st_g * 0.7 + 0.18 + 0.25 * smash_s))
    l_ex = _child_bone_mat(l_pel, pivs, BONE_PELVIS, BONE_EXTRA, pitch=0.25 + 0.16 * math.sin(now * 4.5))

    mats_g = [l_pel, l_tor, l_hd, l_al, l_fl, l_ar, l_fr, l_tl, l_sl, l_tr, l_sr, l_hl, l_hr, l_ex]
    _, hr_off = rig.sockets["hand_r"]
    w_p = 0.65 if (kind == "uku" and sp_w <= 0.0 and at_w <= 0.0 and atk_flash <= 0.0) else 1.45
    w_mat = model_mat @ (l_hr @ _trs_mat4(hr_off, pitch=w_p))
    return SkinnedRenderPose(kind, model_mat, _finalize_skin_mats(mats_g, pivs), weapon_mat=w_mat)


def compute_boss_transforms(
    boss,
    now: float,
    sp_y: float = 0.0,
    sp_yaw: float = 0.0,
    sp_scale: tuple[float, float, float] | None = None,
) -> tuple[str, dict[str, np.ndarray]]:
    """Compatibilidad con pruebas unitarias devolviendo arquetipo y diccionario 4x4."""
    pose = compute_boss_pose(boss, now, sp_y=sp_y, sp_yaw=sp_yaw, sp_scale=sp_scale)
    morph = "puma" if boss.kind == "puma" else ("hanan" if boss.kind == "hanan" else "god_biped")
    world_skin = np.einsum("ij,njk->nik", pose.model_mat, pose.skin_mats).astype(np.float32)
    out = {f"bone_{i}": world_skin[i] for i in range(len(world_skin))}
    if pose.weapon_mat is not None:
        out["weapon"] = pose.weapon_mat
    return morph, out
