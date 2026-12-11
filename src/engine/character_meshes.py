"""Modelos 3D orgánicos continuos (100 % cerrados, Catmull-Clark + 4 huesos en GPU) para los 21 personajes."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .manifold_builder import (
    TAG_BEAK_HORN,
    TAG_CHITIN,
    TAG_CLOTH_MAIN,
    TAG_CLOTH_SECOND,
    TAG_CLOTH_TRIM,
    TAG_DARK_CORRUPT,
    TAG_FACE,
    TAG_FEATHER,
    TAG_FUR,
    TAG_GLOW,
    TAG_HAIR,
    TAG_METAL,
    TAG_PONCHO,
    TAG_SKIN,
    TAG_STONE,
    TAG_WOOD_LEATHER,
    CompiledSkinnedData,
    QuadMeshBuilder,
    compile_skinned_manifold,
)
from .mesh import Mesh, SkinnedGpuMesh


def _compute_smooth_face_normals(verts: np.ndarray) -> np.ndarray:
    v = verts.reshape(-1, 3, 3)
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    fn = np.cross(e1, e2)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(flen, 1e-6))
    return np.repeat(fn, 3, axis=0).astype(np.float32)


# ==============================================================================
# Constantes de huesos del esqueleto humanoide continuo (14 huesos)
# Convención derecha: frente = +Z, arriba = +Y, derecha anatómica = -X, izquierda = +X
# ==============================================================================
BONE_PELVIS = 0
BONE_TORSO = 1
BONE_HEAD = 2
BONE_ARM_L = 3
BONE_FORE_L = 4
BONE_ARM_R = 5
BONE_FORE_R = 6
BONE_THIGH_L = 7
BONE_SHIN_L = 8
BONE_THIGH_R = 9
BONE_SHIN_R = 10
BONE_HAND_L = 11
BONE_HAND_R = 12
BONE_EXTRA = 13  # Coleta (Costa), poncho/manto (Wayna/Mar/Uku/Priest) o espinas (Murmullo)
NUM_HUMANOID_BONES = 14
NUM_CHASKI_BONES = 14

# Constantes de huesos para voladores y quiróptero (10 huesos)
FLY_BODY = 0
FLY_HEAD = 1
FLY_TAIL = 2
FLY_WING_R1 = 3
FLY_WING_R2 = 4
FLY_WING_L1 = 5
FLY_WING_L2 = 6
FLY_LEG_R = 7
FLY_LEG_L = 8
FLY_CREST = 9
NUM_FLYER_BONES = 10

# Constantes para Hanan Pacha (deidad celeste de 4 alas: 15 huesos)
HANAN_PELVIS = 0
HANAN_TORSO = 1
HANAN_HEAD = 2
HANAN_ARM_R = 3
HANAN_FORE_R = 4
HANAN_ARM_L = 5
HANAN_FORE_L = 6
HANAN_WING_UR1 = 7
HANAN_WING_UR2 = 8
HANAN_WING_UL1 = 9
HANAN_WING_UL2 = 10
HANAN_WING_LR1 = 11
HANAN_WING_LR2 = 12
HANAN_WING_LL1 = 13
HANAN_WING_LL2 = 14
NUM_HANAN_BONES = 15

# Constantes para cuadrúpedos y Puma Ancestral (15 huesos)
QUAD_PELVIS = 0
QUAD_SPINE = 1
QUAD_NECK = 2
QUAD_HEAD = 3
QUAD_JAW = 4
QUAD_FR_UPPER = 5
QUAD_FR_LOWER = 6
QUAD_FL_UPPER = 7
QUAD_FL_LOWER = 8
QUAD_BR_UPPER = 9
QUAD_BR_LOWER = 10
QUAD_BL_UPPER = 11
QUAD_BL_LOWER = 12
QUAD_TAIL_1 = 13
QUAD_TAIL_2 = 14
NUM_QUAD_BONES = 15

# Constantes para Escarabajo de Basalto hexápodo (15 huesos)
BTL_ABDOMEN = 0
BTL_THORAX = 1
BTL_HEAD_HORN = 2
BTL_FR1, BTL_FR2 = 3, 4
BTL_FL1, BTL_FL2 = 5, 6
BTL_MR1, BTL_MR2 = 7, 8
BTL_ML1, BTL_ML2 = 9, 10
BTL_BR1, BTL_BR2 = 11, 12
BTL_BL1, BTL_BL2 = 13, 14
NUM_BEETLE_BONES = 15

# Constantes para Fardo Funerario (4 huesos de torsión/respiración)
FRD_BASE = 0
FRD_MID = 1
FRD_CROWN = 2
FRD_MANTLE = 3
NUM_FARDO_BONES = 4


@dataclass
class RiggedEntityModel:
    """Empaqueta la malla continua en GPU, sus pivotes exactos de bind pose y sus sockets."""

    archetype: str
    compiled: CompiledSkinnedData
    gpu_mesh: SkinnedGpuMesh
    bind_pivots: tuple[tuple[float, float, float], ...]
    sockets: dict[str, tuple[int, tuple[float, float, float]]]


# ==============================================================================
# 1. Constructor continuo de humanoides (5 Chaskis + 4 Bípedos + 2 Dioses + Dummy)
# ==============================================================================
def _build_humanoid_rig(variant: str, subdiv_levels: int = 2) -> RiggedEntityModel:
    """Construye un humanoide 100 % continuo y cerrado con indumentaria y facciones propias."""
    b = QuadMeshBuilder()

    # Proporciones anatómicas diferenciadas por personaje
    presets = {
        # (height, sh_w, waist_w, hip_w, depth, arm_r, leg_r, hunch_z)
        "Wayna":    (1.70, 0.205, 0.150, 0.168, 0.120, 0.082, 0.112, 0.00),
        "Sierra":   (1.78, 0.265, 0.200, 0.215, 0.150, 0.108, 0.138, 0.00),
        "Costa":    (1.65, 0.178, 0.128, 0.156, 0.105, 0.070, 0.098, 0.00),
        "Selva":    (1.72, 0.195, 0.142, 0.160, 0.112, 0.076, 0.105, 0.00),
        "Mar":      (1.70, 0.186, 0.134, 0.165, 0.110, 0.072, 0.102, 0.00),
        "guardian": (1.76, 0.305, 0.228, 0.240, 0.180, 0.132, 0.152, 0.02),
        "warrior":  (1.72, 0.245, 0.180, 0.195, 0.138, 0.096, 0.124, 0.03),
        "priest":   (1.74, 0.198, 0.152, 0.188, 0.118, 0.078, 0.104, 0.02),
        "murmullo": (1.56, 0.188, 0.122, 0.142, 0.110, 0.072, 0.090, 0.14),
        "dummy":    (1.70, 0.210, 0.160, 0.178, 0.124, 0.084, 0.112, 0.00),
        "kay":      (1.80, 0.298, 0.220, 0.235, 0.172, 0.124, 0.148, 0.00),
        "uku":      (1.78, 0.225, 0.148, 0.180, 0.122, 0.084, 0.108, 0.02),
    }
    h_tot, sh_w, wa_w, hp_w, dep, arm_r, leg_r, hunch = presets.get(variant, presets["Wayna"])

    hip_y = h_tot * 0.47
    waist_y = h_tot * 0.58
    chest_y = h_tot * 0.72
    collar_y = h_tot * 0.81
    neck_y = h_tot * 0.845
    head_mid_y = h_tot * 0.915
    head_top_y = h_tot * 0.985

    # Etiquetas de material del tronco según personaje
    torso_tag = {
        "Wayna": TAG_CLOTH_SECOND,
        "Sierra": TAG_STONE,
        "Costa": TAG_CLOTH_MAIN,
        "Selva": TAG_PONCHO,
        "Mar": TAG_CLOTH_MAIN,
        "guardian": TAG_STONE,
        "warrior": TAG_DARK_CORRUPT,
        "priest": TAG_CLOTH_MAIN,
        "murmullo": TAG_DARK_CORRUPT,
        "dummy": TAG_WOOD_LEATHER,
        "kay": TAG_STONE,
        "uku": TAG_CHITIN,
    }[variant]

    pelvis_tag = {
        "Wayna": TAG_CLOTH_SECOND,
        "Sierra": TAG_CLOTH_MAIN,
        "Costa": TAG_CLOTH_SECOND,
        "Selva": TAG_CLOTH_MAIN,
        "Mar": TAG_CLOTH_MAIN,
        "guardian": TAG_STONE,
        "warrior": TAG_CLOTH_TRIM,
        "priest": TAG_CLOTH_MAIN,
        "murmullo": TAG_DARK_CORRUPT,
        "dummy": TAG_STONE,
        "kay": TAG_METAL,
        "uku": TAG_DARK_CORRUPT,
    }[variant]

    # Jaula núcleo 3x3x2: 3 columnas X (pierna der -X, puente pélvico/esternón, pierna izq +X),
    # 3 filas Y (pelvis, cintura, pecho/hombro) y 2 tajadas Z (espalda, pecho)
    in_x = hp_w * 0.30
    grid = b.add_grid_box(
        [-hp_w, -in_x, in_x, hp_w],
        [hip_y, waist_y, chest_y, collar_y],
        [-dep, 0.0, dep],
        tag=torso_tag,
        bone=BONE_TORSO,
    )
    vg = grid["verts"]

    # Esculpir silueta anatómica del tronco (cintura estrecha, pecho ancho, inclinación si murmullo)
    for ix in range(4):
        x_sign = -1.0 if ix == 0 else (1.0 if ix == 3 else (-0.30 if ix == 1 else 0.30))
        for iz in range(3):
            z_fac = -1.0 if iz == 0 else (0.0 if iz == 1 else 1.0)
            # Pelvis (j=0)
            v_id = vg[ix, 0, iz]
            if v_id >= 0:
                b.verts[v_id][0] = x_sign * hp_w
                b.verts[v_id][2] = z_fac * dep * 0.95
            # Cintura (j=1)
            v_id = vg[ix, 1, iz]
            if v_id >= 0:
                b.verts[v_id][0] = x_sign * wa_w
                b.verts[v_id][2] = z_fac * dep * 0.86 + hunch * 0.35
            # Pecho (j=2)
            v_id = vg[ix, 2, iz]
            if v_id >= 0:
                b.verts[v_id][0] = x_sign * sh_w
                b.verts[v_id][2] = z_fac * dep * (1.14 if z_fac > 0 else 1.02) + hunch * 0.75
            # Hombros/clavícula (j=3)
            v_id = vg[ix, 3, iz]
            if v_id >= 0:
                b.verts[v_id][0] = x_sign * (sh_w * 0.90)
                b.verts[v_id][2] = z_fac * dep * 0.88 + hunch * 0.95

    # Asignar hueso pelvis y etiquetas de cinturón/peto en las filas del tronco
    for ix in range(3):
        b.quad_bones[grid["front"][ix, 0]] = BONE_PELVIS
        b.quad_bones[grid["back"][ix, 0]] = BONE_PELVIS
        b.quad_tags[grid["front"][ix, 0]] = TAG_CLOTH_TRIM if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar", "kay") else pelvis_tag
        b.quad_tags[grid["back"][ix, 0]] = pelvis_tag
    for iz in range(2):
        b.quad_bones[grid["left"][0, iz]] = BONE_PELVIS
        b.quad_bones[grid["right"][0, iz]] = BONE_PELVIS
        b.quad_tags[grid["left"][0, iz]] = pelvis_tag
        b.quad_tags[grid["right"][0, iz]] = pelvis_tag
    for ix in range(3):
        for iz in range(2):
            b.quad_bones[grid["bottom"][ix, iz]] = BONE_PELVIS
            b.quad_tags[grid["bottom"][ix, iz]] = pelvis_tag

    # Peto frontal decorado en Costa/Mar/Sierra/Kay/Uku
    if variant in ("Sierra", "kay"):
        b.quad_tags[grid["front"][1, 2]] = TAG_METAL
    elif variant == "Mar":
        b.quad_tags[grid["front"][1, 2]] = TAG_CLOTH_TRIM
        b.quad_tags[grid["front"][1, 1]] = TAG_CLOTH_TRIM
    elif variant == "Costa":
        b.quad_tags[grid["front"][1, 2]] = TAG_CLOTH_TRIM
    elif variant in ("guardian", "uku"):
        b.quad_tags[grid["front"][1, 2]] = TAG_GLOW

    # ------------------------------------------------------------------
    # Indumentaria continua extruida desde el tronco ANTES de cuello/piernas
    # ------------------------------------------------------------------
    extra_pivot = (0.0, collar_y, -dep)
    if variant == "Wayna":
        # Poncho andino continuo colgando desde el pecho/hombros (fila j=2) hasta la cadera
        for side_key, z_dir in (("front", 1.0), ("back", -1.0)):
            chest_row = list(grid[side_key][:, 2])
            c_f = b.extrude_faces(
                chest_row,
                offset=(0.0, -0.04, z_dir * 0.052),
                scale=(1.14, 1.05, 1.0),
                side_tag=TAG_PONCHO,
                cap_tag=TAG_PONCHO,
                bone=BONE_TORSO,
                crease_ring=0.40,
            )
            b.extrude_faces(
                c_f,
                offset=(0.0, -0.30, z_dir * 0.022),
                scale=(1.08, 0.65, 1.0),
                side_tag=TAG_PONCHO,
                cap_tag=TAG_CLOTH_TRIM,
                bone=BONE_EXTRA,
                crease_ring=0.50,
            )
        extra_pivot = (0.0, chest_y, 0.0)

    elif variant in ("Sierra", "kay", "warrior", "guardian"):
        # Hombreras monolíticas / placas de coraza escalonadas continuas en clavículas
        pad_tag = TAG_METAL if variant == "kay" else (TAG_CHITIN if variant == "warrior" else TAG_STONE)
        for col_idx, sx in ((0, -1.0), (2, 1.0)):
            if variant == "warrior" and col_idx == 2:
                continue  # Hombrera asimétrica en Guerrero Corrupto
            sh_top = list(grid["top"][col_idx, :])
            b.extrude_faces(
                sh_top,
                offset=(sx * 0.045, 0.055 if variant != "kay" else 0.09, 0.0),
                scale=(1.15, 1.0, 1.18),
                side_tag=pad_tag,
                cap_tag=TAG_METAL if variant in ("Sierra", "kay") else TAG_GLOW,
                bone=BONE_TORSO,
                crease_ring=0.55,
            )
        # Faldellín frontal/trasero ancho de placas (tassets) en Sierra y Kay
        if variant in ("Sierra", "kay"):
            for side_key, z_dir in (("front", 1.0), ("back", -1.0)):
                tasset_row = list(grid[side_key][:, 0])
                b.extrude_faces(
                    tasset_row,
                    offset=(0.0, -0.10, z_dir * 0.028),
                    scale=(1.08, 0.92, 1.0),
                    side_tag=TAG_METAL,
                    cap_tag=TAG_STONE,
                    bone=BONE_PELVIS,
                    crease_ring=0.5,
                )

    elif variant == "Selva":
        # Hombreras orgánicas de corteza amazónica sobre ambos hombros
        for col_idx, sx in ((0, -1.0), (2, 1.0)):
            sh_top = list(grid["top"][col_idx, :])
            b.extrude_faces(
                sh_top,
                offset=(sx * 0.05, 0.032, 0.0),
                scale=(1.22, 1.0, 1.16),
                side_tag=TAG_WOOD_LEATHER,
                cap_tag=TAG_WOOD_LEATHER,
                bone=BONE_TORSO,
                crease_ring=0.48,
            )

    elif variant in ("Mar", "priest", "uku"):
        # Faldones ceremoniales largos abiertos a los costados (Moche en Mar, túnica en Priest/Uku)
        coat_tag = TAG_PONCHO if variant == "Mar" else TAG_DARK_CORRUPT
        trim_tag = TAG_CLOTH_TRIM if variant == "Mar" else TAG_GLOW
        for side_face, sx in ((grid["left"][0, :], -1.0), (grid["right"][0, :], 1.0)):
            f1 = b.extrude_faces(
                side_face,
                offset=(sx * 0.045, -0.16, 0.0),
                scale=(0.85, 1.0, 1.18),
                side_tag=coat_tag,
                cap_tag=coat_tag,
                bone=BONE_PELVIS,
                crease_ring=0.35,
            )
            b.extrude_faces(
                f1,
                offset=(sx * 0.035, -0.32, -0.02),
                scale=(0.80, 1.0, 1.24),
                side_tag=coat_tag,
                cap_tag=trim_tag,
                bone=BONE_EXTRA,
                crease_ring=0.45,
            )
        extra_pivot = (0.0, hip_y, -0.04)

    elif variant == "murmullo":
        # Espinas dorsales corruptas emergiendo de la espalda arqueada
        spine_f = [grid["back"][1, 2], grid["back"][1, 1]]
        for idx_s, sf in enumerate(spine_f):
            sp1 = b.extrude_faces(
                [sf],
                offset=(0.0, 0.08 - idx_s * 0.02, -0.12),
                scale=(0.45, 0.45, 0.6),
                side_tag=TAG_CHITIN,
                cap_tag=TAG_GLOW,
                bone=BONE_EXTRA,
                crease_ring=0.6,
            )
            b.extrude_faces(
                sp1,
                offset=(0.0, 0.09, -0.10),
                scale=(0.25, 0.25, 0.3),
                side_tag=TAG_GLOW,
                cap_tag=TAG_GLOW,
                bone=BONE_EXTRA,
                crease_ring=0.7,
            )
        extra_pivot = (0.0, chest_y, -dep)

    # ------------------------------------------------------------------
    # Cuello (2 anillos) -> Cabeza esculpida proporcionada (compensando contracción Catmull-Clark)
    # ------------------------------------------------------------------
    neck_patch = list(grid["top"][1, :])
    skin_or_stone = TAG_SKIN if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar") else (
        TAG_STONE if variant in ("guardian", "kay") else TAG_DARK_CORRUPT
    )
    head_r = 0.190 if variant in ("guardian", "kay") else (0.162 if variant in ("Sierra", "warrior") else 0.152)
    neck_cap = b.extrude_faces(
        neck_patch,
        target_center=(0.0, neck_y, hunch * 1.10),
        radii=(head_r * 0.56, head_r * 0.58),
        roundness=0.88,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=skin_or_stone,
        cap_tag=skin_or_stone,
        bone=BONE_TORSO,
    )
    # Mandíbula / rostro medio (frame_up=(0,0,1) garantiza rx en X y rz en Z!)
    q_before_head = len(b.quads)
    jaw_cap = b.extrude_faces(
        neck_cap,
        target_center=(0.0, head_mid_y, hunch * 1.18 + 0.015),
        radii=(head_r * 1.02, head_r * 1.08),
        roundness=0.85,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=skin_or_stone,
        cap_tag=TAG_HAIR if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar") else skin_or_stone,
        bone=BONE_HEAD,
    )
    head_side_faces = list(range(q_before_head, len(b.quads)))
    # Etiquetar caras frontales de la cabeza como TAG_FACE (ojos, cejas, nariz, máscara)
    front_face_ids: list[int] = []
    back_face_ids: list[int] = []
    left_ear_ids: list[int] = []
    right_ear_ids: list[int] = []
    for hfi in head_side_faces:
        cent, nrm = b.patch_centroid_and_normal([hfi])
        if nrm[2] > 0.48:
            b.quad_tags[hfi] = TAG_FACE
            b.quad_uv_axes[hfi] = "xy"
            front_face_ids.append(hfi)
        elif nrm[2] < -0.45:
            b.quad_tags[hfi] = TAG_HAIR if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar") else skin_or_stone
            back_face_ids.append(hfi)
        elif nrm[0] > 0.55:
            left_ear_ids.append(hfi)
        elif nrm[0] < -0.55:
            right_ear_ids.append(hfi)

    # Bóveda craneal superior / cabello / vincha
    crown_tag = TAG_HAIR if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar") else (
        TAG_METAL if variant in ("kay", "uku") else (TAG_PONCHO if variant == "priest" else skin_or_stone)
    )
    q_before_crown = len(b.quads)
    top_cap = b.extrude_faces(
        jaw_cap,
        target_center=(0.0, head_top_y + 0.02, hunch * 1.15),
        radii=(head_r * 0.92, head_r * 0.98),
        roundness=0.86,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=TAG_CLOTH_TRIM if variant in ("Wayna", "Sierra") else crown_tag,
        cap_tag=crown_tag,
        bone=BONE_HEAD,
        crease_ring=0.35 if variant in ("Wayna", "Sierra", "kay", "uku") else 0.0,
    )
    _ = q_before_crown

    # Tocados, coletas, coronas y ornamentos cefálicos únicos por personaje
    if variant == "Costa" and back_face_ids:
        # Coleta alta trenzada articulada al hueso BONE_EXTRA
        pt1 = b.extrude_faces(
            [back_face_ids[0]],
            target_center=(0.0, head_top_y + 0.05, -0.10),
            radii=(0.052, 0.052),
            roundness=0.9,
            side_tag=TAG_METAL,
            cap_tag=TAG_HAIR,
            bone=BONE_HEAD,
            crease_ring=0.4,
        )
        pt2 = b.extrude_faces(
            pt1,
            target_center=(0.0, head_mid_y - 0.02, -0.22),
            radii=(0.062, 0.062),
            roundness=0.9,
            side_tag=TAG_HAIR,
            cap_tag=TAG_HAIR,
            bone=BONE_EXTRA,
        )
        b.extrude_faces(
            pt2,
            target_center=(0.0, collar_y - 0.08, -0.26),
            radii=(0.026, 0.026),
            roundness=0.9,
            side_tag=TAG_HAIR,
            cap_tag=TAG_METAL,
            bone=BONE_EXTRA,
        )
        extra_pivot = (0.0, head_top_y + 0.02, -0.10)

    elif variant == "Wayna":
        # Mechones superiores despeinados
        b.extrude_faces(
            top_cap,
            offset=(0.0, 0.045, -0.015),
            scale=(0.68, 1.0, 0.72),
            side_tag=TAG_HAIR,
            cap_tag=TAG_HAIR,
            bone=BONE_HEAD,
        )

    elif variant == "Selva" and right_ear_ids:
        # Plumas amazónicas barridas hacia atrás en la sien derecha
        fe = b.extrude_faces(
            [right_ear_ids[0]],
            offset=(-0.035, 0.035, -0.095),
            scale=(0.35, 0.45, 0.75),
            side_tag=TAG_FEATHER,
            cap_tag=TAG_FEATHER,
            bone=BONE_HEAD,
            crease_ring=0.45,
        )
        b.extrude_faces(
            fe,
            offset=(-0.025, 0.02, -0.11),
            scale=(0.25, 0.30, 0.50),
            side_tag=TAG_FEATHER,
            cap_tag=TAG_GLOW,
            bone=BONE_HEAD,
        )

    elif variant == "Mar":
        # Moño Moche superior + horquilla ceremonial turquesa y aretes circulares
        bun = b.extrude_faces(
            top_cap,
            offset=(0.0, 0.058, -0.035),
            radii=(0.058, 0.058),
            roundness=0.9,
            side_tag=TAG_HAIR,
            cap_tag=TAG_METAL,
            bone=BONE_HEAD,
        )
        _ = bun
        for ear_list, sx in ((right_ear_ids, -1.0), (left_ear_ids, 1.0)):
            if ear_list:
                b.extrude_faces(
                    [ear_list[0]],
                    offset=(sx * 0.028, -0.025, 0.0),
                    scale=(0.55, 0.65, 0.65),
                    side_tag=TAG_METAL,
                    cap_tag=TAG_GLOW,
                    bone=BONE_HEAD,
                    crease_ring=0.5,
                )

    elif variant == "priest":
        # Mitra / capucha ritual puntiaguda de ceniza
        m1 = b.extrude_faces(
            top_cap,
            offset=(0.0, 0.14, -0.03),
            scale=(0.78, 1.0, 0.82),
            side_tag=TAG_PONCHO,
            cap_tag=TAG_GLOW,
            bone=BONE_HEAD,
            crease_ring=0.45,
        )
        b.extrude_faces(
            m1,
            offset=(0.0, 0.11, -0.04),
            scale=(0.32, 1.0, 0.38),
            side_tag=TAG_DARK_CORRUPT,
            cap_tag=TAG_GLOW,
            bone=BONE_HEAD,
            crease_ring=0.6,
        )

    elif variant == "uku":
        # Máscara felina / calavera negra del dios de la muerte Chimú-Mochica (sin gorro alto)
        if front_face_ids:
            b.extrude_faces(
                front_face_ids[: min(2, len(front_face_ids))],
                offset=(0.0, -0.02, 0.048),
                scale=(0.66, 0.56, 1.0),
                side_tag=TAG_CHITIN,
                cap_tag=TAG_FACE,
                bone=BONE_HEAD,
                crease_ring=0.55,
            )
        # Tocado semicircular ancho y bajo Chimú con puntas laterales felinas
        b.extrude_faces(
            top_cap,
            offset=(0.0, 0.075, -0.01),
            scale=(1.55, 1.0, 0.30),
            side_tag=TAG_DARK_CORRUPT,
            cap_tag=TAG_METAL,
            bone=BONE_HEAD,
            crease_ring=0.65,
        )
        for ear_list, sx in ((right_ear_ids, -1.0), (left_ear_ids, 1.0)):
            if ear_list:
                b.extrude_faces(
                    [ear_list[0]],
                    offset=(sx * 0.095, 0.105, 0.01),
                    scale=(0.32, 0.32, 0.32),
                    side_tag=TAG_BEAK_HORN,
                    cap_tag=TAG_GLOW,
                    bone=BONE_HEAD,
                    crease_ring=0.65,
                )

    elif variant in ("kay", "warrior", "guardian"):
        # Corona solar escalonada (Kay), cuernos de obsidiana (Warrior) o colmillos/cresta (Guardian)
        c_h = 0.18 if variant == "kay" else 0.09
        c_tag = TAG_METAL if variant == "kay" else TAG_STONE
        cr = b.extrude_faces(
            top_cap,
            offset=(0.0, c_h, 0.01),
            scale=(1.25 if variant == "kay" else 0.92, 1.0, 0.55),
            side_tag=c_tag,
            cap_tag=TAG_GLOW if variant == "kay" else TAG_METAL,
            bone=BONE_HEAD,
            crease_ring=0.65,
        )
        if variant == "warrior":
            for ear_list, sx in ((right_ear_ids, -1.0), (left_ear_ids, 1.0)):
                if ear_list:
                    b.extrude_faces(
                        [ear_list[0]],
                        offset=(sx * 0.08, 0.12, 0.02),
                        scale=(0.35, 0.35, 0.35),
                        side_tag=TAG_BEAK_HORN,
                        cap_tag=TAG_GLOW,
                        bone=BONE_HEAD,
                        crease_ring=0.6,
                    )
        _ = cr

    # ------------------------------------------------------------------
    # Brazos continuos en pose A natural (3 loops en hombro y codo + mano esculpida)
    # Derecha anatómica = -X (grid["left"]), Izquierda anatómica = +X (grid["right"])
    # ------------------------------------------------------------------
    sh_y = (chest_y + collar_y) * 0.52
    upper_arm_tag = {
        "Wayna": TAG_SKIN,
        "Sierra": TAG_SKIN,
        "Costa": TAG_SKIN,
        "Selva": TAG_SKIN,
        "Mar": TAG_SKIN,
        "guardian": TAG_STONE,
        "warrior": TAG_SKIN,
        "priest": TAG_DARK_CORRUPT,
        "murmullo": TAG_DARK_CORRUPT,
        "dummy": TAG_WOOD_LEATHER,
        "kay": TAG_STONE,
        "uku": TAG_CHITIN,
    }[variant]
    fore_arm_tag = {
        "Wayna": TAG_SKIN,
        "Sierra": TAG_STONE,
        "Costa": TAG_CLOTH_TRIM,
        "Selva": TAG_SKIN,
        "Mar": TAG_SKIN,
        "guardian": TAG_STONE,
        "warrior": TAG_METAL,
        "priest": TAG_CLOTH_TRIM,
        "murmullo": TAG_CHITIN,
        "dummy": TAG_WOOD_LEATHER,
        "kay": TAG_METAL,
        "uku": TAG_GLOW,
    }[variant]
    hand_tag = TAG_BEAK_HORN if variant == "murmullo" else (skin_or_stone if variant not in ("kay",) else TAG_METAL)

    arm_Specs = (
        # (patch, sign_x, b_upper, b_fore, b_hand)
        (grid["left"][2, :], -1.0, BONE_ARM_R, BONE_FORE_R, BONE_HAND_R),
        (grid["right"][2, :], 1.0, BONE_ARM_L, BONE_FORE_L, BONE_HAND_L),
    )
    pivots_arm: dict[str, tuple[float, float, float]] = {}
    for patch, sx, b_up, b_fo, b_ha in arm_Specs:
        sh_px = sx * (sh_w * 0.96)
        el_px = sx * (sh_w + 0.14)
        el_py = sh_y - 0.24
        el_pz = hunch * 0.6 + 0.015
        wr_px = sx * (sh_w + 0.24)
        wr_py = el_py - 0.22
        wr_pz = el_pz + 0.035
        ha_px = sx * (sh_w + 0.28)
        ha_py = wr_py - 0.085
        ha_pz = wr_pz + 0.020

        side_lbl = "r" if sx < 0 else "l"
        pivots_arm[f"sh_{side_lbl}"] = (sh_px, sh_y, hunch * 0.75)
        pivots_arm[f"el_{side_lbl}"] = (el_px, el_py, el_pz)
        pivots_arm[f"wr_{side_lbl}"] = (wr_px, wr_py, wr_pz)
        pivots_arm[f"palm_{side_lbl}"] = (ha_px, ha_py, ha_pz)

        steps_arm = [
            # Deltoides (puente hombro -> brazo)
            ((sx * (sh_w + 0.045), sh_y - 0.04, hunch * 0.72), (arm_r * 1.12, arm_r * 1.18), upper_arm_tag, b_up, 0.75),
            # Bíceps medio
            ((sx * (sh_w + 0.10), sh_y - 0.15, el_pz * 0.6), (arm_r * 0.96, arm_r * 1.00), upper_arm_tag, b_up, 0.92),
            # Codo (loop 1: superior, loop 2: articulación, loop 3: antebrazo alto)
            ((el_px, el_py, el_pz), (arm_r * 0.84, arm_r * 0.86), upper_arm_tag, b_up, 0.95),
            ((sx * (sh_w + 0.175), el_py - 0.07, el_pz + 0.01), (arm_r * 0.90, arm_r * 0.92), fore_arm_tag, b_fo, 0.95),
            # Antebrazo bajo -> muñeca
            ((wr_px, wr_py, wr_pz), (arm_r * 0.68, arm_r * 0.72), fore_arm_tag, b_fo, 0.95),
            # Mano / guantelete esculpido
            ((ha_px, ha_py, ha_pz), (arm_r * 0.52, arm_r * 0.78), hand_tag, b_ha, 0.85),
        ]
        b.extrude_limb_chain(patch, steps_arm, cap_tag=hand_tag, frame_up=(0.0, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Piernas continuas desde pelvis (separadas por el puente pélvico central col=1)
    # ------------------------------------------------------------------
    thigh_tag = pelvis_tag if variant not in ("Costa",) else TAG_CLOTH_SECOND
    shin_tag = {
        "Wayna": TAG_SKIN,
        "Sierra": TAG_STONE,
        "Costa": TAG_CLOTH_SECOND,
        "Selva": TAG_CLOTH_TRIM,
        "Mar": TAG_CLOTH_SECOND,
        "guardian": TAG_STONE,
        "warrior": TAG_METAL,
        "priest": TAG_DARK_CORRUPT,
        "murmullo": TAG_CHITIN,
        "dummy": TAG_WOOD_LEATHER,
        "kay": TAG_STONE,
        "uku": TAG_CHITIN,
    }[variant]
    foot_tag = TAG_WOOD_LEATHER if variant in ("Wayna", "Sierra", "Costa", "Selva", "Mar", "dummy") else shin_tag

    leg_specs = (
        (grid["bottom"][0, :], -1.0, BONE_THIGH_R, BONE_SHIN_R),
        (grid["bottom"][2, :], 1.0, BONE_THIGH_L, BONE_SHIN_L),
    )
    pivots_leg: dict[str, tuple[float, float, float]] = {}
    for patch, sx, b_th, b_sh in leg_specs:
        hx = sx * (hp_w * 0.62)
        knee_y = hip_y * 0.53
        ankle_y = 0.085
        side_lbl = "r" if sx < 0 else "l"
        pivots_leg[f"hip_{side_lbl}"] = (hx, hip_y, 0.0)
        pivots_leg[f"knee_{side_lbl}"] = (hx, knee_y, 0.015)

        steps_leg = [
            # Muslo alto (cadera continua)
            ((hx, hip_y - 0.11, 0.0), (leg_r * 1.12, leg_r * 1.16), thigh_tag, b_th, 0.78),
            # Muslo medio
            ((hx, (hip_y + knee_y) * 0.48, 0.008), (leg_r * 0.96, leg_r * 1.00), thigh_tag, b_th, 0.92),
            # Rodilla (3 anillos suaves)
            ((hx, knee_y, 0.018), (leg_r * 0.82, leg_r * 0.85), thigh_tag, b_th, 0.95),
            ((hx, knee_y - 0.10, 0.005), (leg_r * 0.86, leg_r * 0.90), shin_tag, b_sh, 0.95),
            # Tobillo
            ((hx, ankle_y, -0.008), (leg_r * 0.62, leg_r * 0.66), shin_tag, b_sh, 0.95),
            # Talón/planta a Y=0.02
            ((hx, 0.028, 0.035), (leg_r * 0.68, leg_r * 0.95), foot_tag, b_sh, 0.75),
        ]
        foot_cap = b.extrude_limb_chain(patch, steps_leg, cap_tag=foot_tag, frame_up=(0.0, 0.0, 1.0))
        # Extruir empeine/puntera hacia +Z para formar pie/sandalia anatómica apoyada en Y=0
        b.extrude_faces(
            foot_cap,
            target_center=(hx, 0.024, 0.125),
            radii=(leg_r * 0.62, 0.026),
            roundness=0.65,
            frame_up=(0.0, 1.0, 0.0),
            side_tag=foot_tag,
            cap_tag=foot_tag,
            bone=b_sh,
            crease_ring=0.45,
        )

    # Apoyar exactamente la suela mínima en Y = 0.0
    compiled = compile_skinned_manifold(b, num_bones=NUM_HUMANOID_BONES, subdiv_levels=subdiv_levels, diffusion_iters=5)
    min_y = float(compiled.positions[:, 1].min())
    compiled.positions[:, 1] -= min_y

    bind_pivots = (
        (0.0, hip_y - min_y, 0.0),                                   # 0: BONE_PELVIS
        (0.0, waist_y - min_y, 0.0),                                 # 1: BONE_TORSO
        (0.0, neck_y - min_y, hunch * 1.10),                         # 2: BONE_HEAD
        (pivots_arm["sh_l"][0], pivots_arm["sh_l"][1] - min_y, pivots_arm["sh_l"][2]),  # 3: BONE_ARM_L (+X)
        (pivots_arm["el_l"][0], pivots_arm["el_l"][1] - min_y, pivots_arm["el_l"][2]),  # 4: BONE_FORE_L
        (pivots_arm["sh_r"][0], pivots_arm["sh_r"][1] - min_y, pivots_arm["sh_r"][2]),  # 5: BONE_ARM_R (-X)
        (pivots_arm["el_r"][0], pivots_arm["el_r"][1] - min_y, pivots_arm["el_r"][2]),  # 6: BONE_FORE_R
        (pivots_leg["hip_l"][0], pivots_leg["hip_l"][1] - min_y, 0.0),                  # 7: BONE_THIGH_L (+X)
        (pivots_leg["knee_l"][0], pivots_leg["knee_l"][1] - min_y, 0.015),              # 8: BONE_SHIN_L
        (pivots_leg["hip_r"][0], pivots_leg["hip_r"][1] - min_y, 0.0),                  # 9: BONE_THIGH_R (-X)
        (pivots_leg["knee_r"][0], pivots_leg["knee_r"][1] - min_y, 0.015),              # 10: BONE_SHIN_R
        (pivots_arm["wr_l"][0], pivots_arm["wr_l"][1] - min_y, pivots_arm["wr_l"][2]),  # 11: BONE_HAND_L
        (pivots_arm["wr_r"][0], pivots_arm["wr_r"][1] - min_y, pivots_arm["wr_r"][2]),  # 12: BONE_HAND_R
        (extra_pivot[0], extra_pivot[1] - min_y, extra_pivot[2]),                       # 13: BONE_EXTRA
    )

    sockets = {
        "hand_r": (BONE_HAND_R, (0.0, -0.055, 0.025)),
        "hand_l": (BONE_HAND_L, (0.0, -0.055, 0.025)),
        "back_holster": (BONE_TORSO, (0.04, 0.16, -dep * 1.18)),
        "hip_holster": (BONE_PELVIS, (hp_w * 0.95, -0.04, -0.02)),
        "mouth": (BONE_HEAD, (0.0, 0.025, head_r * 0.72)),
        "chest": (BONE_TORSO, (0.0, 0.14, dep * 1.05)),
    }

    gpu_mesh = SkinnedGpuMesh(
        compiled.positions,
        compiled.normals,
        compiled.uvs,
        compiled.bone_indices,
        compiled.bone_weights,
        compiled.indices,
    )
    return RiggedEntityModel("humanoid", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# 2. Constructor continuo de voladores: Cóndor, Colibrí, Halcón y Ch'iñi (murciélago)
# ==============================================================================
def _build_flyer_rig(kind: str) -> RiggedEntityModel:
    """Construye aves sagradas/rapaces o quiróptero corrupto (chini) de una sola pieza continua."""
    b = QuadMeshBuilder()
    is_bat = kind == "chini"
    is_hummingbird = kind == "colibri"
    is_condor = kind == "condor"

    bx = 0.14 if is_hummingbird else (0.19 if is_bat else 0.22)
    by = 0.13 if is_hummingbird else (0.17 if is_bat else 0.18)
    bz = 0.22 if is_hummingbird else (0.24 if is_bat else 0.34)
    body_tag = TAG_FUR if is_bat else TAG_FEATHER

    grid = b.add_grid_box(
        [-bx, -bx * 0.35, bx * 0.35, bx],
        [-by, 0.0, by],
        [-bz, 0.0, bz],
        tag=body_tag,
        bone=FLY_BODY,
    )

    # Pecho aquillado aerodinámico
    b.scale_and_offset_face_verts(grid["front"], scale=(0.82, 0.85, 1.0), offset=(0.0, 0.02, 0.04))
    b.scale_and_offset_face_verts(grid["back"], scale=(0.72, 0.68, 1.0), offset=(0.0, 0.01, -0.03))

    # Cuello -> Cabeza -> Pico o Fauces/Orejas de murciélago
    neck_patch = [grid["front"][1, 1], grid["front"][1, 0]]
    ruff_tag = TAG_CLOTH_TRIM if is_condor else body_tag  # Gola blanca andina en el Cóndor
    head_z = bz + (0.10 if is_bat else 0.15)
    head_y = 0.08 if not is_bat else 0.05
    n_cap = b.extrude_faces(
        neck_patch,
        target_center=(0.0, head_y * 0.6, bz + 0.06),
        radii=(bx * 0.58 if is_condor else bx * 0.45, by * 0.58),
        roundness=0.88,
        side_tag=ruff_tag,
        cap_tag=body_tag,
        bone=FLY_HEAD,
    )
    q_pre_h = len(b.quads)
    h_cap = b.extrude_faces(
        n_cap,
        target_center=(0.0, head_y + 0.03, head_z + 0.07),
        radii=(bx * 0.48, by * 0.54),
        roundness=0.85,
        side_tag=TAG_FACE,
        cap_tag=TAG_FACE,
        bone=FLY_HEAD,
    )
    h_sides = list(range(q_pre_h, len(b.quads)))

    if is_bat:
        # Hocico corto con colmillos + dos grandes orejas puntiagudas de murciélago
        b.extrude_faces(
            h_cap,
            target_center=(0.0, head_y + 0.01, head_z + 0.16),
            radii=(0.055, 0.045),
            roundness=0.7,
            side_tag=TAG_FACE,
            cap_tag=TAG_BEAK_HORN,
            bone=FLY_CREST,
            crease_ring=0.45,
        )
        for sf in h_sides:
            _, nrm = b.patch_centroid_and_normal([sf])
            if abs(nrm[0]) > 0.45 and nrm[1] > -0.2:
                sx = -1.0 if nrm[0] < 0 else 1.0
                ear1 = b.extrude_faces(
                    [sf],
                    offset=(sx * 0.08, 0.14, 0.01),
                    scale=(0.55, 0.85, 0.45),
                    side_tag=TAG_DARK_CORRUPT,
                    cap_tag=TAG_GLOW,
                    bone=FLY_CREST,
                    crease_ring=0.45,
                )
                b.extrude_faces(
                    ear1,
                    offset=(sx * 0.04, 0.11, -0.01),
                    scale=(0.25, 0.35, 0.25),
                    side_tag=TAG_GLOW,
                    cap_tag=TAG_GLOW,
                    bone=FLY_CREST,
                    crease_ring=0.6,
                )
    else:
        # Pico diferenciado: aguja larga (colibrí), ganchudo con cresta (cóndor) o filo de obsidiana (hawk)
        beak_len = 0.36 if is_hummingbird else (0.19 if is_condor else 0.17)
        beak_drop = -0.01 if is_hummingbird else -0.045
        beak_r = 0.016 if is_hummingbird else 0.036
        b1 = b.extrude_faces(
            h_cap,
            target_center=(0.0, head_y + 0.02, head_z + 0.07 + beak_len * 0.55),
            radii=(beak_r * 1.4, beak_r * 1.5),
            roundness=0.8,
            side_tag=TAG_BEAK_HORN,
            cap_tag=TAG_BEAK_HORN,
            bone=FLY_HEAD,
            crease_ring=0.45,
        )
        b.extrude_faces(
            b1,
            target_center=(0.0, head_y + beak_drop, head_z + 0.07 + beak_len),
            radii=(beak_r * 0.35, beak_r * 0.40),
            roundness=0.8,
            side_tag=TAG_BEAK_HORN,
            cap_tag=TAG_BEAK_HORN,
            bone=FLY_HEAD,
            crease_ring=0.6,
        )
        # Cresta caruncular en Cóndor o cresta de obsidiana en Halcón
        if not is_hummingbird:
            for sf in h_sides:
                _, nrm = b.patch_centroid_and_normal([sf])
                if nrm[1] > 0.55:
                    b.extrude_faces(
                        [sf],
                        offset=(0.0, 0.065, -0.03 if kind == "hawk" else 0.02),
                        scale=(0.45, 0.8, 0.9),
                        side_tag=TAG_GLOW if kind == "hawk" else TAG_CLOTH_MAIN,
                        cap_tag=TAG_CHITIN if kind == "hawk" else TAG_CLOTH_MAIN,
                        bone=FLY_CREST,
                        crease_ring=0.5,
                    )
                    break

    # Cola diferenciada: ahorquillada doble (colibrí), abanico real (cóndor/hawk) o membrana corta (chini)
    if is_hummingbird:
        for col_i, sx in ((0, -1.0), (2, 1.0)):
            tc = b.extrude_faces(
                [grid["back"][col_i, 1]],
                offset=(sx * 0.06, 0.02, -0.26),
                scale=(0.55, 0.35, 1.0),
                side_tag=TAG_FEATHER,
                cap_tag=TAG_GLOW,
                bone=FLY_TAIL,
                crease_ring=0.45,
            )
            b.extrude_faces(
                tc,
                offset=(sx * 0.04, 0.03, -0.18),
                scale=(0.35, 0.25, 1.0),
                side_tag=TAG_GLOW,
                cap_tag=TAG_GLOW,
                bone=FLY_TAIL,
            )
    else:
        tail_len = 0.14 if is_bat else (0.38 if is_condor else 0.32)
        tail_flare = 0.85 if is_bat else (1.65 if is_condor else 1.25)
        b.extrude_faces(
            list(grid["back"][:, 1]),
            offset=(0.0, 0.02, -tail_len),
            scale=(tail_flare, 0.28, 1.0),
            side_tag=TAG_DARK_CORRUPT if is_bat else TAG_FEATHER,
            cap_tag=TAG_GLOW if is_condor else TAG_CHITIN,
            bone=FLY_TAIL,
            crease_ring=0.5,
        )

    # Alas continuas bi-articuladas (sin huecos en hombro ni codo alar)
    span_in = 0.26 if is_hummingbird else (0.52 if is_condor else 0.44)
    span_out = 0.34 if is_hummingbird else (0.64 if is_condor else 0.54)
    chord_in = 0.13 if is_hummingbird else (0.24 if is_condor else 0.21)
    wing_tag = TAG_DARK_CORRUPT if is_bat else TAG_FEATHER
    tip_tag = TAG_GLOW if kind in ("condor", "hawk", "colibri") else TAG_CHITIN

    for side_faces, sx, b_w1, b_w2 in (
        (grid["left"][1, :], -1.0, FLY_WING_R1, FLY_WING_R2),
        (grid["right"][1, :], 1.0, FLY_WING_L1, FLY_WING_L2),
    ):
        w1 = b.extrude_faces(
            side_faces,
            target_center=(sx * (bx + span_in), 0.04, 0.03),
            scale=(1.0, 0.26, chord_in / max(bz, 0.1)),
            side_tag=wing_tag,
            cap_tag=wing_tag,
            bone=b_w1,
            crease_ring=0.35,
        )
        sweep_z = -0.14 if kind in ("hawk", "colibri") else (-0.06 if is_bat else -0.04)
        w2 = b.extrude_faces(
            w1,
            target_center=(sx * (bx + span_in + span_out * 0.62), 0.03, sweep_z),
            scale=(1.0, 0.72, 0.88),
            side_tag=wing_tag,
            cap_tag=tip_tag,
            bone=b_w2,
            crease_ring=0.40,
        )
        b.extrude_faces(
            w2,
            target_center=(sx * (bx + span_in + span_out), 0.01, sweep_z - 0.10),
            scale=(1.0, 0.45, 0.42),
            side_tag=tip_tag,
            cap_tag=tip_tag,
            bone=b_w2,
            crease_ring=0.55,
        )

    # Garras inferiores recogidas
    for col_i, sx, b_lg in ((0, -1.0, FLY_LEG_R), (2, 1.0, FLY_LEG_L)):
        b.extrude_faces(
            [grid["bottom"][col_i, 0]],
            offset=(sx * 0.02, -0.13, -0.04),
            radii=(0.028, 0.032),
            roundness=0.85,
            side_tag=TAG_BEAK_HORN,
            cap_tag=TAG_BEAK_HORN,
            bone=b_lg,
        )

    compiled = compile_skinned_manifold(b, num_bones=NUM_FLYER_BONES, subdiv_levels=2, diffusion_iters=4)
    bind_pivots = (
        (0.0, 0.0, 0.0),                         # 0: FLY_BODY
        (0.0, head_y * 0.5, bz * 0.85),          # 1: FLY_HEAD
        (0.0, 0.01, -bz * 0.90),                 # 2: FLY_TAIL
        (-(bx * 0.92), 0.03, 0.02),              # 3: FLY_WING_R1 (-X)
        (-(bx + span_in), 0.04, 0.02),           # 4: FLY_WING_R2 (-X)
        (bx * 0.92, 0.03, 0.02),                 # 5: FLY_WING_L1 (+X)
        (bx + span_in, 0.04, 0.02),              # 6: FLY_WING_L2 (+X)
        (-bx * 0.55, -by * 0.85, -0.04),         # 7: FLY_LEG_R
        (bx * 0.55, -by * 0.85, -0.04),          # 8: FLY_LEG_L
        (0.0, head_y + 0.04, head_z + 0.05),     # 9: FLY_CREST
    )
    sockets = {
        "mouth": (FLY_HEAD, (0.0, 0.0, 0.22)),
        "chest": (FLY_BODY, (0.0, 0.0, bz)),
    }
    gpu_mesh = SkinnedGpuMesh(
        compiled.positions, compiled.normals, compiled.uvs, compiled.bone_indices, compiled.bone_weights, compiled.indices
    )
    return RiggedEntityModel("flyer", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# 3. Constructor continuo de cuadrúpedos: Zorro Andino, Llama Solar y Puma Ancestral
# ==============================================================================
def _build_quadruped_rig(kind: str) -> RiggedEntityModel:
    """Construye cánido (zorro), camélido (llama) o gran felino mítico (puma) continuo."""
    b = QuadMeshBuilder()
    is_llama = kind == "llama"
    is_puma = kind == "puma"

    # Dimensiones normalizadas respecto a altura ~1.0..1.35 (se escalan limpio por c.scale / boss.scale)
    if is_puma:
        bx, by_lo, by_hi, bz = 0.20, 0.40, 0.72, 0.50
        leg_r = 0.095
    elif is_llama:
        bx, by_lo, by_hi, bz = 0.19, 0.52, 0.84, 0.44
        leg_r = 0.068
    else:  # zorro
        bx, by_lo, by_hi, bz = 0.15, 0.32, 0.55, 0.40
        leg_r = 0.058

    fur_tag = TAG_FUR
    trim_tag = TAG_CLOTH_TRIM if is_llama else (TAG_GLOW if is_puma else TAG_CLOTH_SECOND)

    # Tronco 3x2x3 a lo largo de Z (ancas -Z, lomo medio, pecho/escápulas +Z)
    grid = b.add_grid_box(
        [-bx, -bx * 0.32, bx * 0.32, bx],
        [by_lo, (by_lo + by_hi) * 0.52, by_hi],
        [-bz, -bz * 0.28, bz * 0.28, bz],
        tag=fur_tag,
        bone=QUAD_SPINE,
    )
    vg = grid["verts"]

    # Esculpir cintura felina/cánida y escápulas potentes
    for ix in range(4):
        for iy in range(3):
            # Ancas (iz=0,1 -> QUAD_PELVIS)
            for iz in range(4):
                vid = vg[ix, iy, iz]
                if vid < 0:
                    continue
                if iz == 1:  # Cintura abdominal más esbelta
                    b.verts[vid][0] *= 0.84
                    if iy == 0:
                        b.verts[vid][1] += 0.045 if not is_llama else 0.02
                elif iz == 2 and is_puma:  # Pecho profundo de puma
                    b.verts[vid][0] *= 1.10
                    if iy == 2:
                        b.verts[vid][1] += 0.035

    # Asignar mitad trasera del tronco a QUAD_PELVIS y manta solar en Llama
    for f_arr in (grid["top"], grid["bottom"]):
        for ix in range(3):
            b.quad_bones[f_arr[ix, 0]] = QUAD_PELVIS
            if is_llama and f_arr is grid["top"] and ix in (0, 1, 2):
                b.quad_tags[f_arr[ix, 1]] = TAG_PONCHO
    for side_arr in (grid["left"], grid["right"]):
        for iy in range(2):
            b.quad_bones[side_arr[iy, 0]] = QUAD_PELVIS
            if is_llama and iy == 1:
                b.quad_tags[side_arr[iy, 1]] = TAG_CLOTH_TRIM
            elif is_puma and iy == 1:
                b.quad_tags[side_arr[iy, 1]] = TAG_GLOW
    for ix in range(3):
        for iy in range(2):
            b.quad_bones[grid["back"][ix, iy]] = QUAD_PELVIS

    # Cuello -> Cráneo -> Hocico + Mandíbula inferior + Orejas características
    neck_patch = [grid["top"][1, 2]] if is_llama else [grid["front"][1, 1], grid["top"][1, 2]]
    if is_llama:
        neck_mid = (0.0, by_hi + 0.26, bz * 0.78)
        head_pos = (0.0, by_hi + 0.46, bz * 0.96)
        snout_pos = (0.0, by_hi + 0.44, bz * 0.96 + 0.21)
        hr = (0.115, 0.125)
    elif is_puma:
        neck_mid = (0.0, by_hi + 0.05, bz + 0.08)
        head_pos = (0.0, by_hi + 0.10, bz + 0.22)
        snout_pos = (0.0, by_hi + 0.05, bz + 0.42)
        hr = (0.205, 0.185)
    else:  # zorro
        neck_mid = (0.0, by_hi + 0.05, bz + 0.06)
        head_pos = (0.0, by_hi + 0.10, bz + 0.17)
        snout_pos = (0.0, by_hi + 0.06, bz + 0.37)
        hr = (0.125, 0.115)

    n_cap = b.extrude_faces(
        neck_patch,
        target_center=neck_mid,
        radii=(hr[0] * 0.85, hr[1] * 0.90),
        roundness=0.82,
        side_tag=TAG_CLOTH_TRIM if is_llama else fur_tag,
        cap_tag=fur_tag,
        bone=QUAD_NECK,
    )
    q_pre_skull = len(b.quads)
    skull_cap = b.extrude_faces(
        n_cap,
        target_center=head_pos,
        radii=hr,
        roundness=0.80,
        side_tag=TAG_FACE,
        cap_tag=TAG_FACE,
        bone=QUAD_HEAD,
    )
    skull_sides = list(range(q_pre_skull, len(b.quads)))

    # Hocico superior
    snout_r = (0.095, 0.068) if is_puma else ((0.052, 0.055) if is_llama else (0.036, 0.034))
    b.extrude_faces(
        skull_cap,
        target_center=snout_pos,
        radii=snout_r,
        roundness=0.72,
        side_tag=TAG_FACE,
        cap_tag=TAG_WOOD_LEATHER,
        bone=QUAD_HEAD,
        crease_ring=0.40,
    )

    # Mandíbula inferior articulada (especialmente feroz con colmillos en el Puma) y orejas
    for sf in skull_sides:
        _, nrm = b.patch_centroid_and_normal([sf])
        if nrm[1] < -0.55 and is_puma:
            b.extrude_faces(
                [sf],
                target_center=(0.0, head_pos[1] - 0.11, head_pos[2] + 0.14),
                radii=(0.078, 0.042),
                roundness=0.75,
                side_tag=TAG_BEAK_HORN,
                cap_tag=TAG_BEAK_HORN,
                bone=QUAD_JAW,
                crease_ring=0.50,
            )
        elif abs(nrm[0]) > 0.38 and nrm[1] > 0.25:
            sx = -1.0 if nrm[0] < 0 else 1.0
            if is_llama:
                ear_off = (sx * 0.05, 0.22, -0.02)
                ear_sc = (0.45, 0.85, 0.48)
            elif is_puma:
                ear_off = (sx * 0.09, 0.125, -0.05)
                ear_sc = (0.58, 0.62, 0.58)
            else:  # zorro: orejas grandes puntiagudas
                ear_off = (sx * 0.075, 0.185, -0.01)
                ear_sc = (0.48, 0.82, 0.46)
            b.extrude_faces(
                [sf],
                offset=ear_off,
                scale=ear_sc,
                side_tag=fur_tag,
                cap_tag=trim_tag,
                bone=QUAD_HEAD,
                crease_ring=0.45,
            )

    # Cola articulada de 2 huesos (frondosa en Zorro, látigo felino en Puma, corta lanuda en Llama)
    tail_patch = [grid["back"][1, 1]]
    if is_zorro := (kind == "zorro"):
        t1_pos = (0.0, by_hi - 0.02, -bz - 0.20)
        t2_pos = (0.0, by_lo + 0.06, -bz - 0.42)
        t1_r, t2_r = (0.095, 0.095), (0.032, 0.032)
    elif is_puma:
        t1_pos = (0.0, by_hi - 0.06, -bz - 0.28)
        t2_pos = (0.0, by_lo + 0.08, -bz - 0.58)
        t1_r, t2_r = (0.055, 0.055), (0.036, 0.036)
    else:
        t1_pos = (0.0, by_hi - 0.05, -bz - 0.10)
        t2_pos = (0.0, by_hi - 0.16, -bz - 0.16)
        t1_r, t2_r = (0.052, 0.052), (0.035, 0.035)
    t1_c = b.extrude_faces(
        tail_patch, target_center=t1_pos, radii=t1_r, roundness=0.9, side_tag=fur_tag, cap_tag=fur_tag, bone=QUAD_TAIL_1
    )
    b.extrude_faces(
        t1_c,
        target_center=t2_pos,
        radii=t2_r,
        roundness=0.9,
        side_tag=fur_tag,
        cap_tag=TAG_CLOTH_TRIM if is_zorro else fur_tag,
        bone=QUAD_TAIL_2,
    )

    # 4 Patas articuladas continuas (hombro/anca -> rodilla/corvejón -> zarpa/pezuña)
    paw_tag = TAG_BEAK_HORN if is_puma else TAG_WOOD_LEATHER
    leg_defs = (
        # (patch, sx, z_base, b_up, b_lo, key_prefix)
        ([grid["bottom"][0, 2]], -1.0, bz * 0.64, QUAD_FR_UPPER, QUAD_FR_LOWER, "fr"),
        ([grid["bottom"][2, 2]], 1.0, bz * 0.64, QUAD_FL_UPPER, QUAD_FL_LOWER, "fl"),
        ([grid["bottom"][0, 0]], -1.0, -bz * 0.64, QUAD_BR_UPPER, QUAD_BR_LOWER, "br"),
        ([grid["bottom"][2, 0]], 1.0, -bz * 0.64, QUAD_BL_UPPER, QUAD_BL_LOWER, "bl"),
    )
    leg_pivs: dict[str, tuple[float, float, float]] = {}
    for patch, sx, zb, b_up, b_lo, kp in leg_defs:
        lx = sx * (bx * 0.68)
        mid_y = by_lo * 0.52
        z_knee = zb + (-0.03 if zb < 0 else 0.02)
        leg_pivs[f"{kp}_up"] = (lx, by_lo, zb)
        leg_pivs[f"{kp}_lo"] = (lx, mid_y, z_knee)

        steps_qleg = [
            ((lx, by_lo - 0.08, zb), (leg_r * 1.15, leg_r * 1.25), fur_tag, b_up, 0.82),
            ((lx, mid_y, z_knee), (leg_r * 0.85, leg_r * 0.90), fur_tag, b_up, 0.95),
            ((lx, mid_y * 0.45, zb), (leg_r * 0.68, leg_r * 0.72), fur_tag, b_lo, 0.95),
            ((lx, 0.032, zb + 0.02), (leg_r * 0.78, leg_r * 0.95), paw_tag, b_lo, 0.80),
        ]
        p_cap = b.extrude_limb_chain(patch, steps_qleg, cap_tag=paw_tag, frame_up=(0.0, 0.0, 1.0))
        b.extrude_faces(
            p_cap,
            target_center=(lx, 0.024, zb + (0.11 if is_puma else 0.075)),
            radii=(leg_r * (0.88 if is_puma else 0.65), 0.026),
            roundness=0.65,
            frame_up=(0.0, 1.0, 0.0),
            side_tag=paw_tag,
            cap_tag=paw_tag,
            bone=b_lo,
            crease_ring=0.45,
        )

    compiled = compile_skinned_manifold(b, num_bones=NUM_QUAD_BONES, subdiv_levels=2, diffusion_iters=5)
    min_y = float(compiled.positions[:, 1].min())
    compiled.positions[:, 1] -= min_y

    bind_pivots = (
        (0.0, (by_lo + by_hi) * 0.5 - min_y, -bz * 0.45),     # 0: QUAD_PELVIS
        (0.0, (by_lo + by_hi) * 0.5 - min_y, bz * 0.30),      # 1: QUAD_SPINE
        (0.0, neck_mid[1] - 0.06 - min_y, bz * 0.72),         # 2: QUAD_NECK
        (0.0, head_pos[1] - min_y, head_pos[2] - 0.04),       # 3: QUAD_HEAD
        (0.0, head_pos[1] - 0.06 - min_y, head_pos[2] + 0.02),# 4: QUAD_JAW
        (leg_pivs["fr_up"][0], leg_pivs["fr_up"][1] - min_y, leg_pivs["fr_up"][2]),
        (leg_pivs["fr_lo"][0], leg_pivs["fr_lo"][1] - min_y, leg_pivs["fr_lo"][2]),
        (leg_pivs["fl_up"][0], leg_pivs["fl_up"][1] - min_y, leg_pivs["fl_up"][2]),
        (leg_pivs["fl_lo"][0], leg_pivs["fl_lo"][1] - min_y, leg_pivs["fl_lo"][2]),
        (leg_pivs["br_up"][0], leg_pivs["br_up"][1] - min_y, leg_pivs["br_up"][2]),
        (leg_pivs["br_lo"][0], leg_pivs["br_lo"][1] - min_y, leg_pivs["br_lo"][2]),
        (leg_pivs["bl_up"][0], leg_pivs["bl_up"][1] - min_y, leg_pivs["bl_up"][2]),
        (leg_pivs["bl_lo"][0], leg_pivs["bl_lo"][1] - min_y, leg_pivs["bl_lo"][2]),
        (0.0, by_hi - 0.04 - min_y, -bz),                     # 13: QUAD_TAIL_1
        (t1_pos[0], t1_pos[1] - min_y, t1_pos[2]),            # 14: QUAD_TAIL_2
    )
    sockets = {
        "mouth": (QUAD_HEAD, (0.0, -0.02, 0.18)),
        "spine": (QUAD_SPINE, (0.0, (by_hi - by_lo) * 0.55, 0.0)),
    }
    gpu_mesh = SkinnedGpuMesh(
        compiled.positions, compiled.normals, compiled.uvs, compiled.bone_indices, compiled.bone_weights, compiled.indices
    )
    return RiggedEntityModel("quadruped", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# 4. Constructor continuo del Escarabajo de Basalto (Hexápodo acorazado + cuerno)
# ==============================================================================
def _build_beetle_rig() -> RiggedEntityModel:
    """Construye un coleóptero acorazado de basalto con élitros, escudo frontal, cuerno y 6 patas."""
    b = QuadMeshBuilder()
    bx, by_lo, by_hi, bz = 0.36, 0.24, 0.68, 0.48

    grid = b.add_grid_box(
        [-bx, -bx * 0.34, bx * 0.34, bx],
        [by_lo, (by_lo + by_hi) * 0.48, by_hi],
        [-bz, -bz * 0.30, bz * 0.30, bz],
        tag=TAG_CHITIN,
        bone=BTL_ABDOMEN,
    )
    vg = grid["verts"]

    # Abovedar el caparazón dorsal (élitros) y ensanchar el escudo pronoto frontal
    for ix in (1, 2):
        for iz in (1, 2):
            vid = vg[ix, 2, iz]
            if vid >= 0:
                b.verts[vid][1] += 0.12
    b.crease_face_loop(list(grid["top"].ravel()), 0.48)

    # Tercio delantero = BTL_THORAX (pronoto blindado frontal que reduce 60% el daño)
    for arr in (grid["top"], grid["bottom"]):
        for ix in range(3):
            b.quad_bones[arr[ix, 2]] = BTL_THORAX
            if arr is grid["top"]:
                b.quad_tags[arr[ix, 2]] = TAG_STONE
                b.quad_tags[arr[1, 1]] = TAG_GLOW
    for ix in range(3):
        for iy in range(2):
            b.quad_bones[grid["front"][ix, iy]] = BTL_THORAX
            b.quad_tags[grid["front"][ix, iy]] = TAG_STONE

    # Cabeza blindada + gran cuerno frontal curvo de embestida + mandíbulas laterales
    head_c = b.extrude_faces(
        [grid["front"][1, 0], grid["front"][1, 1]],
        target_center=(0.0, by_lo + 0.16, bz + 0.14),
        radii=(0.16, 0.14),
        roundness=0.72,
        side_tag=TAG_FACE,
        cap_tag=TAG_CHITIN,
        bone=BTL_HEAD_HORN,
        crease_ring=0.50,
    )
    horn1 = b.extrude_faces(
        head_c,
        target_center=(0.0, by_lo + 0.28, bz + 0.32),
        radii=(0.075, 0.085),
        roundness=0.80,
        side_tag=TAG_BEAK_HORN,
        cap_tag=TAG_GLOW,
        bone=BTL_HEAD_HORN,
        crease_ring=0.55,
    )
    b.extrude_faces(
        horn1,
        target_center=(0.0, by_hi + 0.08, bz + 0.44),
        radii=(0.025, 0.032),
        roundness=0.85,
        side_tag=TAG_GLOW,
        cap_tag=TAG_GLOW,
        bone=BTL_HEAD_HORN,
        crease_ring=0.65,
    )
    # Mandíbulas laterales
    for col_i, sx in ((0, -1.0), (2, 1.0)):
        b.extrude_faces(
            [grid["front"][col_i, 0]],
            offset=(sx * 0.04, -0.02, 0.16),
            scale=(0.45, 0.40, 0.6),
            side_tag=TAG_BEAK_HORN,
            cap_tag=TAG_BEAK_HORN,
            bone=BTL_HEAD_HORN,
            crease_ring=0.55,
        )

    # 6 patas quitinosas bi-articuladas desplegadas hacia afuera y abajo
    leg_pairs = (
        ([grid["bottom"][0, 2]], -1.0, bz * 0.56, BTL_FR1, BTL_FR2, "fr"),
        ([grid["bottom"][2, 2]], 1.0, bz * 0.56, BTL_FL1, BTL_FL2, "fl"),
        ([grid["bottom"][0, 1]], -1.0, 0.0, BTL_MR1, BTL_MR2, "mr"),
        ([grid["bottom"][2, 1]], 1.0, 0.0, BTL_ML1, BTL_ML2, "ml"),
        ([grid["bottom"][0, 0]], -1.0, -bz * 0.56, BTL_BR1, BTL_BR2, "br"),
        ([grid["bottom"][2, 0]], 1.0, -bz * 0.56, BTL_BL1, BTL_BL2, "bl"),
    )
    pivs: dict[str, tuple[float, float, float]] = {}
    for patch, sx, zb, b1, b2, kp in leg_pairs:
        hip_p = (sx * bx * 0.75, by_lo, zb)
        knee_p = (sx * (bx + 0.18), by_lo + 0.04, zb + (0.04 if zb >= 0 else -0.04))
        tip_p = (sx * (bx + 0.24), 0.02, zb + (0.06 if zb > 0.1 else (-0.06 if zb < -0.1 else 0.0)))
        pivs[f"{kp}1"] = hip_p
        pivs[f"{kp}2"] = knee_p
        c1 = b.extrude_faces(
            patch, target_center=knee_p, radii=(0.055, 0.062), roundness=0.85, side_tag=TAG_CHITIN, cap_tag=TAG_CHITIN, bone=b1, crease_ring=0.4
        )
        b.extrude_faces(
            c1, target_center=tip_p, radii=(0.024, 0.028), roundness=0.85, side_tag=TAG_BEAK_HORN, cap_tag=TAG_BEAK_HORN, bone=b2, crease_ring=0.5
        )

    compiled = compile_skinned_manifold(b, num_bones=NUM_BEETLE_BONES, subdiv_levels=2, diffusion_iters=4)
    min_y = float(compiled.positions[:, 1].min())
    compiled.positions[:, 1] -= min_y

    bind_pivots = (
        (0.0, 0.44 - min_y, -0.12),
        (0.0, 0.46 - min_y, 0.24),
        (0.0, by_lo + 0.14 - min_y, bz + 0.06),
        (pivs["fr1"][0], pivs["fr1"][1] - min_y, pivs["fr1"][2]),
        (pivs["fr2"][0], pivs["fr2"][1] - min_y, pivs["fr2"][2]),
        (pivs["fl1"][0], pivs["fl1"][1] - min_y, pivs["fl1"][2]),
        (pivs["fl2"][0], pivs["fl2"][1] - min_y, pivs["fl2"][2]),
        (pivs["mr1"][0], pivs["mr1"][1] - min_y, pivs["mr1"][2]),
        (pivs["mr2"][0], pivs["mr2"][1] - min_y, pivs["mr2"][2]),
        (pivs["ml1"][0], pivs["ml1"][1] - min_y, pivs["ml1"][2]),
        (pivs["ml2"][0], pivs["ml2"][1] - min_y, pivs["ml2"][2]),
        (pivs["br1"][0], pivs["br1"][1] - min_y, pivs["br1"][2]),
        (pivs["br2"][0], pivs["br2"][1] - min_y, pivs["br2"][2]),
        (pivs["bl1"][0], pivs["bl1"][1] - min_y, pivs["bl1"][2]),
        (pivs["bl2"][0], pivs["bl2"][1] - min_y, pivs["bl2"][2]),
    )
    sockets = {"mouth": (BTL_HEAD_HORN, (0.0, 0.12, 0.30))}
    gpu_mesh = SkinnedGpuMesh(
        compiled.positions, compiled.normals, compiled.uvs, compiled.bone_indices, compiled.bone_weights, compiled.indices
    )
    return RiggedEntityModel("beetle", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# 5. Constructor continuo de Hanan Pacha (Deidad celeste coronada con 4 alas)
# ==============================================================================
def _build_hanan_rig() -> RiggedEntityModel:
    """Construye a Hanan Pacha con torso divino dorado-celeste, corona solar y 4 alas articuladas."""
    b = QuadMeshBuilder()
    grid = b.add_grid_box(
        [-0.22, -0.08, 0.08, 0.22],
        [0.42, 0.72, 1.04, 1.24],
        [-0.14, 0.0, 0.14],
        tag=TAG_CLOTH_MAIN,
        bone=HANAN_TORSO,
    )
    # Estilizar faldón inferior celeste flotante
    f_hem = b.extrude_faces(
        list(grid["bottom"].ravel()),
        offset=(0.0, -0.36, -0.03),
        scale=(1.32, 1.0, 1.28),
        side_tag=TAG_PONCHO,
        cap_tag=TAG_CLOTH_TRIM,
        bone=HANAN_PELVIS,
        crease_ring=0.45,
    )
    b.extrude_faces(
        f_hem,
        offset=(0.0, -0.18, -0.04),
        scale=(0.55, 1.0, 0.55),
        side_tag=TAG_GLOW,
        cap_tag=TAG_METAL,
        bone=HANAN_PELVIS,
    )
    b.quad_tags[grid["front"][1, 2]] = TAG_METAL
    b.quad_tags[grid["front"][1, 1]] = TAG_GLOW

    # Cabeza divina + halo/corona radiante de 7 rayos (proporción heroica)
    n_c = b.extrude_faces(
        list(grid["top"][1, :]),
        target_center=(0.0, 1.32, 0.0),
        radii=(0.105, 0.105),
        roundness=0.88,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=TAG_SKIN,
        cap_tag=TAG_SKIN,
        bone=HANAN_HEAD,
    )
    q_h0 = len(b.quads)
    h_c = b.extrude_faces(
        n_c,
        target_center=(0.0, 1.50, 0.02),
        radii=(0.175, 0.185),
        roundness=0.85,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=TAG_SKIN,
        cap_tag=TAG_METAL,
        bone=HANAN_HEAD,
    )
    for q_i in range(q_h0, len(b.quads)):
        _, nrm = b.patch_centroid_and_normal([q_i])
        if nrm[2] > 0.45:
            b.quad_tags[q_i] = TAG_FACE
            b.quad_uv_axes[q_i] = "xy"
    b.extrude_faces(
        h_c,
        offset=(0.0, 0.24, -0.02),
        scale=(1.55, 1.0, 0.42),
        side_tag=TAG_METAL,
        cap_tag=TAG_GLOW,
        bone=HANAN_HEAD,
        crease_ring=0.65,
    )

    # Brazos divinos
    for side_p, sx, b_a, b_f in (
        (grid["left"][2, :], -1.0, HANAN_ARM_R, HANAN_FORE_R),
        (grid["right"][2, :], 1.0, HANAN_ARM_L, HANAN_FORE_L),
    ):
        a1 = b.extrude_faces(
            side_p, target_center=(sx * 0.36, 1.02, 0.02), radii=(0.062, 0.065), roundness=0.88, side_tag=TAG_SKIN, cap_tag=TAG_METAL, bone=b_a
        )
        b.extrude_faces(
            a1, target_center=(sx * 0.46, 0.76, 0.08), radii=(0.048, 0.055), roundness=0.88, side_tag=TAG_METAL, cap_tag=TAG_GLOW, bone=b_f
        )

    # 4 Alas emplumadas continuas desde la espalda (par superior majestuoso + par inferior seráfico)
    wing_defs = (
        ([grid["back"][0, 2]], -1.0, 1.15, 0.68, 0.78, 0.22, HANAN_WING_UR1, HANAN_WING_UR2),
        ([grid["back"][2, 2]], 1.0, 1.15, 0.68, 0.78, 0.22, HANAN_WING_UL1, HANAN_WING_UL2),
        ([grid["back"][0, 1]], -1.0, 0.84, 0.46, 0.54, -0.08, HANAN_WING_LR1, HANAN_WING_LR2),
        ([grid["back"][2, 1]], 1.0, 0.84, 0.46, 0.54, -0.08, HANAN_WING_LL1, HANAN_WING_LL2),
    )
    for w_patch, sx, wy, s1, s2, dy_tip, bw1, bw2 in wing_defs:
        w1 = b.extrude_faces(
            w_patch,
            target_center=(sx * (0.22 + s1), wy + dy_tip * 0.4, -0.22),
            scale=(1.0, 0.88, 0.32),
            side_tag=TAG_FEATHER,
            cap_tag=TAG_METAL,
            bone=bw1,
            crease_ring=0.40,
        )
        b.extrude_faces(
            w1,
            target_center=(sx * (0.22 + s1 + s2), wy + dy_tip, -0.34),
            scale=(1.0, 0.48, 0.45),
            side_tag=TAG_GLOW,
            cap_tag=TAG_GLOW,
            bone=bw2,
            crease_ring=0.55,
        )

    compiled = compile_skinned_manifold(b, num_bones=NUM_HANAN_BONES, subdiv_levels=2, diffusion_iters=4)
    bind_pivots = (
        (0.0, 0.42, 0.0),          # 0: HANAN_PELVIS
        (0.0, 0.72, 0.0),          # 1: HANAN_TORSO
        (0.0, 1.28, 0.0),          # 2: HANAN_HEAD
        (-0.22, 1.14, 0.0),        # 3: HANAN_ARM_R
        (-0.36, 1.02, 0.02),       # 4: HANAN_FORE_R
        (0.22, 1.14, 0.0),         # 5: HANAN_ARM_L
        (0.36, 1.02, 0.02),        # 6: HANAN_FORE_L
        (-0.18, 1.14, -0.14),      # 7: HANAN_WING_UR1
        (-0.90, 1.23, -0.22),      # 8: HANAN_WING_UR2
        (0.18, 1.14, -0.14),       # 9: HANAN_WING_UL1
        (0.90, 1.23, -0.22),       # 10: HANAN_WING_UL2
        (-0.18, 0.86, -0.14),      # 11: HANAN_WING_LR1
        (-0.68, 0.80, -0.22),      # 12: HANAN_WING_LR2
        (0.18, 0.86, -0.14),       # 13: HANAN_WING_LL1
        (0.68, 0.80, -0.22),       # 14: HANAN_WING_LL2
    )
    sockets = {
        "hand_r": (HANAN_FORE_R, (-0.08, -0.22, 0.06)),
        "chest": (HANAN_TORSO, (0.0, 0.25, 0.16)),
    }
    gpu_mesh = SkinnedGpuMesh(
        compiled.positions, compiled.normals, compiled.uvs, compiled.bone_indices, compiled.bone_weights, compiled.indices
    )
    return RiggedEntityModel("hanan", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# 6. Constructor continuo del Fardo Funerario Paracas (4 huesos)
# ==============================================================================
def _build_fardo_rig() -> RiggedEntityModel:
    """Construye un fardo funerario Paracas cerrado con amarres de soga, pliegues y máscara superior."""
    b = QuadMeshBuilder()
    grid = b.add_grid_box(
        [-0.36, -0.12, 0.12, 0.36],
        [0.0, 0.38, 0.78],
        [-0.34, 0.0, 0.34],
        tag=TAG_PONCHO,
        bone=FRD_BASE,
    )
    # Abombar vientre textil y marcar estrangulamientos de soga (creases)
    b.scale_and_offset_face_verts(grid["top"], scale=(1.14, 1.0, 1.12), offset=(0.0, 0.0, 0.0))
    for side in ("front", "back", "left", "right"):
        for f_id in grid[side].ravel():
            cent, _ = b.patch_centroid_and_normal([int(f_id)])
            if cent[1] > 0.36:
                b.quad_bones[int(f_id)] = FRD_MID
                b.quad_tags[int(f_id)] = TAG_CLOTH_TRIM

    # Cuello atado con soga -> Falsa cabeza funeraria Paracas con máscara y orejeras -> Penacho
    cinch = b.extrude_faces(
        list(grid["top"].ravel()),
        target_center=(0.0, 0.94, 0.0),
        radii=(0.24, 0.22),
        roundness=0.85,
        side_tag=TAG_WOOD_LEATHER,
        cap_tag=TAG_PONCHO,
        bone=FRD_MID,
        crease_ring=0.60,
    )
    q_m0 = len(b.quads)
    mask_cap = b.extrude_faces(
        cinch,
        target_center=(0.0, 1.24, 0.02),
        radii=(0.20, 0.19),
        roundness=0.78,
        side_tag=TAG_WOOD_LEATHER,
        cap_tag=TAG_METAL,
        bone=FRD_CROWN,
    )
    for qi in range(q_m0, len(b.quads)):
        _, nrm = b.patch_centroid_and_normal([qi])
        if nrm[2] > 0.48:
            b.quad_tags[qi] = TAG_FACE
            b.quad_uv_axes[qi] = "xy"
        elif abs(nrm[0]) > 0.68:
            sx = -1.0 if nrm[0] < 0 else 1.0
            b.extrude_faces(
                [qi],
                offset=(sx * 0.055, 0.0, 0.0),
                scale=(0.55, 0.55, 0.55),
                side_tag=TAG_METAL,
                cap_tag=TAG_GLOW,
                bone=FRD_CROWN,
                crease_ring=0.5,
            )
    b.extrude_faces(
        mask_cap,
        target_center=(0.0, 1.42, -0.01),
        radii=(0.11, 0.06),
        roundness=0.7,
        side_tag=TAG_FEATHER,
        cap_tag=TAG_GLOW,
        bone=FRD_CROWN,
        crease_ring=0.55,
    )

    compiled = compile_skinned_manifold(b, num_bones=NUM_FARDO_BONES, subdiv_levels=2, diffusion_iters=4)
    min_y = float(compiled.positions[:, 1].min())
    compiled.positions[:, 1] -= min_y

    bind_pivots = (
        (0.0, 0.15 - min_y, 0.0),
        (0.0, 0.58 - min_y, 0.0),
        (0.0, 1.05 - min_y, 0.0),
        (0.0, 0.45 - min_y, 0.0),
    )
    sockets = {"chest": (FRD_MID, (0.0, 0.12, 0.0))}
    gpu_mesh = SkinnedGpuMesh(
        compiled.positions, compiled.normals, compiled.uvs, compiled.bone_indices, compiled.bone_weights, compiled.indices
    )
    return RiggedEntityModel("fardo", compiled, gpu_mesh, bind_pivots, sockets)


# ==============================================================================
# Caché global perezosa de modelos riggeados y envoltorio compatible SkinnedHumanoidMesh
# ==============================================================================
_RIG_CACHE: dict[str, RiggedEntityModel] = {}


def clear_rig_cache() -> None:
    """Libera todos los meshes GPU en caché (necesario al cambiar o cerrar el contexto OpenGL)."""
    for rig in _RIG_CACHE.values():
        try:
            rig.gpu_mesh.dispose()
        except Exception:
            pass
    _RIG_CACHE.clear()


def get_rigged_entity_model(entity_key: str) -> RiggedEntityModel:
    """Obtiene o construye en milisegundos el modelo continuo riggeado de cualquiera de las 21 entidades."""
    if entity_key in _RIG_CACHE:
        return _RIG_CACHE[entity_key]

    if entity_key in ("Wayna", "Sierra", "Costa", "Selva", "Mar", "guardian", "warrior", "priest", "murmullo", "dummy", "kay", "uku"):
        rig = _build_humanoid_rig(entity_key)
    elif entity_key in ("condor", "colibri", "chini", "hawk"):
        rig = _build_flyer_rig(entity_key)
    elif entity_key in ("zorro", "llama", "puma"):
        rig = _build_quadruped_rig(entity_key)
    elif entity_key == "beetle":
        rig = _build_beetle_rig()
    elif entity_key == "hanan":
        rig = _build_hanan_rig()
    elif entity_key == "fardo":
        rig = _build_fardo_rig()
    else:
        rig = _build_humanoid_rig("Wayna")

    _RIG_CACHE[entity_key] = rig
    return rig


class SkinnedHumanoidMesh:
    """Fachada compatible que expone los atributos de bind pose y delega el dibujado al GPU."""

    def __init__(self, region_name: str = "Wayna") -> None:
        self.region_name = region_name
        self.rig = get_rigged_entity_model(region_name)
        self.bind_verts = self.rig.compiled.positions
        self.bind_norms = self.rig.compiled.normals
        self.uvs = self.rig.compiled.uvs
        self.indices = self.rig.compiled.indices
        self.b0 = np.rint(self.rig.compiled.bone_indices[:, 0]).astype(np.int32)
        self.b1 = np.rint(self.rig.compiled.bone_indices[:, 1]).astype(np.int32)
        self.w0 = self.rig.compiled.bone_weights[:, 0:1]
        self.w1 = self.rig.compiled.bone_weights[:, 1:2]

    def draw_gpu(self, shader, bone_mats: np.ndarray, model_mat: np.ndarray) -> None:
        self.rig.gpu_mesh.draw_skinned(shader, bone_mats, model_mat)

    def dispose(self) -> None:
        self.rig.gpu_mesh.dispose()


def create_lanzon_monolith_mesh() -> Mesh:
    """Monolito tallado del Lanzón de Chavín (pivote en la base Y=0, altura 3.6 u)."""
    sections = [
        (0.00, 0.42, 0.34, 0.00),
        (0.70, 0.56, 0.44, 0.20),
        (1.85, 0.62, 0.48, 0.52),
        (2.45, 0.82, 0.52, 0.70),
        (2.85, 0.48, 0.38, 0.82),
        (3.60, 0.12, 0.12, 1.00),
    ]
    verts, uvs = [], []
    for idx in range(len(sections) - 1):
        y0, wx0, wz0, v0 = sections[idx]
        y1, wx1, wz1, v1 = sections[idx + 1]
        ring0 = [(-wx0, y0, wz0), (wx0, y0, wz0), (wx0, y0, -wz0), (-wx0, y0, -wz0)]
        ring1 = [(-wx1, y1, wz1), (wx1, y1, wz1), (wx1, y1, -wz1), (-wx1, y1, -wz1)]
        for side in range(4):
            nxt = (side + 1) % 4
            p00, p10 = ring0[side], ring0[nxt]
            p11, p01 = ring1[nxt], ring1[side]
            u0, u1 = side * 0.25, (side + 1) * 0.25
            verts.extend([p00, p10, p11, p00, p11, p01])
            uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v0), (u1, v1), (u0, v1)])
    _, wxt, wzt, _ = sections[-1]
    yt = sections[-1][0]
    top_r = [(-wxt, yt, wzt), (wxt, yt, wzt), (wxt, yt, -wzt), (-wxt, yt, -wzt)]
    verts.extend([top_r[0], top_r[1], top_r[2], top_r[0], top_r[2], top_r[3]])
    uvs.extend([(0.4, 0.95), (0.6, 0.95), (0.6, 1.0), (0.4, 0.95), (0.6, 1.0), (0.4, 1.0)])

    v_arr = np.array(verts, dtype=np.float32)
    return Mesh(v_arr, _compute_smooth_face_normals(v_arr), np.array(uvs, dtype=np.float32))
