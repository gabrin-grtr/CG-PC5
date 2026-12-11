"""Modelos 3D dedicados para armas principales, secundarias [Q] y armas de criaturas/jefes."""

from __future__ import annotations
import math
import numpy as np

from .manifold_builder import (
    TAG_BEAK_HORN,
    TAG_CHITIN,
    TAG_CLOTH_MAIN,
    TAG_CLOTH_TRIM,
    TAG_DARK_CORRUPT,
    TAG_FEATHER,
    TAG_GLOW,
    TAG_METAL,
    TAG_PONCHO,
    TAG_STONE,
    TAG_WOOD_LEATHER,
    QuadMeshBuilder,
    compile_skinned_manifold,
)
from .mesh import Mesh


def _compile_static_weapon(builder: QuadMeshBuilder, subdiv_levels: int = 1) -> Mesh:
    """Compila un QuadMeshBuilder cerrado en un Mesh estático indexado mapeado a 'weapon_atlas'."""
    comp = compile_skinned_manifold(builder, num_bones=1, subdiv_levels=subdiv_levels, diffusion_iters=1)
    return Mesh(comp.positions, comp.normals, comp.uvs, indices=comp.indices)


def _add_shaft(
    b: QuadMeshBuilder,
    y0: float,
    y1: float,
    r_grip: float,
    sections: list[tuple[float, float, float, int, float]],
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Construye un asta base cerrada y extruye secciones sucesivas hacia +Y."""
    base = b.add_grid_box(
        [-r_grip, r_grip],
        [y0, y1],
        [-r_grip, r_grip],
        tag=TAG_CLOTH_TRIM,
        bone=0,
    )
    cap = list(base["top"].ravel())
    for y_t, rx, rz, tag, crease in sections:
        cap = b.extrude_faces(
            cap,
            target_center=(0.0, y_t, 0.0),
            radii=(rx, rz),
            roundness=0.82,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=tag,
            cap_tag=tag,
            bone=0,
            crease_ring=crease,
        )
    return base, cap


def create_primary_weapon_mesh(region_name: str) -> Mesh:
    """Construye el arma principal 3D de cada Chaski con pivote en empuñadura (0,0,0) hacia +Y."""
    b = QuadMeshBuilder()

    if region_name == "Sierra":
        # Gran Hacha-Maza Tumi Ceremonial: asta reforzada + contrapeso de granito + media luna Tumi de bronce
        _, cap = _add_shaft(
            b,
            -0.16,
            0.14,
            0.026,
            [
                (0.46, 0.026, 0.028, TAG_WOOD_LEATHER, 0.0),
                (0.68, 0.036, 0.038, TAG_METAL, 0.45),
            ],
        )
        q0 = len(b.quads)
        head_c = b.extrude_faces(
            cap,
            target_center=(0.0, 0.88, 0.0),
            radii=(0.068, 0.095),
            roundness=0.35,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=TAG_STONE,
            cap_tag=TAG_GLOW,
            bone=0,
            crease_ring=0.55,
        )
        head_sides = list(range(q0, len(b.quads)))
        for sfi in head_sides:
            _, nrm = b.patch_centroid_and_normal([sfi])
            if nrm[2] > 0.55:  # Hoja Tumi semicircular hacia +Z (frente del golpe)
                bl1 = b.extrude_faces(
                    [sfi],
                    offset=(0.0, 0.0, 0.14),
                    scale=(0.55, 1.65, 1.0),
                    side_tag=TAG_METAL,
                    cap_tag=TAG_METAL,
                    bone=0,
                    crease_ring=0.55,
                )
                b.extrude_faces(
                    bl1,
                    offset=(0.0, 0.0, 0.07),
                    scale=(0.18, 1.35, 1.0),
                    side_tag=TAG_METAL,
                    cap_tag=TAG_GLOW,
                    bone=0,
                    crease_ring=0.75,
                )
            elif nrm[2] < -0.55:  # Mazo trasero de granito Chavín
                b.extrude_faces(
                    [sfi],
                    offset=(0.0, 0.0, -0.10),
                    scale=(1.25, 1.10, 1.0),
                    side_tag=TAG_STONE,
                    cap_tag=TAG_STONE,
                    bone=0,
                    crease_ring=0.60,
                )
        b.extrude_faces(head_c, target_center=(0.0, 1.02, 0.0), radii=(0.022, 0.035), roundness=0.6, side_tag=TAG_METAL, cap_tag=TAG_METAL, bone=0)
        return _compile_static_weapon(b, subdiv_levels=1)

    if region_name == "Costa":
        # Hoja Corta Curva Paracas (cimitarra/daga solar ágil de bronce dorado)
        _, cap = _add_shaft(
            b,
            -0.09,
            0.09,
            0.019,
            [
                (0.13, 0.028, 0.068, TAG_METAL, 0.55),  # Guarda alada solar
                (0.32, 0.014, 0.048, TAG_METAL, 0.45),
            ],
        )
        c2 = b.extrude_faces(
            cap,
            target_center=(0.0, 0.50, 0.032),
            radii=(0.011, 0.044),
            roundness=0.55,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=TAG_METAL,
            cap_tag=TAG_METAL,
            bone=0,
            crease_ring=0.45,
        )
        b.extrude_faces(
            c2,
            target_center=(0.0, 0.65, 0.075),
            radii=(0.004, 0.010),
            roundness=0.6,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=TAG_GLOW,
            cap_tag=TAG_GLOW,
            bone=0,
            crease_ring=0.70,
        )
        return _compile_static_weapon(b, subdiv_levels=1)

    if region_name == "Selva":
        # Daga Ritual Amazónica: empuñadura de chonta con plumas + hoja lanceolada de obsidiana negra
        base, cap = _add_shaft(
            b,
            -0.08,
            0.09,
            0.020,
            [
                (0.13, 0.028, 0.048, TAG_CLOTH_TRIM, 0.45),
                (0.34, 0.015, 0.056, TAG_CHITIN, 0.55),
                (0.56, 0.005, 0.012, TAG_GLOW, 0.70),
            ],
        )
        _ = cap
        # Plumas colgantes en el pomo inferior
        b.extrude_faces(
            list(base["bottom"].ravel()),
            offset=(0.0, -0.10, -0.04),
            scale=(0.65, 1.0, 1.6),
            side_tag=TAG_FEATHER,
            cap_tag=TAG_GLOW,
            bone=0,
            crease_ring=0.45,
        )
        return _compile_static_weapon(b, subdiv_levels=1)

    if region_name == "Mar":
        # Báculo Ceremonial de Mama Cocha: vara de plata y madera + cabezal de olas Moche y perla de agua
        _, cap = _add_shaft(
            b,
            -0.32,
            0.16,
            0.022,
            [
                (0.62, 0.021, 0.021, TAG_WOOD_LEATHER, 0.0),
                (0.92, 0.028, 0.030, TAG_METAL, 0.45),
            ],
        )
        q0 = len(b.quads)
        orb = b.extrude_faces(
            cap,
            target_center=(0.0, 1.08, 0.0),
            radii=(0.058, 0.058),
            roundness=0.90,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=TAG_GLOW,
            cap_tag=TAG_GLOW,
            bone=0,
        )
        # Aletas gemelas de media luna oceánica a ambos lados
        for sfi in range(q0, len(b.quads)):
            _, nrm = b.patch_centroid_and_normal([sfi])
            if abs(nrm[2]) > 0.55:
                sz = 1.0 if nrm[2] > 0 else -1.0
                fin = b.extrude_faces(
                    [sfi],
                    offset=(0.0, 0.08, sz * 0.13),
                    scale=(0.48, 1.25, 1.0),
                    side_tag=TAG_METAL,
                    cap_tag=TAG_METAL,
                    bone=0,
                    crease_ring=0.55,
                )
                b.extrude_faces(
                    fin,
                    offset=(0.0, 0.12, -sz * 0.04),
                    scale=(0.35, 0.55, 0.45),
                    side_tag=TAG_GLOW,
                    cap_tag=TAG_METAL,
                    bone=0,
                    crease_ring=0.65,
                )
        b.extrude_faces(orb, target_center=(0.0, 1.24, 0.0), radii=(0.020, 0.020), roundness=0.85, side_tag=TAG_METAL, cap_tag=TAG_GLOW, bone=0)
        return _compile_static_weapon(b, subdiv_levels=1)

    # Wayna (por defecto): Macana Estrellada Andina balanceada (madera + estrella de bronce prominente)
    _, cap = _add_shaft(
        b,
        -0.14,
        0.14,
        0.025,
        [
            (0.48, 0.024, 0.024, TAG_WOOD_LEATHER, 0.0),
            (0.60, 0.042, 0.042, TAG_METAL, 0.55),
        ],
    )
    q0 = len(b.quads)
    mace_c = b.extrude_faces(
        cap,
        target_center=(0.0, 0.76, 0.0),
        radii=(0.092, 0.092),
        roundness=0.55,
        frame_up=(0.0, 0.0, 1.0),
        side_tag=TAG_METAL,
        cap_tag=TAG_METAL,
        bone=0,
        crease_ring=0.60,
    )
    for sfi in range(q0, len(b.quads)):
        _, nrm = b.patch_centroid_and_normal([sfi])
        b.extrude_faces(
            [sfi],
            offset=(float(nrm[0]) * 0.095, 0.0, float(nrm[2]) * 0.095),
            scale=(0.42, 0.52, 0.42),
            side_tag=TAG_METAL,
            cap_tag=TAG_GLOW,
            bone=0,
            crease_ring=0.70,
        )
    b.extrude_faces(mace_c, target_center=(0.0, 0.90, 0.0), radii=(0.018, 0.018), roundness=0.8, side_tag=TAG_METAL, cap_tag=TAG_GLOW, bone=0, crease_ring=0.65)
    return _compile_static_weapon(b, subdiv_levels=1)


def create_ranged_weapon_mesh(region_name: str) -> Mesh:
    """Construye el arma secundaria [Q] real de cada Chaski (lanza en Sierra, cerbatana en Selva, etc.)."""
    b = QuadMeshBuilder()

    if region_name == "Sierra":
        # Lanza Pesada Andina de Chavín (pivote en el centro de agarre de jabalina)
        _, cap = _add_shaft(
            b,
            -0.58,
            0.18,
            0.021,
            [
                (0.62, 0.020, 0.020, TAG_WOOD_LEATHER, 0.0),
                (0.70, 0.032, 0.032, TAG_CLOTH_MAIN, 0.45),  # Borla carmesí bajo la moharra
                (0.86, 0.020, 0.062, TAG_METAL, 0.55),       # Hoja ancha de lanza
                (1.08, 0.005, 0.010, TAG_METAL, 0.70),       # Punta perforante
            ],
        )
        _ = cap
        return _compile_static_weapon(b, subdiv_levels=1)

    if region_name == "Selva":
        # Cerbatana Larga de Chonta (pivote en la embocadura (0,0,0), tubo cónico largo hacia +Y)
        _, cap = _add_shaft(
            b,
            -0.04,
            0.12,
            0.030,  # Embocadura tallada
            [
                (0.45, 0.021, 0.021, TAG_WOOD_LEATHER, 0.35),
                (0.52, 0.024, 0.024, TAG_CLOTH_TRIM, 0.45),  # Anillo de fibra trenzada
                (0.96, 0.018, 0.018, TAG_WOOD_LEATHER, 0.0),
                (1.04, 0.023, 0.023, TAG_FEATHER, 0.45),     # Anillo guía con pluma esmeralda
                (1.26, 0.022, 0.022, TAG_GLOW, 0.55),        # Boquilla distal espiritual
            ],
        )
        _ = cap
        return _compile_static_weapon(b, subdiv_levels=1)

    if region_name == "Mar":
        # Caracola Sagrada Pututu + núcleo hidro-espiritual turquesa
        grid = b.add_grid_box([-0.065, 0.065], [-0.04, 0.14], [-0.055, 0.075], tag=TAG_BEAK_HORN, bone=0)
        sp1 = b.extrude_faces(
            list(grid["top"].ravel()),
            target_center=(0.0, 0.25, -0.02),
            radii=(0.052, 0.055),
            roundness=0.85,
            side_tag=TAG_METAL,
            cap_tag=TAG_BEAK_HORN,
            bone=0,
            crease_ring=0.45,
        )
        b.extrude_faces(
            sp1,
            target_center=(0.0, 0.35, -0.05),
            radii=(0.020, 0.022),
            roundness=0.90,
            side_tag=TAG_BEAK_HORN,
            cap_tag=TAG_GLOW,
            bone=0,
        )
        # Esfera de agua naciente en la boca frontal de la caracola
        b.extrude_faces(
            list(grid["front"].ravel()),
            offset=(0.0, 0.04, 0.095),
            radii=(0.058, 0.058),
            roundness=0.92,
            side_tag=TAG_GLOW,
            cap_tag=TAG_GLOW,
            bone=0,
        )
        return _compile_static_weapon(b, subdiv_levels=1)

    # Wayna y Costa: Warak'a (honda andina trenzada con cuna de cuero/oro y proyectil cargado)
    cord_tag = TAG_METAL if region_name == "Costa" else TAG_CLOTH_TRIM
    stone_tag = TAG_GLOW if region_name == "Costa" else TAG_STONE
    _, cap = _add_shaft(
        b,
        -0.04,
        0.10,
        0.016,
        [
            (0.32, 0.013, 0.022, cord_tag, 0.0),
            (0.46, 0.055, 0.068, TAG_WOOD_LEATHER, 0.45),  # Cuna trenzada
            (0.55, 0.048, 0.052, stone_tag, 0.35),         # Piedra/proyectil solar en cuna
        ],
    )
    _ = cap
    return _compile_static_weapon(b, subdiv_levels=1)


def create_npc_weapon_mesh(npc_kind: str) -> Mesh:
    """Construye armas dedicadas para Guerrero Corrupto, Sacerdote, Kay Pacha, Uku Pacha y Hanan Pacha."""
    b = QuadMeshBuilder()

    if npc_kind == "warrior":
        # Espadón/macana dentada corrupta de obsidiana
        _, cap = _add_shaft(
            b,
            -0.12,
            0.14,
            0.024,
            [
                (0.36, 0.026, 0.030, TAG_DARK_CORRUPT, 0.40),
                (0.66, 0.024, 0.072, TAG_CHITIN, 0.55),
                (0.88, 0.012, 0.036, TAG_GLOW, 0.65),
            ],
        )
        _ = cap
        return _compile_static_weapon(b, subdiv_levels=1)

    if npc_kind == "priest":
        # Báculo ceniciento con incensario ritual púrpura
        _, cap = _add_shaft(
            b,
            -0.30,
            0.18,
            0.021,
            [
                (0.76, 0.020, 0.020, TAG_DARK_CORRUPT, 0.0),
                (0.96, 0.065, 0.065, TAG_BEAK_HORN, 0.50),
                (1.12, 0.042, 0.042, TAG_GLOW, 0.60),
            ],
        )
        _ = cap
        return _compile_static_weapon(b, subdiv_levels=1)

    if npc_kind == "kay":
        # Gran Mazo Monolítico Telúrico de Kay Pacha
        _, cap = _add_shaft(
            b,
            -0.22,
            0.20,
            0.032,
            [
                (0.62, 0.032, 0.032, TAG_METAL, 0.45),
                (0.92, 0.145, 0.175, TAG_STONE, 0.65),
                (1.08, 0.110, 0.135, TAG_GLOW, 0.65),
            ],
        )
        _ = cap
        return _compile_static_weapon(b, subdiv_levels=1)

    if npc_kind == "uku":
        # Cetro-Guadaña Abisal de Obsidiana de Uku Pacha
        _, cap = _add_shaft(
            b,
            -0.34,
            0.20,
            0.024,
            [
                (0.86, 0.024, 0.026, TAG_CHITIN, 0.45),
            ],
        )
        q0 = len(b.quads)
        top = b.extrude_faces(
            cap,
            target_center=(0.0, 1.06, 0.0),
            radii=(0.062, 0.068),
            roundness=0.7,
            frame_up=(0.0, 0.0, 1.0),
            side_tag=TAG_GLOW,
            cap_tag=TAG_CHITIN,
            bone=0,
        )
        for sfi in range(q0, len(b.quads)):
            _, nrm = b.patch_centroid_and_normal([sfi])
            if nrm[2] > 0.55:
                sc1 = b.extrude_faces(
                    [sfi],
                    offset=(0.0, 0.04, 0.22),
                    scale=(0.35, 0.85, 1.0),
                    side_tag=TAG_CHITIN,
                    cap_tag=TAG_GLOW,
                    bone=0,
                    crease_ring=0.60,
                )
                b.extrude_faces(
                    sc1,
                    offset=(0.0, -0.10, 0.14),
                    scale=(0.25, 0.35, 0.5),
                    side_tag=TAG_GLOW,
                    cap_tag=TAG_GLOW,
                    bone=0,
                    crease_ring=0.75,
                )
        b.extrude_faces(top, target_center=(0.0, 1.24, 0.0), radii=(0.018, 0.022), roundness=0.8, side_tag=TAG_CHITIN, cap_tag=TAG_GLOW, bone=0)
        return _compile_static_weapon(b, subdiv_levels=1)

    # Hanan Pacha: Lanza Solar de los Cielos
    _, cap = _add_shaft(
        b,
        -0.35,
        0.25,
        0.022,
        [
            (0.82, 0.022, 0.022, TAG_METAL, 0.0),
            (0.94, 0.028, 0.095, TAG_METAL, 0.60),
            (1.26, 0.008, 0.016, TAG_GLOW, 0.75),
        ],
    )
    _ = cap
    return _compile_static_weapon(b, subdiv_levels=1)


# Compatibilidad con nombres previos si algún script externo los importa
create_weapon_mesh = create_primary_weapon_mesh
