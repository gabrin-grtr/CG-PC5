"""Generación de texturas de entorno y atlas UV 4x4 de 512x512 px para personajes, criaturas, jefes y armas."""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pygame
from OpenGL.GL import (
    GL_CLAMP_TO_EDGE,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_REPEAT,
    GL_RGBA,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glActiveTexture,
    glBindTexture,
    glDeleteTextures,
    glGenTextures,
    glGenerateMipmap,
    glTexImage2D,
    glTexParameteri,
)


def _tile_noise(size: int, seed: int = 0) -> np.ndarray:
    """Ruido suave multi-octava perfectamente repetible en [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.55
    for freq in (4, 8, 16, 32):
        f_eff = min(freq, max(2, size // 2))
        grid = rng.random((f_eff, f_eff), dtype=np.float32)
        rep_y = max(1, math.ceil(size / f_eff))
        up = np.repeat(np.repeat(grid, rep_y, axis=0), rep_y, axis=1)[:size, :size]
        smooth = (
            up
            + np.roll(up, 1, axis=0)
            + np.roll(up, -1, axis=0)
            + np.roll(up, 1, axis=1)
            + np.roll(up, -1, axis=1)
        ) / 5.0
        acc += smooth * amp
        amp *= 0.5
    acc = (acc - acc.min()) / max(float(acc.max() - acc.min()), 1e-5)
    return acc


def _ashlar_stone_pattern(size: int, rows: int, cols: int, mortar_px: int = 3) -> np.ndarray:
    """Patrón de sillares andinos trabados."""
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    row_h = size / rows
    col_w = size / cols
    row_id = np.floor(y_idx / row_h).astype(np.int32)
    x_shifted = (x_idx + (row_id % 2) * (col_w * 0.5)) % size
    ly = y_idx % row_h
    lx = x_shifted % col_w
    edge = np.minimum(np.minimum(lx, col_w - lx), np.minimum(ly, row_h - ly))
    mortar = np.clip(edge / max(mortar_px, 1), 0.0, 1.0)
    col_id = np.floor(x_shifted / col_w).astype(np.int32)
    block_var = 0.88 + 0.16 * (((row_id * 37 + col_id * 17) % 11) / 10.0)
    return (0.48 + 0.52 * mortar) * block_var


# ==============================================================================
# Paletas e iconografía de los 22 personajes/criaturas/jefes + atlas de armas
# ==============================================================================
_ENTITY_PALETTES: dict[str, dict] = {
    "chaski_Wayna": {
        "kind": "human",
        "skin": (0.78, 0.55, 0.39),
        "eye": (0.28, 0.17, 0.10),
        "hair": (0.15, 0.12, 0.10),
        "cloth1": (0.46, 0.43, 0.41),      # Unku gris piedra interior
        "cloth2": (0.24, 0.22, 0.20),      # Pantalón de viaje oscuro
        "poncho_a": (0.76, 0.36, 0.26),    # Terracota andino
        "poncho_b": (0.91, 0.85, 0.70),    # Lana crema alpaca
        "trim": (0.86, 0.72, 0.44),        # Faja y greca tejida
        "stone": (0.52, 0.50, 0.48),
        "metal": (0.82, 0.64, 0.34),
        "wood": (0.46, 0.30, 0.18),
        "feather": (0.86, 0.52, 0.28),
        "glow": (0.98, 0.82, 0.42),
        "trim_style": "chakana",
        "headband": (0.78, 0.64, 0.40),
    },
    "chaski_Sierra": {
        "kind": "human",
        "skin": (0.72, 0.50, 0.36),
        "eye": (0.24, 0.16, 0.09),
        "hair": (0.11, 0.09, 0.09),
        "cloth1": (0.50, 0.36, 0.18),      # Túnica ocre puna
        "cloth2": (0.38, 0.28, 0.16),
        "poncho_a": (0.44, 0.46, 0.48),
        "poncho_b": (0.62, 0.52, 0.32),
        "trim": (0.84, 0.66, 0.34),        # Bronce Chavín grabado
        "stone": (0.43, 0.46, 0.47),       # Granito verdoso tallado Chavín
        "metal": (0.84, 0.66, 0.36),       # Bronce martillado
        "wood": (0.38, 0.25, 0.15),
        "feather": (0.85, 0.68, 0.28),
        "glow": (0.98, 0.76, 0.28),
        "trim_style": "chavin",
        "headband": (0.80, 0.63, 0.34),
    },
    "chaski_Costa": {
        "kind": "human",
        "skin": (0.80, 0.56, 0.38),
        "eye": (0.32, 0.19, 0.09),
        "hair": (0.10, 0.09, 0.10),
        "cloth1": (0.88, 0.74, 0.48),      # Túnica arena solar Paracas
        "cloth2": (0.22, 0.20, 0.18),      # Mallas oscuras ágiles
        "poncho_a": (0.82, 0.66, 0.42),
        "poncho_b": (0.76, 0.32, 0.18),    # Carmesí/terracota Paracas
        "trim": (0.78, 0.34, 0.16),        # Olas y cóndor Paracas
        "stone": (0.66, 0.58, 0.44),
        "metal": (0.94, 0.78, 0.32),       # Oro solar costero
        "wood": (0.58, 0.44, 0.28),
        "feather": (0.95, 0.76, 0.28),
        "glow": (1.00, 0.86, 0.36),
        "trim_style": "paracas",
        "headband": None,
    },
    "chaski_Selva": {
        "kind": "human",
        "skin": (0.76, 0.53, 0.37),
        "eye": (0.22, 0.36, 0.18),
        "hair": (0.11, 0.12, 0.11),
        "cloth1": (0.24, 0.38, 0.20),      # Pantalón musgo amazónico
        "cloth2": (0.18, 0.30, 0.16),
        "poncho_a": (0.24, 0.50, 0.26),    # Chaleco trenzado hoja de palma
        "poncho_b": (0.38, 0.62, 0.32),
        "trim": (0.74, 0.64, 0.42),        # Vendas de fibra natural y kené
        "stone": (0.36, 0.42, 0.34),
        "metal": (0.76, 0.62, 0.32),
        "wood": (0.34, 0.23, 0.15),        # Madera chonta y corteza
        "feather": (0.18, 0.78, 0.42),     # Plumas guacamayo esmeralda/oro
        "glow": (0.28, 0.96, 0.52),
        "trim_style": "kene",
        "cheek_paint": (0.48, 0.28, 0.18),
    },
    "chaski_Mar": {
        "kind": "human",
        "skin": (0.79, 0.55, 0.39),
        "eye": (0.20, 0.16, 0.14),
        "hair": (0.09, 0.09, 0.12),
        "cloth1": (0.08, 0.38, 0.46),      # Turquesa profundo Moche
        "cloth2": (0.06, 0.26, 0.34),      # Azul abisal
        "poncho_a": (0.10, 0.20, 0.34),    # Faldón azul marino ceremonial
        "poncho_b": (0.12, 0.58, 0.66),    # Banda turquesa luminosa
        "trim": (0.92, 0.96, 0.98),        # Olas blancas Moche y ribete plata
        "stone": (0.38, 0.52, 0.58),
        "metal": (0.78, 0.84, 0.88),       # Plata y turquesa mochica
        "wood": (0.58, 0.46, 0.30),
        "feather": (0.20, 0.80, 0.88),
        "glow": (0.22, 0.92, 0.98),
        "trim_style": "moche_wave",
        "headband": None,
    },
    # 5 Criaturas aliadas
    "creature_guardian": {
        "kind": "mask_stone",
        "skin": (0.44, 0.48, 0.50),
        "eye": (0.18, 0.96, 0.88),
        "cloth1": (0.40, 0.44, 0.46),
        "cloth2": (0.32, 0.36, 0.38),
        "poncho_a": (0.44, 0.48, 0.50),
        "poncho_b": (0.22, 0.78, 0.72),
        "trim": (0.22, 0.88, 0.80),
        "stone": (0.46, 0.50, 0.52),
        "metal": (0.74, 0.68, 0.44),
        "wood": (0.38, 0.34, 0.30),
        "glow": (0.18, 0.96, 0.88),
        "trim_style": "chavin",
    },
    "creature_condor": {
        "kind": "animal",
        "eye": (0.96, 0.74, 0.22),
        "fur": (0.16, 0.18, 0.24),
        "feather": (0.18, 0.21, 0.28),
        "feather_tip": (0.45, 0.92, 0.98),
        "trim": (0.94, 0.95, 0.97),        # Gola blanca de plumas del cóndor
        "cloth1": (0.72, 0.26, 0.30),      # Cresta caruncular andina
        "beak": (0.88, 0.82, 0.66),
        "glow": (0.40, 0.94, 1.00),
        "trim_style": "ruff_white",
    },
    "creature_colibri": {
        "kind": "animal",
        "eye": (0.12, 0.12, 0.14),
        "fur": (0.14, 0.68, 0.46),
        "feather": (0.12, 0.76, 0.52),
        "feather_tip": (0.24, 0.94, 0.86),
        "trim": (0.96, 0.84, 0.28),
        "beak": (0.18, 0.20, 0.22),
        "glow": (0.34, 0.98, 0.72),
        "trim_style": "kene",
    },
    "creature_zorro": {
        "kind": "animal",
        "eye": (0.96, 0.68, 0.16),
        "fur": (0.84, 0.44, 0.18),         # Pelaje rojizo-dorado atoq
        "cloth2": (0.94, 0.88, 0.78),      # Pecho/punta de cola blanca
        "trim": (0.96, 0.92, 0.84),
        "wood": (0.22, 0.18, 0.16),        # Zarpas oscuras
        "beak": (0.16, 0.14, 0.14),
        "glow": (1.00, 0.78, 0.30),
        "trim_style": "ruff_white",
    },
    "creature_llama": {
        "kind": "animal",
        "eye": (0.18, 0.12, 0.08),
        "fur": (0.92, 0.86, 0.74),         # Vellón crema solar
        "poncho_a": (0.86, 0.28, 0.18),    # Alforja roja ceremonial
        "poncho_b": (0.96, 0.76, 0.24),    # Bordado solar dorado
        "trim": (0.94, 0.58, 0.20),
        "wood": (0.28, 0.22, 0.18),
        "glow": (1.00, 0.62, 0.22),
        "trim_style": "chakana",
    },
    # 7 Enemigos corruptos
    "creature_murmullo": {
        "kind": "corrupt_mask",
        "eye": (1.00, 0.24, 0.76),
        "dark": (0.16, 0.09, 0.22),
        "chitin": (0.26, 0.12, 0.34),
        "beak": (0.58, 0.22, 0.48),
        "glow": (0.96, 0.24, 0.78),
    },
    "creature_warrior": {
        "kind": "corrupt_mask",
        "skin": (0.42, 0.34, 0.38),
        "eye": (1.00, 0.26, 0.32),
        "dark": (0.22, 0.14, 0.24),
        "chitin": (0.28, 0.18, 0.32),
        "metal": (0.56, 0.36, 0.28),
        "trim": (0.68, 0.18, 0.28),
        "beak": (0.76, 0.68, 0.62),
        "glow": (0.95, 0.22, 0.44),
        "trim_style": "chavin",
    },
    "creature_priest": {
        "kind": "corrupt_mask",
        "eye": (0.78, 0.32, 1.00),
        "cloth1": (0.24, 0.14, 0.34),
        "poncho_a": (0.32, 0.18, 0.44),
        "poncho_b": (0.18, 0.12, 0.24),
        "dark": (0.16, 0.12, 0.22),
        "trim": (0.64, 0.32, 0.86),
        "glow": (0.78, 0.30, 1.00),
        "trim_style": "chakana",
    },
    "creature_chini": {
        "kind": "bat",
        "eye": (1.00, 0.20, 0.42),
        "fur": (0.24, 0.14, 0.30),
        "dark": (0.30, 0.14, 0.28),        # Membrana alar quiróptera veteada
        "chitin": (0.36, 0.18, 0.36),
        "beak": (0.88, 0.82, 0.84),        # Colmillos blancos afilados
        "glow": (0.94, 0.22, 0.56),
    },
    "creature_hawk": {
        "kind": "animal",
        "eye": (1.00, 0.18, 0.18),
        "feather": (0.14, 0.12, 0.16),     # Plumas negras de obsidiana
        "feather_tip": (0.88, 0.18, 0.24),
        "chitin": (0.16, 0.14, 0.20),
        "beak": (0.28, 0.24, 0.30),
        "glow": (1.00, 0.24, 0.22),
    },
    "creature_beetle": {
        "kind": "beetle",
        "eye": (1.00, 0.46, 0.14),
        "stone": (0.28, 0.26, 0.30),       # Pronoto de basalto
        "chitin": (0.18, 0.16, 0.22),      # Caparazón quitinoso negro-violáceo
        "beak": (0.38, 0.32, 0.36),        # Cuerno de embestida
        "glow": (0.98, 0.42, 0.18),        # Fisuras de magma/corrupción
    },
    "creature_fardo": {
        "kind": "mask_stone",
        "eye": (0.86, 0.24, 0.96),
        "poncho_a": (0.48, 0.20, 0.26),    # Manto funerario Paracas carmesí
        "poncho_b": (0.32, 0.24, 0.18),    # Yute antiguo
        "trim": (0.74, 0.52, 0.26),        # Bordado Paracas ocre
        "wood": (0.52, 0.38, 0.22),        # Sogas trenzadas y máscara tallada
        "metal": (0.82, 0.64, 0.26),
        "feather": (0.68, 0.22, 0.38),
        "glow": (0.88, 0.26, 0.96),
        "trim_style": "paracas",
    },
    "creature_dummy": {
        "kind": "mask_stone",
        "eye": (0.35, 0.78, 0.95),
        "wood": (0.58, 0.44, 0.28),
        "stone": (0.52, 0.55, 0.60),
        "trim": (0.86, 0.36, 0.24),
        "glow": (0.40, 0.82, 0.98),
        "trim_style": "chakana",
    },
    # 4 Jefes principales
    "boss_kay": {
        "kind": "mask_stone",
        "eye": (1.00, 0.78, 0.20),
        "stone": (0.38, 0.34, 0.28),       # Roca telúrica megalítica
        "metal": (0.94, 0.74, 0.26),       # Oro incaico solar
        "trim": (0.92, 0.68, 0.22),
        "glow": (1.00, 0.76, 0.22),
        "trim_style": "chavin",
    },
    "boss_uku": {
        "kind": "death_skull",
        "skin": (0.08, 0.07, 0.10),       # Cráneo negro de obsidiana
        "eye": (0.86, 0.30, 1.00),
        "chitin": (0.07, 0.06, 0.09),      # Calavera negra
        "dark": (0.10, 0.06, 0.14),        # Sudario fúnebre
        "metal": (0.48, 0.42, 0.54),       # Plata oxidada Chimú
        "beak": (0.84, 0.80, 0.74),        # Colmillos y hueso mortuorio
        "glow": (0.82, 0.24, 1.00),
        "trim_style": "chavin",
    },
    "boss_hanan": {
        "kind": "human",
        "skin": (0.86, 0.68, 0.48),
        "eye": (0.38, 0.92, 1.00),
        "cloth1": (0.18, 0.56, 0.82),
        "poncho_a": (0.94, 0.82, 0.42),
        "poncho_b": (0.24, 0.72, 0.94),
        "trim": (0.98, 0.90, 0.52),
        "feather": (0.96, 0.88, 0.58),
        "feather_tip": (0.38, 0.90, 1.00),
        "metal": (0.98, 0.84, 0.34),
        "glow": (0.52, 0.94, 1.00),
        "trim_style": "moche_wave",
    },
    "boss_puma": {
        "kind": "puma",
        "eye": (1.00, 0.30, 0.14),
        "fur": (0.78, 0.50, 0.22),         # Pelaje leonado dorado mítico
        "cloth2": (0.34, 0.18, 0.14),
        "beak": (0.94, 0.90, 0.82),        # Colmillos sable y garras
        "glow": (1.00, 0.34, 0.16),        # Glifos Chavín ardientes
    },
    "weapon_atlas": {
        "kind": "mask_stone",
        "eye": (0.25, 0.92, 0.98),
        "skin": (0.76, 0.56, 0.40),
        "cloth1": (0.78, 0.34, 0.22),
        "cloth2": (0.22, 0.46, 0.62),
        "poncho_a": (0.86, 0.72, 0.44),
        "poncho_b": (0.74, 0.28, 0.20),
        "trim": (0.90, 0.76, 0.38),
        "stone": (0.44, 0.46, 0.48),
        "metal": (0.88, 0.72, 0.36),
        "wood": (0.40, 0.26, 0.15),
        "feather": (0.20, 0.82, 0.48),
        "chitin": (0.14, 0.13, 0.18),      # Hoja de obsidiana tallada
        "beak": (0.92, 0.88, 0.80),        # Caracola Pututu marfil / hueso
        "glow": (0.24, 0.94, 0.98),        # Gema Qallpa / agua / espíritu
        "dark": (0.24, 0.12, 0.30),
        "trim_style": "chakana",
    },
}


def _generate_entity_atlas_rgba(material_id: str, size: int = 512) -> np.ndarray:
    """Genera un atlas 4x4 de alta definición (size x size RGBA) con canal alfa PBR/glow."""
    pal = _ENTITY_PALETTES.get(material_id, _ENTITY_PALETTES["chaski_Wayna"])
    atlas = np.zeros((size, size, 4), dtype=np.uint8)
    ts = max(4, size // 4)
    n_tile = _tile_noise(ts, seed=hash(material_id) & 0xFFFF)
    yi, xi = np.mgrid[0:ts, 0:ts]
    lu = (xi + 0.5) / float(ts)
    lv = (yi + 0.5) / float(ts)

    def _put_tile(tag_id: int, rgb: np.ndarray, alpha_val: float | np.ndarray) -> None:
        col = tag_id % 4
        row = tag_id // 4
        r0, r1 = row * ts, (row + 1) * ts
        c0, c1 = col * ts, (col + 1) * ts
        atlas[r0:r1, c0:c1, :3] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        if isinstance(alpha_val, (int, float)):
            atlas[r0:r1, c0:c1, 3] = int(np.clip(alpha_val, 0, 255))
        else:
            atlas[r0:r1, c0:c1, 3] = np.clip(alpha_val, 0.0, 255.0).astype(np.uint8)

    def _col(key: str, fallback: tuple[float, float, float]) -> np.ndarray:
        return np.array(pal.get(key, fallback), dtype=np.float32)

    # 0. TAG_SKIN: piel cálida con contorno muscular suave
    skin_base = _col("skin", (0.76, 0.54, 0.38))
    skin_grad = (0.90 + 0.12 * np.sin(lu * math.pi) + 0.06 * n_tile)[..., None]
    _put_tile(0, skin_base * skin_grad, 84)

    # 1. TAG_FACE: rostro expresivo o máscara ritual con ojos luminosos
    kind = pal.get("kind", "human")
    eye_c = _col("eye", (0.25, 0.16, 0.10))
    face_alpha = np.full((ts, ts), 84.0, dtype=np.float32)
    if kind == "human":
        f_rgb = np.broadcast_to(skin_base, (ts, ts, 3)).copy() * (0.92 + 0.10 * np.sin(lu * math.pi))[..., None]
        # Sombreado de pómulos, puente nasal y labios (lv=0 mentón, lv=1 frente)
        cheek = np.exp(-(((lu - 0.28) / 0.14) ** 2 + ((lv - 0.46) / 0.12) ** 2)) + np.exp(-(((lu - 0.72) / 0.14) ** 2 + ((lv - 0.46) / 0.12) ** 2))
        f_rgb = f_rgb * (1.0 - 0.06 * cheek[..., None]) + np.array([0.08, 0.02, 0.01], dtype=np.float32) * cheek[..., None]
        nose_sh = (np.abs(lu - 0.5) < 0.045) & (lv > 0.40) & (lv < 0.62)
        f_rgb[nose_sh] *= 1.07
        nostrils = (np.abs(np.abs(lu - 0.5) - 0.042) < 0.018) & (np.abs(lv - 0.40) < 0.022)
        f_rgb[nostrils] *= 0.62
        lips = (np.abs(lu - 0.5) < 0.12) & (np.abs(lv - 0.27) < 0.028 * (1.0 - ((lu - 0.5) / 0.13) ** 2))
        f_rgb[lips] = f_rgb[lips] * 0.55 + np.array([0.34, 0.14, 0.12], dtype=np.float32)

        # Ojos almendrados expresivos (esclerótica, iris, pupila, pestaña superior y brillo blanco)
        for ex in (0.33, 0.67):
            dx_e = (lu - ex) / 0.095
            dy_e = (lv - 0.60) / 0.052
            r2_e = dx_e * dx_e + dy_e * dy_e
            sclera = r2_e <= 1.0
            f_rgb[sclera] = np.array([0.95, 0.94, 0.92], dtype=np.float32)
            iris = ((lu - ex) / 0.052) ** 2 + ((lv - 0.60) / 0.048) ** 2 <= 1.0
            f_rgb[iris] = eye_c
            pupil = ((lu - ex) / 0.025) ** 2 + ((lv - 0.60) / 0.025) ** 2 <= 1.0
            f_rgb[pupil] = np.array([0.05, 0.04, 0.05], dtype=np.float32)
            spec_dot = ((lu - (ex + 0.018)) / 0.014) ** 2 + ((lv - 0.618) / 0.014) ** 2 <= 1.0
            f_rgb[spec_dot] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            face_alpha[iris | spec_dot] = 195.0
            lash = (np.abs(lu - ex) < 0.105) & (lv >= 0.635) & (lv <= 0.665)
            f_rgb[lash] = _col("hair", (0.10, 0.09, 0.10))
            brow = (np.abs(lu - ex) < 0.115) & (np.abs(lv - (0.715 - 0.02 * np.abs(lu - 0.5))) < 0.020)
            f_rgb[brow] = _col("hair", (0.12, 0.10, 0.10))

        # Pintura facial amazónica en Selva
        if pal.get("cheek_paint") is not None:
            cp_c = np.array(pal["cheek_paint"], dtype=np.float32)
            stripes = (np.abs(np.abs(lu - 0.5) - 0.25) < 0.10) & ((np.abs(lv - 0.45) < 0.014) | (np.abs(lv - 0.39) < 0.014))
            f_rgb[stripes] = cp_c
        # Vincha / diadema frontal superior
        if pal.get("headband") is not None:
            hb_c = np.array(pal["headband"], dtype=np.float32)
            band_m = lv > 0.80
            fret = ((np.floor(lu * 12.0) + np.floor(lv * 16.0)) % 2) == 0
            f_rgb[band_m] = np.where(fret[band_m, None], hb_c * 1.12, hb_c * 0.76)
            face_alpha[band_m] = 190.0 if material_id == "chaski_Sierra" else 60.0
        _put_tile(1, f_rgb, face_alpha)
    elif kind == "death_skull":
        # Calavera negra / máscara felina del dios de la muerte Chimú-Mochica
        f_rgb = np.broadcast_to(np.array([0.07, 0.06, 0.09], dtype=np.float32), (ts, ts, 3)).copy()
        face_alpha[:] = 125.0
        for ex in (0.31, 0.69):
            socket = ((lu - ex) / 0.13) ** 2 + ((lv - 0.60) / 0.11) ** 2 <= 1.0
            f_rgb[socket] = (0.02, 0.01, 0.03)
            pupil = ((lu - ex) / 0.055) ** 2 + ((lv - 0.60) / 0.048) ** 2 <= 1.0
            f_rgb[pupil] = eye_c
            face_alpha[pupil] = 255.0
        nose = (np.abs(lu - 0.50) < (0.065 * np.clip((0.52 - lv) / 0.16, 0.2, 1.0))) & (lv > 0.36) & (lv < 0.50)
        f_rgb[nose] = (0.01, 0.01, 0.02)
        bone_c = _col("beak", (0.84, 0.80, 0.74))
        mouth = (np.abs(lu - 0.50) < 0.24) & (lv > 0.16) & (lv < 0.31)
        f_rgb[mouth] = (0.02, 0.01, 0.03)
        teeth = mouth & (np.abs(np.sin((lu - 0.50) * 26.0)) > 0.45)
        f_rgb[teeth] = bone_c
        fangs = ((np.abs(lu - 0.34) < 0.036) | (np.abs(lu - 0.66) < 0.036)) & (lv > 0.13) & (lv < 0.34)
        f_rgb[fangs] = bone_c
        face_alpha[fangs] = 195.0
        _put_tile(1, f_rgb, face_alpha)
    else:
        # Máscara Chavín, rostro felino/animal o rostro corrupto con ojos brillantes (alpha=252)
        base_m = _col("fur", _col("stone", _col("dark", (0.28, 0.24, 0.28))))
        f_rgb = base_m * (0.82 + 0.26 * n_tile)[..., None]
        # Grabados simétricos de máscara / hocico
        sym_u = np.abs(lu - 0.5) * 2.0
        carve = 0.82 + 0.22 * np.cos(sym_u * 4.0 * math.pi) * np.sin(lv * 3.0 * math.pi)
        f_rgb *= carve[..., None]
        face_alpha[:] = 110.0
        for ex in (0.31, 0.69):
            slant = (0.5 - ex) * 0.25
            eye_m = ((lu - ex) / 0.095) ** 2 + ((lv - (0.60 + (lu - ex) * slant)) / 0.048) ** 2 <= 1.0
            f_rgb[eye_m] = eye_c
            if kind in ("mask_stone", "corrupt_mask", "bat", "beetle", "puma"):
                face_alpha[eye_m] = 252.0  # Ojos auto-iluminados
        if kind in ("puma", "bat", "mask_stone", "corrupt_mask"):
            # Colmillos rituales blancos en la parte inferior
            fangs = ((np.abs(lu - 0.38) < 0.032) | (np.abs(lu - 0.62) < 0.032)) & (lv > 0.16) & (lv < 0.34)
            f_rgb[fangs] = _col("beak", (0.92, 0.88, 0.82))
            face_alpha[fangs] = 165.0
        _put_tile(1, f_rgb, face_alpha)

    # 2. TAG_HAIR: hebras y trenzas direccionales con brillo anisotrópico
    hair_c = _col("hair", (0.12, 0.10, 0.11))
    strands = 0.76 + 0.28 * np.sin(lu * 28.0 * math.pi + n_tile * 1.6)
    band_shine = 1.0 + 0.22 * np.exp(-(((lv - 0.62) / 0.12) ** 2))
    _put_tile(2, hair_c * (strands * band_shine)[..., None], 105)

    # 3. TAG_CLOTH_MAIN & 4. TAG_CLOTH_SECOND: tejido fino con urdimbre y pliegues suaves
    weave = 0.90 + 0.10 * (np.sin(lu * 32.0 * math.pi) * np.cos(lv * 32.0 * math.pi))
    folds = 0.88 + 0.16 * np.sin(lu * 3.0 * math.pi + 0.4) * (0.85 + 0.15 * n_tile)
    _put_tile(3, _col("cloth1", (0.45, 0.42, 0.40)) * (weave * folds)[..., None], 36)
    _put_tile(4, _col("cloth2", (0.24, 0.22, 0.22)) * (weave * (0.90 + 0.12 * n_tile))[..., None], 44)

    # 5. TAG_CLOTH_TRIM: cenefa cultural (chakana, olas Moche, grecas Paracas, kené amazónico o Chavín)
    t_style = pal.get("trim_style", "chakana")
    t_main = _col("trim", (0.88, 0.72, 0.36))
    t_bg = _col("poncho_a", _col("cloth1", (0.22, 0.20, 0.24)))
    if t_style == "moche_wave":
        wave_y = 0.50 + 0.22 * np.sin(lu * 4.0 * math.pi - np.sin(lu * 4.0 * math.pi) * 0.65)
        crest = lv < wave_y
        border = (lv < 0.14) | (lv > 0.86)
        t_rgb = np.where((crest | border)[..., None], t_main, _col("cloth1", (0.08, 0.38, 0.48)))
        t_alpha = np.where(border, 195.0, 52.0)
    elif t_style == "paracas":
        step = ((np.floor(lu * 8.0) + np.floor(lv * 8.0)) % 2) == 0
        zigzag = np.abs((lv * 4.0) % 1.0 - 0.5) < np.abs((lu * 6.0) % 1.0 - 0.5)
        pat = step ^ zigzag
        t_rgb = np.where(pat[..., None], t_main, _col("cloth1", (0.88, 0.74, 0.48)))
        t_alpha = 56.0
    elif t_style == "kene":
        d1 = np.abs(((lu * 4.0 + lv * 4.0) % 1.0) - 0.5) < 0.16
        d2 = np.abs(((lu * 4.0 - lv * 4.0) % 1.0) - 0.5) < 0.16
        t_rgb = np.where((d1 | d2)[..., None], t_main, t_bg)
        t_alpha = 48.0
    elif t_style == "chavin":
        gx = np.abs(((lu * 4.0) % 1.0) - 0.5)
        gy = np.abs(((lv * 4.0) % 1.0) - 0.5)
        spiral = (np.maximum(gx, gy) > 0.16) & (np.maximum(gx, gy) < 0.34)
        rim = (lv < 0.14) | (lv > 0.86)
        t_rgb = np.where((spiral | rim)[..., None], t_main, _col("stone", (0.42, 0.45, 0.46)))
        t_alpha = np.where(spiral | rim, 205.0, 95.0)
    elif t_style == "ruff_white":
        tuft = 0.86 + 0.16 * np.sin(lu * 18.0 * math.pi) * np.cos(lv * 10.0 * math.pi)
        t_rgb = t_main * tuft[..., None]
        t_alpha = 45.0
    else:  # chakana escalonada
        cx_k = np.abs(((lu * 3.0) % 1.0) - 0.5) * 2.0
        cy_k = np.abs(((lv * 3.0) % 1.0) - 0.5) * 2.0
        chakana = ((cx_k < 0.32) & (cy_k < 0.78)) | ((cy_k < 0.32) & (cx_k < 0.78)) | ((cx_k < 0.56) & (cy_k < 0.56))
        hole = (cx_k < 0.18) & (cy_k < 0.18)
        t_rgb = np.where((chakana & ~hole)[..., None], t_main, t_bg)
        t_alpha = 55.0
    _put_tile(5, t_rgb * weave[..., None], t_alpha)

    # 6. TAG_PONCHO: listado vertical andino (Wayna), trenzado diagonal (Selva) o manto ceremonial
    pa = _col("poncho_a", (0.74, 0.34, 0.24))
    pb = _col("poncho_b", (0.90, 0.84, 0.68))
    if material_id == "chaski_Selva":
        diag_a = (((lu * 8.0 + lv * 8.0) % 1.0) < 0.5)
        bevel = 0.82 + 0.24 * np.sin((lu + lv) * 16.0 * math.pi)
        p_rgb = np.where(diag_a[..., None], pa, pb) * bevel[..., None]
    else:
        stripe_m = (lu > 0.24) & (lu < 0.76)
        pin_m = (np.abs(lu - 0.20) < 0.025) | (np.abs(lu - 0.80) < 0.025)
        hem_fret = (lv < 0.16) & (((np.floor(lu * 10.0) + np.floor(lv * 12.0)) % 2) == 0)
        p_rgb = np.where(hem_fret[..., None], t_main, np.where((stripe_m | pin_m)[..., None], pb, pa)) * weave[..., None]
    _put_tile(6, p_rgb, 40)

    # 7. TAG_STONE: piedra tallada Chavín con bajorrelieves geométricos
    st_c = _col("stone", (0.46, 0.48, 0.50))
    blocks = _ashlar_stone_pattern(ts, rows=4, cols=4, mortar_px=max(1, ts // 36))
    relief = 0.88 + 0.14 * np.cos(lu * 6.0 * math.pi) * np.cos(lv * 6.0 * math.pi)
    _put_tile(7, st_c * (blocks * relief * (0.90 + 0.14 * n_tile))[..., None], 112)

    # 8. TAG_METAL: bronce martillado / oro solar / plata mochica con remaches y alto brillo
    mt_c = _col("metal", (0.86, 0.68, 0.34))
    hammer = 0.88 + 0.18 * n_tile + 0.10 * np.sin(lu * 8.0 * math.pi) * np.sin(lv * 8.0 * math.pi)
    rivet = (((lu * 6.0) % 1.0 - 0.5) ** 2 + ((lv * 6.0) % 1.0 - 0.5) ** 2) < 0.035
    mt_rgb = mt_c * hammer[..., None] * np.where(rivet[..., None], 1.18, 1.0)
    _put_tile(8, mt_rgb, 214)

    # 9. TAG_WOOD_LEATHER: beta de madera chonta / cuero / cuerdas trenzadas
    wd_c = _col("wood", (0.44, 0.28, 0.16))
    grain = 0.78 + 0.24 * np.sin((lv * 14.0 + n_tile * 0.65) * 2.0 * math.pi)
    _put_tile(9, wd_c * grain[..., None], 82)

    # 10. TAG_FEATHER: plumas imbricadas con raquis y puntas iridiscentes (o membrana en chini)
    fe_c = _col("feather", (0.22, 0.68, 0.56))
    fe_tip = _col("feather_tip", _col("glow", (0.40, 0.92, 0.96)))
    if kind == "bat":
        ribs = np.exp(-(((lu * 4.0) % 1.0 - 0.5) ** 2) / 0.012)
        vein = np.clip((n_tile - 0.55) * 2.5, 0.0, 1.0)
        fe_rgb = _col("dark", (0.28, 0.12, 0.26)) * (0.80 + 0.35 * ribs)[..., None] + _col("glow", (0.9, 0.2, 0.5)) * (vein * 0.28)[..., None]
        _put_tile(10, fe_rgb, 96)
    else:
        scallop = np.abs(np.sin(lu * 6.0 * math.pi) * np.cos(lv * 8.0 * math.pi))
        tip_blend = np.clip((1.0 - lv) * 1.25, 0.0, 1.0)[..., None]
        fe_rgb = (fe_c * (1.0 - tip_blend * 0.55) + fe_tip * (tip_blend * 0.55)) * (0.76 + 0.32 * scallop)[..., None]
        _put_tile(10, fe_rgb, 108)

    # 11. TAG_FUR: pelaje direccional con mechones y marcas (rosetas sutiles / glifos en Puma)
    fur_c = _col("fur", (0.78, 0.48, 0.22))
    tufts = 0.80 + 0.24 * np.sin((lu * 18.0 + np.sin(lv * 6.0 * math.pi) * 0.4) * math.pi) * (0.85 + 0.2 * n_tile)
    fur_rgb = fur_c * tufts[..., None]
    if kind == "puma":
        mark = np.clip(np.sin(lu * 5.0 * math.pi) * np.cos(lv * 5.0 * math.pi) - 0.55, 0.0, 1.0) * 1.8
        fur_rgb = fur_rgb * (1.0 - 0.30 * mark[..., None]) + _col("glow", (1.0, 0.35, 0.15)) * (mark * 0.35)[..., None]
    _put_tile(11, fur_rgb, 50)

    # 12. TAG_CHITIN: obsidiana tallada / quitina basáltica hexagonal con vetas ardientes
    ch_c = _col("chitin", (0.16, 0.14, 0.20))
    facet = 0.82 + 0.26 * np.abs(np.sin((lu * 5.0 + n_tile * 0.8) * math.pi) * np.cos((lv * 5.0 - n_tile * 0.8) * math.pi))
    cracks = np.clip((n_tile - 0.74) * 4.2, 0.0, 1.0)
    ch_rgb = ch_c * facet[..., None] + _col("glow", (0.95, 0.35, 0.20)) * (cracks * 0.65)[..., None]
    ch_alpha = np.where(cracks > 0.35, 248.0, 218.0)
    _put_tile(12, ch_rgb, ch_alpha)

    # 13. TAG_BEAK_HORN: marfil/queratina estriada de cuernos, picos, garras y colmillos
    bk_c = _col("beak", (0.88, 0.82, 0.70))
    striation = 0.82 + 0.22 * np.sin(lv * 18.0 * math.pi + n_tile * 0.5)
    _put_tile(13, bk_c * striation[..., None], 152)

    # 14. TAG_GLOW: vetas místicas auto-iluminadas (Qallpa, turquesa, sol, magma, amatista)
    gl_c = _col("glow", (0.28, 0.94, 0.96))
    core = 0.78 + 0.26 * np.sin(lu * 4.0 * math.pi) * np.sin(lv * 4.0 * math.pi) + 0.14 * n_tile
    _put_tile(14, np.clip(gl_c * core[..., None], 0.0, 1.0), 253)

    # 15. TAG_DARK_CORRUPT: ceniza y bruma corrupta con filamentos oscuros
    dk_c = _col("dark", (0.18, 0.12, 0.24))
    wisp = np.clip((n_tile - 0.62) * 2.6, 0.0, 1.0)
    dk_rgb = dk_c * (0.82 + 0.24 * n_tile)[..., None] + _col("glow", (0.85, 0.22, 0.68)) * (wisp * 0.28)[..., None]
    _put_tile(15, dk_rgb, 68)

    return atlas


def generate_material_rgba(material_id: str, size: int = 256) -> np.ndarray:
    """Genera una textura RGBA uint8 (size, size, 4) lista para OpenGL según el material."""
    if material_id in _ENTITY_PALETTES or (
        material_id.startswith(("chaski_", "creature_", "boss_")) and material_id != "chaski_skin"
    ):
        return _generate_entity_atlas_rgba(material_id, size=size)

    n1 = _tile_noise(size, seed=hash(material_id) & 0xFFFF)
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    u = x_idx / float(size)
    v = y_idx / float(size)

    if material_id == "ground":
        stones = _ashlar_stone_pattern(size, rows=6, cols=6, mortar_px=4)
        base = np.stack([0.82 + 0.14 * n1, 0.78 + 0.14 * n1, 0.70 + 0.12 * n1], axis=-1)
        rgb = base * (0.65 + 0.35 * stones[..., None])
    elif material_id == "altar":
        stones = _ashlar_stone_pattern(size, rows=4, cols=4, mortar_px=3)
        carve = 0.92 + 0.08 * np.sin(u * 2.0 * np.pi * 4.0) * np.cos(v * 2.0 * np.pi * 4.0)
        base = np.stack([0.96 + 0.04 * n1, 0.86 + 0.08 * n1, 0.70 + 0.10 * n1], axis=-1)
        rgb = base * stones[..., None] * carve[..., None]
    elif material_id == "terrace":
        stones = _ashlar_stone_pattern(size, rows=6, cols=4, mortar_px=3)
        base = np.stack([0.88 + 0.10 * n1, 0.84 + 0.10 * n1, 0.78 + 0.10 * n1], axis=-1)
        rgb = base * stones[..., None]
    elif material_id == "ramp":
        ridges = 0.72 + 0.28 * np.clip(np.sin(v * 2.0 * np.pi * 12.0) * 0.5 + 0.5, 0.0, 1.0)
        base = np.stack([0.92 + 0.08 * n1, 0.85 + 0.08 * n1, 0.74 + 0.08 * n1], axis=-1)
        rgb = base * ridges[..., None]
    elif material_id == "wall":
        stones = _ashlar_stone_pattern(size, rows=4, cols=3, mortar_px=4)
        moss = np.clip((n1 - 0.58) * 2.2, 0.0, 0.35)
        base = np.stack([0.84 - moss * 0.35, 0.82 + moss * 0.25, 0.76 - moss * 0.30], axis=-1)
        rgb = base * stones[..., None]
    elif material_id == "water_heal":
        n2 = _tile_noise(size, seed=771)
        caustic = np.abs(np.sin((u * 5.0 + n1 * 1.1) * 2.0 * np.pi) + np.cos((v * 5.0 - n2 * 1.1) * 2.0 * np.pi)) * 0.5
        glint = np.clip(1.0 - caustic, 0.0, 1.0) ** 2.2
        rgb = np.stack([0.22 + 0.55 * glint, 0.72 + 0.28 * glint, 0.86 + 0.14 * glint], axis=-1)
    elif material_id == "water_toxic":
        n2 = _tile_noise(size, seed=913)
        swirl = np.abs(np.sin((u * 4.0 + v * 3.0 + n1 * 1.5) * 2.0 * np.pi) + np.cos((v * 4.0 - n2 * 1.3) * 2.0 * np.pi)) * 0.5
        foam = np.clip(1.0 - swirl, 0.0, 1.0) ** 2.1
        # Aguas abisales: negro carbón y gris ceniza con corrientes verde pantano y violeta tenue
        rgb = np.stack([
            0.09 + 0.10 * n1 + 0.12 * foam,
            0.11 + 0.14 * n2 + 0.18 * foam,
            0.11 + 0.09 * n1 + 0.14 * (1.0 - n2) * foam,
        ], axis=-1)
    elif material_id in ("grass", "foliage"):
        rgb = np.stack([0.32 + 0.18 * n1, 0.62 + 0.26 * n1, 0.24 + 0.12 * n1], axis=-1)
    elif material_id in ("thatch", "wood", "bark"):
        grain = 0.78 + 0.22 * np.sin((v * 18.0 + n1 * 0.7) * 2.0 * np.pi)
        rgb = np.stack([0.72 * grain, 0.56 * grain, 0.36 * grain], axis=-1)
    elif material_id == "metal":
        rgb = np.stack([0.78 + 0.16 * n1, 0.62 + 0.14 * n1, 0.36 + 0.10 * n1], axis=-1)
    elif material_id == "lanzon_stone":
        carve_h = np.abs(np.sin(v * 2.0 * np.pi * 6.0))
        carve_v = np.abs(np.sin(u * 2.0 * np.pi * 4.0 + np.floor(v * 6.0) * 0.7))
        groove = np.clip(np.minimum(carve_h, carve_v) * 2.2, 0.42, 1.0)
        rgb = np.stack([0.46 + 0.12 * n1, 0.48 + 0.12 * n1, 0.50 + 0.10 * n1], axis=-1) * groove[..., None]
    elif material_id == "chaski_skin":
        rgb = np.stack([0.76 + 0.06 * n1, 0.56 + 0.05 * n1, 0.42 + 0.04 * n1], axis=-1)
    elif material_id == "slash_trail":
        return _generate_slash_trail_rgba(size)
    elif material_id == "leaf_cluster":
        return _generate_leaf_cluster_rgba(size)
    elif material_id == "ichhu":
        return _generate_ichhu_rgba(size)
    elif material_id == "grass_edge":
        return _generate_grass_edge_rgba(size)
    else:
        rgb = np.stack([0.8 + 0.2 * n1] * 3, axis=-1)

    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha = np.full((size, size, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb_u8, alpha], axis=-1)


def _generate_slash_trail_rgba(size: int) -> np.ndarray:
    """Textura alfa suave para estelas curvas de corte (u = progreso de cola a punta, v = filo)."""
    n1 = _tile_noise(size, seed=5512)
    yi, xi = np.mgrid[0:size, 0:size]
    u = (xi + 0.5) / float(size)
    v = (yi + 0.5) / float(size)
    # Filo exterior brillante en v->1.0, desvanecimiento suave hacia interior v->0.0 y cola u->0.0
    head_fade = np.sin(np.clip(u, 0.0, 1.0) ** 0.65 * math.pi)
    blade_edge = np.clip((v - 0.12) / 0.88, 0.0, 1.0) ** 1.65
    streaks = 0.72 + 0.34 * np.sin((v * 9.0 + n1 * 0.55) * math.pi)
    alpha_f = np.clip(head_fade * blade_edge * streaks * 1.18, 0.0, 1.0)
    core_white = np.clip((v - 0.72) / 0.28, 0.0, 1.0) * head_fade
    rgb = np.clip(0.82 + 0.28 * core_white[..., None], 0.0, 1.0) * np.ones((size, size, 3), dtype=np.float32)
    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[:, :, :3] = (rgb * 255.0).astype(np.uint8)
    out[:, :, 3] = (alpha_f * 255.0).astype(np.uint8)
    return out


def _generate_leaf_cluster_rgba(size: int) -> np.ndarray:
    """Genera textura PNG transparente con hojas definidas."""
    rng = np.random.default_rng(2026)
    img = np.zeros((size, size, 4), dtype=np.uint8)
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    u = x_idx / float(size)
    v = y_idx / float(size)
    for _ in range(150):
        cx = float(rng.uniform(0.12, 0.88))
        cy = float(rng.uniform(0.12, 0.88))
        if math.hypot(cx - 0.5, cy - 0.5) > 0.44:
            continue
        ang = float(rng.uniform(0.0, np.pi))
        rx = float(rng.uniform(0.026, 0.052))
        ry = float(rng.uniform(0.014, 0.028))
        ca, sa = math.cos(ang), math.sin(ang)
        du = (u - cx) * ca + (v - cy) * sa
        dv = -(u - cx) * sa + (v - cy) * ca
        mask = (du / rx) ** 2 + (dv / ry) ** 2 <= 1.0
        shade = float(rng.uniform(0.62, 1.06))
        vein = 1.0 + 0.16 * np.exp(-((dv / max(ry * 0.25, 1e-4)) ** 2))
        img[mask, 0] = np.clip(58 * shade * vein[mask], 0, 255).astype(np.uint8)
        img[mask, 1] = np.clip(124 * shade * vein[mask], 0, 255).astype(np.uint8)
        img[mask, 2] = int(np.clip(42 * shade, 0, 255))
        img[mask, 3] = 255
    return img


def _generate_ichhu_rgba(size: int) -> np.ndarray:
    """Genera textura PNG transparente de ichhu andino."""
    rng = np.random.default_rng(4042)
    img = np.zeros((size, size, 4), dtype=np.uint8)
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    u = x_idx / float(size)
    v = 1.0 - (y_idx / float(size))
    for _ in range(36):
        bx = float(rng.uniform(0.28, 0.72))
        lean = float(rng.uniform(-0.36, 0.36))
        h = float(rng.uniform(0.58, 0.95))
        thick = float(rng.uniform(0.009, 0.018))
        t = np.clip(v / h, 0.0, 1.0)
        center_x = bx + lean * (t ** 1.45)
        width_t = thick * (1.0 - 0.82 * t)
        mask = (v <= h) & (np.abs(u - center_x) <= width_t)
        tone = float(rng.uniform(0.76, 1.08))
        r_c = np.clip((138 + 62 * t) * tone, 0, 255).astype(np.uint8)
        g_c = np.clip((126 + 52 * t) * tone, 0, 255).astype(np.uint8)
        b_c = np.clip((52 + 24 * t) * tone, 0, 255).astype(np.uint8)
        img[mask, 0] = r_c[mask]
        img[mask, 1] = g_c[mask]
        img[mask, 2] = b_c[mask]
        img[mask, 3] = 255
    return img


def _generate_grass_edge_rgba(size: int) -> np.ndarray:
    """Genera banda de degradado irregular usando la textura real de pasto."""
    n1 = _tile_noise(size, seed=3141)
    n2 = _tile_noise(size, seed=8293)
    y_idx, _ = np.mgrid[0:size, 0:size]
    v = y_idx / float(size)
    dist_mid = np.abs(v - 0.5) * 2.0
    noise_mix = (n1 * 0.65 + n2 * 0.35) - 0.48
    alpha_f = np.clip(1.0 - dist_mid * 1.12 + noise_mix * 1.25, 0.0, 1.0)

    grass_path = Path(__file__).resolve().parents[2] / "assets" / "textures" / "grass.jpg"
    if grass_path.exists():
        surf = pygame.image.load(str(grass_path))
        surf = pygame.transform.smoothscale(surf, (size, size))
        raw = pygame.image.tobytes(surf, "RGBA", False)
        rgba = np.frombuffer(raw, dtype=np.uint8).reshape((size, size, 4)).copy()
        rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgba

    rgb = np.stack([0.36 + 0.16 * n1, 0.48 + 0.18 * n1, 0.24 + 0.10 * n1], axis=-1)
    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha_u8 = np.clip(alpha_f * 255.0, 0.0, 255.0).astype(np.uint8)[..., None]
    return np.concatenate([rgb_u8, alpha_u8], axis=-1)


class TextureLibrary:
    """Administra texturas OpenGL cargadas desde assets/textures/ y atlas 512x512 de personajes."""

    def __init__(self, textures_dir: Path | None = None) -> None:
        self._tex_ids: dict[str, int] = {}
        self.textures_dir = textures_dir or (Path(__file__).resolve().parents[2] / "assets" / "textures")

    def _load_rgba_bytes(self, material_id: str) -> tuple[int, int, bytes]:
        # Los atlas de entidades y armas se generan en alta definición 512x512 con canal alfa PBR
        if material_id in _ENTITY_PALETTES or (
            material_id.startswith(("chaski_", "creature_", "boss_")) and material_id != "chaski_skin"
        ):
            rgba = generate_material_rgba(material_id, size=512)
            return 512, 512, rgba.tobytes()

        for ext in ("png", "jpg", "jpeg"):
            candidate = self.textures_dir / f"{material_id}.{ext}"
            if candidate.exists():
                surf = pygame.image.load(str(candidate))
                if surf.get_width() > 512 or surf.get_height() > 512:
                    surf = pygame.transform.smoothscale(surf, (512, 512))
                raw = pygame.image.tobytes(surf, "RGBA", True)
                return surf.get_width(), surf.get_height(), raw
        tex_sz = 256
        rgba = generate_material_rgba(material_id, size=tex_sz)
        return tex_sz, tex_sz, rgba.tobytes()

    def bind(self, material_id: str, unit: int = 0) -> None:
        if material_id not in self._tex_ids:
            w, h, raw = self._load_rgba_bytes(material_id)
            tex_id = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, tex_id)
            is_atlas = material_id in _ENTITY_PALETTES or material_id in ("slash_trail", "leaf_cluster", "ichhu", "grass_edge")
            wrap_s = GL_CLAMP_TO_EDGE if is_atlas else GL_REPEAT
            wrap_t = GL_CLAMP_TO_EDGE if (is_atlas or material_id in ("sky_andean", "sky_caos")) else GL_REPEAT
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap_s)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap_t)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
            glGenerateMipmap(GL_TEXTURE_2D)
            self._tex_ids[material_id] = tex_id

        glActiveTexture(GL_TEXTURE0 + unit)
        glBindTexture(GL_TEXTURE_2D, self._tex_ids[material_id])

    def register_rgba(self, material_id: str, rgba: np.ndarray) -> None:
        """Registra una textura RGBA en memoria (p. ej., mapa de sombras estáticas)."""
        if material_id in self._tex_ids:
            return
        h, w = int(rgba.shape[0]), int(rgba.shape[1])
        tex_id = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, np.ascontiguousarray(rgba).tobytes())
        self._tex_ids[material_id] = tex_id

    def dispose(self) -> None:
        if self._tex_ids:
            glDeleteTextures(list(self._tex_ids.values()))
            self._tex_ids.clear()
