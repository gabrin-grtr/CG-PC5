"""Generador y cargador de gráficos 2D (retratos, emblemas e íconos) para el HUD."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ASSETS_UI_DIR = Path(__file__).resolve().parents[2] / "assets" / "ui"
EXP_DIR = Path(__file__).resolve().parents[2] / "assets_experimental"

# Coordenadas (cx, top_y, size) calibradas para encuadrar rostro y hombros
_PORTRAIT_SPECS: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "Wayna": ("Wayna.jpeg", (1376, 65, 450), (218, 128, 78)),
    "Sierra": ("Amaru-Rumi.jpeg", (848, 140, 580), (220, 162, 68)),
    "Costa": ("Killa.jpeg", (1376, 48, 450), (242, 204, 86)),
    "Selva": ("Sacha.jpeg", (1200, 65, 470), (62, 198, 108)),
    "Mar": ("Yaku.jpeg", (848, 135, 550), (56, 184, 224)),
}


def _remove_uniform_bg(img: Image.Image) -> Image.Image:
    """Elimina el fondo gris neutro de los renders mediante distancia de color y suavizado."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    # Muestra promedio de las esquinas superiores para estimar el fondo
    tl = arr[4:20, 4:20, :3].mean(axis=(0, 1))
    tr = arr[4:20, -20:-4, :3].mean(axis=(0, 1))
    bg_rgb = 0.5 * (tl + tr)

    diff = np.linalg.norm(arr[:, :, :3] - bg_rgb[None, None, :], axis=2)
    # También consideramos baja saturación cercana al gris del fondo
    sat = arr[:, :, :3].max(axis=2) - arr[:, :, :3].min(axis=2)
    is_bg_like = np.clip((diff - 16.0) / 22.0, 0.0, 1.0)
    # Proteger tonos cálidos/saturados de piel y ropa aunque estén cerca del umbral
    sat_boost = np.clip(sat / 28.0, 0.0, 1.0)
    alpha = np.clip(np.maximum(is_bg_like, sat_boost * np.clip((diff - 8.0) / 14.0, 0.0, 1.0)), 0.0, 1.0)
    arr[:, :, 3] = (alpha * 255.0).astype(np.float32)

    out = Image.fromarray(arr.astype(np.uint8), "RGBA")
    # Suavizar ligeramente el canal alfa para evitar bordes dentados
    a_chan = out.split()[3].filter(ImageFilter.GaussianBlur(radius=0.8))
    out.putalpha(a_chan)
    return out


def _build_medallion_portrait(src_path: Path, crop_spec: tuple[int, int, int], accent: tuple[int, int, int], out_size: int = 192) -> Image.Image:
    """Construye un medallón circular estilo Rakion/Genshin con aura elemental y marco dorado."""
    ss = out_size * 2  # Supersampling 2x
    cx, top_y, box_size = crop_spec
    half = box_size // 2

    img = Image.open(src_path)
    crop = img.crop((cx - half, top_y, cx + half, top_y + box_size))
    fg = _remove_uniform_bg(crop).resize((ss, ss), Image.Resampling.LANCZOS)

    # Fondo radial oscuro con aura elemental del Chaski
    yy, xx = np.mgrid[0:ss, 0:ss]
    nx = (xx - ss * 0.5) / (ss * 0.5)
    ny = (yy - ss * 0.5) / (ss * 0.5)
    r = np.sqrt(nx * nx + ny * ny)

    glow = np.clip(1.0 - r * 0.92, 0.0, 1.0) ** 1.6
    bg_arr = np.zeros((ss, ss, 4), dtype=np.uint8)
    base_dark = np.array([14.0, 17.0, 24.0])
    acc = np.array(accent, dtype=np.float32)
    rgb = base_dark[None, None, :] * (1.0 - glow[:, :, None] * 0.55) + acc[None, None, :] * (glow[:, :, None] * 0.62)
    bg_arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    bg_arr[:, :, 3] = 255
    canvas = Image.fromarray(bg_arr, "RGBA")

    # Anillos sutiles internos estilo astrolabio andino
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.ellipse((ss * 0.08, ss * 0.08, ss * 0.92, ss * 0.92), outline=(*accent, 75), width=3)
    draw.ellipse((ss * 0.14, ss * 0.14, ss * 0.86, ss * 0.86), outline=(245, 215, 145, 50), width=2)

    # Componer retrato encima del fondo
    canvas.alpha_composite(fg)

    # Máscara circular suave
    mask = Image.new("L", (ss, ss), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = int(ss * 0.04)
    mdraw.ellipse((pad, pad, ss - pad, ss - pad), fill=255)
    masked = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    masked.paste(canvas, (0, 0), mask)

    # Marco exterior metálico dorado/bronce andino
    fdraw = ImageDraw.Draw(masked, "RGBA")
    fdraw.ellipse((pad, pad, ss - pad, ss - pad), outline=(225, 188, 108, 255), width=8)
    fdraw.ellipse((pad + 7, pad + 7, ss - pad - 7, ss - pad - 7), outline=(35, 28, 18, 220), width=3)
    fdraw.ellipse((pad + 10, pad + 10, ss - pad - 10, ss - pad - 10), outline=(*accent, 180), width=3)

    # Remaches cardinales estilo Chavín/Inca
    for ang in (0, 90, 180, 270):
        rad = math.radians(ang)
        rx = ss * 0.5 + math.cos(rad) * (ss * 0.455)
        ry = ss * 0.5 + math.sin(rad) * (ss * 0.455)
        fdraw.polygon(
            [(rx, ry - 8), (rx + 8, ry), (rx, ry + 8), (rx - 8, ry)],
            fill=(250, 222, 145, 255),
            outline=(45, 32, 14, 255),
        )

    return masked.resize((out_size, out_size), Image.Resampling.LANCZOS)


def _draw_emblem_base(ss: int, bg_col: tuple[int, int, int], ring_col: tuple[int, int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((8, 8, ss - 8, ss - 8), fill=(*bg_col, 235), outline=(*ring_col, 220), width=5)
    draw.ellipse((16, 16, ss - 16, ss - 16), outline=(255, 255, 255, 45), width=2)
    return img, draw


def _generate_ally_icons(size: int = 96) -> None:
    ss = size * 2
    # 1. Guardián de Piedra (Escudo/Monolito con runas)
    img, d = _draw_emblem_base(ss, (24, 34, 40), (110, 215, 195))
    d.polygon([(ss * 0.5, ss * 0.20), (ss * 0.78, ss * 0.34), (ss * 0.72, ss * 0.70), (ss * 0.5, ss * 0.84), (ss * 0.28, ss * 0.70), (ss * 0.22, ss * 0.34)], fill=(95, 195, 180, 230), outline=(225, 245, 240, 255))
    d.rectangle((ss * 0.44, ss * 0.36, ss * 0.56, ss * 0.66), fill=(24, 36, 42, 230))
    d.rectangle((ss * 0.36, ss * 0.46, ss * 0.64, ss * 0.54), fill=(230, 250, 245, 230))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "ally_guardian.png")

    # 2. Cóndor Espiritual (Alas extendidas)
    img, d = _draw_emblem_base(ss, (20, 32, 46), (110, 225, 245))
    d.polygon([(ss * 0.16, ss * 0.42), (ss * 0.38, ss * 0.30), (ss * 0.50, ss * 0.46), (ss * 0.62, ss * 0.30), (ss * 0.84, ss * 0.42), (ss * 0.68, ss * 0.60), (ss * 0.50, ss * 0.54), (ss * 0.32, ss * 0.60)], fill=(125, 235, 250, 240), outline=(235, 250, 255, 255))
    d.polygon([(ss * 0.46, ss * 0.24), (ss * 0.54, ss * 0.24), (ss * 0.50, ss * 0.78)], fill=(235, 250, 255, 240))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "ally_condor.png")

    # 3. Colibrí Sagrado (Ave esmeralda + cruz de curación)
    img, d = _draw_emblem_base(ss, (18, 40, 30), (95, 240, 155))
    d.polygon([(ss * 0.24, ss * 0.58), (ss * 0.48, ss * 0.30), (ss * 0.78, ss * 0.24), (ss * 0.60, ss * 0.48), (ss * 0.44, ss * 0.74)], fill=(100, 242, 160, 240), outline=(225, 255, 235, 255))
    d.ellipse((ss * 0.38, ss * 0.42, ss * 0.56, ss * 0.60), fill=(235, 255, 240, 245))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "ally_colibri.png")

    # 4. Zorro Andino (Cabeza geométrica ágil)
    img, d = _draw_emblem_base(ss, (42, 28, 18), (245, 175, 75))
    d.polygon([(ss * 0.24, ss * 0.26), (ss * 0.42, ss * 0.40), (ss * 0.58, ss * 0.40), (ss * 0.76, ss * 0.26), (ss * 0.72, ss * 0.58), (ss * 0.50, ss * 0.78), (ss * 0.28, ss * 0.58)], fill=(245, 175, 75, 240), outline=(255, 240, 210, 255))
    d.polygon([(ss * 0.36, ss * 0.50), (ss * 0.44, ss * 0.54), (ss * 0.38, ss * 0.58)], fill=(30, 20, 12, 255))
    d.polygon([(ss * 0.64, ss * 0.50), (ss * 0.56, ss * 0.54), (ss * 0.62, ss * 0.58)], fill=(30, 20, 12, 255))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "ally_zorro.png")

    # 5. Llama Solar (Llama ígnea / sol radiante)
    img, d = _draw_emblem_base(ss, (46, 22, 16), (250, 120, 65))
    d.ellipse((ss * 0.30, ss * 0.30, ss * 0.70, ss * 0.70), fill=(250, 125, 60, 240), outline=(255, 230, 165, 255), width=4)
    for ang in range(0, 360, 45):
        rad = math.radians(ang)
        x1 = ss * 0.5 + math.cos(rad) * (ss * 0.24)
        y1 = ss * 0.5 + math.sin(rad) * (ss * 0.24)
        x2 = ss * 0.5 + math.cos(rad) * (ss * 0.36)
        y2 = ss * 0.5 + math.sin(rad) * (ss * 0.36)
        d.line((x1, y1, x2, y2), fill=(255, 220, 130, 240), width=6)
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "ally_llama.png")


def _generate_action_icons(size: int = 96) -> None:
    ss = size * 2
    # Melee (Espada/Macana diagonal)
    img, d = _draw_emblem_base(ss, (22, 26, 36), (230, 195, 115))
    d.polygon([(ss * 0.28, ss * 0.72), (ss * 0.34, ss * 0.66), (ss * 0.72, ss * 0.24), (ss * 0.76, ss * 0.28), (ss * 0.38, ss * 0.70)], fill=(235, 240, 250, 245))
    d.line((ss * 0.26, ss * 0.56, ss * 0.44, ss * 0.74), fill=(225, 185, 95, 255), width=8)
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "icon_melee.png")

    # Ranged (Arco/Mira)
    img, d = _draw_emblem_base(ss, (20, 32, 38), (95, 210, 245))
    d.arc((ss * 0.26, ss * 0.22, ss * 0.70, ss * 0.78), start=280, end=80, fill=(135, 230, 255, 255), width=8)
    d.line((ss * 0.26, ss * 0.50, ss * 0.78, ss * 0.50), fill=(245, 250, 255, 255), width=5)
    d.polygon([(ss * 0.78, ss * 0.50), (ss * 0.66, ss * 0.42), (ss * 0.66, ss * 0.58)], fill=(245, 250, 255, 255))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "icon_ranged.png")

    # Special (Estrella / Chakana elemental)
    img, d = _draw_emblem_base(ss, (34, 24, 42), (245, 195, 90))
    pts = []
    for i in range(8):
        rad = math.radians(i * 45)
        r = ss * 0.30 if i % 2 == 0 else ss * 0.13
        pts.append((ss * 0.5 + math.cos(rad) * r, ss * 0.5 + math.sin(rad) * r))
    d.polygon(pts, fill=(255, 215, 115, 245), outline=(255, 248, 220, 255))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "icon_special.png")

    # Guard (Escudo)
    img, d = _draw_emblem_base(ss, (22, 30, 42), (125, 190, 245))
    d.polygon([(ss * 0.5, ss * 0.22), (ss * 0.76, ss * 0.34), (ss * 0.70, ss * 0.66), (ss * 0.5, ss * 0.80), (ss * 0.30, ss * 0.66), (ss * 0.24, ss * 0.34)], fill=(120, 195, 248, 220), outline=(235, 248, 255, 255))
    img.resize((size, size), Image.Resampling.LANCZOS).save(ASSETS_UI_DIR / "icon_guard.png")


def ensure_ui_assets(force: bool = False) -> Path:
    """Genera los PNGs del HUD en assets/ui si no existen (o si force=True)."""
    ASSETS_UI_DIR.mkdir(parents=True, exist_ok=True)
    expected = [ASSETS_UI_DIR / f"portrait_{k.lower()}.png" for k in _PORTRAIT_SPECS]
    expected += [ASSETS_UI_DIR / f"ally_{k}.png" for k in ("guardian", "condor", "colibri", "zorro", "llama")]
    expected += [ASSETS_UI_DIR / f"icon_{k}.png" for k in ("melee", "ranged", "special", "guard")]
    if not force and all(p.exists() for p in expected):
        return ASSETS_UI_DIR

    for region_name, (filename, crop_spec, accent) in _PORTRAIT_SPECS.items():
        src = EXP_DIR / filename
        if src.exists():
            medallion = _build_medallion_portrait(src, crop_spec, accent, out_size=192)
            medallion.save(ASSETS_UI_DIR / f"portrait_{region_name.lower()}.png")

    _generate_ally_icons(size=96)
    _generate_action_icons(size=96)
    return ASSETS_UI_DIR


if __name__ == "__main__":
    out_dir = ensure_ui_assets(force=True)
    print(f"UI assets generated in {out_dir}")
