"""Sistema de HUD rediseñado (inspiración Rakion + Genshin Impact) para Tres Voces, Un Puma."""

from __future__ import annotations

import math
from pathlib import Path
import pygame

from src.engine.ui_assets import ASSETS_UI_DIR, ensure_ui_assets
from src.game.constants import ALLY_CATALOG, ENERGY_NAME

# Colores de acento por región (RGB)
REGION_ACCENTS: dict[str, tuple[int, int, int]] = {
    "Wayna": (222, 134, 82),
    "Sierra": (225, 168, 72),
    "Costa": (245, 206, 86),
    "Selva": (74, 212, 122),
    "Mar": (64, 194, 235),
}

GOLD_TRIM = (216, 178, 98)
GOLD_BRIGHT = (252, 224, 148)
OBSIDIAN_BG = (12, 15, 22)
TEXT_PRIMARY = (242, 244, 248)
TEXT_MUTED = (182, 190, 204)


def _pick_font(names: list[str], size: int, bold: bool = False) -> pygame.font.Font:
    available = set(pygame.font.get_fonts())
    for name in names:
        if name in available:
            return pygame.font.SysFont(name, size, bold=bold)
    return pygame.font.SysFont(None, size, bold=bold)


def _draw_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    pos: tuple[int, int],
    color: tuple[int, int, int] = TEXT_PRIMARY,
    align: str = "left",
) -> None:
    if not text:
        return
    shadow = font.render(text, True, (8, 10, 14))
    label = font.render(text, True, color)
    x, y = pos
    if align == "center":
        x -= label.get_width() // 2
    elif align == "right":
        x -= label.get_width()
    surface.blit(shadow, (x + 1, y + 1))
    surface.blit(label, (x, y))


def _draw_beveled_panel(
    surface: pygame.Surface,
    rect: tuple[int, int, int, int],
    bg_alpha: int = 205,
    border_col: tuple[int, int, int] = GOLD_TRIM,
    border_alpha: int = 165,
    radius: int = 8,
) -> None:
    x, y, w, h = rect
    panel = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*OBSIDIAN_BG, bg_alpha), (0, 0, w, h), border_radius=radius)
    pygame.draw.rect(panel, (255, 255, 255, 18), (1, 1, w - 2, max(2, h // 2 - 1)), border_radius=radius)
    pygame.draw.rect(panel, (*border_col, border_alpha), (0, 0, w, h), width=1, border_radius=radius)
    surface.blit(panel, (x, y))


def _draw_gradient_bar(
    surface: pygame.Surface,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    col_left: tuple[int, int, int],
    col_right: tuple[int, int, int],
    trail_ratio: float | None = None,
    segments: int = 0,
    border_col: tuple[int, int, int] = GOLD_TRIM,
) -> None:
    ratio = max(0.0, min(1.0, ratio))
    bar = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(bar, (10, 12, 18, 225), (0, 0, w, h), border_radius=h // 2)

    # Estela de daño reciente (estilo Genshin/Rakion)
    if trail_ratio is not None and trail_ratio > ratio:
        tw = max(0, int((w - 2) * min(1.0, trail_ratio)))
        if tw > 0:
            pygame.draw.rect(bar, (255, 235, 200, 155), (1, 1, tw, h - 2), border_radius=max(1, h // 2 - 1))

    fill_w = int((w - 2) * ratio)
    if fill_w > 0:
        # Degradado horizontal suave
        fill_surf = pygame.Surface((fill_w, h - 2), pygame.SRCALPHA)
        for px in range(fill_w):
            t = px / max(1, w - 2)
            r = int(col_left[0] * (1.0 - t) + col_right[0] * t)
            g = int(col_left[1] * (1.0 - t) + col_right[1] * t)
            b = int(col_left[2] * (1.0 - t) + col_right[2] * t)
            pygame.draw.line(fill_surf, (r, g, b, 245), (px, 0), (px, h - 3))
        # Brillo superior
        pygame.draw.line(fill_surf, (255, 255, 255, 70), (0, 1), (fill_w - 1, 1))
        # Máscara redondeada del relleno
        mask = pygame.Surface((fill_w, h - 2), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, fill_w, h - 2), border_radius=max(1, h // 2 - 1))
        fill_surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        bar.blit(fill_surf, (1, 1))

    # Divisiones sutiles opcionales
    if segments > 1:
        for s in range(1, segments):
            sx = int(w * s / segments)
            pygame.draw.line(bar, (12, 14, 20, 135), (sx, 2), (sx, h - 3), 1)

    pygame.draw.rect(bar, (*border_col, 175), (0, 0, w, h), width=1, border_radius=h // 2)
    surface.blit(bar, (x, y))


class GameHud:
    """Renderizador centralizado del HUD de combate estilo Rakion + Genshin Impact."""

    def __init__(self) -> None:
        ensure_ui_assets(force=False)
        self.cinematic_font = _pick_font(["liberationserif", "dejavuserif", "notosans"], 42, bold=True)
        self.title_font = _pick_font(["liberationserif", "notosans", "liberationsans"], 26, bold=True)
        self.header_font = _pick_font(["notosans", "liberationsans", "dejavusans"], 17, bold=True)
        self.body_font = _pick_font(["notosans", "liberationsans", "dejavusans"], 14, bold=True)
        self.small_font = _pick_font(["notosans", "liberationsans", "dejavusans"], 12, bold=False)
        self.key_font = _pick_font(["notosans", "liberationsans", "dejavusans"], 11, bold=True)

        self._portraits: dict[str, pygame.Surface] = {}
        self._ally_icons: dict[str, pygame.Surface] = {}
        self._action_icons: dict[str, pygame.Surface] = {}
        self._load_sprites()

        # Estados suavizados para barras con estela de daño y animación de cierre
        self._hp_trail = 1.0
        self._boss_hp_trail = 1.0
        self._end_anim_t = 0.0
        self._last_ticks = pygame.time.get_ticks()

    def _load_sprites(self) -> None:
        for region in ("Wayna", "Sierra", "Costa", "Selva", "Mar"):
            p = ASSETS_UI_DIR / f"portrait_{region.lower()}.png"
            if p.exists():
                self._portraits[region] = pygame.image.load(str(p)).convert_alpha()
        for key in ALLY_CATALOG:
            p = ASSETS_UI_DIR / f"ally_{key}.png"
            if p.exists():
                self._ally_icons[key] = pygame.image.load(str(p)).convert_alpha()
        for key in ("melee", "ranged", "special", "guard"):
            p = ASSETS_UI_DIR / f"icon_{key}.png"
            if p.exists():
                self._action_icons[key] = pygame.image.load(str(p)).convert_alpha()

    def _step_trails(self, hp_ratio: float, boss_ratio: float, ended: bool = False) -> None:
        now = pygame.time.get_ticks()
        dt = max(0.001, min(0.1, (now - self._last_ticks) / 1000.0))
        self._last_ticks = now
        if ended:
            self._end_anim_t += dt
        else:
            self._end_anim_t = 0.0
        if hp_ratio >= self._hp_trail:
            self._hp_trail = hp_ratio
        else:
            self._hp_trail = max(hp_ratio, self._hp_trail - dt * 0.45)

        if boss_ratio >= self._boss_hp_trail:
            self._boss_hp_trail = boss_ratio
        else:
            self._boss_hp_trail = max(boss_ratio, self._boss_hp_trail - dt * 0.35)

    def render(
        self,
        surface: pygame.Surface,
        player,
        *,
        session=None,
        mode: str = "game",
        controls_lines: list[tuple[str, tuple[int, int, int]]] | None = None,
        extra_footer: str | None = None,
    ) -> None:
        """Dibuja el HUD completo sobre la superficie Pygame."""
        w, h = surface.get_size()
        accent = REGION_ACCENTS.get(player.profile.name, GOLD_TRIM)
        hp_ratio = max(0.0, min(1.0, player.hp / max(1.0, player.max_hp)))

        boss = getattr(session, "active_boss", None) if session is not None else None
        boss_ratio = 0.0
        if boss is not None and getattr(boss, "alive", False):
            boss_ratio = max(0.0, min(1.0, boss.hp / max(1.0, boss.max_hp)))
        ended = session is not None and getattr(session, "status", "playing") != "playing"
        self._step_trails(hp_ratio, boss_ratio, ended=ended)

        # En Victoria / Derrota se oculta el HUD de combate para lucir la transición del escenario 3D
        if ended:
            self._draw_end_screen(surface, w, h, session)
            return

        # 1. Superior izquierda: Medallón del Chaski + Combo + Lanzón / Tiempo
        self._draw_character_plate(surface, player, accent, session, mode)

        # 2. Superior centro: Métricas + Barra de Jefe (estilo Genshin) + Banner de evento
        self._draw_top_center(surface, w, session, boss, boss_ratio, mode)

        # 3. Superior derecha: Panel de controles o spawner
        if controls_lines:
            self._draw_controls_panel(surface, w, controls_lines)

        # 4. Inferior izquierda: Ranuras de invocación de criaturas [1-3] (estilo Rakion)
        if session is not None and hasattr(session, "ally_trio"):
            self._draw_ally_trio(surface, h, player, session)
        elif mode == "combat" and session is not None:
            self._draw_single_guardian_slot(surface, h, player, session)

        # 5. Inferior centro: Barras de HP, Escudo y Qallpa + Píldoras de estado
        if mode != "attacks":
            self._draw_vitals_cluster(surface, w, h, player, accent, hp_ratio)
        else:
            self._draw_attacks_status_strip(surface, w, h, player, accent)

        # 6. Inferior derecha: Nodos circulares de habilidades (estilo Genshin)
        self._draw_skill_cluster(surface, w, h, player, accent)

        # 7. Retícula central dinámica
        self._draw_reticle(surface, w, h, player)

        # 8. Pie opcional (p. ej. bots inmortales en prueba 02B)
        if extra_footer:
            fw = min(w - 32, self.small_font.size(extra_footer)[0] + 28)
            _draw_beveled_panel(surface, (16, h - 46, fw, 30), bg_alpha=185, radius=6)
            _draw_text(surface, self.small_font, extra_footer, (30, h - 38), TEXT_PRIMARY)

        # 9. Destello de daño / veneno en bordes
        if getattr(player, "hit_flash_timer", 0.0) > 0.0:
            dmg_col = (195, 65, 235, 135) if getattr(player, "poison_timer", 0.0) > 0.0 else (235, 55, 55, 145)
            pygame.draw.rect(surface, dmg_col, (0, 0, w, h), width=8)

        # 10. (Pantalla final manejada arriba sin obstruir el escenario)

    def _draw_character_plate(
        self,
        surface: pygame.Surface,
        player,
        accent: tuple[int, int, int],
        session,
        mode: str,
    ) -> None:
        w = surface.get_width()
        # Tarjeta base detrás del medallón (dimensionada para no invadir el centro)
        plate_x = 44
        plate_w = min(296, max(230, int(w * 0.25)))
        plate_h = 80 if (session is not None and hasattr(session, "lanzon")) else 64
        _draw_beveled_panel(surface, (plate_x, 12, plate_w, plate_h), bg_alpha=195, border_col=accent, border_alpha=175, radius=10)

        # Medallón circular del Chaski
        portrait = self._portraits.get(player.profile.name)
        if portrait is not None:
            med = pygame.transform.smoothscale(portrait, (78, 78))
            surface.blit(med, (12, 10))
        else:
            pygame.draw.circle(surface, accent, (51, 49), 36)

        # Nombre + Rol + Tiempo restante (espaciado dinámico)
        tx = 98
        name_txt = player.profile.name
        _draw_text(surface, self.header_font, name_txt, (tx, 18), GOLD_BRIGHT)
        name_w = self.header_font.size(name_txt)[0]
        _draw_text(surface, self.small_font, player.profile.role_label, (tx + name_w + 10, 21), accent)

        if session is not None and hasattr(session, "remaining_seconds"):
            rem = max(0, int(session.remaining_seconds))
            mins, secs = rem // 60, rem % 60
            _draw_text(surface, self.body_font, f"{mins:02d}:{secs:02d}", (plate_x + plate_w - 12, 19), GOLD_BRIGHT, align="right")

        # Barra de Lanzón (si aplica en full_game o combat)
        if session is not None and hasattr(session, "lanzon"):
            ratio = session.lanzon.ratio
            label = "Corrupción del Lanzón" if mode == "game" else "Resonancia del Lanzón"
            _draw_text(surface, self.small_font, f"{label}: {ratio * 100.0:.0f}%", (tx, 43), (235, 195, 255))
            _draw_gradient_bar(surface, tx, 61, plate_x + plate_w - tx - 12, 11, ratio, (165, 55, 205), (235, 95, 145))
        else:
            arma = "Arma secundaria [Q]" if player.use_ranged_weapon else "Arma principal [Q]"
            _draw_text(surface, self.small_font, arma, (tx, 44), TEXT_MUTED)

        # Insignia de Combo estilo Rakion (debajo de la placa cuando combo > 0)
        if player.combo_step > 0:
            cy = 98
            _draw_beveled_panel(surface, (16, cy, 134, 26), bg_alpha=210, border_col=GOLD_BRIGHT, border_alpha=210, radius=6)
            _draw_text(surface, self.body_font, f"COMBO  {player.combo_step}/3", (83, cy + 4), GOLD_BRIGHT, align="center")

    def _draw_top_center(
        self,
        surface: pygame.Surface,
        w: int,
        session,
        boss,
        boss_ratio: float,
        mode: str,
    ) -> None:
        cx = w // 2
        if session is None:
            return

        zone_w = min(430, max(280, int(w * 0.36)))

        # Tira superior de estado estructurada en chips independientes (sin separadores ni datos irrelevantes)
        chip_y = 10
        has_top_chips = False
        if mode == "game":
            gods_done = len(session.defeated_gods)
            enemies_alive = sum(1 for e in session.enemies if e.alive)
            chips = [
                (f"Dioses sellados {gods_done}/3", GOLD_BRIGHT),
                (f"Enemigos {enemies_alive}", (255, 195, 185) if enemies_alive > 0 else TEXT_MUTED),
            ]
            has_top_chips = True
        elif mode == "arena":
            chips = [
                (f"Daño {session.total_damage_dealt:.0f}", TEXT_PRIMARY),
                (f"DPS {session.dps:.1f}", GOLD_BRIGHT),
                (f"Bajas {session.kills_count}", (150, 235, 195)),
                (f"Enemigos {len(session.enemies)}", (255, 195, 185)),
            ]
            has_top_chips = True
        else:
            chips = []

        if chips:
            gap = 10
            widths = [max(96, self.small_font.size(lbl)[0] + 24) for lbl, _ in chips]
            total_w = sum(widths) + gap * (len(chips) - 1)
            cur_x = cx - total_w // 2
            for (lbl, col), cw in zip(chips, widths):
                _draw_beveled_panel(surface, (cur_x, chip_y, cw, 24), bg_alpha=180, border_col=GOLD_TRIM, border_alpha=115, radius=6)
                _draw_text(surface, self.small_font, lbl, (cur_x + cw // 2, chip_y + 4), col, align="center")
                cur_x += cw + gap

        # Barra de Jefe estilo Genshin Impact
        if boss is not None and getattr(boss, "alive", False):
            by = 42 if has_top_chips else 14
            bar_w = min(400, max(260, int(w * 0.33)))
            is_puma = getattr(session, "phase", "") == "puma"
            col_l = (195, 55, 220) if is_puma else (215, 72, 38)
            col_r = (245, 115, 165) if is_puma else (248, 158, 62)

            _draw_text(surface, self.header_font, boss.name, (cx, by), GOLD_BRIGHT, align="center")
            _draw_gradient_bar(
                surface,
                cx - bar_w // 2,
                by + 21,
                bar_w,
                14,
                boss_ratio,
                col_l,
                col_r,
                trail_ratio=self._boss_hp_trail,
                border_col=GOLD_BRIGHT,
            )
            # Diamantes ornamentales en los extremos
            for dx in (cx - bar_w // 2 - 4, cx + bar_w // 2 + 4):
                dy = by + 28
                pygame.draw.polygon(surface, GOLD_BRIGHT, [(dx, dy - 6), (dx + 6, dy), (dx, dy + 6), (dx - 6, dy)])
            _draw_text(surface, self.small_font, f"{boss.hp:.0f} / {boss.max_hp:.0f}", (cx, by + 37), TEXT_MUTED, align="center")

        # Banner de evento / reactivación
        banner_y = 98 if (boss is not None and getattr(boss, "alive", False)) else (42 if metrics else 14)
        react_t = getattr(session, "god_reactivate_timer", 0.0)
        if react_t > 0.0:
            _draw_text(surface, self.small_font, f"Reactivación del dios anterior en {math.ceil(react_t)} s", (cx, banner_y), (255, 190, 95), align="center")
            banner_y += 18

        banner_txt = getattr(session, "last_event_banner", "") or getattr(session, "last_action_text", "")
        if banner_txt:
            bw = min(zone_w, max(260, self.small_font.size(banner_txt[:62])[0] + 28))
            _draw_beveled_panel(surface, (cx - bw // 2, banner_y, bw, 23), bg_alpha=155, border_col=(110, 195, 235), border_alpha=100, radius=6)
            _draw_text(surface, self.small_font, banner_txt[:62], (cx, banner_y + 4), (195, 238, 255), align="center")

    def _draw_controls_panel(
        self,
        surface: pygame.Surface,
        w: int,
        lines: list[tuple[str, tuple[int, int, int]]],
    ) -> None:
        max_tw = max((self.small_font.size(txt)[0] for txt, _ in lines), default=220)
        pw = min(340, max(240, max_tw + 24))
        ph = 14 + len(lines) * 19
        px = w - pw - 14
        _draw_beveled_panel(surface, (px, 12, pw, ph), bg_alpha=180, border_col=GOLD_TRIM, border_alpha=125, radius=8)
        for i, (txt, col) in enumerate(lines):
            _draw_text(surface, self.small_font, txt, (px + 12, 19 + i * 19), col)

    def _draw_ally_trio(self, surface: pygame.Surface, h: int, player, session) -> None:
        """Ranuras de invocación estilo Rakion (abajo a la izquierda)."""
        card_w, card_h = 104, 108
        gap = 10
        base_x = 16
        base_y = h - card_h - 16

        for idx, kind_key in enumerate(session.ally_trio):
            spec = ALLY_CATALOG[kind_key]
            sx = base_x + idx * (card_w + gap)
            active = session.get_slot_ally(idx)
            enough = player.spiritual_energy >= spec.cost

            if active is not None:
                border = (90, 240, 165)
                b_alpha = 230
            elif enough:
                border = GOLD_BRIGHT
                b_alpha = 210
            else:
                border = (110, 120, 140)
                b_alpha = 130

            _draw_beveled_panel(surface, (sx, base_y, card_w, card_h), bg_alpha=205, border_col=border, border_alpha=b_alpha, radius=8)

            # Insignia de tecla [1], [2], [3]
            pygame.draw.rect(surface, (*border, 220), (sx + 6, base_y + 6, 20, 18), border_radius=4)
            _draw_text(surface, self.key_font, str(idx + 1), (sx + 16, base_y + 8), (15, 18, 24), align="center")

            # Ícono de criatura
            icon = self._ally_icons.get(kind_key)
            if icon is not None:
                ic = pygame.transform.smoothscale(icon, (46, 46))
                surface.blit(ic, (sx + (card_w - 46) // 2, base_y + 10))

            # Nombre corto
            short_name = spec.name.split()[0]
            _draw_text(surface, self.small_font, short_name, (sx + card_w // 2, base_y + 59), TEXT_PRIMARY, align="center")

            if active is not None:
                ratio = max(0.0, min(1.0, active.hp / max(1.0, active.max_hp)))
                _draw_text(surface, self.key_font, f"ACTIVO {active.hp:.0f}", (sx + card_w // 2, base_y + 76), (110, 245, 170), align="center")
                _draw_gradient_bar(surface, sx + 8, base_y + 92, card_w - 16, 8, ratio, (60, 205, 130), (130, 250, 185), border_col=(90, 220, 155))
            else:
                ratio = max(0.0, min(1.0, player.spiritual_energy / max(1.0, spec.cost)))
                st_col = (135, 230, 255) if enough else (240, 135, 115)
                st_txt = f"{spec.cost:.0f} {ENERGY_NAME}"
                _draw_text(surface, self.key_font, st_txt, (sx + card_w // 2, base_y + 76), st_col, align="center")
                _draw_gradient_bar(surface, sx + 8, base_y + 92, card_w - 16, 8, ratio, (45, 165, 225) if enough else (140, 75, 70), (110, 225, 255) if enough else (210, 110, 95), border_col=border)

    def _draw_single_guardian_slot(self, surface: pygame.Surface, h: int, player, session) -> None:
        spec = ALLY_CATALOG["guardian"]
        sx, sy, sw, sh = 16, h - 122, 136, 106
        enough = player.spiritual_energy >= spec.cost
        border = GOLD_BRIGHT if enough else (120, 130, 145)
        _draw_beveled_panel(surface, (sx, sy, sw, sh), bg_alpha=205, border_col=border, border_alpha=200, radius=8)
        pygame.draw.rect(surface, (*border, 220), (sx + 6, sy + 6, 20, 18), border_radius=4)
        _draw_text(surface, self.key_font, "1", (sx + 16, sy + 8), (15, 18, 24), align="center")
        icon = self._ally_icons.get("guardian")
        if icon is not None:
            surface.blit(pygame.transform.smoothscale(icon, (46, 46)), (sx + (sw - 46) // 2, sy + 10))
        _draw_text(surface, self.small_font, "Guardián", (sx + sw // 2, sy + 59), TEXT_PRIMARY, align="center")
        ratio = max(0.0, min(1.0, player.spiritual_energy / max(1.0, spec.cost)))
        _draw_text(surface, self.key_font, f"{spec.cost:.0f} {ENERGY_NAME}", (sx + sw // 2, sy + 76), (135, 230, 255) if enough else (240, 135, 115), align="center")
        _draw_gradient_bar(surface, sx + 8, sy + 91, sw - 16, 8, ratio, (55, 180, 235), (125, 235, 255), border_col=border)

    def _draw_vitals_cluster(
        self,
        surface: pygame.Surface,
        w: int,
        h: int,
        player,
        accent: tuple[int, int, int],
        hp_ratio: float,
    ) -> None:
        """Barras centrales inferiores estilo Genshin Impact (HP, Escudo, Qallpa y Estados)."""
        bar_w = min(340, max(230, w // 4))
        cx = w // 2
        bx = cx - bar_w // 2
        hp_y = h - 66
        q_y = h - 38

        # Píldoras de estado centradas por encima de la barra de HP
        flags: list[tuple[str, tuple[int, int, int]]] = []
        if player.guarding:
            flags.append(("GUARDIA", (110, 195, 250)))
        if player.is_exposed:
            flags.append((f"EXPUESTO {player.exposure_timer:.1f}s", (255, 165, 80)))
        if player.in_double_advance:
            flags.append(("IMPULSO", (250, 220, 110)))
        if player.poison_timer > 0.0:
            flags.append((f"VENENO {player.poison_timer:.1f}s", (210, 95, 245)))
        if getattr(player, "slow_timer", 0.0) > 0.0:
            flags.append(("RALENTIZADO", (140, 185, 245)))
        if getattr(player, "shield_hp", 0.0) > 0.0:
            flags.append((f"ESCUDO {player.shield_hp:.0f}", (125, 235, 225)))

        if flags:
            shown = flags[:4]
            widths = [self.key_font.size(txt)[0] + 14 for txt, _ in shown]
            total_fw = sum(widths) + 6 * (len(widths) - 1)
            fx = cx - total_fw // 2
            fy = hp_y - 24
            for (txt, col), tw in zip(shown, widths):
                _draw_beveled_panel(surface, (fx, fy, tw, 18), bg_alpha=200, border_col=col, border_alpha=200, radius=9)
                _draw_text(surface, self.key_font, txt, (fx + tw // 2, fy + 2), col, align="center")
                fx += tw + 6

        # Barra de HP (cambia a tono alerta si < 30%)
        if hp_ratio < 0.30:
            hp_l, hp_r = (210, 52, 58), (245, 110, 82)
        else:
            hp_l, hp_r = (52, 185, 102), (124, 232, 148)
        _draw_gradient_bar(surface, bx, hp_y, bar_w, 18, hp_ratio, hp_l, hp_r, trail_ratio=self._hp_trail, border_col=GOLD_TRIM)

        # Sobrecapa visual de escudo en el extremo derecho de la barra de HP
        if player.shield_hp > 0.0:
            sh_ratio = min(1.0, player.shield_hp / max(1.0, player.max_hp))
            sh_w = int((bar_w - 4) * sh_ratio)
            if sh_w > 2:
                pygame.draw.rect(surface, (130, 240, 255, 185), (bx + 2, hp_y + 2, sh_w, 4), border_radius=2)

        _draw_text(surface, self.body_font, f"{player.hp:.0f} / {player.max_hp:.0f}", (cx, hp_y + 1), TEXT_PRIMARY, align="center")

        # Barra de Qallpa (energía espiritual)
        q_ratio = max(0.0, min(1.0, player.spiritual_energy / max(1.0, player.max_spiritual_energy)))
        _draw_gradient_bar(surface, bx + 18, q_y, bar_w - 36, 12, q_ratio, (38, 145, 215), (95, 225, 250), segments=4, border_col=(95, 185, 225))
        _draw_text(surface, self.key_font, f"{ENERGY_NAME}: {player.spiritual_energy:.0f}/{player.max_spiritual_energy:.0f}", (cx, q_y + 15), (175, 232, 255), align="center")

    def _draw_attacks_status_strip(
        self,
        surface: pygame.Surface,
        w: int,
        h: int,
        player,
        accent: tuple[int, int, int],
    ) -> None:
        """Franja compacta para el laboratorio de ataques (sin barra de Qallpa innecesaria)."""
        cx = w // 2
        chips = [(f"{player.profile.name} ({player.profile.role})", GOLD_BRIGHT)]
        if player.shield_hp > 0:
            chips.append((f"Escudo {player.shield_hp:.0f}", (130, 225, 255)))
        if player.is_exposed:
            chips.append(("Expuesto", (255, 165, 110)))
        if player.in_double_advance:
            chips.append(("Impulso W", (160, 245, 175)))
        gap = 8
        widths = [max(86, self.small_font.size(lbl)[0] + 22) for lbl, _ in chips]
        cur_x = cx - (sum(widths) + gap * (len(chips) - 1)) // 2
        for (lbl, col), cw in zip(chips, widths):
            _draw_beveled_panel(surface, (cur_x, h - 46, cw, 28), bg_alpha=195, border_col=accent, border_alpha=180, radius=8)
            _draw_text(surface, self.small_font, lbl, (cur_x + cw // 2, h - 39), col, align="center")
            cur_x += cw + gap

    def _draw_skill_cluster(
        self,
        surface: pygame.Surface,
        w: int,
        h: int,
        player,
        accent: tuple[int, int, int],
    ) -> None:
        """Nodos circulares de habilidades en esquina inferior derecha (estilo Genshin)."""
        # Posiciones relativas desde la esquina inferior derecha
        nodes = [
            # (cx, cy, radius, icon_key, key_label, cd_rem, cd_max, active_glow, sub_label)
            (w - 234, h - 58, 22, "guard", "Shift", 0.0, 1.0, player.guarding or player.dash_timer > 0.0, "Guardia"),
            (w - 172, h - 60, 24, "ranged" if player.use_ranged_weapon else "melee", "Q", player.ranged_cooldown, max(0.1, player.profile.ranged_cooldown), player.use_ranged_weapon, "Dist." if player.use_ranged_weapon else "C.a.C."),
            (w - 110, h - 58, 24, "melee", "Izq", player.basic_cooldown, max(0.1, player.profile.basic_cooldown), player.combo_step > 0, f"{player.combo_step}/3"),
            (w - 46, h - 66, 30, "special", "Der", player.special_cooldown, max(0.1, player.profile.special_cooldown), player.special_cooldown <= 0.0, "Especial"),
        ]

        for nx, ny, rad, icon_key, key_lbl, cd_rem, cd_max, glow, sub_lbl in nodes:
            node_surf = pygame.Surface((rad * 2 + 12, rad * 2 + 12), pygame.SRCALPHA)
            local_c = rad + 6

            # Halo si está listo o activo
            ring_col = accent if icon_key == "special" else GOLD_TRIM
            if glow and cd_rem <= 0.0:
                pygame.draw.circle(node_surf, (*ring_col, 65), (local_c, local_c), rad + 4)

            pygame.draw.circle(node_surf, (*OBSIDIAN_BG, 225), (local_c, local_c), rad)

            icon = self._action_icons.get(icon_key)
            if icon is not None:
                isize = int(rad * 1.45)
                ic = pygame.transform.smoothscale(icon, (isize, isize))
                if cd_rem > 0.0:
                    ic = ic.copy()
                    ic.set_alpha(125)
                node_surf.blit(ic, (local_c - isize // 2, local_c - isize // 2))

            # Barrido de enfriamiento
            if cd_rem > 0.0:
                ratio = min(1.0, cd_rem / cd_max)
                cd_overlay = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                fill_h = int(rad * 2 * ratio)
                pygame.draw.rect(cd_overlay, (8, 10, 16, 175), (0, rad * 2 - fill_h, rad * 2, fill_h))
                mask = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                pygame.draw.circle(mask, (255, 255, 255, 255), (rad, rad), rad - 1)
                cd_overlay.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
                node_surf.blit(cd_overlay, (6, 6))

            # Borde circular
            border_c = ring_col if (glow and cd_rem <= 0.0) else (120, 130, 148)
            pygame.draw.circle(node_surf, (*border_c, 235), (local_c, local_c), rad, width=2)

            # Anillo de carga si está armando el especial
            if icon_key == "special" and getattr(player, "special_charging", False):
                dur = max(0.1, getattr(player, "special_charge_duration", 0.7))
                pct = min(1.0, player.special_charge_time / dur)
                col_c = (110, 255, 160) if getattr(player, "special_charge_ready", False) else GOLD_BRIGHT
                pygame.draw.arc(node_surf, col_c, (2, 2, rad * 2 + 8, rad * 2 + 8), math.pi / 2, math.pi / 2 + pct * 2 * math.pi, 3)

            surface.blit(node_surf, (nx - local_c, ny - local_c))

            # Texto de cooldown encima del ícono
            if cd_rem > 0.0:
                _draw_text(surface, self.body_font, f"{cd_rem:.1f}", (nx, ny - 8), GOLD_BRIGHT, align="center")

            # Pastilla de tecla debajo del nodo
            kw = max(28, self.key_font.size(key_lbl)[0] + 10)
            pygame.draw.rect(surface, (20, 24, 34, 235), (nx - kw // 2, ny + rad - 6, kw, 16), border_radius=4)
            pygame.draw.rect(surface, (*border_c, 200), (nx - kw // 2, ny + rad - 6, kw, 16), width=1, border_radius=4)
            _draw_text(surface, self.key_font, key_lbl, (nx, ny + rad - 4), TEXT_PRIMARY, align="center")
            _draw_text(surface, self.key_font, sub_lbl, (nx, ny + rad + 12), TEXT_MUTED, align="center")

    def _draw_reticle(self, surface: pygame.Surface, w: int, h: int, player) -> None:
        if not (player.use_ranged_weapon or player.profile.name == "Selva"):
            return
        cx, cy = w // 2, h // 2
        charging = bool(player.bow_charging or player.mar_charging)

        if player.profile.name == "Mar" and player.use_ranged_weapon:
            state_colors = {
                "charging": (75, 185, 255, 240),
                "ready": (95, 248, 145, 245),
                "aborted": (255, 80, 80, 245),
                "idle": (240, 245, 255, 210),
            }
            col = state_colors.get(player.mar_reticle_state, (240, 245, 255, 210))
        elif player.bow_charging:
            col = (110, 255, 165, 235)
        else:
            col = (242, 246, 255, 215)

        rad = 9 if charging else 13
        pygame.draw.circle(surface, col, (cx, cy), rad, width=2)
        pygame.draw.circle(surface, col, (cx, cy), 2)
        gap = rad + 3
        arm = 6
        pygame.draw.line(surface, col, (cx - gap - arm, cy), (cx - gap, cy), 2)
        pygame.draw.line(surface, col, (cx + gap, cy), (cx + gap + arm, cy), 2)
        pygame.draw.line(surface, col, (cx, cy - gap - arm), (cx, cy - gap), 2)
        pygame.draw.line(surface, col, (cx, cy + gap), (cx, cy + gap + arm), 2)

        # Arco de carga circular alrededor de la retícula
        if player.bow_charging:
            pct = min(1.0, player.bow_charge_time / 0.62)
            pygame.draw.arc(surface, (110, 255, 165), (cx - 22, cy - 22, 44, 44), math.pi / 2, math.pi / 2 + pct * 2 * math.pi, 3)
        elif player.mar_charging:
            pct = min(1.0, player.mar_charge_time / 0.68)
            pygame.draw.arc(surface, (90, 225, 255), (cx - 22, cy - 22, 44, 44), math.pi / 2, math.pi / 2 + pct * 2 * math.pi, 3)

    def _draw_end_screen(self, surface: pygame.Surface, w: int, h: int, session) -> None:
        """Presentación cinematográfica de cierre que deja libre el centro para ver la transición del escenario."""
        victory = getattr(session, "victory", False) or getattr(session, "status", "") == "victory"
        t = self._end_anim_t
        alpha = min(1.0, t / 0.75) if t > 0.0 else 1.0
        slide = min(1.0, t / 0.5) if t > 0.0 else 1.0

        accent = (120, 240, 175) if victory else (245, 95, 95)
        bar_h = int(52 * slide)

        # Bandas cinematográficas discretas arriba y abajo (sin oscurecer el escenario 3D)
        if bar_h > 0:
            pygame.draw.rect(surface, (8, 10, 16, 225), (0, 0, w, bar_h))
            pygame.draw.rect(surface, (8, 10, 16, 225), (0, h - bar_h, w, bar_h))
            pygame.draw.line(surface, (*accent, int(185 * alpha)), (0, bar_h), (w, bar_h), 1)
            pygame.draw.line(surface, (*accent, int(185 * alpha)), (0, h - bar_h), (w, h - bar_h), 1)

        cx = w // 2
        drift = int((1.0 - min(1.0, t / 0.8)) * 12) if t > 0.0 else 0
        title_y = bar_h + 18 + drift

        if victory:
            title = "VICTORIA"
            sub_desc = "El Inti resplandece y la paz regresa al valle"
        else:
            reason = getattr(session, "status_reason", "Chaski caído")
            title = "DERROTA"
            sub_desc = reason

        # Título ceremonial flotante en el tercio superior (con sombra suave, sin caja opaca)
        t_surf = self.cinematic_font.render(title, True, accent)
        t_shadow = self.cinematic_font.render(title, True, (8, 10, 14))
        t_surf.set_alpha(int(255 * alpha))
        t_shadow.set_alpha(int(215 * alpha))
        tx = cx - t_surf.get_width() // 2
        surface.blit(t_shadow, (tx + 2, title_y + 2))
        surface.blit(t_surf, (tx, title_y))

        # Divisor expandible con rombo central
        div_y = title_y + 50
        div_prog = min(1.0, max(0.0, (t - 0.12) / 0.65)) if t > 0.0 else 1.0
        half_span = int(min(260, w * 0.25) * div_prog)
        if half_span > 4:
            pygame.draw.line(surface, (*accent, int(215 * alpha)), (cx - half_span, div_y), (cx + half_span, div_y), 2)
            pygame.draw.polygon(
                surface,
                (*GOLD_BRIGHT, int(255 * alpha)),
                [(cx, div_y - 5), (cx + 5, div_y), (cx, div_y + 5), (cx - 5, div_y)],
            )

        # Subtítulo limpio y tarjetas separadas de resumen debajo del divisor
        sub_alpha = alpha * (min(1.0, max(0.0, (t - 0.25) / 0.55)) if t > 0.0 else 1.0)
        s_surf = self.body_font.render(sub_desc, True, TEXT_PRIMARY)
        s_shadow = self.body_font.render(sub_desc, True, (8, 10, 14))
        s_surf.set_alpha(int(255 * sub_alpha))
        s_shadow.set_alpha(int(210 * sub_alpha))
        sx = cx - s_surf.get_width() // 2
        surface.blit(s_shadow, (sx + 1, div_y + 13))
        surface.blit(s_surf, (sx, div_y + 12))

        if hasattr(session, "elapsed_time") and sub_alpha > 0.15:
            cards = [
                ("Tiempo", f"{session.elapsed_time:.1f} s"),
                ("Daño", f"{session.total_damage_dealt:.0f}"),
                ("Bajas", f"{session.kills_count}"),
            ]
            cw, ch, gap = 108, 42, 12
            rx = cx - (cw * 3 + gap * 2) // 2
            ry = div_y + 40
            for lbl, val in cards:
                _draw_beveled_panel(surface, (rx, ry, cw, ch), bg_alpha=int(180 * sub_alpha), border_col=accent, border_alpha=int(130 * sub_alpha), radius=8)
                _draw_text(surface, self.small_font, lbl, (rx + cw // 2, ry + 4), TEXT_MUTED, align="center")
                _draw_text(surface, self.body_font, val, (rx + cw // 2, ry + 19), GOLD_BRIGHT, align="center")
                rx += cw + gap

        # Indicación pulsante en la banda inferior
        if bar_h >= 36:
            pulse = 0.68 + 0.32 * math.sin(t * 4.0)
            restart_txt = "Presiona [R] para reiniciar la partida"
            r_surf = self.body_font.render(restart_txt, True, (190, 232, 255))
            r_surf.set_alpha(int(255 * alpha * pulse))
            surface.blit(r_surf, (cx - r_surf.get_width() // 2, h - bar_h + 15))

    def render_intro(
        self,
        surface: pygame.Surface,
        intro_timer: float,
        intro_duration: float,
        player,
    ) -> None:
        """Cinemática de apertura con tipografía ceremonial y animaciones estilo Genshin/Rakion."""
        w, h = surface.get_size()
        cx = w // 2
        elapsed = max(0.0, intro_duration - intro_timer)
        accent = REGION_ACCENTS.get(player.profile.name, GOLD_TRIM)

        # Desvanecimiento de entrada y salida
        fade_in = min(1.0, elapsed / 0.7)
        fade_out = min(1.0, intro_timer / 0.6)
        alpha = fade_in * fade_out

        # Bandas cinematográficas animadas (deslizan desde los bordes)
        slide = min(1.0, elapsed / 0.45)
        bar_h = int(64 * slide)
        if bar_h > 0:
            pygame.draw.rect(surface, (8, 10, 16, 235), (0, 0, w, bar_h))
            pygame.draw.rect(surface, (8, 10, 16, 235), (0, h - bar_h, w, bar_h))
            pygame.draw.line(surface, (*GOLD_TRIM, int(190 * alpha)), (0, bar_h), (w, bar_h), 1)
            pygame.draw.line(surface, (*GOLD_TRIM, int(190 * alpha)), (0, h - bar_h), (w, h - bar_h), 1)

        # Panel central sutil degradado detrás del título
        card_w = min(740, w - 80)
        card_h = 152
        card_y = h - bar_h - card_h - 22
        card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        pygame.draw.rect(card, (10, 13, 20, int(170 * alpha)), (0, 0, card_w, card_h), border_radius=12)
        pygame.draw.rect(card, (*GOLD_TRIM, int(120 * alpha)), (0, 0, card_w, card_h), width=1, border_radius=12)
        surface.blit(card, (cx - card_w // 2, card_y))

        # Desplazamiento vertical suave de entrada del título
        drift = int((1.0 - min(1.0, elapsed / 0.85)) * 16)
        title_y = card_y + 18 + drift

        # Título principal con brillo cálido
        title_txt = "TRES VOCES, UN PUMA"
        t_surf = self.cinematic_font.render(title_txt, True, GOLD_BRIGHT)
        t_glow = self.cinematic_font.render(title_txt, True, (18, 14, 10))
        t_surf.set_alpha(int(255 * alpha))
        t_glow.set_alpha(int(220 * alpha))
        tx = cx - t_surf.get_width() // 2
        surface.blit(t_glow, (tx + 2, title_y + 2))
        surface.blit(t_surf, (tx, title_y))

        # Divisor dorado expandible con rombo central
        div_y = title_y + 54
        div_progress = min(1.0, max(0.0, (elapsed - 0.15) / 0.7))
        half_span = int((card_w * 0.36) * div_progress)
        if half_span > 4:
            pygame.draw.line(surface, (*GOLD_TRIM, int(225 * alpha)), (cx - half_span, div_y), (cx + half_span, div_y), 2)
            pygame.draw.polygon(
                surface,
                (*GOLD_BRIGHT, int(255 * alpha)),
                [(cx, div_y - 6), (cx + 6, div_y), (cx, div_y + 6), (cx - 6, div_y)],
            )

        # Subtítulo narrativo con entrada escalonada
        sub_alpha = alpha * min(1.0, max(0.0, (elapsed - 0.35) / 0.6))
        sub_txt = "Purifica a los tres dioses antes del despertar del Puma"
        sub_surf = self.body_font.render(sub_txt, True, TEXT_PRIMARY)
        sub_surf.set_alpha(int(255 * sub_alpha))
        surface.blit(sub_surf, (cx - sub_surf.get_width() // 2, div_y + 16))

        # Insignia del Chaski elegido en la banda superior
        portrait = self._portraits.get(player.profile.name)
        if portrait is not None and bar_h >= 48:
            med = pygame.transform.smoothscale(portrait, (44, 44))
            med.set_alpha(int(255 * alpha))
            surface.blit(med, (22, 10))
            _draw_text(surface, self.body_font, f"Chaski: {player.profile.name}", (76, 14), GOLD_BRIGHT)
            _draw_text(surface, self.small_font, player.profile.role_label, (76, 33), accent)

        # Indicador animado de omitir en la banda inferior
        if bar_h >= 40:
            pulse = 0.65 + 0.35 * math.sin(elapsed * 4.5)
            skip_txt = f"Presiona [Espacio] o [Enter] para omitir  ({intro_timer:.1f} s)"
            skip_surf = self.small_font.render(skip_txt, True, (185, 228, 255))
            skip_surf.set_alpha(int(255 * alpha * pulse))
            surface.blit(skip_surf, (cx - skip_surf.get_width() // 2, h - bar_h + 14))

            # Barra de progreso sutil de la cinemática
            prog_w = 240
            prog_ratio = max(0.0, min(1.0, elapsed / max(0.1, intro_duration)))
            _draw_gradient_bar(surface, cx - prog_w // 2, h - bar_h + 36, prog_w, 6, prog_ratio, accent, GOLD_BRIGHT, border_col=GOLD_TRIM)
