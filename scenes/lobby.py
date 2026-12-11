"""Sala de espera gráfica minimalista a pantalla completa: Chaskis, criaturas 3D en vivo, dificultad e Info."""

from __future__ import annotations
import time
import numpy as np
import pygame
from OpenGL.GL import (
    GL_DEPTH_BUFFER_BIT,
    GL_SCISSOR_TEST,
    glClear,
    glClearColor,
    glDisable,
    glEnable,
    glScissor,
    glViewport,
)
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer
from src.game.constants import (
    ALLY_CATALOG,
    DEFAULT_ALLY_TRIO,
    DIFFICULTY_ORDER,
    DIFFICULTY_PRESETS,
    ENERGY_NAME,
    REGIONS,
)
from src.game.creatures import create_ally
from src.game.hud_renderer import (
    GOLD_BRIGHT,
    GOLD_TRIM,
    REGION_ACCENTS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    GameHud,
    _draw_beveled_panel,
    _draw_text,
    _pick_font,
)


def _build_scaled_fonts(scale: float) -> dict[str, pygame.font.Font]:
    s = max(0.88, scale)
    return {
        "title": _pick_font(["liberationserif", "dejavuserif", "notosans"], int(30 * s), bold=True),
        "subtitle": _pick_font(["liberationsans", "dejavusans", "notosans"], int(15 * s), bold=False),
        "section": _pick_font(["liberationsans", "dejavusans", "notosans"], int(19 * s), bold=True),
        "card_title": _pick_font(["liberationsans", "dejavusans", "notosans"], int(18 * s), bold=True),
        "body": _pick_font(["liberationsans", "dejavusans", "notosans"], int(15 * s), bold=False),
        "small": _pick_font(["liberationsans", "dejavusans", "notosans"], int(13 * s), bold=False),
        "badge": _pick_font(["liberationsans", "dejavusans", "notosans"], int(12 * s), bold=True),
        "button": _pick_font(["liberationsans", "dejavusans", "notosans"], int(20 * s), bold=True),
    }


def _ellipsize(font: pygame.font.Font, text: str, max_width: int) -> str:
    if max_width <= 12 or font.size(text)[0] <= max_width:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ell
        if font.size(cand)[0] <= max_width:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best or ell


def _draw_fit_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    pos: tuple[int, int],
    max_width: int,
    color: tuple[int, int, int] = TEXT_PRIMARY,
    align: str = "left",
) -> None:
    _draw_text(surface, font, _ellipsize(font, text, max_width), pos, color, align=align)


def _open_lobby_screen(
    initial_region: str = "Wayna",
    initial_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO,
    initial_difficulty: str = "Normal",
) -> tuple[str, tuple[str, str, str], str] | None:
    """Muestra la sala de espera gráfica a pantalla completa con criaturas en 3D y modal Info."""
    window = GameWindow(
        "Tres Voces, Un Puma — Sala de Espera",
        capture_mouse=False,
        esc_toggles_mouse=False,
        fullscreen=True,
    )
    renderer = ArenaSceneRenderer(window.world_shader)
    hud = GameHud()

    ally_keys = list(ALLY_CATALOG.keys())
    preview_creatures = {k: create_ally(k, (0.0, 0.0, 0.0)) for k in ally_keys}
    for c in preview_creatures.values():
        c.spawn_timer = 0.0
        c.fly_height = 0.0
        c.position[1] = 0.0
    preview_cam = ThirdPersonCamera(320, 220, distance=3.8, pitch_deg=15.0)

    state: dict = {
        "region": initial_region if initial_region in REGIONS else "Wayna",
        "trio": list(initial_trio),
        "difficulty": initial_difficulty if initial_difficulty in DIFFICULTY_PRESETS else "Normal",
        "result": None,
        "info_target": None,  # ("chaski", reg) | ("ally", key) | None
        "chaski_rects": [],
        "ally_rects": [],
        "ally_view_rects": [],
        "diff_rects": [],
        "info_buttons": [],
        "modal_close_rect": None,
        "start_rect": pygame.Rect(0, 0, 1, 1),
        "quit_rect": pygame.Rect(0, 0, 1, 1),
        "cached_scale": -1.0,
        "fonts": {},
    }

    def _compute_layout(w: int, h: int) -> None:
        ui_scale = max(0.88, min(w / 1280.0, h / 720.0))
        if abs(ui_scale - state["cached_scale"]) > 0.03:
            state["cached_scale"] = ui_scale
            state["fonts"] = _build_scaled_fonts(ui_scale)

        fonts = state["fonts"]
        margin_x = max(32, int(w * 0.035))
        card_gap = max(14, int(w * 0.014))
        header_h = max(68, int(h * 0.10))
        footer_h = max(72, int(h * 0.105))

        top_pad = max(10, int(h * 0.015))
        sec_gap = max(10, int(h * 0.018))
        title_h = fonts["section"].get_linesize() + 6
        avail_h = max(280, h - header_h - footer_h - top_pad * 2 - sec_gap * 2 - title_h * 3)

        card_h = int(avail_h * 0.36)
        ally_h = int(avail_h * 0.42)
        diff_h = max(66, avail_h - card_h - ally_h)

        btn_h = min(footer_h - 16, max(44, int(50 * ui_scale)))
        btn_y = h - footer_h + (footer_h - btn_h) // 2
        start_w = min(w // 3, max(230, int(280 * ui_scale)))
        quit_w = min(w // 4, max(160, int(195 * ui_scale)))
        state["start_rect"] = pygame.Rect(w - margin_x - start_w, btn_y, start_w, btn_h)
        state["quit_rect"] = pygame.Rect(margin_x, btn_y, quit_w, btn_h)

        sec1_y = header_h + top_pad
        card_y = sec1_y + title_h
        card_w = (w - margin_x * 2 - card_gap * 4) // 5
        state["chaski_rects"] = [
            (pygame.Rect(margin_x + idx * (card_w + card_gap), card_y, card_w, card_h), reg)
            for idx, reg in enumerate(REGIONS.keys())
        ]

        sec2_y = card_y + card_h + sec_gap
        ally_y = sec2_y + title_h
        ally_w = (w - margin_x * 2 - card_gap * 4) // 5
        ally_rects = []
        ally_views = []
        label_zone = max(34, fonts["card_title"].get_linesize() + 14)
        for idx, akey in enumerate(ally_keys):
            ax = margin_x + idx * (ally_w + card_gap)
            rect = pygame.Rect(ax, ally_y, ally_w, ally_h)
            ally_rects.append((rect, akey))
            view_r = pygame.Rect(ax + 8, ally_y + 26, max(40, ally_w - 16), max(40, ally_h - label_zone - 28))
            ally_views.append((view_r, akey))
        state["ally_rects"] = ally_rects
        state["ally_view_rects"] = ally_views

        sec3_y = ally_y + ally_h + sec_gap
        diff_y = sec3_y + title_h
        diff_w = (w - margin_x * 2 - card_gap * 2) // 3
        state["diff_rects"] = [
            (pygame.Rect(margin_x + idx * (diff_w + card_gap), diff_y, diff_w, diff_h), dkey)
            for idx, dkey in enumerate(DIFFICULTY_ORDER)
        ]
        state["layout_meta"] = {
            "ui_scale": ui_scale,
            "margin_x": margin_x,
            "header_h": header_h,
            "footer_h": footer_h,
            "sec1_y": sec1_y,
            "sec2_y": sec2_y,
            "sec3_y": sec3_y,
        }

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if state["info_target"] is not None:
                    state["info_target"] = None
                else:
                    state["result"] = None
                    window.stop()
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE) and state["info_target"] is None:
                trio = state["trio"]
                state["result"] = (state["region"], (trio[0], trio[1], trio[2]), state["difficulty"])
                window.stop()
            return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            ex, ey = event.pos
            if state["info_target"] is not None:
                close_r = state["modal_close_rect"]
                if close_r is not None and close_r.collidepoint(ex, ey):
                    state["info_target"] = None
                elif close_r is None or not state["modal_rect"].collidepoint(ex, ey):
                    state["info_target"] = None
                return

            for rect, kind, key in state["info_buttons"]:
                if rect.collidepoint(ex, ey):
                    state["info_target"] = (kind, key)
                    return

            if state["start_rect"].collidepoint(ex, ey):
                trio = state["trio"]
                state["result"] = (state["region"], (trio[0], trio[1], trio[2]), state["difficulty"])
                window.stop()
                return
            if state["quit_rect"].collidepoint(ex, ey):
                state["result"] = None
                window.stop()
                return
            for rect, reg in state["chaski_rects"]:
                if rect.collidepoint(ex, ey):
                    state["region"] = reg
                    return
            for rect, akey in state["ally_rects"]:
                if rect.collidepoint(ex, ey):
                    if akey not in state["trio"]:
                        state["trio"].pop(0)
                        state["trio"].append(akey)
                    return
            for rect, dkey in state["diff_rects"]:
                if rect.collidepoint(ex, ey):
                    state["difficulty"] = dkey
                    return

    def on_update(dt: float) -> None:
        _compute_layout(window.width, window.height)
        for c in preview_creatures.values():
            c.walk_cycle += dt * 3.0

    def on_render_3d() -> None:
        glClearColor(0.04, 0.05, 0.08, 1.0)
        glClear(GL_DEPTH_BUFFER_BIT)
        if not state["ally_view_rects"]:
            _compute_layout(window.width, window.height)

        w, h = window.width, window.height
        now = time.monotonic()
        glEnable(GL_SCISSOR_TEST)
        for idx, (view_r, akey) in enumerate(state["ally_view_rects"]):
            gl_y = max(0, h - (view_r.y + view_r.h))
            glViewport(view_r.x, gl_y, view_r.w, view_r.h)
            glScissor(view_r.x, gl_y, view_r.w, view_r.h)
            glClear(GL_DEPTH_BUFFER_BIT)

            creature = preview_creatures[akey]
            creature.yaw_rad = (now * 0.85 + idx * 0.9) % (2.0 * np.pi)
            preview_cam.resize(view_r.w, view_r.h)
            preview_cam.yaw_deg = 0.0
            preview_cam.pitch_deg = 16.0
            is_flyer = akey in ("condor", "colibri")
            preview_cam.distance = 2.8 if is_flyer else (3.6 if creature.is_large else 3.1)
            focus_y = 0.28 if is_flyer else float(creature.scale[1]) * 0.45
            preview_cam.snap_to(np.array([0.0, focus_y, 0.0], dtype=np.float32), height_offset=0.0, arena=None)
            renderer.begin_frame(preview_cam, peace_ratio=1.0)
            renderer.draw_creatures([creature])

        glDisable(GL_SCISSOR_TEST)
        glViewport(0, 0, w, h)

    def _draw_info_modal(surface: pygame.Surface, w: int, h: int, fonts: dict[str, pygame.font.Font], ui_scale: float) -> None:
        dim = pygame.Surface((w, h), pygame.SRCALPHA)
        dim.fill((6, 8, 14, 228))
        surface.blit(dim, (0, 0))

        kind, key = state["info_target"]
        mw = min(640, w - 64)
        mh = min(430, h - 80)
        mx0, my0 = (w - mw) // 2, (h - mh) // 2
        modal_r = pygame.Rect(mx0, my0, mw, mh)
        state["modal_rect"] = modal_r
        # Sombra difuminada exterior en capas + panel completamente opaco para evitar transparencia con el fondo
        for off, al in ((14, 55), (8, 95), (4, 145)):
            sh = pygame.Surface((mw + off * 2, mh + off * 2), pygame.SRCALPHA)
            pygame.draw.rect(sh, (0, 0, 0, al), (0, 0, mw + off * 2, mh + off * 2), border_radius=18)
            surface.blit(sh, (mx0 - off, my0 - off))
        _draw_beveled_panel(surface, tuple(modal_r), bg_alpha=255, border_col=GOLD_BRIGHT, radius=14)

        pad = int(24 * ui_scale)
        if kind == "chaski":
            prof = REGIONS[key]
            accent = REGION_ACCENTS.get(key, GOLD_TRIM)
            portrait = hud._portraits.get(key)
            if portrait is not None:
                ps = int(74 * ui_scale)
                surface.blit(pygame.transform.smoothscale(portrait, (ps, ps)), (mx0 + pad, my0 + pad))
                tx = mx0 + pad + ps + 16
            else:
                tx = mx0 + pad
            _draw_fit_text(surface, fonts["title"], prof.name, (tx, my0 + pad), mw - (tx - mx0) - pad, GOLD_BRIGHT)
            _draw_fit_text(surface, fonts["section"], prof.role_label, (tx, my0 + pad + fonts["title"].get_linesize()), mw - (tx - mx0) - pad, accent)

            rows = [
                ("Salud máxima", f"{prof.max_hp:.0f}"),
                ("Velocidad", f"{prof.move_speed:.1f}"),
                ("Ataque básico", f"{prof.basic_damage:.0f}"),
                ("Habilidad especial", f"{prof.special_damage:.0f}"),
                ("Ataque a distancia", f"{prof.ranged_damage:.0f}"),
                ("Marca elemental", prof.element_mark or "Sin marca"),
            ]
        else:
            spec = ALLY_CATALOG[key]
            accent = (115, 240, 185)
            _draw_fit_text(surface, fonts["title"], spec.name, (mx0 + pad, my0 + pad), mw - pad * 2, GOLD_BRIGHT)
            _draw_fit_text(surface, fonts["section"], spec.role, (mx0 + pad, my0 + pad + fonts["title"].get_linesize()), mw - pad * 2, accent)
            c = preview_creatures[key]
            rows = [
                (f"Costo de {ENERGY_NAME}", f"{spec.cost:.0f}"),
                ("Salud base", f"{c.max_hp:.0f}"),
                ("Daño de ataque", f"{c.damage:.0f}"),
                ("Velocidad", f"{c.speed:.1f}"),
                ("Efecto táctico", spec.ability_summary),
            ]

        # Rejilla limpia de 2 columnas para las métricas
        grid_y = my0 + int(118 * ui_scale)
        col_w = (mw - pad * 2 - 14) // 2
        row_h = max(46, int(52 * ui_scale))
        for idx, (lbl, val) in enumerate(rows):
            col_i = idx % 2
            row_i = idx // 2
            rx = mx0 + pad + col_i * (col_w + 14)
            ry = grid_y + row_i * (row_h + 10)
            _draw_beveled_panel(surface, (rx, ry, col_w, row_h), bg_alpha=205, border_col=GOLD_TRIM, border_alpha=115, radius=8)
            _draw_fit_text(surface, fonts["small"], lbl, (rx + 12, ry + 6), col_w - 24, TEXT_MUTED)
            _draw_fit_text(surface, fonts["body"], val, (rx + 12, ry + 24), col_w - 24, GOLD_BRIGHT)

        close_w, close_h = 180, 42
        close_r = pygame.Rect(mx0 + (mw - close_w) // 2, my0 + mh - close_h - 18, close_w, close_h)
        state["modal_close_rect"] = close_r
        mx, my = pygame.mouse.get_pos()
        hov = close_r.collidepoint(mx, my)
        _draw_beveled_panel(surface, tuple(close_r), bg_alpha=240 if hov else 205, border_col=GOLD_BRIGHT if hov else GOLD_TRIM, radius=8)
        _draw_text(surface, fonts["button"], "Cerrar", (close_r.centerx, close_r.y + 9), GOLD_BRIGHT if hov else TEXT_PRIMARY, align="center")

    def on_render_hud(surface: pygame.Surface) -> None:
        if not state["fonts"]:
            _compute_layout(window.width, window.height)
        w, h = surface.get_size()
        mx, my = pygame.mouse.get_pos()
        fonts = state["fonts"]
        meta = state["layout_meta"]
        ui_scale = meta["ui_scale"]
        margin_x = meta["margin_x"]
        header_h = meta["header_h"]
        footer_h = meta["footer_h"]

        state["info_buttons"] = []

        # Encabezado minimalista
        pygame.draw.rect(surface, (14, 18, 28, 225), (0, 0, w, header_h))
        pygame.draw.line(surface, GOLD_TRIM, (0, header_h), (w, header_h), 1)
        _draw_fit_text(surface, fonts["title"], "Tres Voces, Un Puma", (w // 2, (header_h - fonts["title"].get_linesize()) // 2), w - 40, GOLD_BRIGHT, align="center")

        # 1. Chaskis: solo imagen y nombre + botón Info
        _draw_fit_text(surface, fonts["section"], "Chaski", (margin_x, meta["sec1_y"]), w - margin_x * 2, GOLD_BRIGHT)
        info_w, info_h = max(48, int(54 * ui_scale)), max(22, int(24 * ui_scale))
        for rect, reg in state["chaski_rects"]:
            prof = REGIONS[reg]
            accent = REGION_ACCENTS.get(reg, GOLD_TRIM)
            is_sel = reg == state["region"]
            hov = rect.collidepoint(mx, my)
            _draw_beveled_panel(
                surface,
                tuple(rect),
                bg_alpha=232 if is_sel else (200 if hov else 160),
                border_col=GOLD_BRIGHT if is_sel else (accent if hov else (82, 90, 110)),
                border_alpha=245 if is_sel else 160,
                radius=12,
            )
            info_r = pygame.Rect(rect.right - info_w - 8, rect.y + 8, info_w, info_h)
            i_hov = info_r.collidepoint(mx, my)
            _draw_beveled_panel(surface, tuple(info_r), bg_alpha=230 if i_hov else 185, border_col=GOLD_BRIGHT if i_hov else GOLD_TRIM, border_alpha=150, radius=6)
            _draw_text(surface, fonts["badge"], "Info", (info_r.centerx, info_r.y + 4), GOLD_BRIGHT if i_hov else TEXT_PRIMARY, align="center")
            state["info_buttons"].append((info_r, "chaski", reg))

            portrait = hud._portraits.get(reg)
            name_h = fonts["card_title"].get_linesize() + 10
            avail_img = max(44, rect.h - name_h - 18)
            ps = min(avail_img, rect.w - 28)
            if portrait is not None:
                med = pygame.transform.smoothscale(portrait, (ps, ps))
                surface.blit(med, (rect.centerx - ps // 2, rect.y + 10))
            _draw_fit_text(
                surface,
                fonts["card_title"],
                prof.name,
                (rect.centerx, rect.bottom - name_h + 2),
                rect.w - 16,
                GOLD_BRIGHT if is_sel else TEXT_PRIMARY,
                align="center",
            )

        # 2. Criaturas en 3D: marco limpio transparente sobre el viewport 3D + nombre + botón Info
        _draw_fit_text(surface, fonts["section"], "Criaturas aliadas", (margin_x, meta["sec2_y"]), w - margin_x * 2, GOLD_BRIGHT)
        for rect, akey in state["ally_rects"]:
            spec = ALLY_CATALOG[akey]
            in_trio = akey in state["trio"]
            slot_num = (state["trio"].index(akey) + 1) if in_trio else 0
            hov = rect.collidepoint(mx, my)
            b_col = (100, 235, 180) if in_trio else (GOLD_TRIM if hov else (82, 90, 110))
            pygame.draw.rect(surface, (*b_col, 235 if in_trio else 155), rect, width=2 if in_trio else 1, border_radius=12)

            if in_trio:
                slot_r = pygame.Rect(rect.x + 8, rect.y + 8, max(54, int(58 * ui_scale)), info_h)
                _draw_beveled_panel(surface, tuple(slot_r), bg_alpha=215, border_col=(100, 235, 180), border_alpha=200, radius=6)
                _draw_text(surface, fonts["badge"], f"Slot {slot_num}", (slot_r.centerx, slot_r.y + 4), (130, 250, 195), align="center")

            info_r = pygame.Rect(rect.right - info_w - 8, rect.y + 8, info_w, info_h)
            i_hov = info_r.collidepoint(mx, my)
            _draw_beveled_panel(surface, tuple(info_r), bg_alpha=230 if i_hov else 185, border_col=GOLD_BRIGHT if i_hov else GOLD_TRIM, border_alpha=150, radius=6)
            _draw_text(surface, fonts["badge"], "Info", (info_r.centerx, info_r.y + 4), GOLD_BRIGHT if i_hov else TEXT_PRIMARY, align="center")
            state["info_buttons"].append((info_r, "ally", akey))

            name_h = fonts["card_title"].get_linesize() + 10
            _draw_fit_text(
                surface,
                fonts["card_title"],
                spec.name,
                (rect.centerx, rect.bottom - name_h + 2),
                rect.w - 16,
                (130, 250, 195) if in_trio else TEXT_PRIMARY,
                align="center",
            )

        # 3. Dificultad: diseño limpio y sin sobrecarga
        _draw_fit_text(surface, fonts["section"], "Dificultad", (margin_x, meta["sec3_y"]), w - margin_x * 2, GOLD_BRIGHT)
        for rect, dkey in state["diff_rects"]:
            dspec = DIFFICULTY_PRESETS[dkey]
            is_sel = dkey == state["difficulty"]
            hov = rect.collidepoint(mx, my)
            _draw_beveled_panel(
                surface,
                tuple(rect),
                bg_alpha=232 if is_sel else (200 if hov else 160),
                border_col=GOLD_BRIGHT if is_sel else (GOLD_TRIM if hov else (82, 90, 110)),
                radius=12,
            )
            _draw_fit_text(
                surface,
                fonts["card_title"],
                dspec.key,
                (rect.centerx, rect.y + max(8, int(10 * ui_scale))),
                rect.w - 24,
                GOLD_BRIGHT if is_sel else TEXT_PRIMARY,
                align="center",
            )
            _draw_fit_text(
                surface,
                fonts["small"],
                dspec.description,
                (rect.centerx, rect.y + max(32, fonts["card_title"].get_linesize() + 14)),
                rect.w - 24,
                TEXT_MUTED,
                align="center",
            )

        # Barra inferior
        pygame.draw.rect(surface, (14, 18, 28, 220), (0, h - footer_h, w, footer_h))
        pygame.draw.line(surface, (55, 62, 82), (0, h - footer_h), (w, h - footer_h), 1)
        quit_r = state["quit_rect"]
        q_hov = quit_r.collidepoint(mx, my)
        _draw_beveled_panel(surface, tuple(quit_r), bg_alpha=235 if q_hov else 195, border_col=(235, 95, 95) if q_hov else (140, 90, 95), radius=10)
        _draw_fit_text(surface, fonts["button"], "Salir", (quit_r.centerx, quit_r.centery - fonts["button"].get_linesize() // 2), quit_r.w - 16, (255, 165, 165) if q_hov else TEXT_PRIMARY, align="center")

        start_r = state["start_rect"]
        s_hov = start_r.collidepoint(mx, my)
        _draw_beveled_panel(surface, tuple(start_r), bg_alpha=245 if s_hov else 210, border_col=GOLD_BRIGHT, radius=10)
        _draw_fit_text(surface, fonts["button"], "Iniciar partida", (start_r.centerx, start_r.centery - fonts["button"].get_linesize() // 2), start_r.w - 16, GOLD_BRIGHT, align="center")

        if state["info_target"] is not None:
            _draw_info_modal(surface, w, h, fonts, ui_scale)

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()
    return state["result"]


def run(
    initial_region: str = "Wayna",
    initial_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO,
    initial_difficulty: str = "Normal",
) -> None:
    """Bucle completo: Sala de Espera Gráfica <-> Partida Completa."""
    region = initial_region
    trio = initial_trio
    difficulty = initial_difficulty

    while True:
        choice = _open_lobby_screen(region, trio, difficulty)
        if choice is None:
            break
        region, trio, difficulty = choice
        from scenes.full_game import run as run_full_game

        action = run_full_game(region_name=region, ally_trio=trio, difficulty=difficulty, fullscreen=True)
        if action != "lobby":
            break


if __name__ == "__main__":
    run()
