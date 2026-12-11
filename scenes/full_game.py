"""Partida completa jugable: cinemática de apertura, menú de pausa con ESC, HUD limpio y Caos -> Paz."""

from __future__ import annotations
import time
import numpy as np
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer
from src.game.constants import DEFAULT_ALLY_TRIO
from src.game.full_game_session import FullGameSession
from src.game.hud_renderer import GOLD_BRIGHT, GOLD_TRIM, GameHud, _draw_beveled_panel, _draw_text

INTRO_DURATION = 6.0

_HELP_ITEMS: tuple[tuple[str, str], ...] = (
    ("Movimiento", "W A S D para desplazarte, doble W para sprint"),
    ("Salto y defensa", "Espacio para saltar, Shift para cubrir con el arma"),
    ("Combate básico", "Clic izquierdo para combo de tres golpes"),
    ("Habilidad especial", "Clic derecho para poder único del Chaski"),
    ("Arma secundaria", "Tecla Q para alternar ataque a distancia"),
    ("Invocar aliados", "Teclas 1, 2 y 3 para invocar con Qallpa"),
    ("Utilidades", "H alterna hitboxes, F11 pantalla completa, ESC pausa"),
)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def run(
    region_name: str = "Wayna",
    ally_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO,
    difficulty: str = "Normal",
    fullscreen: bool = False,
) -> str:
    """Ejecuta la partida completa. Devuelve 'lobby' para volver a sala de espera o 'quit' al salir."""
    window = GameWindow(
        f"Tres Voces, Un Puma — {region_name} ({difficulty})",
        capture_mouse=True,
        esc_toggles_mouse=False,
        fullscreen=fullscreen,
    )
    camera = ThirdPersonCamera(window.width, window.height, distance=26.0, pitch_deg=32.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    session = FullGameSession(region_name=region_name, ally_trio=ally_trio, difficulty=difficulty)

    hud = GameHud()

    state: dict = {
        "intro_timer": INTRO_DURATION,
        "peace_ratio": 0.0,
        "jump_queued": False,
        "last_w_tap": 0.0,
        "paused": False,
        "show_help": False,
        "pause_buttons": [],
        "exit_action": "quit",
    }

    def _set_paused(paused: bool) -> None:
        state["paused"] = paused
        if not paused:
            state["show_help"] = False
        window.set_mouse_captured(not paused)

    def _finish_intro() -> None:
        state["intro_timer"] = 0.0
        camera.yaw_deg = 180.0
        camera.pitch_deg = 20.0
        camera.distance = 7.2
        camera.snap_to(session.player.position, height_offset=1.35, arena=session.arena)

    def _update_intro_camera(dt: float) -> None:
        elapsed = INTRO_DURATION - state["intro_timer"]
        if session.active_boss.spawn_timer > 0.0:
            session.active_boss.spawn_timer = max(0.0, session.active_boss.spawn_timer - dt)
        for enemy in session.enemies:
            if enemy.spawn_timer > 0.0:
                enemy.spawn_timer = max(0.0, enemy.spawn_timer - dt)

        if elapsed < 2.4:
            t = _smoothstep(elapsed / 2.4)
            camera.yaw_deg = _lerp(-55.0, 20.0, t)
            camera.pitch_deg = _lerp(34.0, 24.0, t)
            camera.distance = _lerp(28.0, 18.0, t)
            target = np.array([0.0, 2.2, 0.0], dtype=np.float32)
        elif elapsed < 4.5:
            t = _smoothstep((elapsed - 2.4) / 2.1)
            camera.yaw_deg = _lerp(20.0, 12.0, t)
            camera.pitch_deg = _lerp(24.0, 17.0, t)
            camera.distance = _lerp(18.0, 12.5, t)
            target = np.array([0.0, _lerp(2.2, 1.5, t), _lerp(0.0, -5.5, t)], dtype=np.float32)
        else:
            t = _smoothstep((elapsed - 4.5) / (INTRO_DURATION - 4.5))
            camera.yaw_deg = _lerp(12.0, 180.0, t)
            camera.pitch_deg = _lerp(17.0, 20.0, t)
            camera.distance = _lerp(12.5, 7.2, t)
            p_pos = session.player.position
            target = np.array(
                [
                    _lerp(0.0, float(p_pos[0]), t),
                    _lerp(1.5, float(p_pos[1]) + 1.35, t),
                    _lerp(-5.5, float(p_pos[2]), t),
                ],
                dtype=np.float32,
            )
        camera.snap_to(target, height_offset=0.0, arena=None)

    def _trigger_pause_action(action: str) -> None:
        if action == "resume":
            _set_paused(False)
        elif action == "restart":
            session.restart(
                region_name=session.player.profile.name,
                ally_trio=session.ally_trio,
                difficulty=session.difficulty,
            )
            camera.snap_to(session.player.position, height_offset=1.35, arena=session.arena)
            state["peace_ratio"] = 0.0
            state["intro_timer"] = INTRO_DURATION
            _set_paused(False)
        elif action == "help":
            state["show_help"] = not state["show_help"]
        elif action == "hitboxes":
            renderer.toggle_hitboxes()
        elif action == "lobby":
            state["exit_action"] = "lobby"
            window.set_mouse_captured(False)
            window.stop()
        elif action == "quit":
            state["exit_action"] = "quit"
            window.set_mouse_captured(False)
            window.stop()

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.VIDEORESIZE:
            camera.resize(event.w, event.h)
            return

        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if state["intro_timer"] > 0.0:
                _finish_intro()
            elif state["paused"] and state["show_help"]:
                state["show_help"] = False
            else:
                _set_paused(not state["paused"])
            return

        if state["paused"]:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                for rect, action in state["pause_buttons"]:
                    if rect.collidepoint(mx, my):
                        _trigger_pause_action(action)
                        break
            return

        if state["intro_timer"] > 0.0:
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_SPACE, pygame.K_RETURN):
                _finish_intro()
            return

        if event.type == pygame.MOUSEMOTION:
            if window.mouse_captured or pygame.mouse.get_pressed()[1]:
                camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_h:
                renderer.toggle_hitboxes()
            elif event.key == pygame.K_SPACE:
                state["jump_queued"] = True
            elif event.key == pygame.K_w:
                now = time.monotonic()
                if now - state["last_w_tap"] < 0.28:
                    session.player.notify_double_w()
                state["last_w_tap"] = now
            elif event.key == pygame.K_q:
                session.player.toggle_secondary_weapon()
            elif event.key == pygame.K_1:
                session.summon_ally_slot(0)
            elif event.key == pygame.K_2:
                session.summon_ally_slot(1)
            elif event.key == pygame.K_3:
                session.summon_ally_slot(2)
            elif event.key == pygame.K_r:
                _trigger_pause_action("restart")
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                session.handle_left_click()
            elif event.button == 3:
                session.handle_right_down()
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 3:
                session.handle_right_up()

    def on_update(dt: float) -> None:
        if state["paused"]:
            return
        if state["intro_timer"] > 0.0:
            state["intro_timer"] = max(0.0, state["intro_timer"] - dt)
            _update_intro_camera(dt)
            if state["intro_timer"] <= 0.0:
                _finish_intro()
            return

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            camera.rotate_from_mouse(-12.0 * dt * 30.0, 0.0)
        if keys[pygame.K_RIGHT]:
            camera.rotate_from_mouse(12.0 * dt * 30.0, 0.0)
        if keys[pygame.K_UP]:
            camera.rotate_from_mouse(0.0, -10.0 * dt * 30.0)
        if keys[pygame.K_DOWN]:
            camera.rotate_from_mouse(0.0, 10.0 * dt * 30.0)

        fwd = camera.forward_xz()
        right = camera.right_xz()
        move = np.zeros(3, dtype=np.float32)
        if keys[pygame.K_w]:
            move += fwd
        if keys[pygame.K_s]:
            move -= fwd
        if keys[pygame.K_d]:
            move += right
        if keys[pygame.K_a]:
            move -= right

        guard_held = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        over_shoulder = session.player.use_ranged_weapon or session.player.profile.name == "Selva"
        session.update(
            dt,
            move,
            state["jump_queued"],
            guard_held,
            camera_forward_xz=fwd,
            aim_dir_3d=camera.forward_3d(),
            aim_point=camera.aim_world_point(),
            camera_eye=camera.eye,
        )
        state["jump_queued"] = False
        camera.follow(session.player.position, dt, over_shoulder=over_shoulder, arena=session.arena)

        if session.victory:
            state["peace_ratio"] = min(1.0, state["peace_ratio"] + dt * 0.35)
            camera.yaw_deg = (camera.yaw_deg + dt * 9.0) % 360.0
        else:
            state["peace_ratio"] = max(0.0, state["peace_ratio"] - dt * 0.5)

    def on_render_3d() -> None:
        renderer.begin_frame(camera, peace_ratio=state["peace_ratio"])
        renderer.draw_arena(session.arena, session.lanzon)
        renderer.draw_ground_zones(session.ground_zones)
        renderer.draw_player(session.player)
        renderer.draw_creatures(session.allies)
        renderer.draw_creatures(session.enemies)
        if session.active_boss.alive:
            renderer.draw_boss(session.active_boss)
        renderer.draw_projectiles(session.projectiles)
        renderer.draw_shockwaves(session.shockwaves)

    def _draw_pause_menu(surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        dim = pygame.Surface((w, h), pygame.SRCALPHA)
        dim.fill((6, 8, 14, 180))
        surface.blit(dim, (0, 0))

        mx, my = pygame.mouse.get_pos()
        state["pause_buttons"].clear()

        if state["show_help"]:
            pw, ph = min(700, w - 48), min(460, h - 60)
            px, py = (w - pw) // 2, (h - ph) // 2
            _draw_beveled_panel(surface, (px, py, pw, ph), bg_alpha=235, border_col=GOLD_TRIM, radius=12)
            _draw_text(surface, hud.title_font, "Controles y guía del combate", (w // 2, py + 22), GOLD_BRIGHT, align="center")
            yy = py + 72
            for label, desc in _HELP_ITEMS:
                _draw_beveled_panel(surface, (px + 24, yy - 4, 186, 32), bg_alpha=215, border_col=GOLD_TRIM, border_alpha=120, radius=6)
                _draw_text(surface, hud.body_font, label, (px + 34, yy + 3), GOLD_BRIGHT)
                _draw_text(surface, hud.body_font, desc, (px + 226, yy + 3), (232, 236, 244))
                yy += 44
            back_rect = pygame.Rect(w // 2 - 120, py + ph - 62, 240, 42)
            hov = back_rect.collidepoint(mx, my)
            _draw_beveled_panel(
                surface,
                tuple(back_rect),
                bg_alpha=240 if hov else 200,
                border_col=GOLD_BRIGHT if hov else GOLD_TRIM,
                radius=8,
            )
            _draw_text(surface, hud.header_font, "Volver al menú", (back_rect.centerx, back_rect.y + 11), GOLD_BRIGHT if hov else (235, 240, 248), align="center")
            state["pause_buttons"].append((back_rect, "help"))
            return

        pw, ph = 380, 430
        px, py = (w - pw) // 2, (h - ph) // 2
        _draw_beveled_panel(surface, (px, py, pw, ph), bg_alpha=235, border_col=GOLD_TRIM, radius=12)
        _draw_text(surface, hud.title_font, "Partida en pausa", (w // 2, py + 22), GOLD_BRIGHT, align="center")
        _draw_beveled_panel(surface, (px + 42, py + 58, 140, 24), bg_alpha=185, border_col=GOLD_TRIM, border_alpha=110, radius=6)
        _draw_text(surface, hud.small_font, f"Chaski {session.player.profile.name}", (px + 112, py + 62), GOLD_BRIGHT, align="center")
        _draw_beveled_panel(surface, (px + 194, py + 58, 144, 24), bg_alpha=185, border_col=GOLD_TRIM, border_alpha=110, radius=6)
        _draw_text(surface, hud.small_font, f"Dificultad {session.difficulty}", (px + 266, py + 62), (185, 215, 240), align="center")

        items = [
            ("Reanudar partida", "resume"),
            ("Reiniciar partida", "restart"),
            ("Controles y ayuda", "help"),
            ("Alternar hitboxes [H]", "hitboxes"),
            ("Volver a sala de espera", "lobby"),
            ("Abandonar juego", "quit"),
        ]
        by = py + 94
        for label, action in items:
            rect = pygame.Rect(px + 34, by, pw - 68, 44)
            hov = rect.collidepoint(mx, my)
            is_danger = action == "quit"
            bcol = (235, 95, 95) if (is_danger and hov) else (GOLD_BRIGHT if hov else GOLD_TRIM)
            _draw_beveled_panel(surface, tuple(rect), bg_alpha=240 if hov else 200, border_col=bcol, radius=8)
            tcol = (255, 155, 155) if is_danger else (GOLD_BRIGHT if hov else (236, 240, 248))
            _draw_text(surface, hud.header_font, label, (rect.centerx, rect.y + 12), tcol, align="center")
            state["pause_buttons"].append((rect, action))
            by += 52

    def on_render_hud(surface: pygame.Surface) -> None:
        p = session.player
        if state["intro_timer"] > 0.0:
            hud.render_intro(surface, state["intro_timer"], INTRO_DURATION, p)
        else:
            # HUD limpio sin paneles estorbosos de controles (disponibles en menú ESC)
            hud.render(
                surface,
                p,
                session=session,
                mode="game",
                controls_lines=None,
            )
        if state["paused"]:
            _draw_pause_menu(surface)

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()
    return str(state["exit_action"])


if __name__ == "__main__":
    run()
