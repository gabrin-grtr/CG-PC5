"""Prueba Nivel 3 (Integración media del MVP): combate completo con Kay Pacha -> Puma."""

from __future__ import annotations
import time
import numpy as np
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer
from src.game.combat_session import CombatSession
from src.game.hud_renderer import GameHud


def run(region_name: str = "Wayna") -> None:
    window = GameWindow("Prueba 03 — Integración Media: Combate MVP", capture_mouse=False)
    camera = ThirdPersonCamera(window.width, window.height, distance=7.5, pitch_deg=22.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    session = CombatSession(region_name=region_name)
    camera.snap_to(session.player.position)

    hud = GameHud()
    state = {"jump_queued": False, "last_w_tap": 0.0}
    key_to_region = {
        pygame.K_F1: "Wayna",
        pygame.K_F2: "Sierra",
        pygame.K_F3: "Costa",
        pygame.K_F4: "Selva",
        pygame.K_F5: "Mar",
    }

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.VIDEORESIZE:
            camera.resize(event.w, event.h)
        elif event.type == pygame.MOUSEMOTION:
            if window.mouse_captured or pygame.mouse.get_pressed()[1]:
                camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)
        elif event.type == pygame.KEYDOWN:
            if event.key in key_to_region:
                session.switch_character(key_to_region[event.key])
            elif event.key == pygame.K_h:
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
                session.summon_guardian()
            elif event.key == pygame.K_r and session.status != "playing":
                session.restart(region_name=region_name)
                camera.snap_to(session.player.position)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                session.handle_left_click()
            elif event.button == 3:
                session.handle_right_down()
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 3:
                session.handle_right_up()

    def on_update(dt: float) -> None:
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
        camera.follow(session.player.position, dt, over_shoulder=over_shoulder)

    def on_render_3d() -> None:
        renderer.begin_frame(camera)
        renderer.draw_arena(session.arena, session.lanzon)
        renderer.draw_ground_zones(session.ground_zones)
        renderer.draw_player(session.player)
        renderer.draw_creatures(session.allies)
        renderer.draw_creatures(session.enemies)
        renderer.draw_boss(session.active_boss)
        renderer.draw_projectiles(session.projectiles)
        renderer.draw_shockwaves(session.shockwaves)

    def on_render_hud(surface: pygame.Surface) -> None:
        hud.render(
            surface,
            session.player,
            session=session,
            mode="combat",
            controls_lines=[
                ("[F1-F5] Cambiar Chaski", (252, 224, 148)),
                ("[Q] Alternar arma  |  [Shift] Cubrir", (220, 225, 235)),
                ("[1] Invocar Guardián (35 Qallpa)", (150, 230, 255)),
                ("[R] Reiniciar al terminar", (180, 190, 205)),
            ],
        )

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
