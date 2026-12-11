"""Prueba Nivel 4: Arena de Invocación (Enemigos, Jefes y Trío de Aliados con Qallpa y HUD completo)."""

from __future__ import annotations
import time
import numpy as np
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer
from src.game.arena_spawner_session import ArenaSpawnerSession
from src.game.constants import DEFAULT_ALLY_TRIO
from src.game.hud_renderer import GameHud


def run(region_name: str = "Wayna", ally_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO) -> None:
    window = GameWindow("Prueba 04 — Invocación de Enemigos, Jefes y Trío de Aliados", capture_mouse=False)
    camera = ThirdPersonCamera(window.width, window.height, distance=7.5, pitch_deg=22.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    session = ArenaSpawnerSession(region_name=region_name, ally_trio=ally_trio, arena_layout="colosseum")
    camera.snap_to(session.player.position, arena=session.arena)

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
                session.summon_ally_slot(0)
            elif event.key == pygame.K_2:
                session.summon_ally_slot(1)
            elif event.key == pygame.K_3:
                session.summon_ally_slot(2)
            elif event.key == pygame.K_z:
                session.cycle_enemy(-1)
            elif event.key == pygame.K_x:
                session.cycle_enemy(1)
            elif event.key == pygame.K_c:
                session.spawn_selected_enemy()
            elif event.key == pygame.K_v:
                session.cycle_boss(-1)
            elif event.key == pygame.K_b:
                session.cycle_boss(1)
            elif event.key == pygame.K_g:
                session.spawn_selected_boss()
            elif event.key == pygame.K_j:
                session.refill_hp()
            elif event.key == pygame.K_k:
                session.clear_arena()
            elif event.key == pygame.K_l:
                session.refill_qallpa()
            elif event.key == pygame.K_r:
                session.restart(region_name=session.player.profile.name)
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
        camera.follow(session.player.position, dt, over_shoulder=over_shoulder, arena=session.arena)

    def on_render_3d() -> None:
        if getattr(session, "victory", False):
            state["peace_ratio"] = min(1.0, state.get("peace_ratio", 0.0) + 0.008)
        else:
            state["peace_ratio"] = 0.0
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

    def on_render_hud(surface: pygame.Surface) -> None:
        hud.render(
            surface,
            session.player,
            session=session,
            mode="arena",
            controls_lines=[
                (f"Enemigo [Z/X]: {session.selected_enemy_label}", (255, 190, 190)),
                ("  [C] Invocar enemigo", (215, 220, 230)),
                (f"Jefe [V/B]: {session.selected_boss_label}", (255, 220, 140)),
                ("  [G] Invocar jefe", (215, 220, 230)),
                ("[F1-F5] Chaski  |  [J] HP 100%  |  [K] Limpiar", (150, 230, 255)),
                ("[L] Qallpa  |  [R] Reiniciar  |  [F11] Fullscreen", (150, 230, 255)),
            ],
        )

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
