"""Prueba Nivel 2.5 (Laboratorio de Ataques): 5 Chaskis + bots inmortales con empuje, stun y derribo."""

from __future__ import annotations
import time
import numpy as np
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer
from src.game.attack_sandbox import AttackSandboxSession
from src.game.hud_renderer import GameHud

KEY_TO_REGION = {
    pygame.K_1: "Wayna",
    pygame.K_2: "Sierra",
    pygame.K_3: "Costa",
    pygame.K_4: "Selva",
    pygame.K_5: "Mar",
}


def run(region_name: str = "Wayna") -> None:
    window = GameWindow("Prueba 02B — Laboratorio de Ataques y Bots Inmortales", capture_mouse=False)
    camera = ThirdPersonCamera(window.width, window.height, distance=7.5, pitch_deg=22.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    session = AttackSandboxSession(region_name=region_name)
    camera.snap_to(session.player.position)

    hud = GameHud()
    state = {"jump_queued": False, "last_w_tap": 0.0}

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.VIDEORESIZE:
            camera.resize(event.w, event.h)
        elif event.type == pygame.MOUSEMOTION:
            if window.mouse_captured or pygame.mouse.get_pressed()[1]:
                camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)
        elif event.type == pygame.KEYDOWN:
            if event.key in KEY_TO_REGION:
                session.switch_character(KEY_TO_REGION[event.key])
            elif event.key == pygame.K_h:
                renderer.toggle_hitboxes()
            elif event.key == pygame.K_j:
                session.player.heal(session.player.max_hp)
                session.last_action_text = f"Vida restaurada al 100 % ({session.player.hp:.0f}/{session.player.max_hp:.0f})"
            elif event.key == pygame.K_SPACE:
                state["jump_queued"] = True
            elif event.key == pygame.K_q:
                session.player.toggle_secondary_weapon()
            elif event.key == pygame.K_w:
                now = time.monotonic()
                if now - state["last_w_tap"] < 0.28:
                    session.player.notify_double_w()
                state["last_w_tap"] = now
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
            fwd,
            aim_dir_3d=camera.forward_3d(),
            aim_point=camera.aim_world_point(),
            camera_eye=camera.eye,
        )
        state["jump_queued"] = False
        camera.follow(session.player.position, dt, over_shoulder=over_shoulder)

    def on_render_3d() -> None:
        renderer.begin_frame(camera)
        renderer.draw_arena(session.arena)
        renderer.draw_ground_zones(session.ground_zones)
        renderer.draw_player(session.player)
        renderer.draw_creatures(session.dummies)
        renderer.draw_projectiles(session.projectiles)
        renderer.draw_shockwaves(session.shockwaves)

    def on_render_hud(surface: pygame.Surface) -> None:
        down_count = sum(1 for d in session.dummies if d.is_knocked_down)
        stun_count = sum(1 for d in session.dummies if d.is_stunned)
        hud.render(
            surface,
            session.player,
            session=session,
            mode="attacks",
            controls_lines=[
                ("[1-5] Elegir Chaski (Wayna/Sierra/Costa/Selva/Mar)", (252, 224, 148)),
                ("[Q] Alternar arma  |  [Shift] Cubrir", (220, 225, 235)),
                ("[Izq / Der] Básico / Especial  |  [J] Curar", (150, 230, 255)),
            ],
            extra_footer=f"Bots inmortales: {len(session.dummies)} (1 grande inmune a derribo)  ·  Derribados: {down_count}  ·  Aturdidos: {stun_count}",
        )

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
