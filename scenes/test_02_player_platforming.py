"""Prueba Nivel 2 (Integración leve): Chaski, salto en plataformas, cobertura y canales de agua."""

from __future__ import annotations
import numpy as np
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer, draw_hud_text
from src.game.arena import ArenaWorld
from src.game.player import ChaskiPlayer


def run() -> None:
    window = GameWindow("Prueba 02 — Plataformeo, Cobertura y Canales de Agua", capture_mouse=False)
    camera = ThirdPersonCamera(window.width, window.height, distance=11.0, pitch_deg=24.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    arena = ArenaWorld()
    player = ChaskiPlayer(region_name="Sierra", start_pos=(0.0, 0.0, 13.0))
    camera.snap_to(player.position)
    font = pygame.font.SysFont("arial", 20, bold=True)

    state = {"jump_queued": False, "last_channel": "suelo firme"}

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION:
            if window.mouse_captured or pygame.mouse.get_pressed()[2]:
                camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                state["jump_queued"] = True
            elif event.key == pygame.K_q:
                player.toggle_secondary_weapon()

    def on_update(dt: float) -> None:
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            camera.rotate_from_mouse(-12.0 * dt * 30.0, 0.0)
        if keys[pygame.K_RIGHT]:
            camera.rotate_from_mouse(12.0 * dt * 30.0, 0.0)

        fwd = camera.forward_xz()
        right = camera.right_xz()
        move = np.zeros(3, dtype=np.float32)
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            move += fwd
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            move -= fwd
        if keys[pygame.K_d]:
            move += right
        if keys[pygame.K_a]:
            move -= right

        guard_held = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        ch = player.update(dt, move, state["jump_queued"], guard_held, arena, camera_forward_xz=fwd)
        state["jump_queued"] = False
        state["last_channel"] = ch or "suelo firme"
        camera.follow(player.position, dt)

    def on_render_3d() -> None:
        renderer.begin_frame(camera)
        renderer.draw_arena(arena)
        renderer.draw_player(player)

    def on_render_hud(surface: pygame.Surface) -> None:
        draw_hud_text(surface, font, "PRUEBA 02: Chaski + Plataformas + Canales de Agua", (20, 20), (255, 220, 120))
        draw_hud_text(
            surface,
            font,
            f"Pos: ({player.position[0]:.1f}, {player.position[1]:.2f}, {player.position[2]:.1f}) | HP: {player.hp:.0f} | Zona: {state['last_channel']}",
            (20, 48),
        )
        draw_hud_text(
            surface,
            font,
            "WASD: mover | Flechas/Clic der.: cámara | Espacio: saltar | Shift: guardia | Q: arma",
            (20, 76),
        )

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
