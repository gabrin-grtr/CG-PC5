"""Prueba Nivel 5 (GUI): Transición atmosférica progresiva de Caos (atardecer/noche) a Paz al vencer."""

from __future__ import annotations
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.scene_renderer import ArenaSceneRenderer, draw_hud_text
from src.game.arena import ArenaWorld
from src.game.lanzon import LanzonMonolith
from src.game.player import ChaskiPlayer


def run(region_name: str = "Wayna") -> None:
    window = GameWindow("Prueba 05 — Transición Caos -> Paz (Victoria)", capture_mouse=True)
    camera = ThirdPersonCamera(window.width, window.height, distance=10.5, pitch_deg=22.0)
    renderer = ArenaSceneRenderer(window.world_shader)
    arena = ArenaWorld(layout="colosseum")
    lanzon = LanzonMonolith()
    player = ChaskiPlayer(region_name=region_name, start_pos=(0.0, 0.0, 16.5))
    camera.snap_to(player.position, height_offset=1.35)
    font = pygame.font.SysFont("arial", 20, bold=True)

    state = {
        "peace_ratio": 0.0,
        "victory_triggered": False,
        "jump_queued": False,
    }

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION and window.mouse_captured:
            camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                state["jump_queued"] = True
            elif event.key == pygame.K_v:
                state["victory_triggered"] = True
            elif event.key == pygame.K_r:
                state["victory_triggered"] = False
                state["peace_ratio"] = 0.0
            elif event.key == pygame.K_h:
                renderer.toggle_hitboxes()

    def on_update(dt: float) -> None:
        keys = pygame.key.get_pressed()
        fwd = camera.forward_xz()
        right = camera.right_xz()
        move_x = 0.0
        move_z = 0.0
        if keys[pygame.K_w]:
            move_x += float(fwd[0])
            move_z += float(fwd[2])
        if keys[pygame.K_s]:
            move_x -= float(fwd[0])
            move_z -= float(fwd[2])
        if keys[pygame.K_d]:
            move_x += float(right[0])
            move_z += float(right[2])
        if keys[pygame.K_a]:
            move_x -= float(right[0])
            move_z -= float(right[2])

        import numpy as np
        move = np.array([move_x, 0.0, move_z], dtype=np.float32)
        player.update(
            dt,
            move,
            jump_pressed=state["jump_queued"],
            guard_held=bool(pygame.mouse.get_pressed()[2]),
            arena=arena,
            camera_forward_xz=fwd,
        )
        state["jump_queued"] = False

        if state["victory_triggered"] and state["peace_ratio"] < 1.0:
            state["peace_ratio"] = min(1.0, state["peace_ratio"] + dt / 4.5)
        elif not state["victory_triggered"] and state["peace_ratio"] > 0.0:
            state["peace_ratio"] = max(0.0, state["peace_ratio"] - dt / 2.5)

        if keys[pygame.K_RIGHTBRACKET] or keys[pygame.K_EQUALS]:
            state["victory_triggered"] = False
            state["peace_ratio"] = min(1.0, state["peace_ratio"] + dt * 0.45)
        if keys[pygame.K_LEFTBRACKET] or keys[pygame.K_MINUS]:
            state["victory_triggered"] = False
            state["peace_ratio"] = max(0.0, state["peace_ratio"] - dt * 0.45)

        lanzon.charge = 25.0 + 75.0 * (1.0 - state["peace_ratio"])
        camera.follow(player.position, dt, arena=arena)

    def on_render_3d() -> None:
        renderer.begin_frame(camera, peace_ratio=state["peace_ratio"])
        renderer.draw_arena(arena, lanzon)
        renderer.draw_player(player)

    def on_render_hud(surface: pygame.Surface) -> None:
        p_pct = int(round(state["peace_ratio"] * 100))
        estado = "PAZ RESTAURADA" if p_pct >= 98 else ("TRANSICIÓN DE VICTORIA..." if state["victory_triggered"] else "CAOS (TORMENTA / CREPÚSCULO)")
        col = (140, 255, 170) if p_pct >= 98 else (230, 175, 255)
        draw_hud_text(surface, font, f"PRUEBA 05 — {estado} ({p_pct}% Paz)", (20, 20), col)
        draw_hud_text(surface, font, "V: Simular Victoria (Caos -> Paz) | R: Volver a Caos | +/-: Ajuste manual | WASD+Espacio: Mover", (20, 48))

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
