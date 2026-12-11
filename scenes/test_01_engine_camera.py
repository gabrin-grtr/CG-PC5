"""Prueba Nivel 1 (GUI): motor PyOpenGL 3.30, arena con relieves y cámara orbital."""

from __future__ import annotations
import pygame
from src.engine.app import GameWindow
from src.engine.camera import ThirdPersonCamera
from src.engine.math3d import vec3
from src.engine.scene_renderer import ArenaSceneRenderer, draw_hud_text
from src.game.arena import ArenaWorld
from src.game.lanzon import LanzonMonolith


def run() -> None:
    window = GameWindow("Prueba 01 — Motor OpenGL y Cámara Orbital", capture_mouse=False)
    camera = ThirdPersonCamera(window.width, window.height, distance=20.0, pitch_deg=32.0)
    camera.snap_to(vec3(0.0, 0.5, 0.0), height_offset=0.5)
    renderer = ArenaSceneRenderer(window.world_shader)
    arena = ArenaWorld()
    lanzon = LanzonMonolith()
    font = pygame.font.SysFont("arial", 20, bold=True)

    def on_event(event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION:
            if window.mouse_captured or pygame.mouse.get_pressed()[0] or pygame.mouse.get_pressed()[2]:
                camera.rotate_from_mouse(event.rel[0], event.rel[1])
        elif event.type == pygame.MOUSEWHEEL:
            camera.zoom(event.y)

    def on_update(dt: float) -> None:
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            camera.rotate_from_mouse(-10.0 * dt * 30.0, 0.0)
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            camera.rotate_from_mouse(10.0 * dt * 30.0, 0.0)
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            camera.rotate_from_mouse(0.0, -8.0 * dt * 30.0)
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            camera.rotate_from_mouse(0.0, 8.0 * dt * 30.0)
        lanzon.charge = (lanzon.charge + 12.0 * dt) % 100.0
        camera.follow(vec3(0.0, 0.5, 0.0), dt, height_offset=0.5)

    def on_render_3d() -> None:
        renderer.begin_frame(camera)
        renderer.draw_arena(arena, lanzon)

    def on_render_hud(surface: pygame.Surface) -> None:
        draw_hud_text(surface, font, "PRUEBA 01: Motor OpenGL + Cámara Orbital + Relieves", (20, 20), (255, 220, 120))
        draw_hud_text(surface, font, "Arrastra con ratón o usa Flechas/WASD para rotar | Rueda: zoom | ESC: capturar ratón", (20, 48))

    try:
        window.run(on_event, on_update, on_render_3d, on_render_hud)
    finally:
        renderer.dispose()


if __name__ == "__main__":
    run()
