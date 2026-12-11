"""Ventana principal PyGame + contexto PyOpenGL 3.30 core."""

from __future__ import annotations
from pathlib import Path
from typing import Callable
import pygame
from pygame.locals import DOUBLEBUF, FULLSCREEN, OPENGL, RESIZABLE
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    glClear,
    glClearColor,
    glEnable,
    glViewport,
)
from .hud import HudOverlay
from .shader import ShaderProgram

SHADERS_DIR = Path(__file__).resolve().parent.parent / "shaders"


class GameWindow:
    """Administra la ventana, el contexto OpenGL, el reloj y el bucle de escena."""

    def __init__(
        self,
        title: str,
        width: int = 1200,
        height: int = 720,
        capture_mouse: bool = True,
        esc_toggles_mouse: bool = True,
        fullscreen: bool = False,
    ) -> None:
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)

        self.windowed_size = (width, height)
        self.fullscreen = fullscreen
        if fullscreen:
            self.screen = pygame.display.set_mode((0, 0), DOUBLEBUF | OPENGL | FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL | RESIZABLE)
        self.width, self.height = self.screen.get_size()
        pygame.display.set_caption(title)

        glViewport(0, 0, self.width, self.height)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glClearColor(0.36, 0.62, 0.88, 1.0)

        self.world_shader = ShaderProgram(SHADERS_DIR / "world.vert", SHADERS_DIR / "world.frag")
        self.hud_shader = ShaderProgram(SHADERS_DIR / "hud.vert", SHADERS_DIR / "hud.frag")
        self.hud = HudOverlay(self.width, self.height, self.hud_shader)
        self.clock = pygame.time.Clock()
        self.mouse_captured = capture_mouse
        self.esc_toggles_mouse = esc_toggles_mouse
        self._running = False
        self._apply_mouse_capture()
        pygame.event.get()  # Descartar eventos iniciales de creación de ventana

    def _apply_mouse_capture(self) -> None:
        pygame.event.set_grab(self.mouse_captured)
        pygame.mouse.set_visible(not self.mouse_captured)
        if hasattr(pygame.mouse, "set_relative_mode"):
            pygame.mouse.set_relative_mode(self.mouse_captured)
        pygame.mouse.get_rel()  # Limpiar salto inicial del cursor

    def _rebuild_viewport_and_hud(self, new_w: int, new_h: int) -> None:
        self.width = max(320, new_w)
        self.height = max(240, new_h)
        glViewport(0, 0, self.width, self.height)
        self.hud.dispose()
        self.hud = HudOverlay(self.width, self.height, self.hud_shader)
        pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, size=(self.width, self.height), w=self.width, h=self.height))

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.windowed_size = (self.width, self.height)
            self.screen = pygame.display.set_mode((0, 0), DOUBLEBUF | OPENGL | FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, DOUBLEBUF | OPENGL | RESIZABLE)
        new_w, new_h = self.screen.get_size()
        self._rebuild_viewport_and_hud(new_w, new_h)
        self._apply_mouse_capture()

    def set_mouse_captured(self, captured: bool) -> None:
        self.mouse_captured = bool(captured)
        self._apply_mouse_capture()

    def toggle_mouse_capture(self) -> None:
        self.mouse_captured = not self.mouse_captured
        self._apply_mouse_capture()

    def stop(self) -> None:
        self._running = False

    def run(
        self,
        on_event: Callable[[pygame.event.Event], None],
        on_update: Callable[[float], None],
        on_render_3d: Callable[[], None],
        on_render_hud: Callable[[pygame.Surface], None],
        fps: int = 60,
    ) -> None:
        """Ejecuta el bucle principal hasta recibir QUIT."""
        self._running = True
        while self._running:
            dt = min(self.clock.tick(fps) / 1000.0, 0.05)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                    break
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and self.esc_toggles_mouse:
                    self.toggle_mouse_capture()
                elif event.type == pygame.KEYDOWN and (
                    event.key == pygame.K_F11 or (event.key == pygame.K_RETURN and (event.mod & pygame.KMOD_ALT))
                ):
                    self.toggle_fullscreen()
                    continue
                elif event.type == pygame.VIDEORESIZE and (event.w != self.width or event.h != self.height):
                    if not self.fullscreen:
                        self.screen = pygame.display.set_mode((event.w, event.h), DOUBLEBUF | OPENGL | RESIZABLE)
                        self._rebuild_viewport_and_hud(event.w, event.h)
                        continue
                on_event(event)

            if not self._running:
                break

            on_update(dt)

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            on_render_3d()

            hud_surface = self.hud.clear()
            on_render_hud(hud_surface)
            self.hud.render()

            pygame.display.flip()

        self.hud.dispose()
        self.world_shader.dispose()
        self.hud_shader.dispose()
        pygame.quit()
