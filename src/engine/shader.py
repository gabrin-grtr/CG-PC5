"""Compilación de programas GLSL y envío de uniformes a la GPU."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from OpenGL.GL import (
    GL_COMPILE_STATUS,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_TRUE,
    GL_VERTEX_SHADER,
    glAttachShader,
    glCompileShader,
    glCreateProgram,
    glCreateShader,
    glDeleteProgram,
    glDeleteShader,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glShaderSource,
    glUniform1f,
    glUniform1i,
    glUniform3f,
    glUniform4fv,
    glUniformMatrix4fv,
    glUseProgram,
)


class ShaderProgram:
    """Encapsula un programa de shaders GLSL y cachea sus ubicaciones uniformes."""

    def __init__(self, vertex_path: Path, fragment_path: Path) -> None:
        vert_src = vertex_path.read_text(encoding="utf-8")
        frag_src = fragment_path.read_text(encoding="utf-8")
        vert_id = self._compile(GL_VERTEX_SHADER, vert_src, vertex_path.name)
        frag_id = self._compile(GL_FRAGMENT_SHADER, frag_src, fragment_path.name)

        self.program_id = glCreateProgram()
        glAttachShader(self.program_id, vert_id)
        glAttachShader(self.program_id, frag_id)
        glLinkProgram(self.program_id)

        linked = glGetProgramiv(self.program_id, GL_LINK_STATUS)
        if not linked:
            log = glGetProgramInfoLog(self.program_id).decode("utf-8", errors="ignore")
            raise RuntimeError(f"Error al enlazar shader program: {log}")

        glDeleteShader(vert_id)
        glDeleteShader(frag_id)
        self._uniform_cache: dict[str, int] = {}

    @staticmethod
    def _compile(shader_type: int, source: str, label: str) -> int:
        shader_id = glCreateShader(shader_type)
        glShaderSource(shader_id, source)
        glCompileShader(shader_id)
        ok = glGetShaderiv(shader_id, GL_COMPILE_STATUS)
        if ok != GL_TRUE:
            log = glGetShaderInfoLog(shader_id).decode("utf-8", errors="ignore")
            raise RuntimeError(f"Error compilando {label}: {log}")
        return shader_id

    def use(self) -> None:
        glUseProgram(self.program_id)

    def _loc(self, name: str) -> int:
        if name not in self._uniform_cache:
            self._uniform_cache[name] = glGetUniformLocation(self.program_id, name)
        return self._uniform_cache[name]

    def set_mat4(self, name: str, mat: np.ndarray) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

    def set_mat4_array(self, name: str, mats: np.ndarray) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniformMatrix4fv(loc, len(mats), GL_TRUE, np.ascontiguousarray(mats, dtype=np.float32))

    def set_vec3(self, name: str, vec: tuple[float, float, float] | np.ndarray) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform3f(loc, float(vec[0]), float(vec[1]), float(vec[2]))

    def set_vec4_array(self, name: str, arr: np.ndarray) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform4fv(loc, len(arr), arr)

    def set_float(self, name: str, value: float) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform1f(loc, float(value))

    def set_int(self, name: str, value: int) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform1i(loc, int(value))

    def dispose(self) -> None:
        if self.program_id:
            glDeleteProgram(self.program_id)
            self.program_id = 0
