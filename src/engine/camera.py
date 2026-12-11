"""Cámara orbital dinámica en tercera persona."""

from __future__ import annotations
import math
import numpy as np
from .math3d import look_at_mat4, perspective_mat4, vec3


class ThirdPersonCamera:
    """Cámara orbital suave alrededor de un objetivo en tercera persona."""

    def __init__(self, width: int, height: int, distance: float = 7.2, pitch_deg: float = 22.0) -> None:
        self.aspect = width / max(height, 1)
        self.yaw_deg = 0.0
        self.pitch_deg = pitch_deg
        self.distance = distance
        self.target = vec3(0.0, 1.2, 0.0)
        self.eye = vec3(0.0, 4.0, distance)
        self.sensitivity = 0.22
        self.projection = perspective_mat4(60.0, self.aspect, 0.1, 280.0)

    def resize(self, width: int, height: int) -> None:
        self.aspect = width / max(height, 1)
        self.projection = perspective_mat4(60.0, self.aspect, 0.1, 280.0)

    def rotate_from_mouse(self, dx: float, dy: float) -> None:
        """Actualiza ángulos orbitales permitiendo mirar hacia arriba (-65°) y abajo (+75°)."""
        self.yaw_deg = (self.yaw_deg - dx * self.sensitivity) % 360.0
        self.pitch_deg = max(-65.0, min(75.0, self.pitch_deg + dy * self.sensitivity))

    def zoom(self, delta: float) -> None:
        self.distance = max(3.8, min(24.0, self.distance - delta * 1.1))

    def snap_to(self, target_pos: np.ndarray, height_offset: float = 1.4, arena: object | None = None) -> None:
        """Coloca inmediatamente la cámara sobre el objetivo sin interpolación inicial."""
        self.target = np.array(
            [float(target_pos[0]), float(target_pos[1]) + height_offset, float(target_pos[2])],
            dtype=np.float32,
        )
        self._update_eye_from_angles(arena=arena)

    def _update_eye_from_angles(self, arena: object | None = None) -> None:
        yaw_rad = math.radians(self.yaw_deg)
        pitch_rad = math.radians(self.pitch_deg)
        sin_p = math.sin(pitch_rad)
        cos_p = math.cos(pitch_rad)

        eff_dist = self.distance
        floor_min_y = 0.35
        target_y = float(self.target[1])
        # Si la cámara toca el suelo al mirar hacia arriba, se acerca al jugador manteniendo el ángulo
        if sin_p < -1e-4 and (target_y + eff_dist * sin_p) < floor_min_y:
            eff_dist = max(1.6, (floor_min_y - target_y) / sin_p)

        horiz = eff_dist * cos_p
        vert = eff_dist * sin_p
        eye_y = max(floor_min_y, target_y + vert)
        eye = vec3(
            float(self.target[0]) + horiz * math.sin(yaw_rad),
            eye_y,
            float(self.target[2]) + horiz * math.cos(yaw_rad),
        )
        if arena is not None and hasattr(arena, "clip_camera_ray"):
            eye = arena.clip_camera_ray(self.target, eye)
        self.eye = eye

    def forward_3d(self) -> np.ndarray:
        """Vector unitario 3D real hacia donde apunta la cámara (sin desfase artificial)."""
        diff = self.target - self.eye
        norm = float(np.linalg.norm(diff))
        if norm < 1e-5:
            return self.forward_xz()
        return (diff / norm).astype(np.float32)

    def aim_world_point(self, distance: float = 28.0) -> np.ndarray:
        """Punto 3D de puntería proyectado desde la altura del personaje, no desde el ojo aéreo."""
        return (self.target + self.forward_3d() * distance).astype(np.float32)

    def follow(
        self,
        target_pos: np.ndarray,
        dt: float,
        height_offset: float = 1.65,
        over_shoulder: bool = False,
        arena: object | None = None,
    ) -> None:
        """Interpola el foco de cámara detrás del personaje (y sobre el hombro al apuntar)."""
        right = self.right_xz() if over_shoulder else np.zeros(3, dtype=np.float32)
        fwd = self.forward_xz() if over_shoulder else np.zeros(3, dtype=np.float32)
        shoulder_x = float(right[0]) * 0.65 + float(fwd[0]) * 0.8
        shoulder_z = float(right[2]) * 0.65 + float(fwd[2]) * 0.8
        h_off = 1.85 if over_shoulder else height_offset

        desired_target = np.array(
            [float(target_pos[0]) + shoulder_x, float(target_pos[1]) + h_off, float(target_pos[2]) + shoulder_z],
            dtype=np.float32,
        )
        alpha = min(1.0, dt * 10.0)
        self.target = self.target + (desired_target - self.target) * alpha
        self._update_eye_from_angles(arena=arena)

    def forward_xz(self) -> np.ndarray:
        """Vector unitario hacia donde mira la cámara en el plano XZ."""
        yaw_rad = math.radians(self.yaw_deg)
        return np.array([-math.sin(yaw_rad), 0.0, -math.cos(yaw_rad)], dtype=np.float32)

    def right_xz(self) -> np.ndarray:
        """Vector unitario hacia la derecha de la cámara en el plano XZ."""
        yaw_rad = math.radians(self.yaw_deg)
        return np.array([math.cos(yaw_rad), 0.0, -math.sin(yaw_rad)], dtype=np.float32)

    def view_matrix(self) -> np.ndarray:
        return look_at_mat4(self.eye, self.target, vec3(0.0, 1.0, 0.0))
