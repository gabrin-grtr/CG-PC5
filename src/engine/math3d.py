"""Utilidades matemáticas 3D, matrices MVP y geometría de colisión."""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np


def vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Crea un vector 3D float32."""
    return np.array([x, y, z], dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    """Devuelve el vector unitario o cero si su norma es despreciable."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def identity_mat4() -> np.ndarray:
    """Matriz identidad 4x4 float32."""
    return np.identity(4, dtype=np.float32)


def translate_mat4(x: float, y: float, z: float) -> np.ndarray:
    """Matriz de traslación 4x4."""
    m = identity_mat4()
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def scale_mat4(sx: float, sy: float, sz: float) -> np.ndarray:
    """Matriz de escalado 4x4."""
    m = identity_mat4()
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def rotate_y_mat4(angle_rad: float) -> np.ndarray:
    """Matriz de rotación alrededor del eje Y (en radianes)."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = identity_mat4()
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def rotate_x_mat4(angle_rad: float) -> np.ndarray:
    """Matriz de rotación alrededor del eje X (en radianes)."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = identity_mat4()
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def rotate_z_mat4(angle_rad: float) -> np.ndarray:
    """Matriz de rotación alrededor del eje Z (en radianes)."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    m = identity_mat4()
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def compose_model_mat4(
    position: tuple[float, float, float] | np.ndarray,
    yaw_rad: float = 0.0,
    scale: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> np.ndarray:
    """Construye la matriz modelo TRS (traslación * rotación Y-X-Z * escala) sin asignaciones intermedias."""
    cy = math.cos(yaw_rad)
    sy = math.sin(yaw_rad)
    sx = float(scale[0])
    sy_s = float(scale[1])
    sz = float(scale[2])
    m = np.empty((4, 4), dtype=np.float32)

    if abs(pitch_rad) <= 1e-5 and abs(roll_rad) <= 1e-5:
        m[0, 0] = cy * sx
        m[0, 1] = 0.0
        m[0, 2] = sy * sz
        m[1, 0] = 0.0
        m[1, 1] = sy_s
        m[1, 2] = 0.0
        m[2, 0] = -sy * sx
        m[2, 1] = 0.0
        m[2, 2] = cy * sz
    else:
        cp = math.cos(pitch_rad)
        sp = math.sin(pitch_rad)
        cr = math.cos(roll_rad)
        sr = math.sin(roll_rad)
        # R = Ry * Rx * Rz
        r00 = cy * cr + sy * sp * sr
        r01 = -cy * sr + sy * sp * cr
        r02 = sy * cp
        r10 = cp * sr
        r11 = cp * cr
        r12 = -sp
        r20 = -sy * cr + cy * sp * sr
        r21 = sy * sr + cy * sp * cr
        r22 = cy * cp
        m[0, 0] = r00 * sx
        m[0, 1] = r01 * sy_s
        m[0, 2] = r02 * sz
        m[1, 0] = r10 * sx
        m[1, 1] = r11 * sy_s
        m[1, 2] = r12 * sz
        m[2, 0] = r20 * sx
        m[2, 1] = r21 * sy_s
        m[2, 2] = r22 * sz

    m[0, 3] = float(position[0])
    m[1, 3] = float(position[1])
    m[2, 3] = float(position[2])
    m[3, 0] = 0.0
    m[3, 1] = 0.0
    m[3, 2] = 0.0
    m[3, 3] = 1.0
    return m


def perspective_mat4(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Matriz de proyección en perspectiva estándar OpenGL."""
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_mat4(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Matriz de vista hacia un objetivo."""
    forward = normalize(target - eye)
    right = normalize(np.cross(forward, up))
    true_up = np.cross(right, forward)

    m = identity_mat4()
    m[0, 0:3] = right
    m[1, 0:3] = true_up
    m[2, 0:3] = -forward
    m[0, 3] = -float(np.dot(right, eye))
    m[1, 3] = -float(np.dot(true_up, eye))
    m[2, 3] = float(np.dot(forward, eye))
    return m


@dataclass(frozen=True)
class AABB:
    """Caja alineada a los ejes para plataformas, coberturas y zonas."""

    center_x: float
    center_y: float
    center_z: float
    half_w: float
    half_h: float
    half_d: float

    @property
    def min_x(self) -> float:
        return self.center_x - self.half_w

    @property
    def max_x(self) -> float:
        return self.center_x + self.half_w

    @property
    def min_y(self) -> float:
        return self.center_y - self.half_h

    @property
    def max_y(self) -> float:
        return self.center_y + self.half_h

    @property
    def min_z(self) -> float:
        return self.center_z - self.half_d

    @property
    def max_z(self) -> float:
        return self.center_z + self.half_d

    def contains_xz(self, x: float, z: float, radius: float = 0.0) -> bool:
        """Indica si un círculo en el plano XZ intersecta la huella de la caja."""
        return (
            (self.min_x - radius) <= x <= (self.max_x + radius)
            and (self.min_z - radius) <= z <= (self.max_z + radius)
        )

    def resolve_horizontal_circle(
        self, x: float, y: float, z: float, radius: float, height: float, step_height: float = 0.0
    ) -> tuple[float, float]:
        """Empuja fuera del bloque sólido si hay solapamiento vertical y horizontal."""
        if y >= self.max_y - step_height or (y + height) <= self.min_y + 0.05:
            return x, z
        closest_x = max(self.min_x, min(x, self.max_x))
        closest_z = max(self.min_z, min(z, self.max_z))
        dx = x - closest_x
        dz = z - closest_z
        dist_sq = dx * dx + dz * dz
        if dist_sq >= radius * radius:
            return x, z
        if dist_sq > 1e-8:
            dist = math.sqrt(dist_sq)
            push = radius - dist
            return x + (dx / dist) * push, z + (dz / dist) * push
        # Centro exactamente dentro: empujar por el eje de menor penetración
        pen_left = abs(x - self.min_x)
        pen_right = abs(self.max_x - x)
        pen_front = abs(z - self.min_z)
        pen_back = abs(self.max_z - z)
        min_pen = min(pen_left, pen_right, pen_front, pen_back)
        if min_pen == pen_left:
            return self.min_x - radius, z
        if min_pen == pen_right:
            return self.max_x + radius, z
        if min_pen == pen_front:
            return x, self.min_z - radius
        return x, self.max_z + radius


def segment_intersects_aabb_xz(
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    box: AABB,
    ray_y: float = 1.0,
) -> bool:
    """Comprueba si un segmento entre dos puntos choca con un obstáculo alto."""
    if ray_y < box.min_y or ray_y > box.max_y:
        return False
    dx = x1 - x0
    dz = z1 - z0
    t_min = 0.0
    t_max = 1.0
    for p0, d, b_min, b_max in (
        (x0, dx, box.min_x, box.max_x),
        (z0, dz, box.min_z, box.max_z),
    ):
        if abs(d) < 1e-6:
            if p0 < b_min or p0 > b_max:
                return False
        else:
            t1 = (b_min - p0) / d
            t2 = (b_max - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def ray_intersects_aabb(
    origin: np.ndarray,
    direction: np.ndarray,
    box: AABB,
    max_dist: float = 20.0,
) -> float | None:
    """Devuelve la distancia t de impacto si el rayo 3D intersecta la caja, o None."""
    t_min = 0.0
    t_max = max_dist
    mins = (box.min_x, box.min_y, box.min_z)
    maxs = (box.max_x, box.max_y, box.max_z)
    for axis in range(3):
        o = float(origin[axis])
        d = float(direction[axis])
        if abs(d) < 1e-6:
            if o < mins[axis] or o > maxs[axis]:
                return None
        else:
            t1 = (mins[axis] - o) / d
            t2 = (maxs[axis] - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return t_min
