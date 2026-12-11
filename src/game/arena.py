"""Definición física de la arena andina: relieves, plataformas, coberturas y canales."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from src.engine.collision_mesh import TriangleSpatialGrid
from src.engine.math3d import AABB, ray_intersects_aabb, segment_intersects_aabb_xz
from .constants import ARENA_RADIUS
from .nav_graph import NavGraph


@dataclass(frozen=True)
class WaterChannel:
    """Canal de piedra que cura o daña si el personaje lo pisa sin saltar."""

    bounds: AABB
    kind: str  # "healing" | "contaminated"
    rate_per_sec: float


@dataclass(frozen=True)
class Ramp:
    """Rampa inclinada alineada a X o Z para subir y bajar caminando entre alturas."""

    bounds: AABB
    direction: str  # "+x", "-x", "+z", "-z" hacia la parte alta
    y_low: float
    y_high: float

    def height_at(self, x: float, z: float, radius: float = 0.0) -> float | None:
        if not self.bounds.contains_xz(x, z, radius=radius):
            return None
        if self.direction == "+x":
            t = (x - self.bounds.min_x) / max(self.bounds.max_x - self.bounds.min_x, 1e-4)
        elif self.direction == "-x":
            t = (self.bounds.max_x - x) / max(self.bounds.max_x - self.bounds.min_x, 1e-4)
        elif self.direction == "+z":
            t = (z - self.bounds.min_z) / max(self.bounds.max_z - self.bounds.min_z, 1e-4)
        else:
            t = (self.bounds.max_z - z) / max(self.bounds.max_z - self.bounds.min_z, 1e-4)
        t = max(0.0, min(1.0, t))
        return self.y_low + (self.y_high - self.y_low) * t


class ArenaWorld:
    """Gestiona plataformas, rampas, túneles, coberturas, canales de agua y colisiones."""

    def __init__(self, layout: str = "standard") -> None:
        self.layout = layout
        self.arena_radius = 52.0 if layout == "colosseum" else ARENA_RADIUS
        self.ramps: list[Ramp] = []
        self.collision_grid: TriangleSpatialGrid | None = None
        self.nav_graph: NavGraph | None = None
        self.render_submeshes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        self.water_arcs: list = []
        self.foliage_cards: list[tuple[str, tuple[float, float, float], float, float, float]] = []
        self.platforms: list[AABB] = []
        self.cover_blocks: list[AABB] = []
        self.channels: list[WaterChannel] = []
        if layout == "colosseum":
            self._build_colosseum_layout()
        else:
            self._build_standard_layout()

    def _build_standard_layout(self) -> None:
        # Plataformas elevadas y altar central (Chakana)
        self.platforms: list[AABB] = [
            # Altar central (elevado ligeramente)
            AABB(center_x=0.0, center_y=0.25, center_z=0.0, half_w=3.2, half_h=0.25, half_d=3.2),
            # Terraza elevada izquierda (escalón de acceso + plataforma alta)
            AABB(center_x=-9.0, center_y=0.5, center_z=-2.0, half_w=2.2, half_h=0.5, half_d=3.0),
            AABB(center_x=-13.0, center_y=1.1, center_z=-2.0, half_w=2.5, half_h=1.1, half_d=3.5),
            # Terraza elevada derecha
            AABB(center_x=9.0, center_y=0.5, center_z=2.0, half_w=2.2, half_h=0.5, half_d=3.0),
            AABB(center_x=13.0, center_y=1.1, center_z=2.0, half_w=2.5, half_h=1.1, half_d=3.5),
        ]

        # Coberturas sólidas altas (Estelas y muros con Cabezas Clavas)
        self.cover_blocks: list[AABB] = [
            AABB(center_x=0.0, center_y=1.6, center_z=0.0, half_w=0.65, half_h=1.6, half_d=0.65),  # Lanzón
            AABB(center_x=-5.5, center_y=1.2, center_z=6.0, half_w=1.1, half_h=1.2, half_d=0.6),
            AABB(center_x=5.5, center_y=1.2, center_z=-6.0, half_w=1.1, half_h=1.2, half_d=0.6),
        ]

        # Canales de agua tallados en piedra (obligan a saltar o rodear)
        self.channels: list[WaterChannel] = [
            WaterChannel(
                bounds=AABB(center_x=0.0, center_y=0.03, center_z=8.5, half_w=7.5, half_h=0.05, half_d=1.2),
                kind="contaminated",
                rate_per_sec=10.0,
            ),
            WaterChannel(
                bounds=AABB(center_x=0.0, center_y=0.03, center_z=-8.5, half_w=7.5, half_h=0.05, half_d=1.2),
                kind="healing",
                rate_per_sec=4.0,
            ),
        ]

    def _build_colosseum_layout(self) -> None:
        """Templo-Coliseo orgánico multinivel generado con malla única y colisión 1:1."""
        from .colosseum_builder import build_colosseum_arena

        grid, submeshes, water_arcs, nav, foliage_cards = build_colosseum_arena()
        self.collision_grid = grid
        self.render_submeshes = submeshes
        self.water_arcs = water_arcs
        self.nav_graph = nav
        self.foliage_cards = foliage_cards
        # Plataforma base de referencia para la altura del Lanzón central (y = 1.6)
        self.platforms = [AABB(center_x=0.0, center_y=0.8, center_z=0.0, half_w=8.5, half_h=0.8, half_d=8.5)]
        self.cover_blocks = []
        self.channels = []

    def floor_height_at(self, x: float, y: float, z: float, radius: float = 0.45) -> float:
        """Devuelve la altura máxima transitable bajo una entidad (malla de triángulos o plataformas)."""
        if self.collision_grid is not None:
            return self.collision_grid.floor_height_at(x, y, z, radius=radius, step_height=0.65)
        best_y = 0.0
        for plat in self.platforms:
            if plat.contains_xz(x, z, radius=radius * 0.6) and y >= plat.max_y - 0.55:
                best_y = max(best_y, plat.max_y)
        for ramp in self.ramps:
            rh = ramp.height_at(x, z, radius=radius * 0.6)
            if rh is not None and y >= rh - 0.65:
                best_y = max(best_y, rh)
        return best_y

    def ceiling_height_at(self, x: float, y: float, z: float, radius: float = 0.45) -> float | None:
        """Devuelve la altura del techo más bajo sobre los pies (y) o None si está despejado."""
        if self.collision_grid is not None:
            return self.collision_grid.ceiling_height_at(x, y, z, radius=radius)
        best_ceil: float | None = None
        for plat in self.platforms:
            if plat.min_y > y + 0.1 and plat.contains_xz(x, z, radius=radius * 0.5):
                if best_ceil is None or plat.min_y < best_ceil:
                    best_ceil = plat.min_y
        return best_ceil

    def resolve_movement(
        self,
        x: float,
        y: float,
        z: float,
        radius: float = 0.5,
        height: float = 1.6,
    ) -> tuple[float, float]:
        """Resuelve colisiones horizontales contra malla de triángulos o bloques y borde de arena."""
        if self.collision_grid is not None:
            x, z = self.collision_grid.resolve_capsule_horizontal(x, y, z, radius=radius, height=height, step_height=0.58)
        else:
            for block in self.cover_blocks:
                x, z = block.resolve_horizontal_circle(x, y, z, radius, height, step_height=0.05)
            for plat in self.platforms:
                # Permite subir escalones bajos (~0.55) caminando suavemente
                x, z = plat.resolve_horizontal_circle(x, y, z, radius, height, step_height=0.58)

        # Mantener dentro del perímetro circular de la arena
        dist_sq = x * x + z * z
        max_r = self.arena_radius - radius
        if dist_sq > max_r * max_r:
            dist = math.sqrt(dist_sq)
            x = (x / dist) * max_r
            z = (z / dist) * max_r
        return x, z

    def clip_camera_ray(self, target: np.ndarray, eye: np.ndarray) -> np.ndarray:
        """Acerca la cámara si una pared o techo bloquea la vista hacia el jugador."""
        diff = eye - target
        dist = float(np.linalg.norm(diff))
        if dist < 1e-4:
            return eye
        direction = (diff / dist).astype(np.float32)
        if self.collision_grid is not None:
            hit_t = self.collision_grid.raycast(target, direction, max_dist=dist)
            if hit_t is not None and 0.25 < hit_t < dist:
                return (target + direction * max(0.8, hit_t - 0.35)).astype(np.float32)
            return eye
        best_t = dist
        for box in self.cover_blocks + self.platforms:
            hit_t = ray_intersects_aabb(target, direction, box, max_dist=dist)
            if hit_t is not None and 0.25 < hit_t < best_t:
                best_t = max(0.8, hit_t - 0.35)
        if best_t < dist:
            return (target + direction * best_t).astype(np.float32)
        return eye

    def has_line_of_sight(self, x0: float, z0: float, x1: float, z1: float, ray_y: float = 1.0) -> bool:
        """Indica si no hay ningún bloque de cobertura o pared bloqueando el disparo."""
        if self.collision_grid is not None:
            p0 = np.array([x0, ray_y, z0], dtype=np.float32)
            p1 = np.array([x1, ray_y, z1], dtype=np.float32)
            return self.collision_grid.has_line_of_sight(p0, p1)
        for block in self.cover_blocks:
            if segment_intersects_aabb_xz(x0, z0, x1, z1, block, ray_y=ray_y):
                return False
        return True

    def channel_effect_at(self, x: float, y: float, z: float) -> tuple[str | None, float]:
        """Devuelve el efecto del canal o cauce curvo de agua si el personaje está pisándolo."""
        if y > 0.25:
            return None, 0.0
        for arc in self.water_arcs:
            if arc.contains_xz(x, z):
                return arc.kind, arc.rate_per_sec
        for ch in self.channels:
            if ch.bounds.contains_xz(x, z, radius=0.15):
                return ch.kind, ch.rate_per_sec
        return None, 0.0

    def resolve_safe_spawn(self, x: float, z: float, radius: float = 0.85) -> tuple[float, float, float]:
        """Devuelve una posición de aparición libre de pilares y muros."""
        rx, rz = self.resolve_movement(x, 0.0, z, radius, 1.8)
        if math.hypot(rx - x, rz - z) <= 0.20:
            fy = self.floor_height_at(rx, 0.5, rz, radius)
            return rx, fy, rz
        if self.nav_graph is not None and self.nav_graph.nodes:
            best_pos: tuple[float, float, float] | None = None
            best_d = float("inf")
            for node in self.nav_graph.nodes:
                if node.kind not in ("ground", "room"):
                    continue
                nx, nz = float(node.position[0]), float(node.position[2])
                d = math.hypot(nx - x, nz - z)
                if d < best_d:
                    tx, tz = self.resolve_movement(nx, 0.0, nz, radius, 1.8)
                    if math.hypot(tx - nx, tz - nz) <= 0.25:
                        best_d = d
                        best_pos = (tx, float(node.position[1]), tz)
            if best_pos is not None:
                return best_pos
        fy = self.floor_height_at(rx, 0.5, rz, radius)
        return rx, fy, rz
