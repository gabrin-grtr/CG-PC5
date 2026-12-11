"""Grafo de navegación (NavGraph) con A* para rutas multi-nivel de criaturas."""

from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import numpy as np


@dataclass
class NavNode:
    """Nodo transitable en la arena (plaza, rampa, túnel, cuarto o gradería)."""

    node_id: int
    position: np.ndarray
    kind: str = "ground"  # "ground" | "ramp" | "tunnel" | "room" | "terrace"


class NavGraph:
    """Grafo ponderado 3D para que aliados y enemigos rodeen muros, entren a túneles y suban rampas."""

    def __init__(self) -> None:
        self.nodes: list[NavNode] = []
        self.edges: dict[int, list[tuple[int, float]]] = {}

    def add_node(self, position: tuple[float, float, float] | np.ndarray, kind: str = "ground") -> int:
        nid = len(self.nodes)
        pos = np.array(position, dtype=np.float32)
        self.nodes.append(NavNode(node_id=nid, position=pos, kind=kind))
        self.edges[nid] = []
        return nid

    def connect(self, a: int, b: int, bidirectional: bool = True, cost_scale: float = 1.0) -> None:
        dist = float(np.linalg.norm(self.nodes[a].position - self.nodes[b].position)) * cost_scale
        self.edges[a].append((b, dist))
        if bidirectional:
            self.edges[b].append((a, dist))

    def nearest_node(self, pos: np.ndarray, max_vertical_diff: float | None = None) -> int | None:
        """Devuelve el índice del nodo más cercano a pos (opcionalmente filtrando diferencia de altura)."""
        best_id: int | None = None
        best_d = float("inf")
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        for node in self.nodes:
            dy = abs(float(node.position[1]) - py)
            if max_vertical_diff is not None and dy > max_vertical_diff:
                continue
            d = math.sqrt((float(node.position[0]) - px) ** 2 + (dy * 1.4) ** 2 + (float(node.position[2]) - pz) ** 2)
            if d < best_d:
                best_d = d
                best_id = node.node_id
        return best_id

    def is_fully_connected(self) -> bool:
        """Verifica conectividad total del grafo (útil como QA Gate de mapa)."""
        if not self.nodes:
            return True
        visited: set[int] = set()
        stack = [0]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nb, _ in self.edges.get(cur, []):
                if nb not in visited:
                    stack.append(nb)
        return len(visited) == len(self.nodes)

    def find_path(self, start_pos: np.ndarray, goal_pos: np.ndarray) -> list[np.ndarray]:
        """Calcula ruta A* entre start_pos y goal_pos devolviendo la secuencia de waypoints."""
        if not self.nodes:
            return [goal_pos.astype(np.float32)]

        start_id = self.nearest_node(start_pos, max_vertical_diff=2.2)
        if start_id is None:
            start_id = self.nearest_node(start_pos)
        goal_id = self.nearest_node(goal_pos, max_vertical_diff=2.2)
        if goal_id is None:
            goal_id = self.nearest_node(goal_pos)
        if start_id is None or goal_id is None:
            return [goal_pos.astype(np.float32)]
        if start_id == goal_id:
            return [goal_pos.astype(np.float32)]

        goal_node_pos = self.nodes[goal_id].position
        open_heap: list[tuple[float, int]] = [(0.0, start_id)]
        came_from: dict[int, int] = {}
        g_score: dict[int, float] = {start_id: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal_id:
                path: list[np.ndarray] = []
                cur = current
                while cur in came_from:
                    path.append(self.nodes[cur].position)
                    cur = came_from[cur]
                path.reverse()
                path.append(goal_pos.astype(np.float32))
                return path

            cur_g = g_score[current]
            for nb, cost in self.edges.get(current, []):
                tentative = cur_g + cost
                if tentative < g_score.get(nb, float("inf")):
                    came_from[nb] = current
                    g_score[nb] = tentative
                    h = float(np.linalg.norm(self.nodes[nb].position - goal_node_pos))
                    heapq.heappush(open_heap, (tentative + h, nb))

        return [goal_pos.astype(np.float32)]

    def next_waypoint(
        self,
        current_pos: np.ndarray,
        goal_pos: np.ndarray,
        collision_grid: object | None = None,
    ) -> np.ndarray:
        """Devuelve el siguiente punto al que debe dirigirse una criatura."""
        dy = abs(float(goal_pos[1]) - float(current_pos[1]))
        if dy <= 0.8 and collision_grid is not None and hasattr(collision_grid, "has_line_of_sight"):
            p0 = current_pos + np.array([0.0, 0.9, 0.0], dtype=np.float32)
            p1 = goal_pos + np.array([0.0, 0.9, 0.0], dtype=np.float32)
            if collision_grid.has_line_of_sight(p0, p1):
                return goal_pos.astype(np.float32)

        path = self.find_path(current_pos, goal_pos)
        for wp in path:
            if float(np.hypot(float(wp[0] - current_pos[0]), float(wp[2] - current_pos[2]))) > 1.0 or abs(float(wp[1] - current_pos[1])) > 0.6:
                return wp
        return goal_pos.astype(np.float32)
