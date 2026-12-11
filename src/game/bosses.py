"""Jefes del MVP: Kay Pacha (Dios de los Vivos) y Puma Ancestral."""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .arena import ArenaWorld
from .constants import COLOR_HANAN_PACHA, COLOR_KAY_PACHA, COLOR_PUMA, COLOR_UKU_PACHA, GRAVITY


@dataclass
class Shockwave:
    """Onda expansiva en el suelo (esquivable saltando con Espacio)."""

    center: np.ndarray
    radius: float = 0.6
    max_radius: float = 12.5
    speed: float = 11.5
    damage: float = 22.0
    color: tuple[float, float, float] = (0.95, 0.65, 0.20)
    hit_player: bool = False
    alive: bool = True

    def update(self, dt: float) -> None:
        self.radius += self.speed * dt
        if self.radius >= self.max_radius:
            self.alive = False


class BossEntity:
    """Base para jefes grandes (no derribables)."""

    def __init__(
        self,
        name: str,
        position: tuple[float, float, float],
        max_hp: float,
        speed: float,
        color: tuple[float, float, float],
        scale: tuple[float, float, float],
        fly_height: float = 0.0,
    ) -> None:
        self.name = name
        self.position = np.array(position, dtype=np.float32)
        self.fly_height = fly_height
        if fly_height > 0.0:
            self.position[1] = fly_height
        self.velocity_y = 0.0
        self.grounded = fly_height <= 0.0
        self.grounded_stagger_timer = 0.0
        self.stagger_immunity_timer = 0.0
        self.ranged_stagger_accum = 0.0
        self.yaw_rad = 0.0
        self.max_hp = max_hp
        self.hp = max_hp
        self.speed = speed
        self.color = color
        self.scale = scale
        self.radius = 1.1
        self.attack_cooldown = 2.6
        self.attack_windup_timer = 0.0
        self.attack_windup_duration = 0.75
        self.attack_flash_timer = 0.0
        self.attack_anim_duration = 0.45
        self.attack_anim_kind = "melee"
        self.is_moving = False
        self.walk_cycle = 0.0
        self.special_cooldown = 7.0
        self.special_windup_timer = 0.0
        self.leap_cooldown = 4.5
        self.leap_windup_timer = 0.0
        self.recovery_timer = 0.0
        self.pending_special_pos: np.ndarray | None = None
        self.ranged_fallback_cooldown = 0.0
        self.jump_cooldown = 0.0
        self.elevated_target_timer = 0.0
        self.hit_flash_timer = 0.0
        self.spawn_timer = 0.0
        self.spawn_duration = 1.15
        self.kind = "boss"
        self.current_target: object | None = None
        self.aggro_scores: dict[int, float] = {}
        self.next_attack_breaks_guard = False
        self.siphon_timer = 0.0
        self.siphon_cooldown = 14.0
        self.exhausted_timer = 0.0
        self.voice_phase = "kay"
        self.pending_lightning_times: list[float] = []
        self.pending_lightning_positions: list[np.ndarray] = []

    def start_spawn_animation(self, duration: float = 1.15) -> None:
        self.spawn_duration = max(duration, 0.1)
        self.spawn_timer = self.spawn_duration

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    def receive_damage(self, amount: float, attacker: object | None = None) -> None:
        if self.exhausted_timer > 0.0:
            amount *= 1.40
        if self.siphon_timer > 0.0 and amount >= 18.0:
            self.siphon_timer = 0.0
            self.exhausted_timer = 2.5
            self.recovery_timer = max(self.recovery_timer, 2.5)
        self.hp = max(0.0, self.hp - amount)
        self.hit_flash_timer = 0.14
        if attacker is not None and amount > 0.0:
            aid = id(attacker)
            self.aggro_scores[aid] = self.aggro_scores.get(aid, 0.0) + amount

    def trigger_attack_visual(self, kind: str = "melee", duration: float = 0.45) -> None:
        """Dispara la fase activa de golpe/descarga sincronizada con el impacto del jefe."""
        self.attack_anim_kind = kind
        self.attack_anim_duration = max(duration, 0.10)
        self.attack_flash_timer = self.attack_anim_duration

    def decay_aggro(self, dt: float) -> None:
        self.is_moving = False
        self.spawn_timer = max(0.0, self.spawn_timer - dt)
        self.attack_flash_timer = max(0.0, self.attack_flash_timer - dt)
        for aid in list(self.aggro_scores.keys()):
            self.aggro_scores[aid] = max(0.0, self.aggro_scores[aid] - 8.0 * dt)
            if self.aggro_scores[aid] <= 0.1:
                del self.aggro_scores[aid]

    def move_towards(self, target_pos: np.ndarray, dt: float, arena: ArenaWorld, stop_dist: float = 2.0) -> float:
        dx = float(target_pos[0] - self.position[0])
        dz = float(target_pos[2] - self.position[2])
        dist = math.hypot(dx, dz)
        dy = float(target_pos[1] - self.position[1])
        if dy > 0.8:
            self.elevated_target_timer += dt
        else:
            self.elevated_target_timer = 0.0

        if self.elevated_target_timer >= 1.4 and dist < 10.0 and self.grounded and self.jump_cooldown <= 0.0:
            self.velocity_y = 11.8
            self.grounded = False
            self.jump_cooldown = 2.4

        move_mult = 0.20 if (self.special_windup_timer > 0.0 or self.leap_windup_timer > 0.0 or self.recovery_timer > 0.0) else (0.30 if self.attack_windup_timer > 0.0 else 1.0)
        if dist > stop_dist and dist > 1e-4:
            nx, nz = dx / dist, dz / dist
            eff_spd = self.speed * move_mult
            self.is_moving = eff_spd > 0.2
            self.walk_cycle += dt * max(4.0, eff_spd * 1.9)
            self.position[0] += nx * eff_spd * dt
            self.position[2] += nz * eff_spd * dt
            self.yaw_rad = math.atan2(nx, nz)
            rx, rz = arena.resolve_movement(float(self.position[0]), float(self.position[1]), float(self.position[2]), self.radius, 2.2)
            self.position[0] = rx
            self.position[2] = rz

        floor_y = arena.floor_height_at(float(self.position[0]), float(self.position[1]) + 0.35, float(self.position[2]), self.radius)
        if self.fly_height > 0.0 and self.grounded_stagger_timer <= 0.0:
            target_y = floor_y + self.fly_height
            self.position[1] += (target_y - float(self.position[1])) * min(1.0, 4.5 * dt)
            self.velocity_y = 0.0
            self.grounded = False
        else:
            self.velocity_y -= GRAVITY * dt
            self.position[1] += self.velocity_y * dt
            if self.position[1] <= floor_y:
                self.position[1] = floor_y
                self.velocity_y = 0.0
                self.grounded = True
            else:
                self.grounded = False
        return dist


class KayPachaBoss(BossEntity):
    """1.º Dios: Kay Pacha (tierra/vivos), golpe pesado y onda sísmica."""

    def __init__(self, position: tuple[float, float, float] = (0.0, 0.0, -14.0)) -> None:
        super().__init__(
            name="Kay Pacha (Dios de los Vivos)",
            position=position,
            max_hp=420.0,
            speed=4.0,
            color=COLOR_KAY_PACHA,
            scale=(1.7, 2.5, 1.7),
        )
        self.kind = "kay"


class UkuPachaBoss(BossEntity):
    """2.º Dios: Uku Pacha (muerte), maldición a distancia, veneno y paso sombrío."""

    def __init__(self, position: tuple[float, float, float] = (0.0, 0.0, -14.0)) -> None:
        super().__init__(
            name="Uku Pacha (Dios de la Muerte)",
            position=position,
            max_hp=360.0,
            speed=4.6,
            color=COLOR_UKU_PACHA,
            scale=(1.55, 2.35, 1.55),
        )
        self.kind = "uku"
        self.curse_cycle = 0


class HananPachaBoss(BossEntity):
    """3.º Dios: Hanan Pacha (cielo), alterna vuelo alto, medio y bajada dinámica."""

    ALTITUDES: dict[str, float] = {"low": 0.25, "mid": 2.6, "high": 5.6}

    def __init__(self, position: tuple[float, float, float] = (0.0, 5.0, -14.0)) -> None:
        super().__init__(
            name="Hanan Pacha (Dios del Cielo)",
            position=position,
            max_hp=380.0,
            speed=6.0,
            color=COLOR_HANAN_PACHA,
            scale=(2.0, 1.25, 2.2),
            fly_height=2.6,
        )
        self.kind = "hanan"
        self.flight_mode = "mid"
        self.flight_mode_timer = 4.0
        self.orbit_phase = 0.0
        self.element_cycle = 0

    def set_flight_mode(self, mode: str) -> None:
        self.flight_mode = mode
        self.fly_height = self.ALTITUDES.get(mode, 2.6)


class PumaAncestral(BossEntity):
    """Jefe final: Puma Ancestral nacido de la resonancia en el Lanzón."""

    def __init__(self, position: tuple[float, float, float] = (0.0, 0.0, -2.5), weakened: bool = False) -> None:
        max_hp = 460.0 if weakened else 620.0
        super().__init__(
            name="Puma Ancestral",
            position=position,
            max_hp=max_hp,
            speed=6.2,
            color=COLOR_PUMA,
            scale=(2.1, 2.0, 2.6),
        )
        self.kind = "puma"
        self.weakened = weakened
        self.combo_swipes_left = 0
        self.inherited_powers: tuple[str, ...] = () if weakened else ("kay", "uku", "hanan")


BOSS_CATALOG: list[tuple[str, str]] = [
    ("kay", "Kay Pacha (Tierra / Onda sísmica)"),
    ("uku", "Uku Pacha (Muerte / Veneno y maldición)"),
    ("hanan", "Hanan Pacha (Cielo / Volador y rayos)"),
    ("puma", "Puma Ancestral (Jefe final híbrido)"),
]

BOSS_CLASSES: dict[str, type[BossEntity]] = {
    "kay": KayPachaBoss,
    "uku": UkuPachaBoss,
    "hanan": HananPachaBoss,
    "puma": PumaAncestral,
}


def create_boss(
    kind_key: str,
    position: tuple[float, float, float] = (0.0, 0.0, -12.0),
    inherited_powers: tuple[str, ...] | None = None,
) -> BossEntity:
    cls = BOSS_CLASSES.get(kind_key, KayPachaBoss)
    boss = cls(position=position)
    if inherited_powers is not None and hasattr(boss, "inherited_powers"):
        boss.inherited_powers = inherited_powers
    return boss
