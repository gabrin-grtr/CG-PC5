"""Criaturas sanas (aliadas), corruptas, bots de entrenamiento y proyectiles."""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .arena import ArenaWorld
from .constants import (
    COLOR_ALLY_COLIBRI,
    COLOR_ALLY_CONDOR,
    COLOR_ALLY_HEALTHY,
    COLOR_ALLY_LLAMA,
    COLOR_ALLY_ZORRO,
    COLOR_CORRUPT_BEETLE,
    COLOR_CORRUPT_CHINI,
    COLOR_CORRUPT_DARK,
    COLOR_CORRUPT_FARDO,
    COLOR_CORRUPT_HAWK,
    COLOR_CORRUPT_PRIEST,
    COLOR_DUMMY,
    COLOR_DUMMY_LARGE,
    COLOR_MURMULLO,
    GRAVITY,
)


@dataclass
class Projectile:
    """Proyectil de arma secundaria o habilidad a distancia."""

    position: np.ndarray
    velocity: np.ndarray
    damage: float
    from_player: bool
    color: tuple[float, float, float]
    radius: float = 0.28
    ttl: float = 2.2
    gravity: float = 0.0
    bounces: int = 0
    homing_target: object | None = None
    knockback_speed: float = 3.0
    is_roots_seed: bool = False
    explodes_on_ttl: bool = False
    explosion_radius: float = 3.2
    explode_pending: bool = False
    proj_kind: str = "normal"  # "normal" | "heavy_curse" | "fire" | "ice" | "wind"
    alive: bool = True

    def update(self, dt: float, arena: ArenaWorld) -> None:
        if not self.alive:
            return
        if self.homing_target is not None and getattr(self.homing_target, "alive", False):
            target_pos = self.homing_target.position + np.array([0.0, 0.9, 0.0], dtype=np.float32)
            diff = target_pos - self.position
            dist = float(np.linalg.norm(diff))
            if dist > 0.1:
                speed = max(12.0, float(np.linalg.norm(self.velocity)))
                self.velocity = (diff / dist).astype(np.float32) * speed

        prev_x, prev_z = float(self.position[0]), float(self.position[2])
        self.velocity[1] -= self.gravity * dt
        self.position = self.position + self.velocity * dt
        self.ttl -= dt
        if self.ttl <= 0.0:
            if self.explodes_on_ttl:
                self.explode_pending = True
            self.alive = False
            return

        floor_y = arena.floor_height_at(float(self.position[0]), float(self.position[1]) + 0.25, float(self.position[2]), self.radius)
        min_y = (floor_y + 0.15) if (self.is_roots_seed or self.explodes_on_ttl) else 0.15
        if self.position[1] <= min_y:
            if self.bounces > 0:
                self.position[1] = min_y
                # Pierde energía elástica en cada rebote
                self.velocity[1] = abs(self.velocity[1]) * 0.45
                self.velocity[0] *= 0.65
                self.velocity[2] *= 0.65
                self.bounces -= 1
            elif self.explodes_on_ttl:
                # Se queda quieta en el suelo esperando que termine su mecha para explotar
                self.position[1] = min_y
                self.velocity[:] = 0.0
                self.gravity = 0.0
            else:
                self.position[1] = floor_y
                self.alive = False
                return

        if not arena.has_line_of_sight(prev_x, prev_z, float(self.position[0]), float(self.position[2]), float(self.position[1])):
            if self.explodes_on_ttl:
                # Rebotar contra paredes/estelas perdiendo energía elástica
                cur_x, cur_z, cur_y = float(self.position[0]), float(self.position[2]), float(self.position[1])
                blocked_x = not arena.has_line_of_sight(prev_x, prev_z, cur_x, prev_z, cur_y)
                blocked_z = not arena.has_line_of_sight(prev_x, prev_z, prev_x, cur_z, cur_y)
                if blocked_x:
                    self.velocity[0] = -float(self.velocity[0]) * 0.65
                    self.position[0] = prev_x
                if blocked_z or not blocked_x:
                    self.velocity[2] = -float(self.velocity[2]) * 0.65
                    self.position[2] = prev_z
            else:
                self.alive = False


@dataclass
class GroundZone:
    """Zona persistente en el suelo (por ejemplo, Raíces Vivas de Selva)."""

    center: np.ndarray
    radius: float
    ttl: float
    damage_per_sec: float
    color: tuple[float, float, float]
    kind: str = "roots"
    tick_interval: float = 0.65
    tick_timer: float = 0.0
    alive: bool = True


class Creature:
    """Base común para criaturas invocadas, corruptas y bots inmortales de prueba."""

    def __init__(
        self,
        name: str,
        kind: str,
        is_ally: bool,
        position: tuple[float, float, float],
        max_hp: float,
        speed: float,
        damage: float,
        color: tuple[float, float, float],
        scale: tuple[float, float, float],
        is_large: bool = False,
        immortal: bool = False,
        fly_height: float = 0.0,
    ) -> None:
        self.name = name
        self.kind = kind
        self.is_ally = is_ally
        self.position = np.array(position, dtype=np.float32)
        self.fly_height = fly_height
        if fly_height > 0.0:
            self.position[1] = fly_height
        self.velocity_xz = np.zeros(2, dtype=np.float32)
        self.velocity_y = 0.0
        self.grounded = fly_height <= 0.0
        self.yaw_rad = 0.0
        self.max_hp = max_hp
        self.hp = max_hp
        self.speed = speed
        self.damage = damage
        self.color = color
        self.scale = scale
        self.radius = 0.69 if not is_large else 1.19
        self.is_large = is_large
        self.immortal = immortal

        self.attack_cooldown = 0.0
        self.ability_cooldown = 0.0
        self.attack_windup_timer = 0.0
        self.attack_windup_duration = 0.45
        self.attack_flash_timer = 0.0
        self.attack_anim_duration = 0.36
        self.is_moving = False
        self.walk_cycle = 0.0
        self.ranged_fallback_cooldown = 0.0
        self.jump_cooldown = 0.0
        self.elevated_target_timer = 0.0
        self.slot_index: int | None = None
        self.diving = False
        self.flank_angle = (((id(self) >> 4) % 9) - 4) * 0.24
        self.follow_active = False
        self.hit_flash_timer = 0.0
        self.stun_timer = 0.0
        self.knockdown_timer = 0.0
        self.knockdown_immunity_timer = 0.0
        self.slow_timer = 0.0
        self.root_timer = 0.0
        self.poison_timer = 0.0
        self.poison_dps = 2.5
        self.poison_tick_timer = 0.0
        self.spawn_timer = 0.0
        self.spawn_duration = 0.85
        self.active_mark: str | None = None
        self.last_damage_taken = 0.0
        self.fed_lanzon = False

    def start_spawn_animation(self, duration: float = 0.85) -> None:
        self.spawn_duration = max(duration, 0.1)
        self.spawn_timer = self.spawn_duration

    @property
    def is_spawning(self) -> bool:
        return self.spawn_timer > 0.0

    @property
    def alive(self) -> bool:
        return True if self.immortal else (self.hp > 0.0)

    @property
    def is_knocked_down(self) -> bool:
        return self.knockdown_timer > 0.0

    @property
    def is_stunned(self) -> bool:
        return self.stun_timer > 0.0

    @property
    def can_act(self) -> bool:
        """Indica si la criatura puede atacar o ejecutar acciones."""
        return self.alive and not self.is_spawning and not self.is_stunned and not self.is_knocked_down

    def trigger_attack_visual(self, duration: float = 0.36) -> None:
        """Activa la fase de golpe e impacto físico sincronizada con el daño o disparo."""
        self.attack_anim_duration = max(duration, 0.08)
        self.attack_flash_timer = self.attack_anim_duration

    def tick_status(self, dt: float) -> None:
        """Actualiza temporizadores de estado sin aplicar desplazamiento."""
        self.is_moving = False
        self.attack_cooldown = max(0.0, self.attack_cooldown - dt)
        self.attack_flash_timer = max(0.0, self.attack_flash_timer - dt)
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.spawn_timer = max(0.0, self.spawn_timer - dt)
        self.stun_timer = max(0.0, self.stun_timer - dt)
        self.slow_timer = max(0.0, self.slow_timer - dt)
        self.knockdown_immunity_timer = max(0.0, self.knockdown_immunity_timer - dt)
        if self.knockdown_timer > 0.0:
            self.knockdown_timer = max(0.0, self.knockdown_timer - dt)
            if self.knockdown_timer <= 0.0:
                self.knockdown_immunity_timer = 0.5

    def update_status_and_physics(self, dt: float, arena: ArenaWorld) -> None:
        """Actualiza temporizadores de estado, gravedad/vuelo y fricción de empuje (knockback)."""
        self.is_moving = False
        self.attack_cooldown = max(0.0, self.attack_cooldown - dt)
        self.ability_cooldown = max(0.0, self.ability_cooldown - dt)
        self.attack_flash_timer = max(0.0, self.attack_flash_timer - dt)
        self.ranged_fallback_cooldown = max(0.0, self.ranged_fallback_cooldown - dt)
        self.jump_cooldown = max(0.0, self.jump_cooldown - dt)
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.spawn_timer = max(0.0, self.spawn_timer - dt)
        self.stun_timer = max(0.0, self.stun_timer - dt)
        self.slow_timer = max(0.0, self.slow_timer - dt)
        self.root_timer = max(0.0, self.root_timer - dt)
        if self.poison_timer > 0.0:
            self.poison_timer = max(0.0, self.poison_timer - dt)
            self.poison_tick_timer -= dt
            if self.poison_tick_timer <= 0.0:
                self.poison_tick_timer = 0.85
                self.receive_damage(2.2)
        else:
            self.poison_tick_timer = 0.0
        self.knockdown_immunity_timer = max(0.0, self.knockdown_immunity_timer - dt)

        if self.knockdown_timer > 0.0:
            self.knockdown_timer = max(0.0, self.knockdown_timer - dt)
            if self.knockdown_timer <= 0.0:
                self.knockdown_immunity_timer = 0.5

        # Aplicar empuje físico con fricción sobre la arena
        vx, vz = float(self.velocity_xz[0]), float(self.velocity_xz[1])
        if abs(vx) > 0.02 or abs(vz) > 0.02:
            self.position[0] += vx * dt
            self.position[2] += vz * dt
            damping = math.exp(-7.0 * dt)
            self.velocity_xz[0] = vx * damping
            self.velocity_xz[1] = vz * damping
            rx, rz = arena.resolve_movement(
                float(self.position[0]), float(self.position[1]), float(self.position[2]), self.radius, 1.4
            )
            self.position[0] = rx
            self.position[2] = rz
        else:
            self.velocity_xz[0] = 0.0
            self.velocity_xz[1] = 0.0

        # Gravedad, vuelo estable y aterrizaje sobre plataformas o suelo
        floor_y = arena.floor_height_at(
            float(self.position[0]), float(self.position[1]) + 0.35, float(self.position[2]), self.radius
        )
        if self.fly_height > 0.0 and not self.is_knocked_down and not self.diving:
            target_y = floor_y + self.fly_height
            self.position[1] += (target_y - float(self.position[1])) * min(1.0, 5.0 * dt)
            self.velocity_y = 0.0
            self.grounded = False
        else:
            prev_y = float(self.position[1])
            self.velocity_y -= GRAVITY * dt
            self.position[1] += self.velocity_y * dt
            if self.velocity_y > 0.0:
                ceil_y = arena.ceiling_height_at(float(self.position[0]), prev_y, float(self.position[2]), self.radius)
                if ceil_y is not None and (self.position[1] + 1.4) > ceil_y:
                    self.position[1] = max(prev_y, ceil_y - 1.4)
                    self.velocity_y = 0.0
            if self.position[1] <= floor_y:
                self.position[1] = floor_y
                self.velocity_y = 0.0
                self.grounded = True
                self.diving = False
            else:
                self.grounded = False

    def receive_damage(
        self,
        amount: float,
        knockback_dir: np.ndarray | None = None,
        knockback_dist: float = 0.0,
        stun_duration: float = 0.0,
        knockdown: bool = False,
    ) -> None:
        """Aplica daño, empuje físico, aturdimiento y derribo según tamaño."""
        self.last_damage_taken = amount
        if self.immortal:
            self.hp = self.max_hp if self.hp - amount <= 0.0 else (self.hp - amount)
        else:
            self.hp = max(0.0, self.hp - amount)

        self.hit_flash_timer = 0.14
        if knockback_dir is not None and knockback_dist > 0.0:
            scale_kb = 0.35 if self.is_large else 1.0
            speed_impulse = knockback_dist * 6.0 * scale_kb
            self.velocity_xz[0] += float(knockback_dir[0]) * speed_impulse
            self.velocity_xz[1] += float(knockback_dir[2]) * speed_impulse

        if stun_duration > 0.0 and not self.is_large:
            self.stun_timer = max(self.stun_timer, stun_duration)
            self.attack_windup_timer = 0.0

        if knockdown and not self.is_large and self.knockdown_immunity_timer <= 0.0 and self.knockdown_timer <= 0.0:
            self.knockdown_timer = 1.2
            self.attack_windup_timer = 0.0

        if knockback_dist >= 1.2 and not self.is_large:
            self.attack_windup_timer = 0.0

    def move_towards(self, target_pos: np.ndarray, dt: float, arena: ArenaWorld, stop_dist: float = 1.3) -> float:
        """Desplaza la criatura en XZ (y salta si el objetivo está en plataforma elevada)."""
        if self.is_knocked_down or self.is_stunned or self.root_timer > 0.0:
            return 999.0
        dx = float(target_pos[0] - self.position[0])
        dz = float(target_pos[2] - self.position[2])
        dist = math.hypot(dx, dz)
        # Mientras desliza por un empuje fuerte, no camina en sentido contrario
        if math.hypot(float(self.velocity_xz[0]), float(self.velocity_xz[1])) > 2.5:
            return dist
        dy = float(target_pos[1] - self.position[1])
        if dy > 0.8:
            self.elevated_target_timer += dt
        else:
            self.elevated_target_timer = 0.0

        # Solo salta si el objetivo lleva tiempo sostenido en una plataforma elevada (>= 1.4 s)
        if self.elevated_target_timer >= 1.4 and dist < 8.5 and self.grounded and self.jump_cooldown <= 0.0 and not self.immortal:
            self.velocity_y = 11.2
            self.grounded = False
            self.jump_cooldown = 2.0

        # Si está telegrafiando un golpe, frena ligeramente en vez de patinar sin control
        move_mult = 0.35 if self.attack_windup_timer > 0.0 else (0.60 if self.slow_timer > 0.0 else 1.0)
        if dist > stop_dist and dist > 1e-4:
            steer_pos = target_pos
            if self.fly_height <= 0.0 and getattr(arena, "nav_graph", None) is not None and dist > 2.4:
                steer_pos = arena.nav_graph.next_waypoint(self.position, target_pos, collision_grid=arena.collision_grid)
            sdx = float(steer_pos[0] - self.position[0])
            sdz = float(steer_pos[2] - self.position[2])
            sdist = math.hypot(sdx, sdz)
            nx, nz = (sdx / sdist, sdz / sdist) if sdist > 1e-4 else (dx / dist, dz / dist)
            eff_speed = self.speed * move_mult
            self.is_moving = eff_speed > 0.15
            self.walk_cycle += dt * max(4.0, eff_speed * 2.15)
            self.position[0] += nx * eff_speed * dt
            self.position[2] += nz * eff_speed * dt
            self.yaw_rad = math.atan2(nx, nz)

            if self.fly_height <= 0.0:
                rx, rz = arena.resolve_movement(float(self.position[0]), float(self.position[1]), float(self.position[2]), self.radius, 1.4)
                self.position[0] = rx
                self.position[2] = rz
        return dist

    def apply_air_separation(self, peers: list[Creature], dt: float, min_dist: float = 2.6) -> None:
        """Separa criaturas voladoras entre sí para que no se peguen ni queden inmóviles."""
        sep_x, sep_z = 0.0, 0.0
        for peer in peers:
            if peer is self or not peer.alive or peer.fly_height <= 0.0:
                continue
            pdx = float(self.position[0] - peer.position[0])
            pdz = float(self.position[2] - peer.position[2])
            pdist = math.hypot(pdx, pdz)
            if pdist < 1e-3:
                ang = self.flank_angle + (id(self) % 7) * 0.9
                sep_x += math.cos(ang) * 2.5
                sep_z += math.sin(ang) * 2.5
            elif pdist < min_dist:
                push = ((min_dist - pdist) / min_dist) * 4.5
                sep_x += (pdx / pdist) * push
                sep_z += (pdz / pdist) * push
        if abs(sep_x) > 1e-3 or abs(sep_z) > 1e-3:
            self.position[0] += sep_x * dt
            self.position[2] += sep_z * dt
            self.is_moving = True

    def compute_dispersed_flyer_target(self, target_pos: np.ndarray, orbit_radius: float, peers: list[Creature], time_now: float) -> np.ndarray:
        """Calcula punto orbital aéreo disperso para que los voladores siempre rodeen sin estancarse."""
        ang = self.flank_angle * 2.2 + time_now * (0.55 if (id(self) % 2 == 0) else -0.55)
        goal = target_pos.copy()
        goal[0] = float(target_pos[0]) + math.cos(ang) * orbit_radius
        goal[2] = float(target_pos[2]) + math.sin(ang) * orbit_radius
        for peer in peers:
            if peer is self or not peer.alive or peer.fly_height <= 0.0:
                continue
            pdx = float(self.position[0] - peer.position[0])
            pdz = float(self.position[2] - peer.position[2])
            pdist = math.hypot(pdx, pdz)
            if 1e-4 < pdist < 2.8:
                push = (2.8 - pdist) * 1.6
                goal[0] += (pdx / pdist) * push
                goal[2] += (pdz / pdist) * push
        return goal

    def compute_dispersed_target(self, target_pos: np.ndarray, peers: list[Creature]) -> np.ndarray:
        """Calcula un punto de flanqueo y separación entre compañeros para evitar convergencia artificial."""
        dx = float(self.position[0] - target_pos[0])
        dz = float(self.position[2] - target_pos[2])
        dist = math.hypot(dx, dz)
        goal = target_pos.copy()
        if dist > 2.4:
            base_ang = math.atan2(dx, dz) + self.flank_angle
            spread_r = 1.9
            goal[0] = float(target_pos[0]) + math.sin(base_ang) * spread_r
            goal[2] = float(target_pos[2]) + math.cos(base_ang) * spread_r

        sep_x, sep_z = 0.0, 0.0
        for peer in peers:
            if peer is self or not peer.alive:
                continue
            pdx = float(self.position[0] - peer.position[0])
            pdz = float(self.position[2] - peer.position[2])
            pdist = math.hypot(pdx, pdz)
            if 1e-4 < pdist < 1.8:
                push = (1.8 - pdist) * 1.4
                sep_x += (pdx / pdist) * push
                sep_z += (pdz / pdist) * push
        goal[0] += sep_x
        goal[2] += sep_z
        return goal

    def follow_with_deadzone(self, player_pos: np.ndarray, dt: float, arena: ArenaWorld, start_dist: float = 5.0, stop_dist: float = 2.6) -> float:
        """Sigue al jugador de forma natural esperando a que se aleje cierta distancia."""
        dist = math.hypot(float(player_pos[0] - self.position[0]), float(player_pos[2] - self.position[2]))
        if dist > start_dist:
            self.follow_active = True
        elif dist <= stop_dist:
            self.follow_active = False
        if self.follow_active:
            return self.move_towards(player_pos, dt, arena, stop_dist=stop_dist)
        return dist


class TrainingDummy(Creature):
    """Bot inmortal sin movimiento voluntario: solo reacciona a empujes, stun y derribo."""

    def __init__(self, position: tuple[float, float, float], is_large: bool = False) -> None:
        super().__init__(
            name="Bot Grande (Inmune a derribo)" if is_large else "Bot Inmortal",
            kind="dummy",
            is_ally=False,
            position=position,
            max_hp=500.0,
            speed=0.0,
            damage=0.0,
            color=COLOR_DUMMY_LARGE if is_large else COLOR_DUMMY,
            scale=(1.75, 2.62, 1.75) if is_large else (1.06, 1.81, 1.06),
            is_large=is_large,
            immortal=True,
        )


class StoneGuardian(Creature):
    """Criatura sana invocable 1 (tanque cuerpo a cuerpo, grande, aturde)."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Guardián de Piedra",
            kind="guardian",
            is_ally=True,
            position=position,
            max_hp=180.0,
            speed=5.2,
            damage=16.0,
            color=COLOR_ALLY_HEALTHY,
            scale=(1.31, 1.75, 1.31),
            is_large=True,
        )


class SpiritCondor(Creature):
    """Criatura sana invocable 2 (volador a distancia, alcanza enemigos aéreos)."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Cóndor Espiritual",
            kind="condor",
            is_ally=True,
            position=position,
            max_hp=135.0,
            speed=6.6,
            damage=14.0,
            color=COLOR_ALLY_CONDOR,
            scale=(1.50, 0.69, 1.00),
            fly_height=3.4,
        )


class SacredHummingbird(Creature):
    """Criatura sana invocable 3 (volador soporte: cura aliados/jugador y limpia veneno)."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Colibrí Sagrado",
            kind="colibri",
            is_ally=True,
            position=position,
            max_hp=115.0,
            speed=7.2,
            damage=8.0,
            color=COLOR_ALLY_COLIBRI,
            scale=(0.81, 0.56, 0.81),
            fly_height=2.6,
        )


class AndeanFox(Creature):
    """Criatura sana invocable 4 (hostigador veloz con embestida y derribo)."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Zorro Andino",
            kind="zorro",
            is_ally=True,
            position=position,
            max_hp=140.0,
            speed=7.4,
            damage=15.0,
            color=COLOR_ALLY_ZORRO,
            scale=(0.94, 0.88, 1.44),
        )


class SolarLlama(Creature):
    """Criatura sana invocable 5 (artillero táctico de bolas ígneas en área)."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Llama Solar",
            kind="llama",
            is_ally=True,
            position=position,
            max_hp=150.0,
            speed=5.4,
            damage=18.0,
            color=COLOR_ALLY_LLAMA,
            scale=(1.06, 1.69, 1.50),
        )


class Murmullo(Creature):
    """Criatura corrupta veloz que corre hacia el Lanzón para despertar al Puma."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Murmullo",
            kind="murmullo",
            is_ally=False,
            position=position,
            max_hp=20.0,
            speed=6.2,
            damage=5.0,
            color=COLOR_MURMULLO,
            scale=(0.69, 0.94, 0.69),
        )


class CorruptWarrior(Creature):
    """Criatura corrupta de choque que persigue al jugador y a sus aliados."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Guerrero Corrupto",
            kind="warrior",
            is_ally=False,
            position=position,
            max_hp=36.0,
            speed=4.1,
            damage=11.0,
            color=COLOR_CORRUPT_DARK,
            scale=(1.06, 1.56, 1.06),
        )


class AshPriest(Creature):
    """Tirador mágico terrestre que mantiene distancia y cura a corruptos cercanos."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Sacerdote de Ceniza",
            kind="priest",
            is_ally=False,
            position=position,
            max_hp=30.0,
            speed=4.0,
            damage=12.0,
            color=COLOR_CORRUPT_PRIEST,
            scale=(1.00, 1.69, 1.00),
        )


class CorruptChini(Creature):
    """Hostigador volador ágil que dispara dardos sónicos desde altura media."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Ch'iñi Corrupto",
            kind="chini",
            is_ally=False,
            position=position,
            max_hp=24.0,
            speed=5.8,
            damage=6.0,
            color=COLOR_CORRUPT_CHINI,
            scale=(1.06, 0.63, 0.94),
            fly_height=2.8,
        )


class ObsidianHawk(Creature):
    """Depredador volador alto que telegrafía embestidas en picada."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Halcón de Obsidiana",
            kind="hawk",
            is_ally=False,
            position=position,
            max_hp=34.0,
            speed=6.8,
            damage=16.0,
            color=COLOR_CORRUPT_HAWK,
            scale=(1.38, 0.69, 1.13),
            fly_height=4.5,
        )


class BasaltBeetle(Creature):
    """Tanque acorazado grande con reducción frontal y embestida lineal."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Escarabajo de Basalto",
            kind="beetle",
            is_ally=False,
            position=position,
            max_hp=65.0,
            speed=3.1,
            damage=16.0,
            color=COLOR_CORRUPT_BEETLE,
            scale=(1.56, 1.19, 1.69),
            is_large=True,
        )


class FuneraryBundle(Creature):
    """Invocador estático que genera Murmullos y emite pulsos tóxicos."""

    def __init__(self, position: tuple[float, float, float]) -> None:
        super().__init__(
            name="Fardo Funerario",
            kind="fardo",
            is_ally=False,
            position=position,
            max_hp=48.0,
            speed=0.0,
            damage=8.0,
            color=COLOR_CORRUPT_FARDO,
            scale=(1.31, 1.63, 1.31),
            is_large=True,
        )


ALLY_CLASSES: dict[str, type[Creature]] = {
    "guardian": StoneGuardian,
    "condor": SpiritCondor,
    "colibri": SacredHummingbird,
    "zorro": AndeanFox,
    "llama": SolarLlama,
}

ENEMY_CATALOG: list[tuple[str, str]] = [
    ("murmullo", "Murmullo (Enjambre)"),
    ("warrior", "Guerrero Corrupto (Melee)"),
    ("priest", "Sacerdote de Ceniza (Mágico)"),
    ("chini", "Ch'iñi Corrupto (Volador)"),
    ("hawk", "Halcón de Obsidiana (Picada)"),
    ("beetle", "Escarabajo de Basalto (Tanque)"),
    ("fardo", "Fardo Funerario (Invocador)"),
]

ENEMY_CLASSES: dict[str, type[Creature]] = {
    "murmullo": Murmullo,
    "warrior": CorruptWarrior,
    "priest": AshPriest,
    "chini": CorruptChini,
    "hawk": ObsidianHawk,
    "beetle": BasaltBeetle,
    "fardo": FuneraryBundle,
}


def create_ally(kind_key: str, position: tuple[float, float, float]) -> Creature:
    cls = ALLY_CLASSES.get(kind_key, StoneGuardian)
    return cls(position)


def create_enemy(kind_key: str, position: tuple[float, float, float]) -> Creature:
    cls = ENEMY_CLASSES.get(kind_key, CorruptWarrior)
    return cls(position)
