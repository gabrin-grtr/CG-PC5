"""Lógica del jugador Chaski: movimiento, salto, guardia, ataques por perfil y exposición."""

from __future__ import annotations
import math
import numpy as np
from .arena import ArenaWorld
from .constants import GRAVITY, REGIONS, RegionProfile


class ChaskiPlayer:
    """Representa al Chaski controlado por el jugador según su perfil de ABILITY_MATRIX.md."""

    def __init__(self, region_name: str = "Wayna", start_pos: tuple[float, float, float] = (0.0, 0.0, 12.0)) -> None:
        self.profile: RegionProfile = REGIONS[region_name]
        self.position = np.array(start_pos, dtype=np.float32)
        self.velocity_y = 0.0
        self.yaw_rad = math.pi
        self.desired_yaw_rad: float | None = None
        self.radius = 0.55
        self.height = 1.65

        self.max_hp = self.profile.max_hp
        self.hp = self.max_hp
        self.shield_hp = 0.0
        self.shield_timer = 0.0
        self.spiritual_energy = 40.0
        self.max_spiritual_energy = 100.0

        self.grounded = True
        self.coyote_timer = 0.0
        self.guarding = False
        self.use_ranged_weapon = False
        self.bow_charging = False
        self.bow_charge_time = 0.0
        self.mar_charging = False
        self.mar_charge_time = 0.0
        self.mar_aimed_target: object | None = None
        self.mar_locked_target: object | None = None
        self.mar_reticle_state = "idle"
        self.special_charging = False
        self.special_charge_time = 0.0

        self.basic_cooldown = 0.0
        self.special_cooldown = 0.0
        self.ranged_cooldown = 0.0
        self.attack_flash_timer = 0.0
        self.hit_flash_timer = 0.0
        self.guard_block_timer = 0.0
        self.attack_anim_kind = "slash_lr"
        self.attack_anim_duration = 0.22
        self.exposure_timer = 0.0  # Ventana en la que queda expuesto tras ciertos ataques
        self.knockdown_timer = 0.0
        self.knockdown_immunity_timer = 0.0
        self.poison_timer = 0.0
        self.poison_dps = 2.5
        self.poison_tick_timer = 0.0
        self.channel_tick_timer = 0.0
        self.slow_timer = 0.0

        self.walk_cycle = 0.0
        self.is_moving = False
        self.victory_pose = False
        self.is_sprinting = False
        self.move_local_x = 0.0
        self.move_local_z = 0.0
        self.landing_timer = 0.0
        self.weapon_swap_timer = 0.0
        self.last_dt = 0.016
        self.combo_step = 0
        self.combo_window_timer = 0.0

        # Impulso exclusivo de Costa (dash) y carrera/avanzón fluido de doble W
        self.dash_timer = 0.0
        self.dash_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.post_dash_exposure = 0.0
        self.costa_remate_used = False
        self.double_w_timer = 0.0
        self.lunge_timer = 0.0
        self.lunge_duration = 0.16
        self.lunge_distance = 0.0
        self.knockback_vel_xz = np.zeros(2, dtype=np.float32)

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def in_double_advance(self) -> bool:
        return self.double_w_timer > 0.0

    @property
    def is_exposed(self) -> bool:
        return self.exposure_timer > 0.0

    @property
    def is_knocked_down(self) -> bool:
        return self.knockdown_timer > 0.0

    def apply_knockdown(self, duration: float = 1.2) -> bool:
        """Derriba al Chaski si no tiene inmunidad de recuperación."""
        if self.knockdown_immunity_timer > 0.0 or self.knockdown_timer > 0.0:
            return False
        self.knockdown_timer = duration
        self.guarding = False
        return True

    def register_knockdown_click(self) -> bool:
        """Acelera la recuperación de derribo al pulsar Clic izq. repetidamente."""
        if self.knockdown_timer <= 0.0:
            return False
        self.knockdown_timer = max(0.0, self.knockdown_timer - 0.45)
        if self.knockdown_timer <= 0.0:
            self.knockdown_immunity_timer = 0.5
            return True
        return False

    def start_costa_dash(self, dir_xz: np.ndarray) -> None:
        norm = float(math.hypot(float(dir_xz[0]), float(dir_xz[2])))
        if norm > 1e-4:
            self.dash_dir = np.array([float(dir_xz[0]) / norm, 0.0, float(dir_xz[2]) / norm], dtype=np.float32)
        else:
            self.dash_dir = self.forward_dir()
        self.dash_timer = 0.26
        self.post_dash_exposure = 0.32
        self.costa_remate_used = False

    def start_double_advance_lunge(self, dir_xz: np.ndarray, distance: float = 3.2, exposure: float = 0.40, duration: float = 0.30) -> None:
        norm = float(math.hypot(float(dir_xz[0]), float(dir_xz[2])))
        if norm > 1e-4:
            self.yaw_rad = math.atan2(float(dir_xz[0]) / norm, float(dir_xz[2]) / norm)
        self.start_lunge(distance, duration)
        self.exposure_timer = max(self.exposure_timer, exposure)

    def switch_profile(self, region_name: str) -> None:
        """Cambia de personaje manteniendo la posición actual (útil en escenarios de prueba)."""
        self.profile = REGIONS[region_name]
        self.max_hp = self.profile.max_hp
        self.hp = self.max_hp
        self.combo_step = 0
        self.basic_cooldown = 0.0
        self.special_cooldown = 0.0
        self.ranged_cooldown = 0.0
        self.exposure_timer = 0.0
        self.dash_timer = 0.0
        self.bow_charging = False
        self.bow_charge_time = 0.0
        self.mar_charging = False
        self.mar_charge_time = 0.0
        self.mar_aimed_target = None
        self.mar_locked_target = None
        self.mar_reticle_state = "idle"
        self.special_charging = False
        self.special_charge_time = 0.0

    def aim_towards_direction(self, dir_xz: np.ndarray) -> None:
        """Solicita girar suavemente hacia la dirección de la mira (útil al disparar quieto)."""
        nx = float(dir_xz[0])
        nz = float(dir_xz[2])
        if math.hypot(nx, nz) > 1e-4:
            self.desired_yaw_rad = math.atan2(nx, nz)
    def forward_dir(self) -> np.ndarray:
        return np.array([math.sin(self.yaw_rad), 0.0, math.cos(self.yaw_rad)], dtype=np.float32)

    def notify_double_w(self) -> None:
        """Habilita carrera/avance fluido al hacer doble W con arma principal."""
        if self.use_ranged_weapon:
            return
        self.double_w_timer = 0.55

    def start_lunge(self, distance: float, duration: float = 0.16) -> None:
        """Inicia un desplazamiento con desaceleración suave (ease-out)."""
        self.lunge_duration = max(duration, 0.05)
        self.lunge_timer = self.lunge_duration
        self.lunge_distance = distance

    def update(
        self,
        dt: float,
        move_dir_xz: np.ndarray,
        jump_pressed: bool,
        guard_held: bool,
        arena: ArenaWorld,
        camera_forward_xz: np.ndarray | None = None,
    ) -> str | None:
        """Actualiza física, temporizadores, escudo y efecto de canales de agua."""
        self.last_dt = max(1e-4, min(0.1, float(dt)))
        self.basic_cooldown = max(0.0, self.basic_cooldown - dt)
        self.special_cooldown = max(0.0, self.special_cooldown - dt)
        self.ranged_cooldown = max(0.0, self.ranged_cooldown - dt)
        self.attack_flash_timer = max(0.0, self.attack_flash_timer - dt)
        self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        self.guard_block_timer = max(0.0, self.guard_block_timer - dt)
        self.landing_timer = max(0.0, self.landing_timer - dt)
        self.weapon_swap_timer = max(0.0, self.weapon_swap_timer - dt)
        self.slow_timer = max(0.0, self.slow_timer - dt)
        self.exposure_timer = max(0.0, self.exposure_timer - dt)
        self.knockdown_immunity_timer = max(0.0, self.knockdown_immunity_timer - dt)
        if self.poison_timer > 0.0:
            self.poison_timer = max(0.0, self.poison_timer - dt)
            self.poison_tick_timer -= dt
            if self.poison_tick_timer <= 0.0:
                self.poison_tick_timer = 0.85  # Tick discreto lento-medio para veneno
                self.receive_damage(2.2, unblockable=True)
        else:
            self.poison_tick_timer = 0.0
        if self.knockdown_timer > 0.0:
            self.knockdown_timer = max(0.0, self.knockdown_timer - dt)
            if self.knockdown_timer <= 0.0:
                self.knockdown_immunity_timer = 0.5
        self.double_w_timer = max(0.0, self.double_w_timer - dt)
        self.combo_window_timer = max(0.0, self.combo_window_timer - dt)
        if self.combo_window_timer <= 0.0:
            self.combo_step = 0
        if self.bow_charging:
            self.bow_charge_time = min(0.70, self.bow_charge_time + dt)
        if self.mar_charging:
            if self.mar_locked_target is not None and self.mar_aimed_target is self.mar_locked_target:
                self.mar_charge_time = min(0.68, self.mar_charge_time + dt)
                self.mar_reticle_state = "ready" if self.mar_charge_time >= 0.68 else "charging"
            else:
                self.cancel_mar_charge(aborted=True)
        if self.special_charging:
            self.special_charge_time = min(self.special_charge_duration, self.special_charge_time + dt)

        # Giro suave hacia la mira cuando se disparó estando quieto
        if self.desired_yaw_rad is not None:
            diff = (self.desired_yaw_rad - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            step = min(abs(diff), 14.0 * dt)
            self.yaw_rad += math.copysign(step, diff)
            if abs(diff) <= 0.02:
                self.yaw_rad = self.desired_yaw_rad
                self.desired_yaw_rad = None

        if self.shield_timer > 0.0:
            self.shield_timer = max(0.0, self.shield_timer - dt)
            if self.shield_timer <= 0.0:
                self.shield_hp = 0.0

        self.guarding = guard_held and self.grounded and not self.is_exposed
        if self.guarding and camera_forward_xz is not None:
            cfx, cfz = float(camera_forward_xz[0]), float(camera_forward_xz[2])
            if math.hypot(cfx, cfz) > 1e-4:
                target_yaw = math.atan2(cfx, cfz)
                diff = (target_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                max_turn = 3.2 * dt  # Giro pesado al cubrirse (~1.0 s para 180°)
                self.yaw_rad += math.copysign(min(abs(diff), max_turn), diff)
                self.desired_yaw_rad = None
        speed = self.profile.move_speed * (0.45 if self.guarding else (0.60 if self.slow_timer > 0.0 else 1.0))

        if self.dash_timer > 0.0:
            # Impulso rápido exclusivo de Costa
            self.dash_timer = max(0.0, self.dash_timer - dt)
            self.position[0] += float(self.dash_dir[0]) * 24.0 * dt
            self.position[2] += float(self.dash_dir[2]) * 24.0 * dt
            self.is_moving = True
            self.is_sprinting = True
            self.move_local_x = 0.0
            self.move_local_z = 1.0
            self.walk_cycle += dt * 18.0
            if self.dash_timer <= 0.0 and self.post_dash_exposure > 0.0:
                self.exposure_timer = max(self.exposure_timer, self.post_dash_exposure)
                self.post_dash_exposure = 0.0
        elif self.lunge_timer > 0.0:
            # Desaceleración fluida ease-out (t^1.5) para conservar inercia sin frenado en seco
            t_norm = self.lunge_timer / self.lunge_duration
            instant_speed = (2.5 * self.lunge_distance / self.lunge_duration) * (t_norm ** 1.5)
            self.lunge_timer = max(0.0, self.lunge_timer - dt)
            fwd = self.forward_dir()
            self.position[0] += float(fwd[0]) * instant_speed * dt
            self.position[2] += float(fwd[2]) * instant_speed * dt
            self.is_moving = True
            self.is_sprinting = True
            self.move_local_x = 0.0
            self.move_local_z = 1.0
            self.walk_cycle += dt * (6.0 + 10.0 * t_norm)
        else:
            horiz_norm = float(math.hypot(float(move_dir_xz[0]), float(move_dir_xz[2])))
            self.is_moving = horiz_norm > 1e-4
            self.is_sprinting = False
            if not self.is_moving:
                self.move_local_x = 0.0
                self.move_local_z = 0.0
            if self.is_moving:
                nx = float(move_dir_xz[0]) / horiz_norm
                nz = float(move_dir_xz[2]) / horiz_norm

                backpedaling = False
                strafing = False
                forward_sprint = False
                if camera_forward_xz is not None:
                    cfx = float(camera_forward_xz[0])
                    cfz = float(camera_forward_xz[2])
                    cf_norm = math.hypot(cfx, cfz)
                    if cf_norm > 1e-4:
                        cfx /= cf_norm
                        cfz /= cf_norm
                        dot = nx * cfx + nz * cfz
                        self.yaw_rad = math.atan2(cfx, cfz)
                        if dot < -0.15:
                            backpedaling = True
                        elif abs(dot) < 0.35:
                            strafing = True
                        elif self.in_double_advance and not self.is_exposed:
                            forward_sprint = True
                else:
                    self.yaw_rad = math.atan2(nx, nz)
                    if self.in_double_advance and not self.is_exposed:
                        forward_sprint = True

                # Durante exposición o carga de habilidades potentes, la movilidad se reduce según el balance
                if self.is_exposed and self.grounded:
                    speed_factor = 0.45
                elif self.bow_charging or self.mar_charging:
                    speed_factor = 0.42
                elif self.special_charging:
                    charge_factors = {"Sierra": 0.0, "Selva": 0.0, "Mar": 0.25, "Wayna": 0.35, "Costa": 0.50}
                    speed_factor = charge_factors.get(self.profile.name, 0.35)
                elif backpedaling:
                    speed_factor = 0.65
                elif strafing:
                    speed_factor = 0.90
                elif forward_sprint:
                    speed_factor = 1.38 if self.profile.name == "Costa" else 1.28
                else:
                    speed_factor = 1.0

                effective_speed = speed * speed_factor
                self.is_sprinting = forward_sprint
                fwd_now = self.forward_dir()
                # Componente frontal (+Z local) y lateral (+X local = izquierda anatómica)
                self.move_local_z = nx * float(fwd_now[0]) + nz * float(fwd_now[2])
                self.move_local_x = nx * math.cos(self.yaw_rad) - nz * math.sin(self.yaw_rad)
                self.position[0] += nx * effective_speed * dt
                self.position[2] += nz * effective_speed * dt
                self.walk_cycle += dt * (15.0 if forward_sprint else (8.5 if backpedaling else 11.0))

        # Aplicar retroceso físico por impactos recibidos (guardia pesada o ataques indefendibles)
        kvx, kvz = float(self.knockback_vel_xz[0]), float(self.knockback_vel_xz[1])
        if abs(kvx) > 0.02 or abs(kvz) > 0.02:
            self.position[0] += kvx * dt
            self.position[2] += kvz * dt
            damping = math.exp(-7.5 * dt)
            self.knockback_vel_xz[0] = kvx * damping
            self.knockback_vel_xz[1] = kvz * damping
        else:
            self.knockback_vel_xz[0] = 0.0
            self.knockback_vel_xz[1] = 0.0

        was_grounded = self.grounded
        jumped_now = False
        if jump_pressed and (self.grounded or self.coyote_timer > 0.0) and not self.is_exposed:
            self.velocity_y = 10.5
            self.grounded = False
            self.coyote_timer = 0.0
            jumped_now = True

        prev_y = float(self.position[1])
        self.velocity_y -= GRAVITY * dt
        self.position[1] += self.velocity_y * dt

        if self.velocity_y > 0.0:
            ceil_y = arena.ceiling_height_at(float(self.position[0]), prev_y, float(self.position[2]), self.radius)
            if ceil_y is not None and (self.position[1] + self.height) > ceil_y:
                self.position[1] = max(prev_y, ceil_y - self.height)
                self.velocity_y = 0.0

        check_y = prev_y if self.velocity_y > 0.0 else float(self.position[1])
        floor_y = arena.floor_height_at(float(self.position[0]), check_y, float(self.position[2]), self.radius)
        downhill_snap = was_grounded and not jumped_now and self.velocity_y <= 0.0 and 0.0 <= (self.position[1] - floor_y) <= 0.35
        if self.position[1] <= floor_y or downhill_snap:
            if not was_grounded and self.velocity_y < -3.5:
                self.landing_timer = 0.16
            self.position[1] = floor_y
            self.velocity_y = 0.0
            self.grounded = True
            self.coyote_timer = 0.12
        else:
            self.grounded = False
            self.coyote_timer = max(0.0, self.coyote_timer - dt)

        rx, rz = arena.resolve_movement(
            float(self.position[0]), float(self.position[1]), float(self.position[2]), self.radius, self.height
        )
        self.position[0] = rx
        self.position[2] = rz

        channel_kind, rate = arena.channel_effect_at(float(self.position[0]), float(self.position[1]), float(self.position[2]))
        if channel_kind == "contaminated":
            self.channel_tick_timer -= dt
            if self.channel_tick_timer <= 0.0:
                self.channel_tick_timer = 0.65
                self.receive_damage(rate * 0.65, unblockable=True)
            return "contaminated"
        if channel_kind == "healing":
            self.channel_tick_timer = 0.0
            self.hp = min(self.max_hp, self.hp + rate * dt)
            return "healing"
        self.channel_tick_timer = 0.0
        return None

    @property
    def special_requires_charge(self) -> bool:
        """Sierra, Mar y Selva arman su especial; Costa y Wayna lo lanzan al instante."""
        return self.profile.name in ("Sierra", "Mar", "Selva")

    @property
    def special_charge_duration(self) -> float:
        """Tiempo de armado corto del ataque especial."""
        return 0.55

    @property
    def special_charge_ready(self) -> bool:
        return self.special_charging and self.special_charge_time >= self.special_charge_duration

    def start_special_charge(self) -> bool:
        """Inicia el armado del especial (solo en perfiles que requieren carga, sin guardia)."""
        if not self.special_requires_charge or self.use_ranged_weapon or self.in_double_advance or self.is_exposed or self.guarding:
            return False
        self.special_charging = True
        self.special_charge_time = 0.0
        return True

    def trigger_instant_special(self) -> bool:
        """Lanza el especial instantáneo (Costa, Wayna) aplicando cooldown obligatorio."""
        if self.special_requires_charge or self.use_ranged_weapon or self.in_double_advance or self.is_exposed or self.guarding:
            return False
        if self.special_cooldown > 0.0:
            return False
        self.special_cooldown = self.profile.special_cooldown
        self.attack_flash_timer = 0.25
        return True

    def release_special_charge(self) -> bool:
        """Al soltar Clic der.: dispara si completó el armado; permite volver a cargar tras la exposición."""
        if not self.special_charging:
            return False
        ready = self.special_charge_time >= self.special_charge_duration
        self.special_charging = False
        self.special_charge_time = 0.0
        if ready:
            self.attack_flash_timer = 0.25
        return ready

    def toggle_secondary_weapon(self) -> bool:
        self.use_ranged_weapon = not self.use_ranged_weapon
        self.weapon_swap_timer = 0.22
        # Limpiar estados residuales del arma anterior
        self.double_w_timer = 0.0
        self.combo_step = 0
        self.combo_window_timer = 0.0
        self.bow_charging = False
        self.bow_charge_time = 0.0
        self.mar_charging = False
        self.mar_charge_time = 0.0
        self.mar_aimed_target = None
        self.mar_locked_target = None
        self.mar_reticle_state = "idle"
        self.special_charging = False
        self.special_charge_time = 0.0
        self.attack_flash_timer = 0.0
        self.attack_anim_kind = "idle"
        return self.use_ranged_weapon

    def cancel_mar_charge(self, aborted: bool = False) -> None:
        self.mar_charging = False
        self.mar_charge_time = 0.0
        self.mar_locked_target = None
        self.mar_reticle_state = "aborted" if aborted else "idle"

    def start_mar_charge(self, target: object | None) -> bool:
        """Inicia la carga de Mar de inmediato tras un básico si hay entidad apuntada."""
        if (
            not self.use_ranged_weapon
            or self.profile.name != "Mar"
            or self.is_exposed
            or self.guarding
            or target is None
        ):
            self.cancel_mar_charge(aborted=True)
            return False
        self.ranged_cooldown = 0.0
        self.mar_locked_target = target
        self.mar_charging = True
        self.mar_charge_time = 0.0
        self.mar_reticle_state = "charging"
        return True

    def release_mar_charge(self) -> tuple[bool, object | None]:
        """Suelta la maldición de Mar: solo dispara si completó carga manteniendo el contacto."""
        if not self.mar_charging:
            self.mar_reticle_state = "idle"
            return False, None
        ready = (
            self.mar_charge_time >= 0.68
            and self.mar_locked_target is not None
            and self.mar_aimed_target is self.mar_locked_target
        )
        target = self.mar_locked_target if ready else None
        self.cancel_mar_charge(aborted=False)
        if ready:
            self.ranged_cooldown = 0.10  # Sin cooldown largo tras lanzar, igual que Selva
            self.set_attack_animation("ranged_cast", 0.16)
        return ready, target

    def start_bow_charge(self) -> bool:
        """Inicia la retención del arco cargado de Selva de inmediato tras un básico."""
        if not self.use_ranged_weapon or self.profile.name != "Selva" or self.is_exposed or self.guarding:
            return False
        self.ranged_cooldown = 0.0
        self.bow_charging = True
        self.bow_charge_time = 0.0
        return True

    def release_bow_charge(self) -> float | None:
        """Suelta la flecha cargada y devuelve la proporción de carga [0.0, 1.0]."""
        if not self.bow_charging:
            return None
        ratio = min(1.0, self.bow_charge_time / 0.62)
        self.bow_charging = False
        self.bow_charge_time = 0.0
        self.ranged_cooldown = 0.10  # Pausa mínima para animación de disparo antes de volver a cargar
        self.set_attack_animation("ranged_cast", 0.14)
        return ratio

    def can_basic_attack(self) -> bool:
        if self.is_exposed or self.guarding:
            return False
        if self.use_ranged_weapon:
            return self.ranged_cooldown <= 0.0
        return self.basic_cooldown <= 0.0

    def set_attack_animation(self, kind: str, duration: float = 0.22) -> None:
        """Define la geometría visual del ataque (horizontal, vertical, diagonal, lineal, área)."""
        self.attack_anim_kind = kind
        self.attack_anim_duration = max(duration, 0.05)
        self.attack_flash_timer = self.attack_anim_duration

    def trigger_basic_attack(self) -> tuple[str, int]:
        """Dispara ataque básico separado estrictamente entre arma secundaria y principal."""
        if self.use_ranged_weapon:
            self.ranged_cooldown = self.profile.ranged_cooldown
            self.set_attack_animation("ranged_cast", 0.18)
            return ("ranged_air" if not self.grounded else "ranged"), 1
        if self.profile.name == "Costa" and self.dash_timer > 0.0:
            self.basic_cooldown = 0.30
            self.costa_remate_used = True
            self.set_attack_animation("linear_thrust", 0.22)
            return "costa_dash_finisher", 1
        if not self.grounded:
            self.basic_cooldown = 0.36
            self.set_attack_animation("vertical_slam", 0.22)
            return "air", 3
        if self.in_double_advance and self.profile.name != "Selva":
            self.double_w_timer = 0.0
            self.basic_cooldown = 0.35
            dw_kind = "low_sweep" if self.profile.name == "Costa" else ("tidal_sweep" if self.profile.name == "Mar" else "linear_thrust")
            self.set_attack_animation(dw_kind, 0.28)
            return "double_w_left", 1
        self.combo_step = (self.combo_step % 3) + 1
        self.combo_window_timer = 1.15
        self.basic_cooldown = self.profile.basic_cooldown if self.combo_step < 3 else (self.profile.basic_cooldown + 0.14)
        kind = "slash_lr" if self.combo_step == 1 else ("slash_rl" if self.combo_step == 2 else "diagonal_dive")
        self.set_attack_animation(kind, 0.28 if self.combo_step < 3 else 0.34)
        return "melee", self.combo_step

    def trigger_special_attack(self) -> str | None:
        """Ejecuta habilidad especial (arma principal) o disparo especial (arma secundaria)."""
        if self.is_exposed or self.guarding:
            return None
        if self.use_ranged_weapon:
            if self.ranged_cooldown > 0.0:
                return None
            self.ranged_cooldown = self.profile.ranged_cooldown * 1.4
            self.attack_flash_timer = 0.0
            self.attack_anim_kind = "idle"
            return "ranged_special"
        if self.in_double_advance:
            self.double_w_timer = 0.0
            return "double_w_right"
        if self.special_cooldown > 0.0:
            return None
        self.special_cooldown = self.profile.special_cooldown
        self.attack_flash_timer = 0.25
        return "special"

    def grant_shield(self, amount: float, duration: float) -> None:
        self.shield_hp = amount
        self.shield_timer = duration

    def heal(self, amount: float) -> None:
        self.hp = min(self.max_hp, self.hp + amount)

    def gain_spiritual_energy(self, amount: float) -> None:
        self.spiritual_energy = min(self.max_spiritual_energy, self.spiritual_energy + amount)

    def spend_spiritual_energy(self, cost: float) -> bool:
        if self.spiritual_energy < cost:
            return False
        self.spiritual_energy -= cost
        return True

    def receive_damage(
        self,
        amount: float,
        unblockable: bool = False,
        attack_origin: np.ndarray | None = None,
        is_basic: bool = True,
        knockback: float = 0.0,
    ) -> float:
        """La guardia (Shift) sigue la cámara, anula golpes ligeros, reduce medios/fuertes con empuje y los indefendibles empujan con daño completo."""
        raw_amount = amount
        push_speed = 0.0

        if self.guarding and not unblockable and is_basic:
            frontal = True
            if attack_origin is not None:
                dx = float(attack_origin[0] - self.position[0])
                dz = float(attack_origin[2] - self.position[2])
                dist = math.hypot(dx, dz)
                if dist > 1e-4:
                    fwd = self.forward_dir()
                    dot = (dx / dist) * float(fwd[0]) + (dz / dist) * float(fwd[2])
                    frontal = dot >= 0.45
            if frontal:
                amount = 0.0
                push_speed = 3.6 + min(6.5, raw_amount * 0.28)
                self.guard_block_timer = 0.22

        if push_speed <= 0.0 and (unblockable or not is_basic or knockback > 0.0):
            if amount > 0.0:
                push_speed = max(knockback * 6.0, 5.0 + min(9.0, raw_amount * 0.30))

        if push_speed > 0.0 and attack_origin is not None:
            dx = float(self.position[0] - attack_origin[0])
            dz = float(self.position[2] - attack_origin[2])
            dist = math.hypot(dx, dz)
            if dist > 1e-4:
                self.knockback_vel_xz[0] += (dx / dist) * push_speed
                self.knockback_vel_xz[1] += (dz / dist) * push_speed
            else:
                fwd = self.forward_dir()
                self.knockback_vel_xz[0] -= float(fwd[0]) * push_speed
                self.knockback_vel_xz[1] -= float(fwd[2]) * push_speed

        if self.shield_hp > 0.0:
            absorbed = min(self.shield_hp, amount)
            self.shield_hp -= absorbed
            amount -= absorbed
        if amount > 0.0 or (push_speed > 0.0 and self.guard_block_timer <= 0.0):
            self.hit_flash_timer = 0.22
        self.hp = max(0.0, self.hp - amount)
        return amount
