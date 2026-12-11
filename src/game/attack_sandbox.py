"""Sesión de pruebas aisladas de ataques, empujes, aturdimiento y derribo (sin sinergias)."""

from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
from src.engine.math3d import AABB, ray_intersects_aabb
from .arena import ArenaWorld
from .bosses import Shockwave
from .creatures import GroundZone, Projectile, TrainingDummy
from .player import ChaskiPlayer


@dataclass
class ActiveSweepAttack:
    """Ataque cuerpo a cuerpo o de desplazamiento que golpea a todos en su camino."""

    ttl: float
    radius: float
    damage: float
    full_circle: bool = False
    knockback: float = 0.6
    stun: float = 0.0
    knockdown: bool = False
    min_dot: float = -0.1
    shield_on_hit: float = 0.0
    shield_granted: bool = False
    forward_knockback: bool = False
    hit_ids: set[int] = field(default_factory=set)


class AttackSandboxSession:
    """Escenario con bots inmortales estáticos para probar ataques de los 5 Chaskis."""

    def __init__(self, region_name: str = "Wayna") -> None:
        self.arena = ArenaWorld()
        self.player = ChaskiPlayer(region_name=region_name, start_pos=(0.0, 0.0, 12.0))
        self.dummies: list[TrainingDummy] = [
            TrainingDummy((-3.5, 0.0, 6.5)),
            TrainingDummy((0.0, 0.0, 6.0)),
            TrainingDummy((3.5, 0.0, 6.5)),
            TrainingDummy((-6.0, 0.0, 1.5)),
            TrainingDummy((6.0, 0.0, -1.5)),
            TrainingDummy((0.0, 0.0, -5.0), is_large=True),  # Bot grande inmune a derribo
        ]
        self.projectiles: list[Projectile] = []
        self.shockwaves: list[Shockwave] = []
        self.ground_zones: list[GroundZone] = []
        self.active_sweeps: list[ActiveSweepAttack] = []
        self.aim_dir_3d = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.aim_point = np.array([0.0, 1.2, -16.0], dtype=np.float32)
        self.camera_eye = np.array([0.0, 4.0, 22.0], dtype=np.float32)
        self.last_action_text = f"Personaje: {self.player.profile.name} ({self.player.profile.role})"

    def switch_character(self, region_name: str) -> None:
        self.player.switch_profile(region_name)
        self.last_action_text = f"Cambiado a {self.player.profile.name} ({self.player.profile.role})"

    def _iter_combat_targets(self) -> list:
        """Entidades atacables de la sesión actual (bots en sandbox, enemigos/jefe en combate)."""
        return list(self.dummies)

    def _on_hit_target(self, target: object, apply_mark: bool = False) -> None:
        """Hook para aplicar marcas, sinergias y energía espiritual en combate real."""
        return

    def _on_special_post_effect(self, name: str, hits: int) -> None:
        """Hook para efectos adicionales tras ejecutar un especial (limpiar veneno, curar aliados)."""
        return

    def _find_target_in_crosshair(self, max_range: float = 26.0):
        """Rayo 3D exacto desde la cámara/retícula contra las hitboxes de cada entidad."""
        ray_origin = self.camera_eye
        norm_dir = float(np.linalg.norm(self.aim_dir_3d))
        ray_dir = (self.aim_dir_3d / norm_dir).astype(np.float32) if norm_dir > 1e-4 else self.player.forward_dir()

        cam_to_player = float(np.linalg.norm(self.player.position - ray_origin))
        best = None
        best_t = cam_to_player + max_range

        for d in self._iter_combat_targets():
            # Distancia real al jugador limitada a max_range
            dist_player = float(np.linalg.norm(d.position - self.player.position))
            if dist_player > max_range:
                continue
            knocked = getattr(d, "is_knocked_down", False)
            h = 0.40 if knocked else float(d.scale[1])
            half_x = float(d.scale[0]) * 0.5
            half_z = (float(d.scale[1]) if knocked else float(d.scale[2])) * 0.5
            box = AABB(
                center_x=float(d.position[0]),
                center_y=float(d.position[1]) + h * 0.5,
                center_z=float(d.position[2]),
                half_w=half_x,
                half_h=h * 0.5,
                half_d=half_z,
            )
            t = ray_intersects_aabb(ray_origin, ray_dir, box, max_dist=best_t)
            if t is not None and t < best_t:
                # Comprobar que no haya un muro/estela tapando el contacto directo
                los_y = max(float(self.player.position[1]) + 1.15, float(d.position[1]) + float(d.scale[1]) * 0.45)
                if self.arena.has_line_of_sight(
                    float(self.player.position[0]),
                    float(self.player.position[2]),
                    float(d.position[0]),
                    float(d.position[2]),
                    ray_y=los_y,
                ):
                    best_t = t
                    best = d
        if best is None and self.player.mar_charging:
            locked = self.player.mar_locked_target
            if locked is not None and getattr(locked, "alive", False):
                dist_player = float(np.linalg.norm(locked.position - self.player.position))
                if dist_player <= max_range + 2.0:
                    target_center = locked.position + np.array([0.0, float(locked.scale[1]) * 0.5, 0.0], dtype=np.float32)
                    to_t = target_center - ray_origin
                    n_to = float(np.linalg.norm(to_t))
                    if n_to > 1e-4 and float(np.dot(to_t / n_to, ray_dir)) >= 0.96:
                        los_y = max(float(self.player.position[1]) + 1.15, float(locked.position[1]) + float(locked.scale[1]) * 0.45)
                        if self.arena.has_line_of_sight(
                            float(self.player.position[0]),
                            float(self.player.position[2]),
                            float(locked.position[0]),
                            float(locked.position[2]),
                            los_y,
                        ):
                            return locked
        return best

    def _start_sweep_attack(
        self,
        duration: float,
        radius: float,
        damage: float,
        full_circle: bool = False,
        knockback: float = 0.6,
        stun: float = 0.0,
        knockdown: bool = False,
        min_dot: float = -0.1,
        shield_on_hit: float = 0.0,
        forward_knockback: bool = False,
    ) -> int:
        """Registra un barrido continuo y evalúa su primer instante inmediatamente."""
        sweep = ActiveSweepAttack(
            ttl=duration,
            radius=radius,
            damage=damage,
            full_circle=full_circle,
            knockback=knockback,
            stun=stun,
            knockdown=knockdown,
            min_dot=min_dot,
            shield_on_hit=shield_on_hit,
            forward_knockback=forward_knockback,
        )
        hits = self._evaluate_sweep(sweep)
        if duration > 0.0:
            self.active_sweeps.append(sweep)
        return hits

    def _evaluate_sweep(self, sweep: ActiveSweepAttack) -> int:
        fwd = self.player.forward_dir()
        hits = 0
        for d in self._iter_combat_targets():
            if id(d) in sweep.hit_ids:
                continue
            delta = d.position - self.player.position
            dist = float(math.hypot(float(delta[0]), float(delta[2])))
            if dist <= sweep.radius + d.radius:
                dir_x = float(delta[0]) / max(dist, 1e-4)
                dir_z = float(delta[2]) / max(dist, 1e-4)
                if sweep.full_circle or dist < 1.2 or (dir_x * float(fwd[0]) + dir_z * float(fwd[2])) > sweep.min_dot:
                    if sweep.forward_knockback:
                        kb_dir = np.array([float(fwd[0]), 0.0, float(fwd[2])], dtype=np.float32)
                    else:
                        kb_dir = np.array([dir_x, 0.0, dir_z], dtype=np.float32)
                    try:
                        d.receive_damage(
                            sweep.damage,
                            knockback_dir=kb_dir,
                            knockback_dist=sweep.knockback,
                            stun_duration=sweep.stun,
                            knockdown=sweep.knockdown,
                        )
                    except TypeError:
                        d.receive_damage(sweep.damage)
                    self._on_hit_target(d, apply_mark=sweep.full_circle or sweep.knockdown or sweep.stun > 0.0)
                    sweep.hit_ids.add(id(d))
                    hits += 1
        if hits > 0 and sweep.shield_on_hit > 0.0 and not sweep.shield_granted:
            sweep.shield_granted = True
            self.player.grant_shield(sweep.shield_on_hit, 3.5)
        return hits

    def handle_left_click(self) -> None:
        if not self.player.can_basic_attack():
            return
        mode, step = self.player.trigger_basic_attack()
        name = self.player.profile.name

        if mode == "costa_dash_finisher":
            hits = self._start_sweep_attack(0.20, 2.9, 10.0, full_circle=False, knockback=0.8)
            self.player.post_dash_exposure = 0.36
            self.last_action_text = f"Costa: Remate en dash ({hits} imp.)"
            return

        if mode in ("ranged", "ranged_air"):
            self._spawn_secondary_left(air=(mode == "ranged_air"))
            return

        if mode == "double_w_left":
            if name == "Selva":
                self.last_action_text = "Selva no tiene ataque de doble avance"
                return
            if name == "Costa":
                self.player.start_lunge(5.0, 0.28)
                self.player.set_attack_animation("low_sweep", 0.28)
                hits = self._start_sweep_attack(0.28, 3.0, 12.0, knockback=1.0, knockdown=True, forward_knockback=True)
                self.player.exposure_timer = 0.36
                self.last_action_text = f"Costa: Deslizamiento largo -> derribo ({hits} imp., exp. 0.36s)"
                return
            if name == "Mar":
                self.player.start_lunge(2.2, 0.26)
                self.player.set_attack_animation("tidal_sweep", 0.26)
                hits = self._start_sweep_attack(0.24, 4.5, 16.0, knockback=1.5, knockdown=True, min_dot=0.35, forward_knockback=True)
                self.player.exposure_timer = 0.40
                self.last_action_text = f"Mar: Pulso rasante -> derribo ({hits} imp., exp. 0.40s)"
                return
            # Wayna / Sierra
            lunge_dist = 3.5 if name == "Wayna" else 2.8
            lunge_dur = 0.28 if name == "Wayna" else 0.30
            dmg = 10.0 if name == "Wayna" else 14.0
            exp = 0.38 if name == "Wayna" else 0.42
            self.player.start_lunge(lunge_dist, lunge_dur)
            self.player.set_attack_animation("linear_thrust", lunge_dur)
            hits = self._start_sweep_attack(lunge_dur, 3.1, dmg, knockback=1.45, forward_knockback=True)
            self.player.exposure_timer = exp
            self.last_action_text = f"{name}: Aventón simple ({hits} imp., exp. {exp:.2f}s)"
            return

        if mode == "air":
            if name == "Sierra":
                self.player.set_attack_animation("area_slam", 0.24)
                hits = self._start_sweep_attack(0.16, 3.0, 16.0, full_circle=True, knockback=1.5, stun=0.5)
                self.player.exposure_timer = 0.35
                self.shockwaves.append(Shockwave(center=self.player.position.copy(), max_radius=3.0, speed=12.0, damage=0.0, hit_player=True))
            elif name == "Costa":
                self.player.set_attack_animation("diagonal_dive", 0.22)
                hits = self._start_sweep_attack(0.20, 2.6, 10.0, knockback=1.0)
                self.player.exposure_timer = 0.22
            elif name == "Mar":
                self.player.set_attack_animation("area_slam", 0.22)
                hits = self._start_sweep_attack(0.16, 2.8, 11.0, full_circle=True, knockback=1.5)
                self.player.exposure_timer = 0.25
                self.shockwaves.append(Shockwave(center=self.player.position.copy(), max_radius=2.8, speed=11.0, damage=0.0, color=self.player.profile.color, hit_player=True))
            elif name == "Selva":
                self.player.set_attack_animation("slash_lr", 0.20)
                hits = self._start_sweep_attack(0.16, 2.3, 6.0, full_circle=False, knockback=1.4)
            else:
                self.player.set_attack_animation("vertical_slam", 0.22)
                hits = self._start_sweep_attack(0.16, 2.6, 12.0, full_circle=False, knockback=1.2, min_dot=0.25)
                self.player.exposure_timer = 0.25
            self.last_action_text = f"{name}: Ataque en salto ({hits} imp.)"
            return

        # Ataque básico estándar / combo (Selva usa la daga para abrir espacio con mayor empuje)
        mult = 1.0 if step == 1 else (1.2 if step == 2 else 1.5)
        if name == "Selva":
            kb = 1.25 if step < 3 else 1.85
        else:
            kb = 0.35 if step < 3 else 1.55
        hits = self._start_sweep_attack(0.16, self.player.profile.basic_range, self.player.profile.basic_damage * mult, full_circle=(step == 3), knockback=kb)
        self.last_action_text = f"{name}: Básico combo {step}/3 ({hits} imp.)"

    def handle_right_down(self) -> None:
        """Al presionar Clic der.: Selva/Mar (Q) o armado de especial (arma principal) retienen carga."""
        if self.player.use_ranged_weapon:
            if self.player.profile.name == "Selva":
                if self.player.start_bow_charge():
                    self.last_action_text = "Selva (Q): Cargando dardo de cerbatana..."
            elif self.player.profile.name == "Mar":
                aimed = self._find_target_in_crosshair(max_range=26.0)
                self.player.mar_aimed_target = aimed
                if self.player.start_mar_charge(aimed):
                    self.last_action_text = f"Mar (Q): Procede carga sobre {aimed.name}..."
                else:
                    self.last_action_text = "Mar (Q): No procede — apunta a una entidad primero"
            else:
                self.handle_right_click()
            return

        if self.player.in_double_advance:
            self.handle_right_click()
            return

        if self.player.special_requires_charge:
            if self.player.start_special_charge():
                self.last_action_text = f"{self.player.profile.name}: Armando especial..."
        else:
            if self.player.trigger_instant_special():
                self._execute_special_effect()

    def handle_right_up(self) -> None:
        """Al soltar Clic der.: dispara arco de Selva o especial armado si completó la carga."""
        if self.player.bow_charging:
            ratio = self.player.release_bow_charge()
            if ratio is None:
                return
            shoot_dir, aim_xz = self._camera_aim_vectors()
            self.player.aim_towards_direction(aim_xz)
            # Boquilla exacta de la cerbatana llevada a los labios del Chaski Selva
            origin = self.player.position + np.array([0.0, 1.44, 0.0], dtype=np.float32) + aim_xz * 1.05
            shoot_dir, _ = self._camera_aim_vectors(origin)
            if ratio >= 0.85:
                self.projectiles.append(Projectile(origin, shoot_dir * 42.0, 34.0, True, self.player.profile.color, ttl=1.85, knockback_speed=7.5))
                self.last_action_text = "Selva (Q): Dardo cargado completo (34 daño, largo alcance)"
            else:
                dmg = 8.0 + 22.0 * ratio
                spd = 25.0 + 15.0 * ratio
                self.projectiles.append(Projectile(origin, shoot_dir * spd, dmg, True, self.player.profile.color, ttl=1.55, gravity=0.9, knockback_speed=3.5))
                self.last_action_text = f"Selva (Q): Dardo semicargado ({int(ratio * 100)}%, {dmg:.0f} daño)"
            return

        if self.player.mar_charging or self.player.mar_reticle_state == "aborted":
            ready, target = self.player.release_mar_charge()
            if ready and target is not None:
                shoot_dir, aim_xz = self._camera_aim_vectors()
                origin_base = self.player.position + np.array([0.0, 1.05, 0.0], dtype=np.float32)
                self.player.aim_towards_direction(aim_xz)
                for lat in (-0.35, 0.35):
                    off = np.array([-float(aim_xz[2]) * lat, 0.15, float(aim_xz[0]) * lat], dtype=np.float32)
                    self.projectiles.append(
                        Projectile(origin_base + aim_xz * 0.6 + off, shoot_dir * 18.0, 13.0, True, self.player.profile.color, ttl=3.2, homing_target=target)
                    )
                self.player.exposure_timer = 0.22
                self.last_action_text = "Mar (Q): ¡Maldición lanzada! Orbes persiguen al objetivo (exp. 0.22s)"
            else:
                self.last_action_text = "Mar (Q): Maldición cancelada — vuelve a presionar sobre entidad"
            return

        if self.player.special_charging:
            if self.player.release_special_charge():
                self._execute_special_effect()
            else:
                self.last_action_text = f"{self.player.profile.name}: Armado cancelado (sin exposición)"

    def handle_right_click(self) -> None:
        action = self.player.trigger_special_attack()
        if action is None:
            return
        name = self.player.profile.name

        if action == "ranged_special":
            self.last_action_text = f"{name} (Q): Sin disparo secundario especial"
            return

        if action == "double_w_right":
            if name in ("Wayna", "Sierra"):
                lunge_dist = 3.5 if name == "Wayna" else 2.8
                lunge_dur = 0.30 if name == "Wayna" else 0.34
                dmg = 18.0 if name == "Wayna" else 24.0
                stun = 0.8 if name == "Wayna" else 1.0
                exp = 0.46 if name == "Wayna" else 0.52
                self.player.start_lunge(lunge_dist, lunge_dur)
                self.player.set_attack_animation("dash_heavy_slam", lunge_dur)
                hits = self._start_sweep_attack(lunge_dur, 3.2, dmg, knockback=1.8, stun=stun, forward_knockback=True)
                self.player.exposure_timer = exp
                self.last_action_text = f"{name}: Doble W + Clic der. -> Stun {stun}s ({hits} imp., exp. {exp}s)"
            else:
                self.player.attack_flash_timer = 0.0
                self.last_action_text = f"{name}: Sin acción en Doble W + Clic der."
            return

        self._execute_special_effect()

    def _execute_special_effect(self) -> None:
        """Ejecuta el efecto del ataque especial con animaciones extendidas y vulnerabilidad."""
        name = self.player.profile.name
        if name == "Costa":
            self.player.set_attack_animation("spin_whirlwind", 0.55)
            hits = self._start_sweep_attack(0.45, 3.8, 26.0, full_circle=True, knockback=1.4)
            self.player.exposure_timer = 0.45
            self.shockwaves.append(Shockwave(center=self.player.position.copy(), max_radius=3.8, speed=9.0, damage=0.0, color=self.player.profile.color, hit_player=True))
            self.last_action_text = f"Costa: Torbellino de Arena ({hits} imp., exp. 0.45s)"
            self._on_special_post_effect(name, hits)
        elif name == "Sierra":
            self.player.set_attack_animation("granite_slam", 0.70)
            hits = self._start_sweep_attack(0.50, 3.8, 26.0, full_circle=True, knockback=2.2, knockdown=True, shield_on_hit=20.0)
            self.player.exposure_timer = 0.80
            self.shockwaves.append(Shockwave(center=self.player.position.copy(), max_radius=4.0, speed=7.5, damage=0.0, color=self.player.profile.color, hit_player=True))
            shield_txt = "escudo activo" if hits > 0 else "sin escudo (0 imp.)"
            self.last_action_text = f"Sierra: Escudo de Granito ({hits} imp., {shield_txt}, exp. 0.80s)"
            self._on_special_post_effect(name, hits)
        elif name == "Mar":
            self.player.set_attack_animation("tidal_wave", 0.62)
            hits = self._start_sweep_attack(0.48, 5.5, 22.0, knockback=2.6, stun=0.6, min_dot=0.45)
            self.player.exposure_timer = 0.60
            self.shockwaves.append(Shockwave(center=self.player.position.copy(), max_radius=5.2, speed=10.0, damage=0.0, color=self.player.profile.color, hit_player=True))
            self.last_action_text = f"Mar: Oleaje Purificador ({hits} empujados, exp. 0.60s)"
            self._on_special_post_effect(name, hits)
        elif name == "Selva":
            origin_base = self.player.position + np.array([0.0, 1.1, 0.0], dtype=np.float32)
            shoot_dir, aim_xz = self._camera_aim_vectors()
            self.player.aim_towards_direction(aim_xz)
            self.player.set_attack_animation("ranged_cast", 0.35)
            vy = max(-4.0, min(8.5, float(shoot_dir[1]) * 12.0 + 4.2))
            vel = np.array([float(aim_xz[0]) * 17.0, vy, float(aim_xz[2]) * 17.0], dtype=np.float32)
            self.projectiles.append(
                Projectile(origin_base + aim_xz * 0.6, vel, 5.0, True, self.player.profile.color, ttl=3.0, gravity=14.0, knockback_speed=0.0, is_roots_seed=True)
            )
            self.player.exposure_timer = 0.80
            self.last_action_text = "Selva: Semilla de Raíces Vivas arrojada (cura al atrapar)"
        else:
            self.player.set_attack_animation("cone_wave", 0.52)
            hits = self._start_sweep_attack(0.40, 3.5, 22.0, knockback=1.8, min_dot=0.35)
            self.player.exposure_timer = 0.55
            self.last_action_text = f"Wayna: Golpe de empuje ({hits} imp., exp. 0.55s)"
            self._on_special_post_effect(name, hits)

    def _raycast_convergence_point(self, max_dist: float = 65.0) -> np.ndarray:
        """Lanza un rayo desde la cámara y halla el primer impacto real (bot, muro, plataforma o suelo)."""
        ray_origin = self.camera_eye
        norm_3d = float(np.linalg.norm(self.aim_dir_3d))
        ray_dir = (self.aim_dir_3d / norm_3d).astype(np.float32) if norm_3d > 1e-4 else self.player.forward_dir()

        cam_to_player = float(np.linalg.norm(self.player.position - ray_origin))
        min_t = cam_to_player + 1.5
        best_t = cam_to_player + max_dist

        for d in self._iter_combat_targets():
            knocked = getattr(d, "is_knocked_down", False)
            h = 0.40 if knocked else float(d.scale[1])
            half_x = float(d.scale[0]) * 0.5
            half_z = (float(d.scale[1]) if knocked else float(d.scale[2])) * 0.5
            box = AABB(float(d.position[0]), float(d.position[1]) + h * 0.5, float(d.position[2]), half_x, h * 0.5, half_z)
            t = ray_intersects_aabb(ray_origin, ray_dir, box, max_dist=best_t)
            if t is not None and min_t <= t < best_t:
                best_t = t

        for block in self.arena.cover_blocks + self.arena.platforms:
            t = ray_intersects_aabb(ray_origin, ray_dir, block, max_dist=best_t)
            if t is not None and min_t <= t < best_t:
                best_t = t

        if float(ray_dir[1]) < -1e-4:
            t_floor = -float(ray_origin[1]) / float(ray_dir[1])
            if min_t <= t_floor < best_t:
                best_t = t_floor

        return (ray_origin + ray_dir * best_t).astype(np.float32)

    def _camera_aim_vectors(self, origin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Vector 3D convergente desde el arma hacia el punto de impacto de la retícula."""
        target_pt = self._raycast_convergence_point()
        if origin is None:
            origin = self.player.position + np.array([0.0, 1.05, 0.0], dtype=np.float32)
        to_target = target_pt - origin
        norm_3d = float(np.linalg.norm(to_target))
        if norm_3d > 1e-4:
            dir_3d = (to_target / norm_3d).astype(np.float32)
        else:
            dir_3d = self.player.forward_dir()
        xz = np.array([float(dir_3d[0]), 0.0, float(dir_3d[2])], dtype=np.float32)
        xz_norm = float(np.linalg.norm(xz))
        if xz_norm > 1e-4:
            xz = (xz / xz_norm).astype(np.float32)
        else:
            xz = self.player.forward_dir()
        return dir_3d, xz

    def _spawn_secondary_left(self, air: bool) -> None:
        name = self.player.profile.name
        muzzle_h = 1.44 if name == "Selva" else (1.36 if name == "Sierra" else 1.18)
        muzzle_fwd = 1.05 if name == "Selva" else 0.72
        origin_base = self.player.position + np.array([0.0, muzzle_h, 0.0], dtype=np.float32)
        shoot_dir, fwd = self._camera_aim_vectors(origin_base)
        self.player.aim_towards_direction(fwd)
        origin = origin_base + fwd * muzzle_fwd
        # Recalcular convergencia exacta desde la salida real de la cerbatana/lanza/honda/caracola
        shoot_dir, _ = self._camera_aim_vectors(origin)
        aim_y = float(shoot_dir[1])

        horiz_boost = 1.12 if air else 1.0
        if name == "Costa":
            for ang in (-0.25, 0.0, 0.25):
                ca, sa = math.cos(ang), math.sin(ang)
                rx = float(fwd[0]) * ca - float(fwd[2]) * sa
                rz = float(fwd[0]) * sa + float(fwd[2]) * ca
                vel = np.array([rx * 23.0 * horiz_boost, 1.8 + aim_y * 20.0, rz * 23.0 * horiz_boost], dtype=np.float32)
                self.projectiles.append(
                    Projectile(origin.copy(), vel, 4.0, True, self.player.profile.color, ttl=0.95, gravity=4.8, knockback_speed=1.8)
                )
            self.last_action_text = "Costa (Q): Ráfaga en abanico extendida"
            return

        if name == "Sierra":
            vel = np.array([float(fwd[0]) * 19.5 * horiz_boost, 4.2 + aim_y * 18.0, float(fwd[2]) * 19.5 * horiz_boost], dtype=np.float32)
            self.projectiles.append(
                Projectile(origin, vel, 10.0, True, self.player.profile.color, ttl=2.20, gravity=8.5, knockback_speed=4.5)
            )
        elif name == "Mar":
            vel = np.array([float(fwd[0]) * 20.0 * horiz_boost, 3.6 + aim_y * 19.0, float(fwd[2]) * 20.0 * horiz_boost], dtype=np.float32)
            self.projectiles.append(
                Projectile(
                    origin, vel, 10.0, True, self.player.profile.color,
                    ttl=1.75, gravity=10.0, bounces=2, knockback_speed=2.5,
                    explodes_on_ttl=True, explosion_radius=3.2,
                )
            )
        elif name == "Selva":
            vel = shoot_dir * (27.0 * horiz_boost)
            self.projectiles.append(
                Projectile(origin, vel, 8.0, True, self.player.profile.color, ttl=1.35, gravity=1.1, knockback_speed=1.5)
            )
        else:  # Wayna (honda parabólica)
            vel = np.array([float(fwd[0]) * 22.0 * horiz_boost, 3.8 + aim_y * 20.0, float(fwd[2]) * 22.0 * horiz_boost], dtype=np.float32)
            self.projectiles.append(
                Projectile(origin, vel, 8.0, True, self.player.profile.color, ttl=2.25, gravity=7.6, knockback_speed=2.5)
            )
        self.last_action_text = f"{name}: Disparo secundario (Q)"

    def _bloom_roots_zone(self, pos: np.ndarray) -> int:
        """Despliega Raíces Vivas al impactar; solo cura si atrapa al menos 1 enemigo."""
        floor_y = self.arena.floor_height_at(float(pos[0]), float(pos[1]) + 0.5, float(pos[2]), 0.4)
        center = np.array([float(pos[0]), floor_y, float(pos[2])], dtype=np.float32)
        self.ground_zones.append(GroundZone(center=center, radius=4.0, ttl=3.0, damage_per_sec=5.0, color=self.player.profile.color))
        hits = 0
        for d in self._iter_combat_targets():
            if math.hypot(float(d.position[0] - center[0]), float(d.position[2] - center[2])) <= 4.0 + d.radius:
                try:
                    d.receive_damage(5.0, stun_duration=2.5)
                except TypeError:
                    d.receive_damage(5.0)
                self._on_hit_target(d, apply_mark=True)
                hits += 1
        if hits > 0:
            self.player.heal(6.0)
            self._on_special_post_effect("Selva", hits)
        heal_txt = "+6 HP" if hits > 0 else "sin cura (0 imp.)"
        self.last_action_text = f"Selva: Raíces Vivas brotaron ({hits} atrapados, {heal_txt})"
        return hits

    def _explode_bomb(self, pos: np.ndarray, radius: float, damage: float) -> None:
        """Explota bombita de Mar haciendo daño en área media."""
        self.shockwaves.append(
            Shockwave(center=np.array([float(pos[0]), 0.0, float(pos[2])], dtype=np.float32), max_radius=radius, speed=12.0, damage=0.0, color=self.player.profile.color, hit_player=True)
        )
        hits = 0
        for d in self._iter_combat_targets():
            dx = float(d.position[0] - pos[0])
            dz = float(d.position[2] - pos[2])
            dist = math.hypot(dx, dz)
            if dist <= radius + d.radius:
                kb_dir = np.array([dx / max(dist, 1e-4), 0.0, dz / max(dist, 1e-4)], dtype=np.float32)
                try:
                    d.receive_damage(damage, knockback_dir=kb_dir, knockback_dist=0.9)
                except TypeError:
                    d.receive_damage(damage)
                self._on_hit_target(d, apply_mark=True)
                hits += 1
        if hits > 0:
            self.last_action_text = f"Mar (Q): Estallido acuático en área ({hits} imp.)"

    def update(
        self,
        dt: float,
        move_dir_xz: np.ndarray,
        jump_pressed: bool,
        guard_held: bool,
        camera_forward_xz: np.ndarray,
        aim_dir_3d: np.ndarray | None = None,
        aim_point: np.ndarray | None = None,
        camera_eye: np.ndarray | None = None,
    ) -> None:
        if aim_dir_3d is not None:
            self.aim_dir_3d = aim_dir_3d
        else:
            self.aim_dir_3d = camera_forward_xz
        if camera_eye is not None:
            self.camera_eye = camera_eye
        else:
            self.camera_eye = self.player.position + np.array([0.0, 1.4, 0.0], dtype=np.float32) - self.aim_dir_3d * 10.0
        if aim_point is not None:
            self.aim_point = aim_point
        else:
            self.aim_point = self.player.position + np.array([0.0, 1.2, 0.0], dtype=np.float32) + self.aim_dir_3d * 24.0

        # Solo se evalúa contacto en mira mientras Mar está cargando (sin fijación automática previa)
        if self.player.use_ranged_weapon and self.player.profile.name == "Mar" and self.player.mar_charging:
            self.player.mar_aimed_target = self._find_target_in_crosshair(max_range=26.0)
            self.player.update(dt, move_dir_xz, jump_pressed, guard_held, self.arena, camera_forward_xz=camera_forward_xz)
            if not self.player.mar_charging:
                self.last_action_text = "Mar (Q): Contacto interrumpido — carga cancelada"
        else:
            self.player.mar_aimed_target = None
            self.player.update(dt, move_dir_xz, jump_pressed, guard_held, self.arena, camera_forward_xz=camera_forward_xz)
        for sw in self.active_sweeps:
            sw.ttl -= dt
            self._evaluate_sweep(sw)
        self.active_sweeps = [sw for sw in self.active_sweeps if sw.ttl > 0.0]

        for d in self.dummies:
            d.update_status_and_physics(dt, self.arena)

        for p in self.projectiles:
            p.update(dt, self.arena)
            if not p.alive:
                if p.is_roots_seed:
                    self._bloom_roots_zone(p.position)
                elif p.explode_pending:
                    self._explode_bomb(p.position, p.explosion_radius, p.damage)
                continue
            for d in self.dummies:
                half_x = float(d.scale[0]) * 0.5
                half_z = (float(d.scale[1]) if d.is_knocked_down else float(d.scale[2])) * 0.5
                d_top = float(d.position[1]) + (0.35 if d.is_knocked_down else float(d.scale[1]))
                hit_xz = (
                    abs(float(p.position[0] - d.position[0])) <= half_x + p.radius
                    and abs(float(p.position[2] - d.position[2])) <= half_z + p.radius
                )
                hit_y = (float(d.position[1]) - p.radius) <= float(p.position[1]) <= (d_top + p.radius)
                if hit_xz and hit_y:
                    if p.explodes_on_ttl:
                        self._explode_bomb(p.position, p.explosion_radius, p.damage)
                    else:
                        kb_dir = np.array([float(p.velocity[0]), 0.0, float(p.velocity[2])], dtype=np.float32)
                        norm = float(np.linalg.norm(kb_dir))
                        if norm > 1e-4:
                            kb_dir /= norm
                        d.receive_damage(p.damage, knockback_dir=kb_dir, knockback_dist=p.knockback_speed * 0.15)
                    p.alive = False
                    if p.is_roots_seed:
                        self._bloom_roots_zone(p.position)
                    break
        self.projectiles = [p for p in self.projectiles if p.alive]

        for z in self.ground_zones:
            z.ttl -= dt
            if z.ttl <= 0.0:
                z.alive = False
                continue
            z.tick_timer += dt
            interval = getattr(z, "tick_interval", 0.65)
            if z.tick_timer < interval:
                continue
            z.tick_timer = 0.0
            for d in self._iter_combat_targets():
                if math.hypot(float(d.position[0] - z.center[0]), float(d.position[2] - z.center[2])) <= z.radius + d.radius:
                    d.receive_damage(z.damage_per_sec * interval)
                    if getattr(z, "kind", "roots") == "roots":
                        if hasattr(d, "root_timer"):
                            d.root_timer = max(d.root_timer, 1.0)
                        self._on_hit_target(d, apply_mark=True)
        self.ground_zones = [z for z in self.ground_zones if z.alive]

        for sw in self.shockwaves:
            sw.update(dt)
        self.shockwaves = [s for s in self.shockwaves if s.alive]
