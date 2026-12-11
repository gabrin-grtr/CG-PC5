"""Sesión de Prueba 04: invocación selectiva de enemigos/jefes, trío de aliados con Qallpa y métricas."""

from __future__ import annotations
import math
import numpy as np
from .bosses import BOSS_CATALOG, BossEntity, Shockwave, create_boss
from .combat_session import CombatSession
from .constants import ALLY_CATALOG, DEFAULT_ALLY_TRIO, ENERGY_NAME
from .creatures import (
    ENEMY_CATALOG,
    Creature,
    GroundZone,
    Projectile,
    create_ally,
    create_enemy,
)


class ArenaSpawnerSession(CombatSession):
    """Arena de pruebas avanzada con spawner de enemigos/jefes y trío de criaturas aliadas."""

    def __init__(
        self,
        region_name: str = "Wayna",
        ally_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO,
        arena_layout: str = "standard",
    ) -> None:
        super().__init__(region_name=region_name, arena_layout=arena_layout)
        self.ally_trio: tuple[str, str, str] = ally_trio
        self.enemies: list[Creature] = []
        self.active_boss: BossEntity = create_boss("kay", position=(0.0, 0.0, -14.0))
        self.active_boss.hp = 0.0  # Arena inicia limpia para que el jugador invoque a gusto

        self.selected_enemy_idx = 0
        self.selected_boss_idx = 0
        self.elapsed_time = 0.0
        self.total_damage_dealt = 0.0
        self.kills_count = 0
        self.last_action_text = f"Prueba 04 lista ({region_name}) | Usa [Z/X]+[C] Enemigo, [V/B]+[G] Jefe, [1-3] Aliados"
        self.last_event_banner = self.last_action_text

    def restart(self, region_name: str | None = None, ally_trio: tuple[str, str, str] | None = None) -> None:
        self.__init__(
            region_name=region_name or self.player.profile.name,
            ally_trio=ally_trio or self.ally_trio,
            arena_layout=self.arena.layout,
        )

    @property
    def selected_enemy_key(self) -> str:
        return ENEMY_CATALOG[self.selected_enemy_idx][0]

    @property
    def selected_enemy_label(self) -> str:
        return ENEMY_CATALOG[self.selected_enemy_idx][1]

    @property
    def selected_boss_key(self) -> str:
        return BOSS_CATALOG[self.selected_boss_idx][0]

    @property
    def selected_boss_label(self) -> str:
        return BOSS_CATALOG[self.selected_boss_idx][1]

    @property
    def dps(self) -> float:
        return self.total_damage_dealt / max(self.elapsed_time, 1.0)

    def cycle_enemy(self, delta: int) -> None:
        self.selected_enemy_idx = (self.selected_enemy_idx + delta) % len(ENEMY_CATALOG)

    def cycle_boss(self, delta: int) -> None:
        self.selected_boss_idx = (self.selected_boss_idx + delta) % len(BOSS_CATALOG)

    def spawn_selected_enemy(self) -> Creature:
        fwd = self.player.forward_dir()
        pos = self.player.position + fwd * 8.5
        spawn = self.arena.resolve_safe_spawn(float(np.clip(pos[0], -18.0, 18.0)), float(np.clip(pos[2], -18.0, 18.0)), radius=0.85)
        enemy = create_enemy(self.selected_enemy_key, spawn)
        enemy.start_spawn_animation(0.85)
        self.enemies.append(enemy)
        self.last_action_text = f"Invocado enemigo: {enemy.name}"
        self.last_event_banner = self.last_action_text
        return enemy

    def spawn_selected_boss(self) -> BossEntity:
        fwd = self.player.forward_dir()
        pos = self.player.position + fwd * 11.0
        bx = float(np.clip(pos[0], -16.0, 16.0))
        bz = float(np.clip(pos[2], -16.0, 16.0))
        boss = create_boss(self.selected_boss_key, position=(bx, 0.0, bz))
        boss.start_spawn_animation(1.15)
        self.active_boss = boss
        self.phase = "puma" if boss.kind == "puma" else "god_kay"
        self.last_action_text = f"Invocado jefe: {boss.name}"
        self.last_event_banner = self.last_action_text
        return boss

    def clear_arena(self) -> None:
        self.enemies.clear()
        self.active_boss.hp = 0.0
        self.projectiles.clear()
        self.ground_zones.clear()
        self.shockwaves.clear()
        self.last_action_text = "Arena limpiada (enemigos y jefes eliminados)"
        self.last_event_banner = self.last_action_text

    def refill_qallpa(self) -> None:
        self.player.spiritual_energy = self.player.max_spiritual_energy
        self.last_action_text = f"{ENERGY_NAME} recargada al 100 %"
        self.last_event_banner = self.last_action_text

    def refill_hp(self) -> None:
        self.player.heal(self.player.max_hp)
        self.last_action_text = f"Vida restaurada al 100 % ({self.player.hp:.0f}/{self.player.max_hp:.0f})"
        self.last_event_banner = self.last_action_text

    def get_slot_ally(self, slot_idx: int) -> Creature | None:
        for ally in self.allies:
            if ally.alive and ally.slot_index == slot_idx:
                return ally
        return None

    def summon_ally_slot(self, slot_idx: int) -> bool:
        """Invoca la criatura asignada al slot (0..2), máximo 1 activa por slot y 3 en campo."""
        if not (0 <= slot_idx < 3):
            return False
        if self.get_slot_ally(slot_idx) is not None:
            self.last_action_text = f"Slot {slot_idx + 1} ya activo en campo (máx. 1 por slot)"
            self.last_event_banner = self.last_action_text
            return False
        if len([a for a in self.allies if a.alive]) >= 3:
            self.last_action_text = "Máximo de 3 criaturas aliadas en el campo"
            self.last_event_banner = self.last_action_text
            return False

        kind_key = self.ally_trio[slot_idx]
        spec = ALLY_CATALOG[kind_key]
        if not self.player.spend_spiritual_energy(spec.cost):
            self.last_action_text = f"{ENERGY_NAME} insuficiente para {spec.name} ({self.player.spiritual_energy:.0f}/{spec.cost:.0f})"
            self.last_event_banner = self.last_action_text
            return False

        fwd = self.player.forward_dir()
        side = np.array([-float(fwd[2]), 0.0, float(fwd[0])], dtype=np.float32) * ((slot_idx - 1) * 1.6)
        spawn_pos = self.player.position + fwd * 2.0 + side
        safe_pos = self.arena.resolve_safe_spawn(float(spawn_pos[0]), float(spawn_pos[2]), radius=0.80)
        ally = create_ally(kind_key, safe_pos)
        ally.slot_index = slot_idx
        ally.start_spawn_animation(0.85)
        self.allies.append(ally)
        self.last_action_text = f"Invocado Slot {slot_idx + 1}: {spec.name} (-{spec.cost:.0f} {ENERGY_NAME})"
        self.last_event_banner = self.last_action_text
        return True

    def _on_hit_target(self, target: object, apply_mark: bool = False) -> None:
        last_dmg = float(getattr(target, "last_damage_taken", 0.0))
        if last_dmg > 0.0:
            self.total_damage_dealt += last_dmg
        if isinstance(target, Creature) and not target.alive:
            self.kills_count += 1
        super()._on_hit_target(target, apply_mark=apply_mark)

    def _update_waves(self, dt: float) -> None:
        # En Prueba 04 no aparecen oleadas automáticas ni derrota por tiempo
        return

    def update(
        self,
        dt: float,
        move_dir_xz: np.ndarray,
        jump_pressed: bool,
        guard_held: bool,
        camera_forward_xz: np.ndarray | None = None,
        aim_dir_3d: np.ndarray | None = None,
        aim_point: np.ndarray | None = None,
        camera_eye: np.ndarray | None = None,
    ) -> None:
        if self.status != "playing":
            self.player.update(dt, np.zeros(3, dtype=np.float32), False, False, self.arena)
            self._update_shockwaves(dt)
            return
        self.elapsed_time += dt
        self.remaining_seconds = 300.0  # Sin límite de tiempo en arena de pruebas
        super().update(
            dt,
            move_dir_xz,
            jump_pressed,
            guard_held,
            camera_forward_xz=camera_forward_xz,
            aim_dir_3d=aim_dir_3d,
            aim_point=aim_point,
            camera_eye=camera_eye,
        )

    def _update_allies(self, dt: float) -> None:
        for ally in self.allies:
            ally.update_status_and_physics(dt, self.arena)
            if not ally.can_act:
                continue

            # Colibrí Sagrado: soporte curativo volador y limpieza de veneno con espera natural
            if ally.kind == "colibri":
                ally.follow_with_deadzone(self.player.position + np.array([1.8, 0.0, 1.8], dtype=np.float32), dt, self.arena)
                if ally.ability_cooldown <= 0.0:
                    ally.ability_cooldown = 6.0
                    ally.trigger_attack_visual(0.40)
                    self.player.heal(8.0)
                    for other in self.allies:
                        other.hp = min(other.max_hp, other.hp + 8.0)
                    self._clean_poison_near(ally.position, radius=6.0)
                continue

            target_entity = self.active_boss if self.active_boss.alive else None
            best_dist = float(np.linalg.norm(self.active_boss.position - ally.position)) if target_entity else 999.0
            for enemy in self.enemies:
                if not enemy.alive:
                    continue
                d = float(np.linalg.norm(enemy.position - ally.position))
                if d < best_dist:
                    best_dist = d
                    target_entity = enemy

            if target_entity is None:
                ally.follow_with_deadzone(self.player.position, dt, self.arena)
                continue

            # Cóndor Espiritual y Llama Solar atacan a distancia (voladores orbitan dispersos)
            if ally.kind in ("condor", "llama"):
                if ally.fly_height > 0.0:
                    ally.apply_air_separation(self.allies, dt)
                    goal = ally.compute_dispersed_flyer_target(target_entity.position, 6.8, self.allies, self.elapsed_time)
                    ally.move_towards(goal, dt, self.arena, stop_dist=1.0)
                    dist = float(math.hypot(float(target_entity.position[0] - ally.position[0]), float(target_entity.position[2] - ally.position[2])))
                else:
                    dist = ally.move_towards(target_entity.position, dt, self.arena, stop_dist=8.5)
                if dist <= 13.5 and ally.attack_cooldown <= 0.0:
                    ally.attack_cooldown = 2.2 if ally.kind == "condor" else 2.6
                    ally.trigger_attack_visual(0.36)
                    spawn_h = 0.15 if ally.kind == "condor" else 1.05
                    origin_a = ally.position + np.array([0.0, spawn_h, 0.0], dtype=np.float32) + np.array([math.sin(ally.yaw_rad) * 0.45, 0.0, math.cos(ally.yaw_rad) * 0.45], dtype=np.float32)
                    diff = target_entity.position + np.array([0.0, 0.7, 0.0], dtype=np.float32) - origin_a
                    norm = max(1e-4, float(np.linalg.norm(diff)))
                    vel = (diff / norm).astype(np.float32) * (20.0 if ally.kind == "condor" else 16.0)
                    self.projectiles.append(
                        Projectile(
                            origin_a,
                            vel,
                            ally.damage,
                            True,
                            ally.color,
                            ttl=1.4,
                            explodes_on_ttl=(ally.kind == "llama"),
                            explosion_radius=2.2,
                        )
                    )
                continue

            # Guardián de Piedra y Zorro Andino atacan cuerpo a cuerpo con sus habilidades
            dist = ally.move_towards(target_entity.position, dt, self.arena, stop_dist=1.7)
            if dist <= 2.3 and ally.attack_cooldown <= 0.0:
                ally.attack_cooldown = 1.85 if ally.kind == "guardian" else 1.55
                ally.trigger_attack_visual(0.40)
                if isinstance(target_entity, Creature):
                    stun = 0.7 if (ally.kind == "guardian" and ally.ability_cooldown <= 0.0) else 0.0
                    kd = ally.kind == "zorro" and ally.ability_cooldown <= 0.0
                    if stun > 0.0 or kd:
                        ally.ability_cooldown = 5.5
                    target_entity.receive_damage(ally.damage, stun_duration=stun, knockdown=kd)
                else:
                    target_entity.receive_damage(ally.damage)

    def _update_enemies(self, dt: float) -> None:
        for enemy in self.enemies:
            enemy.update_status_and_physics(dt, self.arena)
            if not enemy.can_act:
                continue

            target_pos = self.player.position
            hit_ally: Creature | None = None
            best_dist = float(np.linalg.norm(self.player.position - enemy.position))
            for ally in self.allies:
                d = float(np.linalg.norm(ally.position - enemy.position))
                if d < best_dist:
                    best_dist = d
                    target_pos = ally.position
                    hit_ally = ally

            # Fardo Funerario: estático, invoca Murmullos y emite pulso tóxico
            if enemy.kind == "fardo":
                if enemy.ability_cooldown <= 0.0 and len(self.enemies) < 8:
                    enemy.ability_cooldown = 11.0
                    m = create_enemy("murmullo", (float(enemy.position[0]) + 1.2, 0.0, float(enemy.position[2])))
                    m.start_spawn_animation(0.75)
                    self.enemies.append(m)
                if enemy.attack_cooldown <= 0.0 and best_dist <= 3.2:
                    enemy.attack_cooldown = 6.0
                    enemy.trigger_attack_visual(0.48)
                    self.shockwaves.append(Shockwave(center=enemy.position.copy(), max_radius=3.2, speed=9.0, damage=enemy.damage, color=enemy.color))
                continue

            # Sacerdote de Ceniza: mantiene distancia, cura aliados corruptos y lanza proyectiles
            if enemy.kind == "priest":
                if best_dist < 6.0:
                    away = enemy.position - target_pos
                    away[1] = 0.0
                    n = max(1e-4, float(np.linalg.norm(away)))
                    enemy.move_towards(enemy.position + (away / n) * 4.0, dt, self.arena, stop_dist=0.2)
                elif best_dist > 12.0:
                    enemy.move_towards(target_pos, dt, self.arena, stop_dist=9.0)
                if enemy.ability_cooldown <= 0.0:
                    enemy.ability_cooldown = 9.5
                    for other in self.enemies:
                        if other is not enemy and float(np.linalg.norm(other.position - enemy.position)) <= 5.0:
                            other.hp = min(other.max_hp, other.hp + 10.0)
                if enemy.attack_cooldown <= 0.0 and best_dist <= 16.5:
                    enemy.attack_cooldown = 3.2
                    enemy.trigger_attack_visual(0.40)
                    self._spawn_enemy_rock(enemy.position, target_pos, damage=enemy.damage, color=enemy.color)
                continue

            # Ch'iñi Corrupto: volador medio que orbita disperso y dispara dardos sónicos
            if enemy.kind == "chini":
                enemy.apply_air_separation(self.enemies, dt)
                goal = enemy.compute_dispersed_flyer_target(target_pos, 6.5, self.enemies, self.elapsed_time)
                enemy.move_towards(goal, dt, self.arena, stop_dist=1.0)
                dist = best_dist
                if dist <= 13.5 and enemy.attack_cooldown <= 0.0:
                    enemy.attack_cooldown = 2.9
                    enemy.trigger_attack_visual(0.32)
                    diff = target_pos + np.array([0.0, 0.9, 0.0], dtype=np.float32) - enemy.position
                    norm = max(1e-4, float(np.linalg.norm(diff)))
                    vel = (diff / norm).astype(np.float32) * 16.0
                    self.projectiles.append(Projectile(enemy.position.copy(), vel, enemy.damage, False, enemy.color, ttl=1.3))
                continue

            # Halcón de Obsidiana: volador alto con órbita dispersa y picada telegrafiada
            if enemy.kind == "hawk":
                enemy.apply_air_separation(self.enemies, dt)
                goal = enemy.compute_dispersed_flyer_target(target_pos, 5.2, self.enemies, self.elapsed_time)
                enemy.move_towards(goal, dt, self.arena, stop_dist=1.0)
                dist = best_dist
                if enemy.attack_windup_timer > 0.0:
                    enemy.attack_windup_timer = max(0.0, enemy.attack_windup_timer - dt)
                    if enemy.attack_windup_timer <= 0.0:
                        enemy.diving = True
                        enemy.attack_cooldown = 4.5
                        diff = target_pos - enemy.position
                        n = max(1e-4, float(np.linalg.norm(diff)))
                        enemy.velocity_xz[0] = (float(diff[0]) / n) * 14.0
                        enemy.velocity_xz[1] = (float(diff[2]) / n) * 14.0
                        enemy.velocity_y = -10.0
                elif dist <= 6.5 and enemy.attack_cooldown <= 0.0 and not enemy.diving:
                    enemy.attack_windup_timer = 0.72
                if enemy.diving and best_dist <= 2.0 and abs(float(target_pos[1] - enemy.position[1])) <= 1.3:
                    enemy.diving = False
                    if hit_ally is not None:
                        hit_ally.receive_damage(enemy.damage)
                    else:
                        self.player.receive_damage(enemy.damage, attack_origin=enemy.position, is_basic=False, knockback=1.4)
                continue

            # Escarabajo de Basalto, Guerrero Corrupto y Murmullo (cuerpo a cuerpo con dispersión y telegrafía)
            goal_pos = enemy.compute_dispersed_target(target_pos, self.enemies)
            # Los Murmullos cerca de una nube de veneno reciben impulso de velocidad
            if enemy.kind == "murmullo" and any(
                gz.kind == "poison" and float(np.linalg.norm(enemy.position - gz.center)) <= gz.radius + 1.5
                for gz in self.ground_zones
            ):
                enemy.move_towards(goal_pos, dt * 1.35, self.arena, stop_dist=1.0)
            else:
                enemy.move_towards(goal_pos, dt, self.arena, stop_dist=1.0)
            dist = best_dist
            dy = float(target_pos[1] - enemy.position[1])
            if dy > 0.9 and enemy.elevated_target_timer >= 1.4 and dist > 2.2 and enemy.ranged_fallback_cooldown <= 0.0:
                enemy.ranged_fallback_cooldown = 3.8
                self._spawn_enemy_rock(enemy.position, target_pos, damage=8.0, color=enemy.color)

            if enemy.attack_windup_timer > 0.0:
                enemy.attack_windup_timer = max(0.0, enemy.attack_windup_timer - dt)
                if enemy.attack_windup_timer <= 0.0:
                    enemy.attack_cooldown = 2.5 if enemy.kind == "beetle" else 2.25
                    enemy.trigger_attack_visual(0.38)
                    cur_dist = float(math.hypot(float(target_pos[0] - enemy.position[0]), float(target_pos[2] - enemy.position[2])))
                    if cur_dist <= 2.3 and abs(float(target_pos[1] - enemy.position[1])) <= 1.3:
                        if hit_ally is not None:
                            hit_ally.receive_damage(enemy.damage)
                        else:
                            self.player.receive_damage(enemy.damage, attack_origin=enemy.position, is_basic=True)
            elif dist <= 1.9 and abs(dy) <= 1.2 and enemy.attack_cooldown <= 0.0:
                enemy.attack_windup_timer = 0.45

    def _update_boss(self, dt: float) -> None:
        if not self.active_boss.alive:
            return
        boss = self.active_boss
        boss.decay_aggro(dt)
        boss.attack_cooldown = max(0.0, boss.attack_cooldown - dt)
        boss.special_cooldown = max(0.0, boss.special_cooldown - dt)
        boss.leap_cooldown = max(0.0, boss.leap_cooldown - dt)
        boss.recovery_timer = max(0.0, boss.recovery_timer - dt)
        boss.ranged_fallback_cooldown = max(0.0, boss.ranged_fallback_cooldown - dt)
        boss.jump_cooldown = max(0.0, boss.jump_cooldown - dt)
        boss.grounded_stagger_timer = max(0.0, boss.grounded_stagger_timer - dt)
        boss.stagger_immunity_timer = max(0.0, boss.stagger_immunity_timer - dt)
        boss.hit_flash_timer = max(0.0, boss.hit_flash_timer - dt)

        target = self._select_boss_target(boss)

        # Hanan Pacha: alterna dinámicamente entre flote medio, flote alto, bajada rasante y elementos
        if boss.kind == "hanan":
            # Procesar rayos escalonados pendientes
            if boss.pending_lightning_times:
                boss.pending_lightning_times = [t - dt for t in boss.pending_lightning_times]
                while boss.pending_lightning_times and boss.pending_lightning_times[0] <= 0.0:
                    boss.pending_lightning_times.pop(0)
                    lpos = boss.pending_lightning_positions.pop(0)
                    self.shockwaves.append(Shockwave(center=lpos, max_radius=5.6, speed=8.0, damage=24.0, color=boss.color))

            boss.orbit_phase += dt * 1.35
            boss.flight_mode_timer -= dt
            if boss.flight_mode_timer <= 0.0 and boss.grounded_stagger_timer <= 0.0:
                next_mode = {"mid": "high", "high": "low", "low": "mid"}.get(boss.flight_mode, "mid")
                boss.set_flight_mode(next_mode)
                boss.flight_mode_timer = 4.2 if next_mode == "low" else 5.0
                mode_labels = {"low": "desciende a ras del suelo", "mid": "sube a flote medio", "high": "asciende a flote alto (fuera de salto)"}
                self.last_event_banner = f"Hanan Pacha {mode_labels[next_mode]}!"

            orbit_r = 3.2 if boss.flight_mode == "low" else (6.5 if boss.flight_mode == "mid" else 8.5)
            goal = target.position + np.array([math.cos(boss.orbit_phase) * orbit_r, 0.0, math.sin(boss.orbit_phase) * orbit_r], dtype=np.float32)
            dist = boss.move_towards(goal, dt, self.arena, stop_dist=1.0)
            target_dist = float(math.hypot(float(target.position[0] - boss.position[0]), float(target.position[2] - boss.position[2])))

            if boss.attack_windup_timer > 0.0:
                boss.attack_windup_timer = max(0.0, boss.attack_windup_timer - dt)
                if boss.attack_windup_timer <= 0.0:
                    boss.trigger_attack_visual("cast", 0.44)
                    if boss.flight_mode == "low" and self._boss_frontal_hit(boss, target, 3.1, min_dot=0.38):
                        boss.attack_cooldown = 3.2
                        self._apply_boss_damage(boss, target, 18.0, is_basic=True, knockback=1.3)
                    else:
                        boss.attack_cooldown = 3.5
                        elems = [("fire", (1.0, 0.42, 0.12)), ("ice", (0.35, 0.85, 1.0)), ("wind", (0.75, 0.95, 0.85))]
                        ekind, ecol = elems[boss.element_cycle % 3]
                        boss.element_cycle += 1
                        diff = target.position + np.array([0.0, 0.9, 0.0], dtype=np.float32) - boss.position
                        n = max(1e-4, float(np.linalg.norm(diff)))
                        vel = (diff / n).astype(np.float32) * 20.0
                        self.projectiles.append(Projectile(boss.position.copy(), vel, 15.0, False, ecol, ttl=1.6, proj_kind=ekind))
            elif boss.attack_cooldown <= 0.0 and boss.special_windup_timer <= 0.0:
                boss.attack_windup_timer = 0.75

            if boss.special_windup_timer > 0.0:
                boss.special_windup_timer = max(0.0, boss.special_windup_timer - dt)
                if boss.special_windup_timer <= 0.0:
                    boss.special_cooldown = 7.5
                    boss.trigger_attack_visual("lightning", 0.55)
                    center = boss.pending_special_pos if boss.pending_special_pos is not None else target.position.copy()
                    boss.pending_special_pos = None
                    self.shockwaves.append(Shockwave(center=center, max_radius=5.6, speed=8.0, damage=24.0, color=boss.color))
                    if boss.flight_mode == "high":
                        # En flote alto descarga rayos múltiples escalonados (0.35 s entre sí)
                        for idx_l, off in enumerate((np.array([4.0, 0.0, 0.0], dtype=np.float32), np.array([-3.5, 0.0, 3.0], dtype=np.float32))):
                            boss.pending_lightning_times.append(0.35 * (idx_l + 1))
                            boss.pending_lightning_positions.append(center + off)
                    self.last_event_banner = "Hanan Pacha invoca rayos celestiales!"
            elif boss.special_cooldown <= 0.0 and boss.attack_windup_timer <= 0.0:
                boss.special_windup_timer = 1.05
                boss.pending_special_pos = np.array([float(target.position[0]), 0.0, float(target.position[2])], dtype=np.float32)
                self.last_event_banner = "¡CUIDADO! Hanan Pacha concentra rayos celestiales..."
            return

        # Uku Pacha: alterna tiro rápido bloqueable vs descarga pesada rompe-guardia + ulti con paso sombrío
        if boss.kind == "uku":
            dist = boss.move_towards(target.position, dt, self.arena, stop_dist=8.5)
            target_dist = float(math.hypot(float(target.position[0] - boss.position[0]), float(target.position[2] - boss.position[2])))
            cornered = target_dist <= 4.5 or (boss.hp <= boss.max_hp * 0.5 and target_dist <= 7.0)

            if boss.attack_windup_timer > 0.0:
                boss.attack_windup_timer = max(0.0, boss.attack_windup_timer - dt)
                if boss.attack_windup_timer <= 0.0:
                    heavy = (boss.curse_cycle % 2 == 1)
                    boss.curse_cycle += 1
                    boss.attack_cooldown = 3.4 if heavy else 2.7
                    boss.trigger_attack_visual("heavy_cast" if heavy else "cast", 0.44)
                    origin_uku = boss.position + np.array([0.0, 1.45, 0.0], dtype=np.float32)
                    diff = target.position + np.array([0.0, 0.9, 0.0], dtype=np.float32) - origin_uku
                    n = max(1e-4, float(np.linalg.norm(diff)))
                    vel = (diff / n).astype(np.float32) * (22.0 if heavy else 19.0)
                    p_kind = "heavy_curse" if heavy else "normal"
                    dmg = 22.0 if heavy else 14.0
                    self.projectiles.append(Projectile(origin_uku, vel, dmg, False, boss.color, ttl=1.7, proj_kind=p_kind))
            elif boss.attack_cooldown <= 0.0 and boss.special_windup_timer <= 0.0:
                boss.attack_windup_timer = 0.95 if (boss.curse_cycle % 2 == 1) else 0.55

            if boss.special_windup_timer > 0.0:
                boss.special_windup_timer = max(0.0, boss.special_windup_timer - dt)
                if boss.special_windup_timer <= 0.0:
                    boss.special_cooldown = 18.0
                    boss.pending_special_pos = None
                    boss.trigger_attack_visual("poison_ulti", 0.55)
                    origin_poison = boss.position.copy()
                    # Primer radio (6.8 u): nube persistente de zona nociva
                    self.ground_zones.append(GroundZone(center=origin_poison, radius=6.8, kind="poison", ttl=4.5, damage_per_sec=8.0, color=(0.55, 0.15, 0.65), tick_interval=0.75))
                    # Segundo radio (12.5 u): estallido instantáneo no persistente que aplica efecto temporal de veneno
                    outer_radius = 12.5
                    self.shockwaves.append(Shockwave(center=origin_poison.copy(), max_radius=outer_radius, speed=24.0, damage=0.0, color=(0.68, 0.22, 0.85), hit_player=True))
                    if float(np.linalg.norm(self.player.position - origin_poison)) <= outer_radius:
                        self.player.poison_timer = max(self.player.poison_timer, 2.5)
                    for ally in self.allies:
                        if ally.alive and float(np.linalg.norm(ally.position - origin_poison)) <= outer_radius + ally.radius:
                            ally.poison_timer = max(ally.poison_timer, 2.5)
                    # Paso sombrío hacia atrás para no quedar atrapado dentro de su propia nube
                    away = boss.position - target.position
                    away[1] = 0.0
                    n_away = max(1e-4, float(np.linalg.norm(away)))
                    dest = boss.position + (away / n_away) * 7.0
                    rx, rz = self.arena.resolve_movement(float(dest[0]), 0.0, float(dest[2]), boss.radius, 2.2)
                    boss.position[0] = rx
                    boss.position[2] = rz
                    self.last_event_banner = "Uku Pacha desató su ulti: ¡onda tóxica y paso sombrío!"
            elif cornered and boss.special_cooldown <= 0.0 and boss.attack_windup_timer <= 0.0:
                boss.special_windup_timer = 1.05
                boss.pending_special_pos = boss.position.copy()
                self.last_event_banner = "¡CUIDADO! Uku Pacha está acorralado: prepara ulti de veneno..."
            return

        # Kay Pacha y Puma Ancestral: combate base + anti-campeo + ondas sísmicas
        super()._update_boss(dt)

    def _update_projectiles(self, dt: float) -> None:
        prev_boss_hp = self.active_boss.hp if self.active_boss.alive else 0.0
        super()._update_projectiles(dt)
        if self.active_boss.alive and self.active_boss.hp < prev_boss_hp:
            dealt = prev_boss_hp - self.active_boss.hp
            self.total_damage_dealt += dealt
            if self.active_boss.kind == "hanan" and self.active_boss.grounded_stagger_timer <= 0.0 and self.active_boss.stagger_immunity_timer <= 0.0:
                self.active_boss.ranged_stagger_accum += dealt
                if self.active_boss.ranged_stagger_accum >= 45.0:
                    self.active_boss.ranged_stagger_accum = 0.0
                    self.active_boss.grounded_stagger_timer = 2.6
                    self.active_boss.stagger_immunity_timer = 8.0
                    self.last_event_banner = "Hanan Pacha derribado del cielo tras daño sostenido!"
