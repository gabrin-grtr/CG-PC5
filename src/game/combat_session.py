"""Orquestador de combate desacoplado del renderizado (nivel de integración media del MVP)."""

from __future__ import annotations
import math
import numpy as np
from .arena import ArenaWorld
from .attack_sandbox import ActiveSweepAttack, AttackSandboxSession
from .bosses import BossEntity, KayPachaBoss, PumaAncestral, Shockwave
from .constants import GUARDIAN_COST_EE, MAX_MATCH_SECONDS, SYNERGY_EFFECTS
from .creatures import CorruptWarrior, Creature, GroundZone, Murmullo, Projectile, StoneGuardian
from .lanzon import LanzonMonolith
from .player import ChaskiPlayer


class CombatSession(AttackSandboxSession):
    """Simula una partida completa del MVP compartiendo las mecánicas exactas de AttackSandboxSession."""

    def __init__(self, region_name: str = "Wayna", arena_layout: str = "standard") -> None:
        self.arena = ArenaWorld(layout=arena_layout)
        self.player = ChaskiPlayer(region_name=region_name)
        self.lanzon = LanzonMonolith(max_charge=100.0)

        self.dummies = []
        self.allies: list[Creature] = []
        self.enemies: list[Creature] = [
            CorruptWarrior((3.0, 0.0, 7.5)),
            Murmullo((-3.0, 0.0, 7.0)),
        ]
        self.projectiles: list[Projectile] = []
        self.shockwaves: list[Shockwave] = []
        self.ground_zones: list[GroundZone] = []
        self.active_sweeps: list[ActiveSweepAttack] = []

        self.active_boss: BossEntity = KayPachaBoss()
        self.phase = "god_kay"  # "god_kay" | "puma"
        self.status = "playing"  # "playing" | "victory" | "defeat"
        self.status_reason = ""

        self.remaining_seconds = MAX_MATCH_SECONDS
        self.wave_timer = 2.0
        self.lanzon_tick_timer = 0.0
        self.aim_dir_3d = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.aim_point = self.player.position + np.array([0.0, 1.0, -12.0], dtype=np.float32)
        self.camera_eye = self.player.position + np.array([0.0, 4.0, 10.0], dtype=np.float32)
        self.last_action_text = f"{self.player.profile.name} ({self.player.profile.role_label}): derrota a Kay Pacha"
        self.last_event_banner = self.last_action_text

    def _iter_combat_targets(self) -> list:
        targets: list = [e for e in self.enemies if e.alive]
        if self.active_boss.alive:
            targets.append(self.active_boss)
        return targets

    def _on_hit_target(self, target: object, apply_mark: bool = False) -> None:
        if isinstance(target, Creature):
            if apply_mark:
                self._apply_mark_and_synergy(target, self.player.profile.element_mark)
            if not target.alive:
                self.player.gain_spiritual_energy(15.0)
            else:
                self.player.gain_spiritual_energy(10.0)
        elif target is self.active_boss:
            dmg = float(getattr(self.active_boss, "hp", 0.0))
            self.player.gain_spiritual_energy(6.0)
            self.active_boss.aggro_scores[id(self.player)] = self.active_boss.aggro_scores.get(id(self.player), 0.0) + 12.0

    def _on_special_post_effect(self, name: str, hits: int) -> None:
        if name == "Mar":
            cleaned = self._clean_poison_near(self.player.position, radius=5.5)
            if cleaned:
                self.last_action_text = f"Mar: Oleaje Purificador ({hits} empujados, {cleaned} venenos limpiados)"
        elif name == "Selva" and hits > 0:
            for ally in self.allies:
                ally.hp = min(ally.max_hp, ally.hp + 6.0)
        self.last_event_banner = self.last_action_text

    def switch_character(self, region_name: str) -> None:
        super().switch_character(region_name)
        self.last_event_banner = self.last_action_text

    def restart(self, region_name: str | None = None) -> None:
        self.__init__(region_name=region_name or self.player.profile.name)

    def summon_guardian(self) -> bool:
        """Invoca un Guardián de Piedra aliado frente al jugador (tecla 1)."""
        if self.status != "playing":
            return False
        if not self.player.spend_spiritual_energy(GUARDIAN_COST_EE):
            self.last_event_banner = "Energía Espiritual insuficiente (necesitas 35)"
            return False
        fwd = self.player.forward_dir()
        spawn = self.player.position + fwd * 1.8
        guardian = StoneGuardian((float(spawn[0]), float(spawn[1]), float(spawn[2])))
        guardian.start_spawn_animation(0.85)
        self.allies.append(guardian)
        self.last_event_banner = "Guardián de Piedra invocado"
        return True

    def _apply_mark_and_synergy(self, target: Creature, incoming_mark: str | None) -> None:
        if incoming_mark is None:
            return
        if target.active_mark is not None and target.active_mark != incoming_mark:
            pair = frozenset({target.active_mark, incoming_mark})
            syn_name, syn_dmg = SYNERGY_EFFECTS.get(pair, ("Resonancia Regional", 18.0))
            target.receive_damage(syn_dmg)
            if "ralentiza" in syn_name:
                target.slow_timer = 4.0
            elif "derriba" in syn_name:
                target.knockdown_timer = 1.2
            target.active_mark = None
            target.mark_timer = 0.0
            self.last_event_banner = f"Sinergia: {syn_name}!"
        else:
            target.active_mark = incoming_mark
            target.mark_timer = 6.0

    def handle_left_click(self) -> None:
        self.player_basic_attack()

    def handle_right_down(self) -> None:
        if self.status != "playing" or self.player.is_knocked_down:
            return
        super().handle_right_down()
        self.last_event_banner = self.last_action_text

    def handle_right_up(self) -> None:
        if self.status != "playing":
            return
        super().handle_right_up()
        self.last_event_banner = self.last_action_text

    def player_basic_attack(self) -> None:
        if self.status != "playing":
            return
        if self.player.is_knocked_down:
            if self.player.register_knockdown_click():
                hits = self._start_sweep_attack(0.16, 2.6, 10.0, full_circle=True, knockback=0.9)
                self.last_event_banner = f"Contraataque al levantarse ({hits} impactos)"
            return
        super().handle_left_click()
        self.last_event_banner = self.last_action_text

    def player_double_advance_attack(self, heavy_right_click: bool) -> None:
        """Ejecuta ataque tras doble W usando la misma lógica que el laboratorio."""
        if self.status != "playing" or self.player.is_knocked_down or self.player.is_exposed:
            return
        self.player.notify_double_w()
        if heavy_right_click:
            self.handle_right_click()
        else:
            super().handle_left_click()
        self.last_event_banner = self.last_action_text

    def player_special_attack(self) -> None:
        """Ejecuta la habilidad especial única de cada uno de los cinco Chaskis."""
        if self.status != "playing" or not self.player.trigger_special_attack():
            return
        if self.player.profile.name == "Selva":
            hits = self._bloom_roots_zone(self.player.position)
            self.player.exposure_timer = 0.80
            heal_msg = "+6 HP" if hits > 0 else "sin cura"
            self.last_action_text = f"Raíces Vivas ({heal_msg}, {hits} atrapados)"
            self.last_event_banner = self.last_action_text
            return
        self._execute_special_effect()
        self.last_event_banner = self.last_action_text

    def _clean_poison_near(self, origin: np.ndarray, radius: float) -> int:
        kept: list[GroundZone] = []
        cleaned = 0
        for gz in self.ground_zones:
            dist = float(math.hypot(float(gz.center[0] - origin[0]), float(gz.center[2] - origin[2])))
            if gz.kind == "poison" and dist <= radius + gz.radius:
                cleaned += 1
            else:
                kept.append(gz)
        self.ground_zones = kept
        if cleaned > 0:
            self.player.poison_timer = 0.0
            for ally in self.allies:
                ally.poison_timer = 0.0
        return cleaned

    def _apply_melee_arc(
        self,
        radius: float,
        damage: float,
        full_circle: bool = False,
        knockback: float = 0.5,
        knockdown: bool = False,
        stun_sec: float = 0.0,
    ) -> int:
        fwd = self.player.forward_dir()
        mark = self.player.profile.element_mark
        hits = 0
        for enemy in self.enemies:
            if not enemy.alive:
                continue
            delta = enemy.position - self.player.position
            dist = float(math.hypot(float(delta[0]), float(delta[2])))
            if dist <= radius + enemy.radius:
                dir_x = float(delta[0]) / max(dist, 1e-4)
                dir_z = float(delta[2]) / max(dist, 1e-4)
                if full_circle or dist < 1.2 or (dir_x * float(fwd[0]) + dir_z * float(fwd[2])) > -0.1:
                    kb_dir = np.array([dir_x, 0.0, dir_z], dtype=np.float32)
                    enemy.receive_damage(damage, knockback_dir=kb_dir, knockback_dist=knockback)
                    if knockdown:
                        enemy.knockdown_timer = max(enemy.knockdown_timer, 1.2)
                    if stun_sec > 0.0:
                        enemy.stun_timer = max(enemy.stun_timer, stun_sec)
                    self._apply_mark_and_synergy(enemy, mark)
                    hits += 1
                    if not enemy.alive:
                        self.player.gain_spiritual_energy(15.0)

        if self.active_boss.alive:
            delta = self.active_boss.position - self.player.position
            dist = float(math.hypot(float(delta[0]), float(delta[2])))
            if dist <= radius + self.active_boss.radius:
                dir_x = float(delta[0]) / max(dist, 1e-4)
                dir_z = float(delta[2]) / max(dist, 1e-4)
                if full_circle or dist < 1.8 or (dir_x * float(fwd[0]) + dir_z * float(fwd[2])) > -0.1:
                    self.active_boss.receive_damage(damage)
                    hits += 1

        if hits > 0:
            self.player.gain_spiritual_energy(8.0 * hits)
        return hits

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
        """Avanza un paso de simulación de combate."""
        if self.status != "playing":
            self.player.update(dt, np.zeros(3, dtype=np.float32), False, False, self.arena)
            self._update_shockwaves(dt)
            return

        if camera_eye is not None:
            self.camera_eye = camera_eye.astype(np.float32)
        if aim_dir_3d is not None:
            norm = float(np.linalg.norm(aim_dir_3d))
            if norm > 1e-4:
                self.aim_dir_3d = (aim_dir_3d / norm).astype(np.float32)
        elif camera_forward_xz is not None:
            self.aim_dir_3d = camera_forward_xz.astype(np.float32)
        if aim_point is not None:
            self.aim_point = aim_point.astype(np.float32)

        self.remaining_seconds = max(0.0, self.remaining_seconds - dt)
        if self.remaining_seconds <= 0.0:
            self.status = "defeat"
            self.status_reason = "Se agotó el límite de 5 minutos"
            return

        if self.player.use_ranged_weapon and self.player.profile.name == "Mar" and self.player.mar_charging:
            self.player.mar_aimed_target = self._find_target_in_crosshair(max_range=26.0)
            self.player.update(dt, move_dir_xz, jump_pressed, guard_held, self.arena, camera_forward_xz=camera_forward_xz)
            if not self.player.mar_charging:
                self.last_event_banner = "Mar (Q): Contacto interrumpido — carga cancelada"
        else:
            self.player.mar_aimed_target = None
            self.player.update(dt, move_dir_xz, jump_pressed, guard_held, self.arena, camera_forward_xz=camera_forward_xz)

        for sw in self.active_sweeps:
            sw.ttl -= dt
            self._evaluate_sweep(sw)
        self.active_sweeps = [sw for sw in self.active_sweeps if sw.ttl > 0.0]
        if not self.player.alive:
            self.status = "defeat"
            self.status_reason = "El Chaski cayó en combate"
            return

        self._update_waves(dt)
        self._update_ground_zones(dt)
        self._update_allies(dt)
        self._update_enemies(dt)
        self._update_boss(dt)
        self._update_projectiles(dt)
        self._update_shockwaves(dt)

        self.allies = [a for a in self.allies if a.alive]
        self.enemies = [e for e in self.enemies if e.alive]
        self.ground_zones = [gz for gz in self.ground_zones if gz.alive]

    def _update_ground_zones(self, dt: float) -> None:
        for gz in self.ground_zones:
            gz.ttl -= dt
            if gz.ttl <= 0.0:
                gz.alive = False
                continue
            gz.tick_timer += dt
            interval = getattr(gz, "tick_interval", 0.65)
            if gz.tick_timer < interval:
                continue
            gz.tick_timer = 0.0
            if gz.kind in ("roots", "fire", "storm"):
                for target in self._iter_combat_targets():
                    d = float(math.hypot(float(target.position[0] - gz.center[0]), float(target.position[2] - gz.center[2])))
                    if d <= gz.radius + target.radius:
                        target.receive_damage(gz.damage_per_sec * interval)
                        if gz.kind == "roots":
                            if hasattr(target, "root_timer"):
                                target.root_timer = max(target.root_timer, 1.0)
                            if isinstance(target, Creature):
                                self._apply_mark_and_synergy(target, "Selva")
            elif gz.kind == "poison":
                # Nube volumétrica en el espacio circundante con daño discreto
                dp3d = float(np.linalg.norm(self.player.position - gz.center))
                if dp3d <= gz.radius:
                    self.player.receive_damage(gz.damage_per_sec * interval, unblockable=True)
                    self.player.poison_timer = max(self.player.poison_timer, 2.5)
                for ally in self.allies:
                    if ally.alive and float(np.linalg.norm(ally.position - gz.center)) <= gz.radius + ally.radius:
                        ally.receive_damage(gz.damage_per_sec * interval)
                        ally.poison_timer = max(ally.poison_timer, 2.5)

    def _update_waves(self, dt: float) -> None:
        self.wave_timer -= dt
        if self.wave_timer <= 0.0 and len(self.enemies) < 7:
            self.wave_timer = 7.0
            angle = (self.remaining_seconds * 1.7) % (2.0 * math.pi)
            sx = math.cos(angle) * 16.0
            sz = math.sin(angle) * 16.0
            m = Murmullo((sx, 0.0, sz))
            m.start_spawn_animation(0.75)
            w = CorruptWarrior((-sx * 0.8, 0.0, -sz * 0.8))
            w.start_spawn_animation(0.85)
            self.enemies.append(m)
            self.enemies.append(w)

        self.lanzon_tick_timer += dt
        if self.lanzon_tick_timer >= 1.0:
            self.lanzon_tick_timer = 0.0
            if self.phase == "god_kay" and self.lanzon.feed(0.8 + 0.3 * len(self.enemies)):
                self._spawn_puma(weakened=False)

    def _update_allies(self, dt: float) -> None:
        for ally in self.allies:
            ally.update_status_and_physics(dt, self.arena)
            target_pos = self.active_boss.position
            target_entity: Creature | BossEntity = self.active_boss

            best_dist = 999.0
            for enemy in self.enemies:
                d = float(np.linalg.norm(enemy.position - ally.position))
                if d < best_dist:
                    best_dist = d
                    target_pos = enemy.position
                    target_entity = enemy

            dist = ally.move_towards(target_pos, dt, self.arena, stop_dist=1.6)
            if dist <= 2.1 and ally.attack_cooldown <= 0.0 and ally.can_act:
                ally.attack_cooldown = 1.1
                ally.trigger_attack_visual(0.38)
                if target_entity is self.active_boss:
                    self.active_boss.receive_damage(ally.damage, attacker=ally)
                else:
                    target_entity.receive_damage(ally.damage)

    def _spawn_enemy_rock(self, origin: np.ndarray, target_pos: np.ndarray, damage: float, color: tuple[float, float, float]) -> None:
        """Lanza un proyectil parabólico contra jugadores que campean en plataformas altas."""
        start = origin + np.array([0.0, 1.1, 0.0], dtype=np.float32)
        diff = target_pos + np.array([0.0, 0.9, 0.0], dtype=np.float32) - start
        dist = max(1.0, float(math.hypot(float(diff[0]), float(diff[2]))))
        t_flight = max(0.35, min(1.1, dist / 14.0))
        vx = float(diff[0]) / t_flight
        vz = float(diff[2]) / t_flight
        vy = (float(diff[1]) + 0.5 * 8.5 * t_flight * t_flight) / t_flight
        self.projectiles.append(
            Projectile(
                position=start,
                velocity=np.array([vx, vy, vz], dtype=np.float32),
                damage=damage,
                from_player=False,
                color=color,
                ttl=1.8,
                gravity=8.5,
            )
        )

    def _update_enemies(self, dt: float) -> None:
        lanzon_center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        for enemy in self.enemies:
            enemy.update_status_and_physics(dt, self.arena)
            if enemy.kind == "murmullo":
                dist_lanzon = enemy.move_towards(lanzon_center, dt, self.arena, stop_dist=1.4)
                if dist_lanzon <= 1.7 and not enemy.fed_lanzon and enemy.can_act:
                    enemy.fed_lanzon = True
                    enemy.hp = 0.0
                    if self.lanzon.feed(8.0) and self.phase == "god_kay":
                        self._spawn_puma(weakened=False)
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

            goal_pos = enemy.compute_dispersed_target(target_pos, self.enemies)
            enemy.move_towards(goal_pos, dt, self.arena, stop_dist=1.0)
            dist = float(math.hypot(float(target_pos[0] - enemy.position[0]), float(target_pos[2] - enemy.position[2])))
            dy = float(target_pos[1] - enemy.position[1])

            # Si el jugador campea en altura de forma sostenida (>= 1.4 s), arroja piedra corrupta
            if enemy.elevated_target_timer >= 1.4 and dist > 2.2 and enemy.ranged_fallback_cooldown <= 0.0 and enemy.can_act:
                enemy.ranged_fallback_cooldown = 3.8
                self._spawn_enemy_rock(enemy.position, target_pos, damage=8.0, color=enemy.color)

            # Telegrafía legible (0.56 s) antes de impactar, cancelable con stun/derribo/empuje
            if enemy.attack_windup_timer > 0.0:
                if not enemy.can_act:
                    enemy.attack_windup_timer = 0.0
                    continue
                enemy.attack_windup_timer = max(0.0, enemy.attack_windup_timer - dt)
                if enemy.attack_windup_timer <= 0.0:
                    enemy.attack_cooldown = 2.25
                    enemy.trigger_attack_visual(0.36)
                    cur_dist = float(math.hypot(float(target_pos[0] - enemy.position[0]), float(target_pos[2] - enemy.position[2])))
                    if cur_dist <= 2.15 and abs(float(target_pos[1] - enemy.position[1])) <= 1.3:
                        if hit_ally is not None:
                            hit_ally.receive_damage(enemy.damage)
                        else:
                            self.player.receive_damage(enemy.damage, attack_origin=enemy.position, is_basic=True)
            elif dist <= 1.85 and abs(dy) <= 1.2 and enemy.attack_cooldown <= 0.0 and enemy.can_act:
                enemy.attack_windup_duration = 0.45
                enemy.attack_windup_timer = 0.45

    def _select_boss_target(self, boss: BossEntity) -> Creature | object:
        """Elige objetivo del jefe según cercanía, peligrosidad, aggro por daño, visibilidad y altura."""
        # No cambia de objetivo bruscamente en mitad de una animación/aviso
        if (
            boss.current_target is not None
            and getattr(boss.current_target, "alive", False)
            and (boss.attack_windup_timer > 0.0 or boss.special_windup_timer > 0.0 or boss.leap_windup_timer > 0.0)
        ):
            return boss.current_target

        candidates: list = [self.player] + [a for a in self.allies if a.alive]
        best_target = self.player
        best_score = 1e9

        for cand in candidates:
            dist = float(np.linalg.norm(cand.position - boss.position))
            score = dist

            # Peligrosidad por rol y aggro acumulado por daño reciente
            kind = getattr(cand, "kind", "player")
            if kind == "guardian":
                score -= 3.5
            elif kind in ("llama", "zorro"):
                score -= 2.5
            elif kind in ("condor", "colibri"):
                score -= 1.5
            elif cand is self.player and (self.player.attack_flash_timer > 0.0 or dist < 4.0):
                score -= 1.0

            aggro = boss.aggro_scores.get(id(cand), 0.0)
            score -= min(5.0, aggro * 0.08)

            # Visibilidad (línea de visión directa sin estelas/muros)
            if not self.arena.has_line_of_sight(
                float(boss.position[0]), float(boss.position[2]),
                float(cand.position[0]), float(cand.position[2]),
                ray_y=1.1,
            ):
                score += 4.5

            # Jefes terrestres priorizan objetivos alcanzables en tierra sobre voladores altos
            if getattr(boss, "fly_height", 0.0) <= 0.0 and getattr(cand, "fly_height", 0.0) > 2.0:
                score += 3.0

            if score < best_score:
                best_score = score
                best_target = cand
        boss.current_target = best_target
        return best_target

    def _boss_frontal_hit(self, boss: BossEntity, target: object, max_range: float, min_dot: float = 0.38) -> bool:
        """Comprueba alcance y cono frontal del jefe para permitir esquiva lateral."""
        dx = float(target.position[0] - boss.position[0])
        dz = float(target.position[2] - boss.position[2])
        cur_dist = math.hypot(dx, dz)
        if cur_dist > max_range or abs(float(target.position[1] - boss.position[1])) > 1.8:
            return False
        if cur_dist <= 1.05:
            return True
        fx = math.sin(float(boss.yaw_rad))
        fz = math.cos(float(boss.yaw_rad))
        dot = (dx / cur_dist) * fx + (dz / cur_dist) * fz
        return dot >= min_dot

    def _apply_boss_damage(self, boss: BossEntity, target: object, dmg: float, is_basic: bool = True, knockback: float = 0.0) -> None:
        if target is self.player:
            self.player.receive_damage(dmg, attack_origin=boss.position, is_basic=is_basic, knockback=knockback)
        else:
            target.receive_damage(dmg)

    def _update_boss(self, dt: float) -> None:
        if not self.active_boss.alive:
            if self.phase == "god_kay":
                self._spawn_puma(weakened=True)
            else:
                self.status = "victory"
                self.player.victory_pose = True
                for enemy in self.enemies:
                    enemy.hp = 0.0
                self.enemies.clear()
                self.allies.clear()
                self.projectiles.clear()
                self.ground_zones.clear()
                self.status_reason = "¡Purificaste el mito derrotando al Puma Ancestral!"
            return

        boss = self.active_boss
        boss.decay_aggro(dt)
        boss.attack_cooldown = max(0.0, boss.attack_cooldown - dt)
        boss.special_cooldown = max(0.0, boss.special_cooldown - dt)
        boss.leap_cooldown = max(0.0, boss.leap_cooldown - dt)
        boss.recovery_timer = max(0.0, boss.recovery_timer - dt)
        boss.siphon_cooldown = max(0.0, boss.siphon_cooldown - dt)
        boss.exhausted_timer = max(0.0, boss.exhausted_timer - dt)
        boss.ranged_fallback_cooldown = max(0.0, boss.ranged_fallback_cooldown - dt)
        boss.jump_cooldown = max(0.0, boss.jump_cooldown - dt)
        boss.hit_flash_timer = max(0.0, boss.hit_flash_timer - dt)

        if boss.pending_lightning_times:
            boss.pending_lightning_times = [t - dt for t in boss.pending_lightning_times]
            while boss.pending_lightning_times and boss.pending_lightning_times[0] <= 0.0:
                boss.pending_lightning_times.pop(0)
                lpos = boss.pending_lightning_positions.pop(0)
                self.shockwaves.append(Shockwave(center=lpos, max_radius=5.6, speed=8.0, damage=24.0, color=boss.color))

        if boss.kind == "puma":
            hp_r = boss.hp / max(1.0, boss.max_hp)
            boss.voice_phase = "kay" if hp_r > 0.65 else ("uku" if hp_r > 0.30 else "hanan")

        target = self._select_boss_target(boss)
        if boss.siphon_timer > 0.0:
            boss.siphon_timer = max(0.0, boss.siphon_timer - dt)
            if boss.siphon_timer <= 0.0:
                boss.hp = min(boss.max_hp, boss.hp + 45.0)
                self.shockwaves.append(Shockwave(center=boss.position.copy(), max_radius=11.0, speed=11.5, damage=22.0, color=boss.color))
                self.last_event_banner = "¡El Puma completó el Sifón del Lanzón (+45 HP)!"
            return
        if boss.recovery_timer > 0.0 or boss.exhausted_timer > 0.0:
            boss.move_towards(target.position, dt, self.arena, stop_dist=99.0)
            return

        # Salto aplastante / depredador hacia objetivo lejano (> 10 u)
        if boss.leap_windup_timer > 0.0:
            boss.leap_windup_timer = max(0.0, boss.leap_windup_timer - dt)
            if boss.leap_windup_timer <= 0.0:
                boss.leap_cooldown = 9.5
                dest = boss.pending_special_pos if boss.pending_special_pos is not None else target.position.copy()
                boss.pending_special_pos = None
                rx, rz = self.arena.resolve_movement(float(dest[0]), 0.0, float(dest[2]), boss.radius, 2.2)
                boss.position[0] = rx
                boss.position[2] = rz
                boss.position[1] = self.arena.floor_height_at(rx, 0.5, rz, boss.radius)
                boss.trigger_attack_visual("leap_slam", 0.50)
                self.shockwaves.append(Shockwave(center=boss.position.copy(), max_radius=5.5 if boss.kind == "puma" else 4.0, speed=11.0, damage=20.0, color=boss.color))
                if boss.kind == "puma" and boss.voice_phase == "uku":
                    self.ground_zones.append(GroundZone(center=boss.position.copy(), radius=4.8, kind="poison", ttl=4.0, damage_per_sec=7.0, color=(0.50, 0.16, 0.62), tick_interval=0.75))
                self.last_event_banner = f"¡{boss.name} impactó con salto aplastante!"
            return

        dist = boss.move_towards(target.position, dt, self.arena, stop_dist=2.2)
        dy = float(target.position[1] - boss.position[1])

        if dist > 10.0 and boss.leap_cooldown <= 0.0 and boss.attack_windup_timer <= 0.0 and boss.special_windup_timer <= 0.0:
            boss.leap_windup_timer = 0.85
            boss.pending_special_pos = target.position.copy()
            self.last_event_banner = f"¡CUIDADO! {boss.name} prepara salto hacia tu posición..."
            return

        if boss.elevated_target_timer >= 1.4 and dist > 2.8 and boss.ranged_fallback_cooldown <= 0.0:
            boss.ranged_fallback_cooldown = 3.8
            self._spawn_enemy_rock(boss.position, target.position, damage=12.0, color=boss.color)
            self.last_event_banner = f"{boss.name} lanza roca hacia la plataforma!"

        if boss.attack_windup_timer > 0.0:
            boss.attack_windup_timer = max(0.0, boss.attack_windup_timer - dt)
            if boss.attack_windup_timer <= 0.0:
                cur_dist = float(math.hypot(float(target.position[0] - boss.position[0]), float(target.position[2] - boss.position[2])))
                if boss.kind == "puma" and getattr(boss, "combo_swipes_left", 0) > 1:
                    boss.combo_swipes_left -= 1
                    boss.trigger_attack_visual("swipe_r", 0.34)
                    if self._boss_frontal_hit(boss, target, 3.3, min_dot=0.35):
                        self._apply_boss_damage(boss, target, 14.0, is_basic=True, knockback=0.8)
                    boss.attack_windup_duration = 0.45
                    boss.attack_windup_timer = 0.45  # Segundo zarpazo rápido
                else:
                    if boss.kind == "puma" and getattr(boss, "combo_swipes_left", 0) == 1:
                        boss.combo_swipes_left = 0
                        boss.recovery_timer = 0.90  # Pausa de castigo tras zarpazo doble
                        boss.attack_cooldown = 3.1
                        boss.trigger_attack_visual("swipe_l", 0.44)
                        if self._boss_frontal_hit(boss, target, 3.3, min_dot=0.35):
                            self._apply_boss_damage(boss, target, 16.0, is_basic=True, knockback=1.4)
                    else:
                        breaks_guard = boss.next_attack_breaks_guard
                        boss.next_attack_breaks_guard = False
                        boss.attack_cooldown = 3.3 if self.phase == "god_kay" else 2.8
                        boss.trigger_attack_visual("heavy_slam" if breaks_guard else "melee", 0.48)
                        if self._boss_frontal_hit(boss, target, 3.0, min_dot=0.40):
                            dmg = 24.0 if breaks_guard else 18.0
                            self._apply_boss_damage(boss, target, dmg, is_basic=(not breaks_guard), knockback=1.6 if breaks_guard else 1.0)
        elif dist <= 3.1 and abs(dy) <= 1.5 and boss.attack_cooldown <= 0.0 and boss.special_windup_timer <= 0.0:
            if boss.kind == "puma":
                boss.combo_swipes_left = 2
                boss.attack_windup_duration = 0.65
                boss.attack_windup_timer = 0.65
            else:
                # Kay Pacha alterna golpe bloqueable y golpe lento rompe-guardia
                boss.next_attack_breaks_guard = not boss.next_attack_breaks_guard
                boss.attack_windup_duration = 1.00 if boss.next_attack_breaks_guard else 0.75
                boss.attack_windup_timer = boss.attack_windup_duration

        if boss.kind == "puma" and boss.siphon_cooldown <= 0.0 and boss.attack_windup_timer <= 0.0 and boss.special_windup_timer <= 0.0:
            boss.siphon_timer = 2.6
            boss.siphon_cooldown = 16.0
            self.last_event_banner = "¡El Puma canaliza el Lanzón! Interrúmpelo con golpe pesado"
            return

        if boss.special_windup_timer > 0.0:
            boss.special_windup_timer = max(0.0, boss.special_windup_timer - dt)
            if boss.special_windup_timer <= 0.0:
                boss.special_cooldown = 8.0 if self.phase == "god_kay" else 7.0
                boss.trigger_attack_visual("seismic", 0.55)
                self.shockwaves.append(Shockwave(center=boss.position.copy(), max_radius=12.5, speed=11.5, damage=22.0))
                if boss.kind == "puma" and boss.voice_phase == "uku":
                    diff = target.position + np.array([0.0, 0.9, 0.0], dtype=np.float32) - boss.position
                    n = max(1e-4, float(np.linalg.norm(diff)))
                    base_dir = diff / n
                    for ang in (-0.30, 0.0, 0.30):
                        ca, sa = math.cos(ang), math.sin(ang)
                        vx = float(base_dir[0]) * ca - float(base_dir[2]) * sa
                        vz = float(base_dir[0]) * sa + float(base_dir[2]) * ca
                        vel = np.array([vx * 18.0, float(base_dir[1]) * 18.0, vz * 18.0], dtype=np.float32)
                        self.projectiles.append(Projectile(boss.position + np.array([0.0, 1.1, 0.0], dtype=np.float32), vel, 13.0, False, (0.68, 0.22, 0.86), ttl=1.8, proj_kind="normal"))
                elif boss.kind == "puma" and boss.voice_phase == "hanan":
                    for idx_l, off in enumerate((np.array([3.5, 0.0, 0.0], dtype=np.float32), np.array([-3.5, 0.0, 2.5], dtype=np.float32))):
                        boss.pending_lightning_times.append(0.35 * (idx_l + 1))
                        boss.pending_lightning_positions.append(target.position.copy() + off)
                    boss.exhausted_timer = 1.6
                    boss.recovery_timer = 1.6
                self.last_event_banner = f"{boss.name} lanzó onda sísmica amplia (¡salta con Espacio!)"
        elif boss.special_cooldown <= 0.0 and boss.attack_windup_timer <= 0.0:
            boss.special_windup_timer = 1.05
            self.last_event_banner = f"¡CUIDADO! {boss.name} prepara onda sísmica..."

    def _spawn_puma(self, weakened: bool) -> None:
        self.phase = "puma"
        self.active_boss = PumaAncestral(weakened=weakened)
        self.active_boss.start_spawn_animation(1.25)
        self.lanzon.triggered_puma = True
        self.lanzon.charge = self.lanzon.max_charge
        estado = "debilitado" if weakened else "al 100 %"
        self.last_event_banner = f"¡Despertó el Puma Ancestral ({estado})!"

    def _update_projectiles(self, dt: float) -> None:
        mark = self.player.profile.element_mark
        for proj in self.projectiles:
            proj.update(dt, self.arena)
            if not proj.alive:
                if proj.is_roots_seed:
                    self._bloom_roots_zone(proj.position)
                elif proj.explode_pending:
                    self._explode_bomb(proj.position, proj.explosion_radius, proj.damage)
                continue
            if not proj.from_player:
                p_center = self.player.position + np.array([0.0, 0.9, 0.0], dtype=np.float32)
                if float(np.linalg.norm(p_center - proj.position)) <= self.player.radius + proj.radius + 0.35:
                    kind = getattr(proj, "proj_kind", "normal")
                    is_basic = kind not in ("heavy_curse", "wind")
                    kb = 2.4 if kind == "wind" else (1.5 if kind == "heavy_curse" else 0.0)
                    self.player.receive_damage(proj.damage, attack_origin=proj.position, is_basic=is_basic, knockback=kb)
                    if kind == "heavy_curse" and float(np.linalg.norm(self.player.position - self.active_boss.position)) <= 6.0:
                        self.player.apply_knockdown(1.2)
                    elif kind == "ice":
                        self.player.slow_timer = max(self.player.slow_timer, 2.5)
                    elif kind == "fire":
                        self.ground_zones.append(GroundZone(center=self.player.position.copy(), radius=2.6, kind="fire", ttl=2.5, damage_per_sec=10.0, color=(1.0, 0.42, 0.12), tick_interval=0.35))
                    proj.alive = False
                    continue
                for ally in self.allies:
                    if ally.alive and float(np.linalg.norm(ally.position + np.array([0.0, 0.7, 0.0], dtype=np.float32) - proj.position)) <= ally.radius + proj.radius + 0.25:
                        ally.receive_damage(proj.damage)
                        if getattr(proj, "proj_kind", "normal") == "ice":
                            ally.slow_timer = max(ally.slow_timer, 2.5)
                        proj.alive = False
                        break
                continue
            for enemy in self.enemies:
                if enemy.alive and np.linalg.norm(enemy.position[:3:2] - proj.position[:3:2]) <= enemy.radius + proj.radius:
                    if proj.explodes_on_ttl:
                        self._explode_bomb(proj.position, proj.explosion_radius, proj.damage)
                    else:
                        enemy.receive_damage(proj.damage)
                        self._apply_mark_and_synergy(enemy, mark)
                        if not enemy.alive:
                            self.player.gain_spiritual_energy(15.0)
                        else:
                            self.player.gain_spiritual_energy(4.0)
                    proj.alive = False
                    if proj.is_roots_seed:
                        self._bloom_roots_zone(proj.position)
                    break
            if proj.alive and self.active_boss.alive:
                if np.linalg.norm(self.active_boss.position[:3:2] - proj.position[:3:2]) <= self.active_boss.radius + proj.radius:
                    if proj.explodes_on_ttl:
                        self._explode_bomb(proj.position, proj.explosion_radius, proj.damage)
                    else:
                        self.active_boss.receive_damage(proj.damage, attacker=self.player)
                        self.player.gain_spiritual_energy(4.0)
                    proj.alive = False
                    if proj.is_roots_seed:
                        self._bloom_roots_zone(proj.position)

        self.projectiles = [p for p in self.projectiles if p.alive]

    def _update_shockwaves(self, dt: float) -> None:
        for sw in self.shockwaves:
            sw.update(dt)
            if not sw.alive or sw.hit_player or sw.damage <= 0.0:
                continue
            dist = float(math.hypot(float(self.player.position[0] - sw.center[0]), float(self.player.position[2] - sw.center[2])))
            if abs(dist - sw.radius) <= 0.7 and self.player.position[1] < 0.65:
                sw.hit_player = True
                self.player.receive_damage(sw.damage, unblockable=True, attack_origin=sw.center, is_basic=False, knockback=1.8)
        self.shockwaves = [s for s in self.shockwaves if s.alive]
