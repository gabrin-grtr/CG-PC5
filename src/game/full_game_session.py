"""Sesión de partida completa: rotación de 3 dioses (Kay -> Uku -> Hanan), oleadas y Puma Ancestral."""

from __future__ import annotations
import math
import numpy as np
from .arena_spawner_session import ArenaSpawnerSession
from .bosses import create_boss
from .constants import DEFAULT_ALLY_TRIO, DIFFICULTY_PRESETS, MAX_MATCH_SECONDS
from .creatures import ENEMY_CATALOG, create_enemy


class FullGameSession(ArenaSpawnerSession):
    """Orquesta una partida completa en el Coliseo con rotación de los 3 dioses y jefe final."""

    GOD_ORDER: tuple[str, ...] = ("kay", "uku", "hanan")

    def __init__(
        self,
        region_name: str = "Wayna",
        ally_trio: tuple[str, str, str] = DEFAULT_ALLY_TRIO,
        difficulty: str = "Normal",
    ) -> None:
        super().__init__(region_name=region_name, ally_trio=ally_trio, arena_layout="colosseum")
        self.player.position = np.array([0.0, 0.0, 26.5], dtype=np.float32)
        self.player.yaw_rad = math.pi  # Mirando al Altar Central (0, 0, 0)

        self.difficulty = difficulty if difficulty in DIFFICULTY_PRESETS else "Normal"
        self.diff_spec = DIFFICULTY_PRESETS[self.difficulty]
        self.god_idx = 0
        self.defeated_gods: set[str] = set()
        self.god_reactivate_timer = 0.0
        self.wave_timer = 1.5
        self.wave_index = 0
        self.remaining_seconds = self.diff_spec.match_seconds

        # Invocar al primer dios (Kay Pacha) y guardia inicial para la cinemática de apertura
        self.active_boss = create_boss("kay", position=(0.0, 1.6, -6.5))
        self.active_boss.max_hp *= self.diff_spec.boss_hp_mult
        self.active_boss.hp = self.active_boss.max_hp
        self.active_boss.spawn_timer = 1.6
        self.active_boss.spawn_duration = 1.6
        self.phase = "god_kay"
        self.status = "playing"
        self.status_reason = ""
        self.victory = False
        self.enemies = [
            create_enemy("warrior", (-4.5, 0.0, 14.5)),
            create_enemy("murmullo", (4.5, 0.0, 14.5)),
        ]
        for e in self.enemies:
            e.max_hp *= self.diff_spec.enemy_hp_mult
            e.hp = e.max_hp
            e.damage *= self.diff_spec.enemy_dmg_mult
            e.spawn_timer = 1.1
            e.spawn_duration = 1.1
        self.last_event_banner = "Derrota a Kay Pacha, Uku Pacha y Hanan Pacha antes de que despierte el Puma"

    def restart(
        self,
        region_name: str | None = None,
        ally_trio: tuple[str, str, str] | None = None,
        difficulty: str | None = None,
    ) -> None:
        self.__init__(
            region_name=region_name or self.player.profile.name,
            ally_trio=ally_trio or self.ally_trio,
            difficulty=difficulty or self.difficulty,
        )

    def _spawn_arena_wave(self) -> None:
        alive_cnt = sum(1 for e in self.enemies if e.alive)
        if alive_cnt >= self.diff_spec.max_enemies:
            return
        self.wave_index += 1
        ang_base = (self.wave_index * 1.15) % (2.0 * math.pi)
        pool = ("murmullo", "warrior", "priest", "chini", "hawk", "beetle", "fardo")
        for off in range(2):
            if alive_cnt + off >= self.diff_spec.max_enemies:
                break
            kind = pool[(self.wave_index + off) % len(pool)]
            ang = ang_base + off * 2.1
            rad = 24.5 if kind == "fardo" else 16.5
            raw_x, raw_z = math.cos(ang) * rad, math.sin(ang) * rad
            pos = self.arena.resolve_safe_spawn(raw_x, raw_z, radius=1.15 if kind in ("beetle", "fardo") else 0.75)
            enemy = create_enemy(kind, pos)
            enemy.max_hp *= self.diff_spec.enemy_hp_mult
            enemy.hp = enemy.max_hp
            enemy.damage *= self.diff_spec.enemy_dmg_mult
            self.enemies.append(enemy)

    def _advance_boss_rotation(self) -> None:
        if self.phase == "puma":
            self.status = "victory"
            self.victory = True
            self.player.victory_pose = True
            for enemy in self.enemies:
                enemy.hp = 0.0
            self.enemies.clear()
            self.allies.clear()
            self.projectiles.clear()
            self.ground_zones.clear()
            self.status_reason = "Puma Ancestral purificado — ¡Paz restaurada!"
            self.last_event_banner = self.status_reason
            return

        current_god = self.active_boss.kind
        self.defeated_gods.add(current_god)
        if len(self.defeated_gods) >= len(self.GOD_ORDER):
            # Todos los dioses purificados -> Puma Ancestral debilitado
            self.phase = "puma"
            self.god_reactivate_timer = 0.0
            self.active_boss = create_boss("puma", position=(0.0, 1.6, 0.0))
            self.active_boss.max_hp *= 0.65 * self.diff_spec.boss_hp_mult
            self.active_boss.hp = self.active_boss.max_hp
            self.last_event_banner = "¡Los 3 dioses cayeron! El Puma Ancestral despierta debilitado"
            return

        self.god_idx = (self.god_idx + 1) % len(self.GOD_ORDER)
        next_god = self.GOD_ORDER[self.god_idx]
        self.phase = f"god_{next_god}"
        self.god_reactivate_timer = 45.0
        self.active_boss = create_boss(next_god, position=(0.0, 0.0, -14.0))
        self.active_boss.max_hp *= self.diff_spec.boss_hp_mult
        self.active_boss.hp = self.active_boss.max_hp
        self.last_event_banner = f"¡{self.active_boss.name} entra en combate! (45 s para sellar al anterior)"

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

        self.remaining_seconds = max(0.0, self.remaining_seconds - dt)
        if self.remaining_seconds <= 0.0:
            self.status = "defeat"
            self.status_reason = "Tiempo agotado en el santuario"
            self.last_event_banner = self.status_reason
            return

        # Oleadas automáticas y despertar del Puma si el Lanzón llega al 100%
        self.wave_timer -= dt
        if self.wave_timer <= 0.0:
            self.wave_timer = self.diff_spec.wave_interval
            self._spawn_arena_wave()

        if self.lanzon.charge >= self.lanzon.max_charge and self.phase != "puma":
            self.phase = "puma"
            self.god_reactivate_timer = 0.0
            inherited = tuple(g for g in self.GOD_ORDER if g not in self.defeated_gods)
            self.active_boss = create_boss("puma", position=(0.0, 1.6, 0.0), inherited_powers=inherited)
            self.active_boss.max_hp *= self.diff_spec.boss_hp_mult
            self.active_boss.hp = self.active_boss.max_hp
            self.last_event_banner = "¡El Lanzón alcanzó 100 %! El Puma Ancestral despierta con poder heredado"

        if self.god_reactivate_timer > 0.0 and self.phase != "puma":
            self.god_reactivate_timer = max(0.0, self.god_reactivate_timer - dt)

        saved_rem = self.remaining_seconds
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
        self.remaining_seconds = saved_rem

        if not self.player.alive:
            self.status = "defeat"
            self.status_reason = "El Chaski ha caído en combate"
            self.last_event_banner = self.status_reason
            return

        if not self.active_boss.alive:
            self._advance_boss_rotation()
