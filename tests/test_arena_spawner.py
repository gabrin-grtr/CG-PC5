"""Pruebas unitarias de Prueba 04: spawner de enemigos/jefes, trío de aliados y Qallpa."""

import unittest
import numpy as np
from src.game.arena_spawner_session import ArenaSpawnerSession
from src.game.bosses import BOSS_CATALOG
from src.game.constants import ALLY_CATALOG
from src.game.creatures import ENEMY_CATALOG


class TestArenaSpawner(unittest.TestCase):
    """Valida invocación selectiva, slots 1-3 de aliados, Qallpa y todos los arquetipos."""

    def test_ally_trio_slots_and_qallpa_limits(self) -> None:
        # Trío con repetición permitida: dos Cóndores y un Guardián
        session = ArenaSpawnerSession("Wayna", ally_trio=("condor", "condor", "guardian"))
        session.player.spiritual_energy = 100.0

        # Slot 1 invoca Cóndor (-30 Qallpa) y no permite duplicar mientras siga vivo
        self.assertTrue(session.summon_ally_slot(0))
        self.assertAlmostEqual(session.player.spiritual_energy, 70.0)
        self.assertFalse(session.summon_ally_slot(0))

        # Slot 2 invoca segundo Cóndor (-30 Qallpa)
        self.assertTrue(session.summon_ally_slot(1))
        self.assertAlmostEqual(session.player.spiritual_energy, 40.0)

        # Slot 3 invoca Guardián (-35 Qallpa) -> máximo 3 activos en campo
        self.assertTrue(session.summon_ally_slot(2))
        self.assertAlmostEqual(session.player.spiritual_energy, 5.0)
        self.assertEqual(len(session.allies), 3)

        # Si muere el aliado del slot 1, sin Qallpa suficiente no invoca; al recargar sí
        session.allies[0].hp = 0.0
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(len(session.allies), 2)
        self.assertFalse(session.summon_ally_slot(0))
        session.refill_qallpa()
        self.assertTrue(session.summon_ally_slot(0))
        self.assertEqual(len(session.allies), 3)

    def test_all_five_allies_and_seven_enemies_and_four_bosses(self) -> None:
        self.assertEqual(len(ALLY_CATALOG), 5)
        self.assertEqual(len(ENEMY_CATALOG), 7)
        self.assertEqual(len(BOSS_CATALOG), 4)

        session = ArenaSpawnerSession("Selva", ally_trio=("colibri", "zorro", "llama"))
        session.refill_qallpa()
        self.assertTrue(session.summon_ally_slot(0))
        self.assertTrue(session.summon_ally_slot(1))
        self.assertTrue(session.summon_ally_slot(2))
        self.assertGreater(session.allies[0].fly_height, 0.0)  # Colibrí volador

        # Invocar los 7 tipos de enemigos normales
        for _ in ENEMY_CATALOG:
            enemy = session.spawn_selected_enemy()
            self.assertTrue(enemy.alive)
            session.cycle_enemy(1)
        self.assertEqual(len(session.enemies), 7)

        # Invocar los 4 jefes (incluido Hanan Pacha volador)
        for _ in BOSS_CATALOG:
            boss = session.spawn_selected_boss()
            self.assertTrue(boss.alive)
            session.cycle_boss(1)
        session.update(0.1, np.zeros(3, dtype=np.float32), False, False)

    def test_metrics_track_damage_and_kills(self) -> None:
        session = ArenaSpawnerSession("Sierra")
        enemy = session.spawn_selected_enemy()  # Murmullo (28 HP)
        enemy.position = session.player.position + np.array([0.0, 0.0, -1.8], dtype=np.float32)
        session.player.yaw_rad = 3.1415926
        session.handle_right_down()
        for _ in range(12):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        session.handle_right_up()
        self.assertGreater(session.total_damage_dealt, 0.0)
        self.assertGreaterEqual(session.kills_count, 0)

    def test_enemy_dispersion_and_ally_follow_deadzone(self) -> None:
        session = ArenaSpawnerSession("Wayna", ally_trio=("guardian", "condor", "colibri"))
        session.refill_qallpa()
        session.summon_ally_slot(0)
        ally = session.allies[0]
        ally.spawn_timer = 0.0  # Ya terminó su animación de aparición
        # A distancia media (3.5 u <= 5.0 u), el aliado espera sin seguir instantáneamente
        ally.position = session.player.position + np.array([3.5, 0.0, 0.0], dtype=np.float32)
        x_wait = float(ally.position[0])
        session.update(0.1, np.zeros(3, dtype=np.float32), False, False)
        self.assertAlmostEqual(float(ally.position[0]), x_wait, places=3)

        # Si el jugador se aleja > 5.0 u, el aliado comienza a seguirlo
        session.player.position = np.array([0.0, 0.0, 20.0], dtype=np.float32)
        session.update(0.1, np.zeros(3, dtype=np.float32), False, False)
        self.assertTrue(ally.follow_active)

        # Dos enemigos juntos calculan metas dispersas distintas
        e1 = session.spawn_selected_enemy()
        e2 = session.spawn_selected_enemy()
        e1.position = np.array([0.0, 0.0, 12.0], dtype=np.float32)
        e2.position = np.array([0.2, 0.0, 12.0], dtype=np.float32)
        g1 = e1.compute_dispersed_target(session.player.position, session.enemies)
        g2 = e2.compute_dispersed_target(session.player.position, session.enemies)
        self.assertGreater(float(np.linalg.norm(g1 - g2)), 0.1)

    def test_boss_target_selection_and_lab_restart_after_defeat(self) -> None:
        session = ArenaSpawnerSession("Sierra", ally_trio=("guardian", "zorro", "llama"))
        session.refill_qallpa()
        session.summon_ally_slot(0)  # Guardián de Piedra
        guardian = session.allies[0]
        boss = session.spawn_selected_boss()  # Kay Pacha

        # Colocar al Guardián cerca y visible frente al jefe, y al jugador lejos
        boss.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        guardian.position = np.array([0.0, 0.0, 3.0], dtype=np.float32)
        session.player.position = np.array([0.0, 0.0, 14.0], dtype=np.float32)
        self.assertIs(session._select_boss_target(boss), guardian)

        # Al morir el jugador, el estado pasa a derrota y restart() reinicia conservando el trío
        session.player.hp = 0.0
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(session.status, "defeat")
        session.restart()
        self.assertEqual(session.status, "playing")
        self.assertEqual(session.player.hp, session.player.max_hp)
        self.assertEqual(session.ally_trio, ("guardian", "zorro", "llama"))

    def test_uku_pacha_volumetric_poison_persists_outside_area(self) -> None:
        session = ArenaSpawnerSession("Mar")
        from src.game.creatures import GroundZone
        # Nube de veneno en (0, 0, 0) con radio 6.8; jugador flotando/saltando en y=2.0 dentro del radio
        session.ground_zones.append(GroundZone(center=np.array([0.0, 0.0, 0.0], dtype=np.float32), radius=6.8, ttl=2.0, damage_per_sec=8.0, color=(0.55, 0.15, 0.65), kind="poison", tick_interval=0.75))
        session.player.position = np.array([2.0, 2.0, 0.0], dtype=np.float32)
        hp_start = session.player.hp
        for _ in range(16):  # 0.80 s -> dispara tick discreto de 0.75 s dentro de la nube
            session.player.position = np.array([2.0, 2.0, 0.0], dtype=np.float32)
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertLess(session.player.hp, hp_start)
        self.assertGreater(session.player.poison_timer, 1.5)
        self.assertGreater(session.player.hit_flash_timer, 0.0)

        # Al salir fuera del área (z=15.0), aplica ticks discretos de veneno (0.85 s) con menor daño y la nube expira
        session.player.position = np.array([0.0, 0.0, 15.0], dtype=np.float32)
        session.player.hit_flash_timer = 0.0
        hp_outside = session.player.hp
        flashed_outside = False
        for _ in range(26):  # 1.30 s -> la nube (ttl=2.0s) desaparece y dispara ticks discretos
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
            if session.player.hit_flash_timer > 0.0:
                flashed_outside = True
        dmg_outside = hp_outside - session.player.hp
        self.assertGreater(dmg_outside, 1.0)
        self.assertLess(dmg_outside, 5.0)  # Menor que el daño dentro de la nube (6.0 por tick)
        self.assertTrue(flashed_outside)
        self.assertEqual(len(session.ground_zones), 0)  # La nube desaparece al expirar su ttl

    def test_hanan_pacha_dynamic_three_altitude_cycle(self) -> None:
        session = ArenaSpawnerSession("Selva")
        session.selected_boss_idx = 2  # Hanan Pacha
        boss = session.spawn_selected_boss()
        self.assertEqual(boss.flight_mode, "mid")
        self.assertAlmostEqual(boss.fly_height, 2.6)

        # Tras agotar timer pasa a flote alto (fuera de salto: 5.6 u)
        boss.flight_mode_timer = 0.01
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(boss.flight_mode, "high")
        self.assertGreater(boss.fly_height, 5.0)

        # Luego desciende a bajada rasante ("low": 0.25 u)
        boss.flight_mode_timer = 0.01
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(boss.flight_mode, "low")
        self.assertLess(boss.fly_height, 0.5)

    def test_boss_attacks_have_visible_slow_windup(self) -> None:
        session = ArenaSpawnerSession("Wayna")
        boss = session.spawn_selected_boss()  # Kay Pacha
        boss.special_cooldown = 0.0
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        # Debe entrar en recarga/aviso (1.05 s) sin lanzar la onda inmediatamente
        self.assertGreater(boss.special_windup_timer, 0.9)
        self.assertEqual(len(session.shockwaves), 0)
        for _ in range(22):  # 1.10 s
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertGreaterEqual(len(session.shockwaves), 1)

    def test_uku_pacha_poison_ulti_only_when_cornered_around_self(self) -> None:
        session = ArenaSpawnerSession("Wayna")
        session.selected_boss_idx = 1  # Uku Pacha
        boss = session.spawn_selected_boss()
        boss.special_cooldown = 0.0
        boss.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        session.player.position = np.array([0.0, 0.0, 12.0], dtype=np.float32)

        # A distancia (12 u > 4.5 u), no activa la ulti de veneno
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(boss.special_windup_timer, 0.0)
        self.assertEqual(len(session.ground_zones), 0)

        # Al acorralarlo de cerca (<= 4.5 u), prepara y libera la nube centrada en el dios con cooldown largo
        session.player.position = np.array([0.0, 0.0, 3.0], dtype=np.float32)
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertGreater(boss.special_windup_timer, 0.9)
        for _ in range(22):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(len(session.ground_zones), 1)
        # Nube centrada en Uku Pacha (no en el jugador), y el dios retrocede ~7 u con paso sombrío
        self.assertGreater(float(np.linalg.norm(session.ground_zones[0].center - session.player.position)), 0.5)
        self.assertGreater(float(np.linalg.norm(boss.position - session.ground_zones[0].center)), 6.0)
        self.assertGreaterEqual(boss.special_cooldown, 14.0)

        # Un aliado en el segundo radio instantáneo (9.0 u > 6.8 u, <= 12.5 u) recibe efecto temporal de veneno
        session.refill_qallpa()
        session.ally_trio = ("guardian", "condor", "colibri")
        session.summon_ally_slot(0)
        ally = session.allies[0]
        ally.spawn_timer = 0.0
        ally.position = np.array([0.0, 0.0, 9.0], dtype=np.float32)
        boss.special_cooldown = 0.0
        boss.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        session.player.position = np.array([0.0, 0.0, 3.0], dtype=np.float32)
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        for _ in range(22):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertGreater(ally.poison_timer, 1.0)

    def test_uku_shadow_step_and_hanan_elements(self) -> None:
        session = ArenaSpawnerSession("Wayna")
        session.selected_boss_idx = 1  # Uku Pacha
        uku = session.spawn_selected_boss()
        uku.special_cooldown = 0.0
        uku.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        session.player.position = np.array([0.0, 0.0, 3.0], dtype=np.float32)
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        for _ in range(22):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        # Tras soltar la ulti en (0,0,0), Uku Pacha retrocede con paso sombrío hacia -Z
        self.assertLess(float(uku.position[2]), -3.0)

        # Hanan Pacha rota proyectiles elementales (fire -> ice -> wind)
        session.clear_arena()
        session.selected_boss_idx = 2
        hanan = session.spawn_selected_boss()
        hanan.flight_mode = "mid"
        hanan.attack_cooldown = 0.0
        kinds_seen = []
        for _ in range(3):
            hanan.attack_cooldown = 0.0
            hanan.special_cooldown = 10.0
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
            for _ in range(16):
                session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
            if session.projectiles:
                kinds_seen.append(session.projectiles[-1].proj_kind)
                session.projectiles.clear()
        self.assertEqual(kinds_seen, ["fire", "ice", "wind"])

    def test_spawn_animations_by_nature_tick_down(self) -> None:
        session = ArenaSpawnerSession("Wayna", ally_trio=("guardian", "condor", "llama"))
        session.refill_qallpa()
        session.summon_ally_slot(0)
        ally = session.allies[0]
        enemy = session.spawn_selected_enemy()
        boss = session.spawn_selected_boss()

        self.assertTrue(ally.is_spawning)
        self.assertFalse(ally.can_act)
        self.assertTrue(enemy.is_spawning)
        self.assertGreater(boss.spawn_timer, 0.5)

        for _ in range(25):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertFalse(ally.is_spawning)
        self.assertTrue(ally.can_act)
        self.assertFalse(enemy.is_spawning)
        self.assertEqual(boss.spawn_timer, 0.0)

    def test_colosseum_ramps_tunnels_and_q_animation_reset(self) -> None:
        session = ArenaSpawnerSession("Sierra", arena_layout="colosseum")
        arena = session.arena
        self.assertEqual(arena.layout, "colosseum")
        self.assertEqual(arena.arena_radius, 52.0)
        self.assertIsNotNone(arena.collision_grid)
        self.assertIsNotNone(arena.nav_graph)
        self.assertTrue(arena.nav_graph.is_fully_connected())

        # Rampa-puente este hacia el Gran Altar (r=12.0 -> 8.7, y=0.0 -> 1.6)
        self.assertAlmostEqual(arena.floor_height_at(10.35, 0.8, 0.0), 0.8, places=1)
        self.assertAlmostEqual(arena.floor_height_at(4.0, 1.8, 0.0), 1.6, places=2)
        # Corona del Coliseo supera el Altar (4.8 > 1.6)
        self.assertAlmostEqual(arena.floor_height_at(0.0, 5.0, -47.0), 4.8, places=2)
        # Debajo de la galería Sur es cuarto transitable a y=0.0, y encima a y=4.0
        self.assertAlmostEqual(arena.floor_height_at(0.0, 0.0, 36.5), 0.0, places=2)
        self.assertAlmostEqual(arena.floor_height_at(0.0, 4.1, 36.5), 4.0, places=2)
        # Canal purificador (12.2..14.4 en 45°) y contaminado (21.5..26.0 desfasado a 90°) separados por tierra firme
        self.assertLess(arena.floor_height_at(9.4, -0.3, 9.4), -0.35)
        self.assertEqual(arena.channel_effect_at(9.4, -0.3, 9.4)[0], "healing")
        self.assertIsNone(arena.channel_effect_at(12.7, 0.0, 12.7)[0])
        self.assertLess(arena.floor_height_at(0.0, -0.3, 23.8), -0.35)
        self.assertEqual(arena.channel_effect_at(0.0, -0.3, 23.8)[0], "contaminated")
        self.assertIsNone(arena.channel_effect_at(16.8, 0.0, 16.8)[0])  # Rampa diagonal 45° despejada
        # Rampa invertida en el tercio medio lateral (r=37.0, ang=22.5°): baja de 2.0 (27°) a 0.0 (18°) hacia el cuarto
        r_inv = 0.39269908  # 22.5 deg
        self.assertAlmostEqual(arena.floor_height_at(37.0 * 0.92388, 1.1, 37.0 * 0.38268), 1.0, places=1)
        # Parkour ligero en espacio vacío (22.5°): estela (r=18.2, y=2.7) -> plataforma colgada (r=25.0, y=3.35)
        self.assertAlmostEqual(arena.floor_height_at(18.2 * 0.92388, 2.8, 18.2 * 0.38268), 2.7, places=1)
        self.assertAlmostEqual(arena.floor_height_at(25.0 * 0.92388, 3.4, 25.0 * 0.38268), 3.35, places=1)

        # Cambio a Q o clic der. en Q no deja animación residual de especial primario
        session.player.set_attack_animation("granite_slam", 0.70)
        session.player.toggle_secondary_weapon()
        self.assertEqual(session.player.attack_flash_timer, 0.0)
        self.assertEqual(session.player.attack_anim_kind, "idle")
        session.player.attack_anim_kind = "granite_slam"
        session.handle_right_down()
        self.assertEqual(session.player.attack_flash_timer, 0.0)


if __name__ == "__main__":
    unittest.main()
