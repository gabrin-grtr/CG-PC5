"""Pruebas unitarias de mecánicas núcleo (sin ventana OpenGL)."""

import unittest
import numpy as np
from src.game.arena import ArenaWorld
from src.game.combat_session import CombatSession
from src.game.constants import GUARDIAN_COST_EE
from src.game.lanzon import LanzonMonolith
from src.game.player import ChaskiPlayer


class TestCoreMechanics(unittest.TestCase):
    """Valida física de plataformas, canales, guardia, Lanzón y flujo de combate."""

    def test_platform_height_and_cover_line_of_sight(self) -> None:
        arena = ArenaWorld()
        # Sobre la terraza elevada izquierda (-13, z=-2) la altura es 2.2
        floor_y = arena.floor_height_at(-13.0, 2.5, -2.0)
        self.assertGreater(floor_y, 1.5)

        # El Lanzón central (0,0) bloquea la línea de visión entre z=-5 y z=+5
        self.assertFalse(arena.has_line_of_sight(0.0, -5.0, 0.0, 5.0, ray_y=1.0))
        self.assertTrue(arena.has_line_of_sight(-12.0, -5.0, -12.0, 5.0, ray_y=1.0))

    def test_guard_reduces_normal_damage_but_not_unblockable(self) -> None:
        player = ChaskiPlayer("Sierra", start_pos=(0.0, 0.0, 0.0))
        player.yaw_rad = 3.1415926  # Mirando hacia -Z
        player.guarding = True

        # Al cubrirse no puede atacar
        self.assertFalse(player.can_basic_attack())
        self.assertIsNone(player.trigger_special_attack())
        self.assertFalse(player.start_special_charge())

        # Al cubrirse sigue la dirección de la cámara de forma lenta/pesada (difícil girar rápido)
        arena = ArenaWorld()
        cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        player.update(0.05, np.zeros(3, dtype=np.float32), False, True, arena, camera_forward_xz=cam_right)
        self.assertLess(abs(player.yaw_rad - 1.5707963), abs(3.1415926 - 1.5707963))
        self.assertGreater(abs(player.yaw_rad - 1.5707963), 0.5)
        for _ in range(11):
            player.update(0.05, np.zeros(3, dtype=np.float32), False, True, arena, camera_forward_xz=cam_right)
        self.assertAlmostEqual(player.yaw_rad, 1.5707963, places=3)
        player.yaw_rad = 3.1415926

        # Ataque básico frontal (incluidos golpes de jefes) se retiene sin daño, empuja y vibra
        z_before = float(player.position[2])
        dealt_front = player.receive_damage(20.0, attack_origin=np.array([0.0, 0.0, -3.0], dtype=np.float32), is_basic=True)
        self.assertAlmostEqual(dealt_front, 0.0)
        self.assertGreater(float(player.knockback_vel_xz[1]), 0.0)
        self.assertGreater(player.guard_block_timer, 0.0)
        player.update(0.15, np.zeros(3, dtype=np.float32), False, True, arena, camera_forward_xz=np.array([0.0, 0.0, -1.0], dtype=np.float32))
        self.assertGreater(float(player.position[2]), z_before)

        # Ataque ligero frontal también se retiene sin daño, con empuje y vibración
        player.knockback_vel_xz[:] = 0.0
        dealt_light_front = player.receive_damage(11.0, attack_origin=np.array([0.0, 0.0, -3.0], dtype=np.float32), is_basic=True)
        self.assertAlmostEqual(dealt_light_front, 0.0)
        self.assertGreater(float(player.knockback_vel_xz[1]), 0.0)
        self.assertGreater(player.guard_block_timer, 0.0)

        # Ataque básico lateral o por la espalda NO se bloquea
        dealt_side = player.receive_damage(20.0, attack_origin=np.array([3.0, 0.0, 0.0], dtype=np.float32), is_basic=True)
        self.assertAlmostEqual(dealt_side, 20.0)
        dealt_back = player.receive_damage(20.0, attack_origin=np.array([0.0, 0.0, 3.0], dtype=np.float32), is_basic=True)
        self.assertAlmostEqual(dealt_back, 20.0)

        # Ataques especiales/indefendibles aplican daño completo y empuje según el ataque
        player.knockback_vel_xz[:] = 0.0
        dealt_special = player.receive_damage(20.0, attack_origin=np.array([0.0, 0.0, -3.0], dtype=np.float32), is_basic=False)
        self.assertAlmostEqual(dealt_special, 20.0)
        self.assertGreater(float(player.knockback_vel_xz[1]), 0.0)
        player.knockback_vel_xz[:] = 0.0
        dealt_unblockable = player.receive_damage(20.0, unblockable=True, attack_origin=np.array([0.0, 0.0, -3.0], dtype=np.float32), knockback=1.8)
        self.assertAlmostEqual(dealt_unblockable, 20.0)
        self.assertGreater(float(player.knockback_vel_xz[1]), 8.0)

    def test_water_channels_heal_and_damage_unless_jumping(self) -> None:
        arena = ArenaWorld()
        player = ChaskiPlayer("Sierra", start_pos=(0.0, 0.0, 8.5))
        hp_before = player.hp
        effect = player.update(0.5, np.zeros(3, dtype=np.float32), False, False, arena)
        self.assertEqual(effect, "contaminated")
        self.assertLess(player.hp, hp_before)

        # Al saltar por encima del canal contaminado no recibe daño de agua
        player.position[1] = 1.0
        hp_air = player.hp
        effect_air = player.update(0.05, np.zeros(3, dtype=np.float32), False, False, arena)
        self.assertIsNone(effect_air)
        self.assertAlmostEqual(player.hp, hp_air)

    def test_lanzon_triggers_puma_at_full_charge(self) -> None:
        lanzon = LanzonMonolith(max_charge=100.0)
        self.assertFalse(lanzon.feed(60.0))
        self.assertTrue(lanzon.feed(40.0))
        self.assertTrue(lanzon.triggered_puma)

    def test_combat_session_summon_and_victory_flow(self) -> None:
        session = CombatSession("Mar")
        self.assertGreaterEqual(session.player.spiritual_energy, GUARDIAN_COST_EE)
        self.assertTrue(session.summon_guardian())
        self.assertEqual(len(session.allies), 1)

        # Derrotar a Kay Pacha debe invocar al Puma debilitado
        session.active_boss.receive_damage(999.0)
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(session.phase, "puma")
        self.assertEqual(session.active_boss.name, "Puma Ancestral")

        # Derrotar al Puma Ancestral otorga la victoria
        session.active_boss.receive_damage(999.0)
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(session.status, "victory")

    def test_combo_chain_and_dash_attack(self) -> None:
        session = CombatSession("Sierra")
        # Colocar al jugador frente al guerrero inicial (3.0, 0.0, 7.5)
        session.player.position = np.array([3.0, 0.0, 9.2], dtype=np.float32)
        session.player.yaw_rad = 3.14159  # Mirando hacia -Z
        enemy_hp_start = session.enemies[0].hp
        session.player_basic_attack()
        self.assertEqual(session.player.combo_step, 1)
        self.assertLess(session.enemies[0].hp, enemy_hp_start)

    def test_backpedal_keeps_forward_facing_and_is_slower(self) -> None:
        arena = ArenaWorld()
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        p_fwd = ChaskiPlayer("Sierra", start_pos=(0.0, 0.0, 12.0))
        p_fwd.update(0.5, cam_fwd, False, False, arena, camera_forward_xz=cam_fwd)
        dist_fwd = abs(float(p_fwd.position[2]) - 12.0)

        p_back = ChaskiPlayer("Sierra", start_pos=(0.0, 0.0, 12.0))
        p_back.update(0.5, -cam_fwd, False, False, arena, camera_forward_xz=cam_fwd)
        dist_back = abs(float(p_back.position[2]) - 12.0)

        # Al retroceder sigue mirando hacia -Z (yaw == pi) y recorre menor distancia
        self.assertAlmostEqual(abs(p_back.yaw_rad), 3.1415926, places=4)
        self.assertLess(dist_back, dist_fwd)

        # Al moverse lateralmente (strafe) también mantiene la vista hacia -Z
        cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        p_strafe = ChaskiPlayer("Sierra", start_pos=(0.0, 0.0, 12.0))
        p_strafe.update(0.5, cam_right, False, False, arena, camera_forward_xz=cam_fwd)
        self.assertAlmostEqual(abs(p_strafe.yaw_rad), 3.1415926, places=4)
        self.assertGreater(float(p_strafe.position[0]), 0.0)

    def test_five_profiles_specials_synergy_and_knockdown_recovery(self) -> None:
        from src.game.combat_session import GroundZone

        # Costa: especial activa área Torbellino de Arena (el impulso es por doble W)
        s_costa = CombatSession("Costa")
        s_costa.player_special_attack()
        self.assertEqual(s_costa.player.dash_timer, 0.0)
        self.assertGreater(s_costa.player.special_cooldown, 0.0)

        # Sierra: especial otorga escudo temporal solo al conectar con enemigos (sin dash)
        s_sierra = CombatSession("Sierra")
        s_sierra.player.position = np.array([3.0, 0.0, 8.2], dtype=np.float32)
        s_sierra.player_special_attack()
        self.assertEqual(s_sierra.player.dash_timer, 0.0)
        self.assertGreater(s_sierra.player.shield_hp, 0.0)

        # Mar: especial limpia veneno en suelo
        s_mar = CombatSession("Mar")
        s_mar.ground_zones.append(
            GroundZone(center=s_mar.player.position.copy(), radius=2.0, kind="poison", ttl=5.0, damage_per_sec=10.0, color=(0.5, 0.1, 0.6))
        )
        s_mar.player_special_attack()
        self.assertEqual(len(s_mar.ground_zones), 0)

        # Selva: especial crea zona persistente y solo cura si atrapa >= 1 enemigo
        s_selva = CombatSession("Selva")
        s_selva.player.hp = 80.0
        s_selva.player_special_attack()  # Al aire (sin enemigos): no cura
        self.assertEqual(len(s_selva.ground_zones), 1)
        self.assertAlmostEqual(s_selva.player.hp, 80.0)
        s_selva.player.exposure_timer = 0.0
        s_selva.player.special_cooldown = 0.0
        s_selva.player.position = np.array([3.0, 0.0, 8.2], dtype=np.float32)  # Cerca del Guerrero en (3, 0, 7.5)
        s_selva.player_special_attack()
        self.assertGreater(s_selva.player.hp, 80.0)

        # Sinergia Sierra + Mar en un mismo enemigo
        target = s_mar.enemies[0]
        hp_before = target.hp
        s_mar._apply_mark_and_synergy(target, "Mar")
        s_mar._apply_mark_and_synergy(target, "Sierra")
        self.assertLess(target.hp, hp_before)
        self.assertGreater(target.slow_timer, 0.0)

        # Recuperación acelerada de derribo con clics
        self.assertTrue(s_mar.player.apply_knockdown(1.2))
        self.assertTrue(s_mar.player.is_knocked_down)
        for _ in range(3):
            s_mar.player_basic_attack()
        self.assertFalse(s_mar.player.is_knocked_down)

    def test_creature_can_act_and_enemy_melee_update(self) -> None:
        session = CombatSession("Wayna")
        warrior = session.enemies[0]
        self.assertTrue(warrior.can_act)
        warrior.position = session.player.position + np.array([0.0, 0.0, -1.2], dtype=np.float32)
        hp_before = session.player.hp
        # Primer frame inicia el aviso (windup) sin golpe instantáneo impredecible
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertGreater(warrior.attack_windup_timer, 0.0)
        self.assertAlmostEqual(session.player.hp, hp_before)
        # Al completar el aviso de 0.42 s, el ataque conecta
        for _ in range(10):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertLess(session.player.hp, hp_before)
        warrior.stun_timer = 1.0
        self.assertFalse(warrior.can_act)

    def test_enemy_anti_camp_platform_jump_and_knockback(self) -> None:
        session = CombatSession("Mar")
        warrior = session.enemies[0]
        # Empuje de Oleaje Purificador debe desplazar físicamente al enemigo en CombatSession
        warrior.position = session.player.position + np.array([0.0, 0.0, -2.0], dtype=np.float32)
        z_before = float(warrior.position[2])
        session.player.yaw_rad = 3.1415926
        session.player_special_attack()
        for _ in range(10):
            session.update(0.04, np.zeros(3, dtype=np.float32), False, False)
        self.assertLess(float(warrior.position[2]), z_before - 0.8)

        # Un salto breve no hace que el enemigo salte contigo; solo tras campear >= 1.4 s en plataforma
        session.player.position = np.array([-13.0, 2.2, -2.0], dtype=np.float32)
        warrior.position = np.array([-10.5, 0.0, -2.0], dtype=np.float32)
        warrior.ranged_fallback_cooldown = 0.0
        warrior.jump_cooldown = 0.0
        warrior.elevated_target_timer = 0.0
        warrior.stun_timer = 0.0
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
        self.assertEqual(warrior.velocity_y, 0.0)
        self.assertFalse(any(not p.from_player for p in session.projectiles))

        jumped = False
        for _ in range(30):  # 30 * 0.05 = 1.50 s adicionales en altura
            session.player.position = np.array([-13.0, 2.2, -2.0], dtype=np.float32)
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False)
            if warrior.velocity_y > 0.0 or float(warrior.position[1]) > 0.5:
                jumped = True
        self.assertTrue(jumped)
        self.assertTrue(any(not p.from_player for p in session.projectiles))


if __name__ == "__main__":
    unittest.main()
