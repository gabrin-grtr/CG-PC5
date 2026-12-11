"""Pruebas unitarias de ataques de los 5 Chaskis, empuje, aturdimiento y derribo en bots inmortales."""

import unittest
import numpy as np
from src.game.attack_sandbox import AttackSandboxSession
from src.game.constants import REGIONS


class TestAttacksAndDummies(unittest.TestCase):
    """Valida reacciones físicas de bots inmortales y ataques diferenciados sin sinergias."""

    def test_all_five_profiles_exist(self) -> None:
        self.assertEqual(set(REGIONS.keys()), {"Wayna", "Sierra", "Costa", "Selva", "Mar"})

    def test_dummy_immortality_knockback_and_auto_stand_up(self) -> None:
        session = AttackSandboxSession("Mar")
        dummy = session.dummies[1]  # Bot normal en (0, 0, 6.0)
        large_dummy = session.dummies[5]  # Bot grande en (0, 0, -5.0)
        z_before = float(dummy.position[2])

        # Colocar a Mar frente al bot normal y ejecutar doble W + Clic izq. (pulso rasante con derribo)
        session.player.position = np.array([0.0, 0.0, 8.2], dtype=np.float32)
        session.player.yaw_rad = np.pi
        session.player.notify_double_w()
        session.handle_left_click()

        self.assertTrue(dummy.is_knocked_down)
        self.assertTrue(dummy.alive)  # Inmortal

        # Avanzar simulación para observar empuje y levantamiento automático tras 1.2 s
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        for _ in range(30):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)

        self.assertLess(float(dummy.position[2]), z_before)  # Empujado hacia -Z
        self.assertFalse(dummy.is_knocked_down)  # Se levantó solo tras 1.5 s

        # El bot grande es inmune al derribo aunque reciba el mismo ataque
        session.player.position = np.array([0.0, 0.0, -2.5], dtype=np.float32)
        session.player.exposure_timer = 0.0
        session.player.basic_cooldown = 0.0
        session.player.notify_double_w()
        session.handle_left_click()
        self.assertFalse(large_dummy.is_knocked_down)

    def test_costa_whirlwind_special_and_fan_secondary(self) -> None:
        session = AttackSandboxSession("Costa")
        session.player.position = np.array([0.0, 0.0, 7.0], dtype=np.float32)
        session.player.yaw_rad = np.pi
        hp_before = session.dummies[1].hp
        session.handle_right_click()
        self.assertEqual(session.player.dash_timer, 0.0)
        self.assertTrue(session.player.is_exposed)
        self.assertLess(session.dummies[1].hp, hp_before)

        # Arma secundaria de Costa dispara ráfaga en abanico de 3 proyectiles cortos
        session.player.exposure_timer = 0.0
        session.player.toggle_secondary_weapon()
        session.handle_left_click()
        self.assertEqual(len(session.projectiles), 3)

        # Doble W + Clic der. en Costa no tiene acción ni debe activar animación residual
        session.player.toggle_secondary_weapon()
        session.player.attack_flash_timer = 0.0
        session.player.notify_double_w()
        session.handle_right_down()
        self.assertEqual(session.player.attack_flash_timer, 0.0)

    def test_mar_homing_orb_requires_target_in_crosshair(self) -> None:
        session = AttackSandboxSession("Mar")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        session.player.toggle_secondary_weapon()

        # Sin entidad apuntada al presionar Clic der.: rechaza de inmediato y no carga
        session.player.position = np.array([0.0, 0.0, 12.0], dtype=np.float32)
        aim_plus_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        cam_eye_back = np.array([0.0, 1.0, 20.0], dtype=np.float32)
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False, aim_plus_z, aim_dir_3d=aim_plus_z, camera_eye=cam_eye_back)
        session.handle_right_down()
        self.assertFalse(session.player.mar_charging)
        self.assertEqual(session.player.mar_reticle_state, "aborted")  # Rojo al rechazar sin objetivo
        session.handle_right_up()
        self.assertEqual(session.player.mar_reticle_state, "idle")

        # Apuntando exactamente al dummy lejano (3.5, 0, 6.5) sin confundir con uno más cercano a un lado
        session.dummies[0].position = np.array([-2.2, 0.0, 8.5], dtype=np.float32)
        aim_dir_target = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        eye_on_target = np.array([3.5, 0.7, 15.0], dtype=np.float32)
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=aim_dir_target, camera_eye=eye_on_target)
        session.handle_right_down()
        self.assertTrue(session.player.mar_charging)
        self.assertEqual(session.player.mar_reticle_state, "charging")  # Azul mientras carga
        locked = session.player.mar_locked_target
        self.assertIs(locked, session.dummies[2])  # El dummy en (3.5, 0, 6.5)

        # Si pierde el contacto en la mira durante la carga, se cancela y pasa a rojo ("aborted")
        session.update(0.05, np.zeros(3, dtype=np.float32), False, False, aim_plus_z, aim_dir_3d=aim_plus_z, camera_eye=cam_eye_back)
        self.assertFalse(session.player.mar_charging)
        self.assertEqual(session.player.mar_reticle_state, "aborted")
        session.handle_right_up()

        # Manteniendo contacto hasta completar 0.68 s: pasa a verde ("ready") y al soltar persiguen
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=aim_dir_target, camera_eye=eye_on_target)
        session.handle_right_down()
        for _ in range(14):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=aim_dir_target, camera_eye=eye_on_target)
        self.assertEqual(session.player.mar_reticle_state, "ready")
        session.handle_right_up()
        self.assertEqual(len(session.projectiles), 2)
        self.assertIs(session.projectiles[0].homing_target, locked)
        self.assertIs(session.projectiles[1].homing_target, locked)
        self.assertLessEqual(session.player.ranged_cooldown, 0.12)

    def test_mar_bombs_lose_energy_and_explode_in_area(self) -> None:
        session = AttackSandboxSession("Mar")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        # Colocar dummy cerca de donde caerá la bombita (x=0, z=4)
        session.dummies[1].position = np.array([0.0, 0.0, 4.0], dtype=np.float32)
        hp_before = session.dummies[1].hp
        session.player.position = np.array([0.0, 0.0, 12.0], dtype=np.float32)
        session.player.toggle_secondary_weapon()
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        session.handle_left_click()
        self.assertEqual(len(session.projectiles), 1)
        self.assertTrue(session.projectiles[0].explodes_on_ttl)

        # Avanzar más allá del ttl (1.35 s): debe perder energía, detenerse y explotar en área
        for _ in range(32):
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        self.assertEqual(len(session.projectiles), 0)
        self.assertLess(session.dummies[1].hp, hp_before)

        # Rebote contra pared/estela (Lanzón en 0,0): la bombita rebota invirtiendo velocidad en Z
        session.dummies.clear()
        session.player.ranged_cooldown = 0.0
        session.player.position = np.array([0.0, 0.0, 2.2], dtype=np.float32)
        session.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        session.handle_left_click()
        bomb = session.projectiles[0]
        vz_initial = float(bomb.velocity[2])
        for _ in range(6):
            bomb.update(0.04, session.arena)
        self.assertTrue(bomb.alive)
        self.assertGreater(float(bomb.velocity[2]) * (-vz_initial), 0.0)  # Invirtió dirección en Z al rebotar

    def test_lunge_sweep_hits_all_dummies_along_path_once(self) -> None:
        session = AttackSandboxSession("Costa")
        # Colocar a Costa en z=10.5 mirando -Z; hay dummy al inicio (0,0,6.0? no, movemos dos dummies en el camino)
        session.dummies[0].position = np.array([0.0, 0.0, 8.8], dtype=np.float32)  # Al inicio del recorrido
        session.dummies[1].position = np.array([0.0, 0.0, 5.2], dtype=np.float32)  # Al final del recorrido
        hp0_start = session.dummies[0].hp
        hp1_start = session.dummies[1].hp

        session.player.position = np.array([0.0, 0.0, 10.5], dtype=np.float32)
        session.player.yaw_rad = np.pi
        session.player.notify_double_w()
        session.handle_left_click()

        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        for _ in range(10):
            session.update(0.03, np.zeros(3, dtype=np.float32), False, False, cam_fwd)

        # Ambos dummies en el camino fueron golpeados exactamente una vez (12 de daño)
        self.assertAlmostEqual(session.dummies[0].hp, hp0_start - 12.0)
        self.assertAlmostEqual(session.dummies[1].hp, hp1_start - 12.0)

    def test_secondary_weapon_never_triggers_costa_dash_or_double_w(self) -> None:
        session = AttackSandboxSession("Costa")
        session.player.toggle_secondary_weapon()
        session.player.notify_double_w()
        self.assertFalse(session.player.in_double_advance)

        # Disparar con Q y luego presionar Clic der. durante cooldown no debe activar dash
        session.handle_left_click()
        session.handle_right_click()
        self.assertEqual(session.player.dash_timer, 0.0)

    def test_mar_jump_attack_never_freezes_air_movement(self) -> None:
        session = AttackSandboxSession("Mar")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        z_start = float(session.player.position[2])

        # Saltar y atacar en el aire con Mar
        session.update(0.05, cam_fwd, True, False, cam_fwd)
        self.assertFalse(session.player.grounded)
        session.handle_left_click()

        # Seguir avanzando en el aire debe mantener desplazamiento fluido
        z_after_attack = float(session.player.position[2])
        session.update(0.15, cam_fwd, False, False, cam_fwd)
        self.assertLess(float(session.player.position[2]), z_after_attack)
        self.assertLess(float(session.player.position[2]), z_start)

    def test_special_charge_cancel_and_complete_exposure(self) -> None:
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        s = AttackSandboxSession("Sierra")

        # Soltar antes de completar el armado (0.55 s) omite la carga sin cooldown ni exposición
        s.handle_right_down()
        self.assertTrue(s.player.special_charging)
        s.update(0.20, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        s.handle_right_up()
        self.assertFalse(s.player.special_charging)
        self.assertEqual(s.player.special_cooldown, 0.0)
        self.assertFalse(s.player.is_exposed)

        # Completar el armado y soltar al aire (0 enemigos): NO debe otorgar escudo
        s.handle_right_down()
        for _ in range(12):  # 0.60 s > 0.55 s
            s.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        s.handle_right_up()
        self.assertEqual(s.player.special_cooldown, 0.0)
        self.assertTrue(s.player.is_exposed)
        self.assertEqual(s.player.shield_hp, 0.0)

        # Conectar sobre un enemigo sí otorga escudo temporal
        s.player.exposure_timer = 0.0
        s.player.position = np.array([0.0, 0.0, 7.5], dtype=np.float32)
        s.handle_right_down()
        for _ in range(12):
            s.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        s.handle_right_up()
        self.assertGreater(s.player.shield_hp, 0.0)

        # Costa es instantáneo, aplica exposición y cooldown obligatorio
        s_costa = AttackSandboxSession("Costa")
        s_costa.handle_right_down()
        self.assertFalse(s_costa.player.special_charging)
        self.assertGreater(s_costa.player.special_cooldown, 0.0)
        self.assertTrue(s_costa.player.is_exposed)

    def test_camera_pitch_up_aim_on_idle_throw_and_heavy_charge_immobility(self) -> None:
        from src.engine.camera import ThirdPersonCamera

        # Cámara permite mirar hacia arriba (pitch negativo) acercándose al jugador al tocar el piso
        cam = ThirdPersonCamera(800, 600, distance=11.5, pitch_deg=10.0)
        cam.snap_to(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        cam.rotate_from_mouse(0.0, -260.0)
        cam.snap_to(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        self.assertLess(cam.pitch_deg, -35.0)
        self.assertGreaterEqual(float(cam.eye[1]), 0.34)
        self.assertLess(float(np.linalg.norm(cam.target - cam.eye)), 11.5)
        self.assertGreater(float(cam.forward_3d()[1]), 0.45)

        # Sierra queda inmóvil al armar su especial pesado
        s_sierra = AttackSandboxSession("Sierra")
        x0 = float(s_sierra.player.position[0])
        s_sierra.handle_right_down()
        s_sierra.update(0.20, np.array([1.0, 0.0, 0.0], dtype=np.float32), False, False, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        self.assertAlmostEqual(float(s_sierra.player.position[0]), x0)

        # Al lanzar quieto mirando a otro lado, el personaje gira suavemente hacia la mira
        s_wayna = AttackSandboxSession("Wayna")
        s_wayna.player.yaw_rad = 0.0  # Mirando +Z
        s_wayna.player.toggle_secondary_weapon()
        aim_right = np.array([1.0, 0.2, 0.0], dtype=np.float32)
        s_wayna.update(0.016, np.zeros(3, dtype=np.float32), False, False, np.array([1.0, 0.0, 0.0], dtype=np.float32), aim_dir_3d=aim_right)
        s_wayna.handle_left_click()
        self.assertIsNotNone(s_wayna.player.desired_yaw_rad)
        for _ in range(15):
            s_wayna.update(0.02, np.zeros(3, dtype=np.float32), False, False, np.array([1.0, 0.0, 0.0], dtype=np.float32), aim_dir_3d=aim_right)
        self.assertGreater(s_wayna.player.yaw_rad, 1.0)

    def test_jump_throw_potentiates_range_instead_of_dropping_short(self) -> None:
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        s = AttackSandboxSession("Wayna")
        s.dummies.clear()  # Sin dummies; carril x=-12 libre de obstáculos centrales
        s.player.position = np.array([-12.0, 0.0, 12.0], dtype=np.float32)
        s.player.toggle_secondary_weapon()

        # Tiro desde el suelo
        s.handle_left_click()
        p_ground = s.projectiles[0]
        for _ in range(35):
            p_ground.update(0.04, s.arena)
        dist_ground = 12.0 - float(p_ground.position[2])

        # Tiro saltando (air=True) debe alcanzar mayor distancia por altura e inercia
        s.projectiles.clear()
        s.player.ranged_cooldown = 0.0
        s.player.position = np.array([-12.0, 1.5, 12.0], dtype=np.float32)
        s.player.grounded = False
        s.handle_left_click()
        p_air = s.projectiles[0]
        for _ in range(35):
            p_air.update(0.04, s.arena)
        dist_air = 12.0 - float(p_air.position[2])

        self.assertGreater(dist_air, dist_ground)

    def test_camera_aim_offset_shoots_forward_and_aims_at_reticle(self) -> None:
        from src.engine.camera import ThirdPersonCamera

        cam = ThirdPersonCamera(1200, 720, distance=11.5, pitch_deg=12.0)
        s = AttackSandboxSession("Selva")
        s.player.position = np.array([-3.0, 0.0, 12.0], dtype=np.float32)
        s.dummies[1].position = np.array([-2.35, 0.0, 6.0], dtype=np.float32)
        cam.snap_to(s.player.position, over_shoulder=True) if False else cam.follow(s.player.position, 1.0, over_shoulder=True)
        aim_dir = cam.forward_3d()

        # Aunque la cámara está sobre el hombro derecho (+0.65 X), el raycast converge desde la mano hacia el dummy
        s.player.toggle_secondary_weapon()
        s.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam.forward_xz(), aim_dir_3d=aim_dir, camera_eye=cam.eye)
        s.handle_left_click()
        self.assertEqual(len(s.projectiles), 1)
        # El proyectil debe inclinarse ligeramente hacia +X (hacia el dummy en -2.35) y colisión respeta altura 3D
        self.assertGreater(float(s.projectiles[0].velocity[0]), 0.0)
        s.projectiles[0].position = np.array([-2.35, 5.0, 6.0], dtype=np.float32)
        hp_before = s.dummies[1].hp
        s.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam.forward_xz(), aim_dir_3d=aim_dir, camera_eye=cam.eye)
        self.assertEqual(s.dummies[1].hp, hp_before)

    def test_selva_special_throws_roots_zone_towards_aim(self) -> None:
        s = AttackSandboxSession("Selva")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        s.player.position = np.array([-10.0, 0.0, 12.0], dtype=np.float32)
        aim_pt = np.array([-10.0, 1.0, 0.0], dtype=np.float32)
        s.update(0.016, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=cam_fwd, aim_point=aim_pt)

        s.handle_right_down()
        for _ in range(12):  # Completa armado de 0.55 s
            s.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=cam_fwd, aim_point=aim_pt)
        s.handle_right_up()
        self.assertEqual(len(s.projectiles), 1)
        self.assertTrue(s.projectiles[0].is_roots_seed)

        # Avanzar hasta que la semilla toque el suelo y despliegue Raíces Vivas (alcance reducido <= 12u)
        for _ in range(30):
            s.update(0.04, np.zeros(3, dtype=np.float32), False, False, cam_fwd, aim_dir_3d=cam_fwd, aim_point=aim_pt)
        self.assertEqual(len(s.ground_zones), 1)
        dist_thrown = 12.0 - float(s.ground_zones[0].center[2])
        self.assertGreater(dist_thrown, 3.0)
        self.assertLessEqual(dist_thrown, 12.5)

    def test_selva_bow_hold_and_release_charged_shot(self) -> None:
        session = AttackSandboxSession("Selva")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        session.player.toggle_secondary_weapon()

        # Tiro normal rápido con Clic izq. permite iniciar carga de arco inmediatamente sin esperar cooldown
        session.handle_left_click()
        self.assertEqual(len(session.projectiles), 1)
        session.projectiles.clear()

        # Mantener Clic der. retiene la flecha de inmediato
        session.handle_right_down()
        self.assertTrue(session.player.bow_charging)
        self.assertEqual(len(session.projectiles), 0)

        for _ in range(15):  # 0.75 s > 0.70 s de carga completa
            session.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        self.assertEqual(len(session.projectiles), 0)

        # Soltar Clic der. dispara el proyectil cargado completo (34 de daño) con vuelta rápida a carga
        session.handle_right_up()
        self.assertFalse(session.player.bow_charging)
        self.assertEqual(len(session.projectiles), 1)
        self.assertAlmostEqual(session.projectiles[0].damage, 34.0)
        self.assertLessEqual(session.player.ranged_cooldown, 0.12)
        session.update(0.12, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        session.handle_right_down()
        self.assertTrue(session.player.bow_charging)

    def test_double_advance_pushes_forward_uniformly_not_sideways(self) -> None:
        session = AttackSandboxSession("Wayna")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        session.player.position = np.array([0.0, 0.0, 10.0], dtype=np.float32)
        session.player.yaw_rad = np.pi
        # Colocar un bot ligeramente a la derecha (x=1.1, z=8.0)
        side_dummy = session.dummies[2]
        side_dummy.position = np.array([1.1, 0.0, 8.0], dtype=np.float32)
        x_before = float(side_dummy.position[0])
        z_before = float(side_dummy.position[2])

        session.player.notify_double_w()
        session.handle_left_click()
        for _ in range(10):
            session.update(0.03, np.zeros(3, dtype=np.float32), False, False, cam_fwd)

        # Debe ser empujado hacia adelante (-Z), sin desviarse lateralmente en X
        self.assertLess(float(side_dummy.position[2]), z_before - 0.5)
        self.assertAlmostEqual(float(side_dummy.position[0]), x_before, places=3)

    def test_selva_roots_zone_applies_continuous_damage_and_root(self) -> None:
        s = AttackSandboxSession("Selva")
        cam_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        dummy = s.dummies[0]
        dummy.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        s._bloom_roots_zone(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        hp_after_bloom = float(dummy.hp)
        dummy.root_timer = 0.0

        # Avanzar 1.4 s (> 2 ticks de 0.65 s): debe seguir dañando y enraizando
        for _ in range(28):
            s.update(0.05, np.zeros(3, dtype=np.float32), False, False, cam_fwd)
        self.assertLess(float(dummy.hp), hp_after_bloom)
        self.assertGreater(float(dummy.root_timer), 0.0)


if __name__ == "__main__":
    unittest.main()
