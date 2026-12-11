"""Pruebas unitarias de Fase 1: colisión por triángulos (TriangleSpatialGrid) y NavGraph."""

from __future__ import annotations
import unittest
import numpy as np
from src.engine.collision_mesh import TriangleSpatialGrid
from src.game.arena import ArenaWorld
from src.game.nav_graph import NavGraph


def _quad_ccw(p0: tuple[float, float, float], p1: tuple[float, float, float], p2: tuple[float, float, float], p3: tuple[float, float, float]) -> list[list[tuple[float, float, float]]]:
    """Divide un quad CCW (p0->p1->p2->p3) en dos triángulos CCW."""
    return [[p0, p1, p2], [p0, p2, p3]]


class TestCollisionAndNav(unittest.TestCase):
    """Valida colisión continua por triángulos, deslizamiento, túneles, raycast y NavGraph."""

    def test_ramp_continuous_climb_and_diagonal_wall_slide(self) -> None:
        tris = []
        # Rampa ascendente en +Z de z=0 (y=0) a z=4 (y=2), x en [-2, 2]
        tris.extend(_quad_ccw((-2.0, 0.0, 0.0), (-2.0, 2.0, 4.0), (2.0, 2.0, 4.0), (2.0, 0.0, 0.0)))
        # Muro diagonal a 45° en x + z = 8.0 (fuera de la rampa)
        tris.extend(_quad_ccw((6.0, 0.0, 2.0), (6.0, 3.0, 2.0), (2.0, 3.0, 6.0), (2.0, 0.0, 6.0)))

        grid = TriangleSpatialGrid(np.array(tris, dtype=np.float32), cell_size=3.0)

        # Subida continua por la rampa sin enganches horizontales
        y = 0.0
        for step in range(1, 9):
            z = step * 0.45
            nx, nz = grid.resolve_capsule_horizontal(0.0, y, z, radius=0.5, height=1.6)
            self.assertAlmostEqual(nx, 0.0, places=3)
            self.assertAlmostEqual(nz, z, places=3)
            y = grid.floor_height_at(nx, y, nz, radius=0.5)
            self.assertAlmostEqual(y, z * 0.5, places=2)

        # Empujar contra muro diagonal a 45° desde el lado (-X, -Z) debe deslizar suavemente sin atravesar
        sx, sz = grid.resolve_capsule_horizontal(3.8, 0.0, 3.8, radius=0.55, height=1.6)
        self.assertLessEqual(sx + sz, 8.0 - 0.55 * (2 ** 0.5) + 0.08)

    def test_tunnel_floor_under_roof_and_camera_raycast(self) -> None:
        tris = []
        # Piso del túnel en y=0, x in [-3, 3], z in [-5, 5]
        tris.extend(_quad_ccw((-3.0, 0.0, -5.0), (-3.0, 0.0, 5.0), (3.0, 0.0, 5.0), (3.0, 0.0, -5.0)))
        # Techo del túnel: cara superior transitable en y=3.2 y cara inferior en y=2.8
        tris.extend(_quad_ccw((-3.0, 3.2, -5.0), (-3.0, 3.2, 5.0), (3.0, 3.2, 5.0), (3.0, 3.2, -5.0)))
        tris.extend(_quad_ccw((-3.0, 2.8, 5.0), (-3.0, 2.8, -5.0), (3.0, 2.8, -5.0), (3.0, 2.8, 5.0)))

        arena = ArenaWorld(layout="standard")
        arena.collision_grid = TriangleSpatialGrid(np.array(tris, dtype=np.float32), cell_size=4.0)

        # Caminar debajo del techo (y=0.0) mantiene piso en 0.0 y techo detectado en 2.8
        self.assertAlmostEqual(arena.floor_height_at(0.0, 0.0, 0.0), 0.0, places=2)
        self.assertAlmostEqual(arena.collision_grid.ceiling_height_at(0.0, 0.0, 0.0), 2.8, places=2)
        # Caminar encima del techo (y=3.3) apoya en 3.2
        self.assertAlmostEqual(arena.floor_height_at(0.0, 3.3, 0.0), 3.2, places=2)

        # Rayo de cámara desde dentro del túnel (y=1.5) hacia arriba/atrás (y=5.0) es recortado por el techo
        clipped = arena.clip_camera_ray(
            np.array([0.0, 1.5, 0.0], dtype=np.float32),
            np.array([0.0, 5.5, 4.0], dtype=np.float32),
        )
        self.assertLess(float(clipped[1]), 3.0)

    def test_nav_graph_astar_routes_around_wall_and_validates_connectivity(self) -> None:
        # Muro sólido en z=0, x in [-6, 6], altura 3.0
        wall_tris = _quad_ccw((-6.0, 0.0, 0.0), (-6.0, 3.0, 0.0), (6.0, 3.0, 0.0), (6.0, 0.0, 0.0))
        grid = TriangleSpatialGrid(np.array(wall_tris, dtype=np.float32), cell_size=4.0)

        nav = NavGraph()
        n_south = nav.add_node((0.0, 0.0, 4.0), kind="ground")
        n_gate_e = nav.add_node((8.0, 0.0, 0.0), kind="tunnel")
        n_north = nav.add_node((0.0, 0.0, -4.0), kind="ground")
        nav.connect(n_south, n_gate_e)
        nav.connect(n_gate_e, n_north)

        self.assertTrue(nav.is_fully_connected())
        start = np.array([0.0, 0.0, 4.0], dtype=np.float32)
        goal = np.array([0.0, 0.0, -4.0], dtype=np.float32)
        wp = nav.next_waypoint(start, goal, collision_grid=grid)
        # No puede cruzar z=0 en línea recta: debe rodear por el nodo (8.0, 0.0, 0.0)
        self.assertGreater(float(wp[0]), 6.0)

    def test_colosseum_bot_traversal_zero_stuck(self) -> None:
        arena = ArenaWorld(layout="colosseum")
        self.assertIsNotNone(arena.nav_graph)
        self.assertTrue(arena.nav_graph.is_fully_connected())

        # Simular caminata continua por ruta Altar -> Anillo -> Cuarto Sur -> Corona (4.8 u)
        waypoints = [
            np.array([0.0, 0.0, 15.0], dtype=np.float32),
            np.array([0.0, 1.6, 5.0], dtype=np.float32),
            np.array([0.0, 0.0, 15.5], dtype=np.float32),
            np.array([0.0, 0.0, 36.5], dtype=np.float32),
            np.array([18.0, 0.0, 18.0], dtype=np.float32),
            np.array([25.1, 2.0, 25.1], dtype=np.float32),
            np.array([34.5, 4.8, 34.5], dtype=np.float32),
        ]
        pos = waypoints[0].copy()
        for target in waypoints[1:]:
            for _ in range(180):
                diff = target - pos
                dist_xz = float(np.hypot(float(diff[0]), float(diff[2])))
                if dist_xz < 1.2:
                    break
                step = 0.35
                nx = float(pos[0]) + (float(diff[0]) / dist_xz) * step
                nz = float(pos[2]) + (float(diff[2]) / dist_xz) * step
                rx, rz = arena.resolve_movement(nx, float(pos[1]), nz, radius=0.55, height=1.65)
                ny = arena.floor_height_at(rx, float(pos[1]), rz, radius=0.55)
                pos = np.array([rx, ny, rz], dtype=np.float32)
            self.assertLess(float(np.hypot(float(target[0] - pos[0]), float(target[2] - pos[2]))), 1.6)
        self.assertAlmostEqual(float(pos[1]), 4.8, places=1)

    def test_jumping_under_roof_never_passes_through_from_below(self) -> None:
        from src.game.player import ChaskiPlayer

        arena = ArenaWorld(layout="colosseum")
        player = ChaskiPlayer("Wayna", start_pos=(0.0, 0.0, 36.5))
        # El jugador salta repetidamente dentro del cuarto techado (techo en y=3.5)
        for _ in range(40):
            player.update(0.03, np.zeros(3, dtype=np.float32), jump_pressed=True, guard_held=False, arena=arena)
            self.assertLessEqual(float(player.position[1]) + player.height, 3.55)
        # No debe haber atravesado al techo superior (y=4.0)
        self.assertLess(float(player.position[1]), 2.5)

    def test_can_jump_while_running_downhill_on_ramp(self) -> None:
        from src.game.player import ChaskiPlayer

        arena = ArenaWorld(layout="colosseum")
        player = ChaskiPlayer("Costa", start_pos=(9.2, 1.38, 0.0))
        move_down = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Bajando la rampa este (8.7 -> 12.0)
        for _ in range(5):
            player.update(0.03, move_down, jump_pressed=False, guard_held=False, arena=arena)
        self.assertTrue(player.grounded)
        player.update(0.03, move_down, jump_pressed=True, guard_held=False, arena=arena)
        self.assertGreater(player.velocity_y, 7.0)

    def test_procedural_material_textures_generate_valid_rgba(self) -> None:
        from src.engine.textures import TextureLibrary, generate_material_rgba

        lib = TextureLibrary()
        for mat in ("ground", "grass", "grass_edge", "thatch", "altar", "terrace", "ramp", "wall", "wood", "bark", "leaf_cluster", "ichhu", "metal", "water_heal", "water_toxic"):
            img = generate_material_rgba(mat, size=64)
            self.assertEqual(img.shape, (64, 64, 4))
            self.assertEqual(img.dtype, np.uint8)
            self.assertGreater(int(img[:, :, :3].std()), 1)
            w, h, raw = lib._load_rgba_bytes(mat)
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            self.assertEqual(len(raw), w * h * 4)

        arena = ArenaWorld(layout="colosseum")
        for expected_mat in ("ground", "thatch", "altar", "terrace", "ramp", "wall", "wood", "bark", "leaf_cluster", "ichhu", "metal", "water_heal", "water_toxic"):
            self.assertIn(expected_mat, arena.render_submeshes)
        # Verificar que los 4 lagos tóxicos (incluido el 4.º en 332..388°) tienen normales hacia arriba
        wt_norms = arena.render_submeshes["water_toxic"][1]
        self.assertGreater(int((wt_norms[:, 1] > 0.9).sum()), 100)

    def test_static_shadow_map_and_andean_backdrop_textures(self) -> None:
        from src.engine.textures import TextureLibrary
        from src.game.colosseum_builder import generate_colosseum_shadow_map

        shadow_rgba = generate_colosseum_shadow_map(size=128)
        self.assertEqual(shadow_rgba.shape, (128, 128, 4))
        self.assertEqual(shadow_rgba.dtype, np.uint8)
        self.assertLess(int(shadow_rgba[:, :, 0].min()), 200)
        self.assertLess(int(shadow_rgba[:, :, 1].min()), 200)
        self.assertEqual(int(shadow_rgba[:, :, 0].max()), 255)

        lib = TextureLibrary()
        for tex_name in ("sky_andean", "sky_caos", "clouds_sky"):
            w, h, raw = lib._load_rgba_bytes(tex_name)
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            self.assertEqual(len(raw), w * h * 4)

    def test_glb_decimator_reduces_to_rakion_l4d_budget(self) -> None:
        from src.engine.glb_optimizer import decimate_triangles

        # Esfera UV de 40x40 = 3,200 quads = 6,400 triángulos -> reducir a <= 1,200 tris
        vs, ns, uvs = [], [], []
        stacks, slices = 40, 40
        for i in range(stacks):
            p0 = np.pi * i / stacks - np.pi * 0.5
            p1 = np.pi * (i + 1) / stacks - np.pi * 0.5
            for j in range(slices):
                t0 = 2.0 * np.pi * j / slices
                t1 = 2.0 * np.pi * (j + 1) / slices
                pts = [(np.cos(p) * np.cos(t), np.sin(p), np.cos(p) * np.sin(t)) for p, t in ((p0, t0), (p0, t1), (p1, t1), (p1, t0))]
                for idx in (0, 1, 2, 0, 2, 3):
                    vs.append(pts[idx])
                    ns.append(pts[idx])
                    uvs.append((0.5, 0.5))
        v_arr = np.array(vs, dtype=np.float32)
        n_arr = np.array(ns, dtype=np.float32)
        uv_arr = np.array(uvs, dtype=np.float32)
        v_out, n_out, uv_out = decimate_triangles(v_arr, n_arr, uv_arr, target_tris=1200)
        tris_out = len(v_out) // 3
        self.assertGreater(tris_out, 200)
        self.assertLessEqual(tris_out, 1200)
        self.assertEqual(v_out.shape, n_out.shape)
        self.assertEqual(len(uv_out), len(v_out))

    def test_chaski_optimized_glb_models_load_cleanly(self) -> None:
        from pathlib import Path
        from src.engine.glb_loader import load_glb, split_humanoid_parts

        for region in ("Wayna", "Sierra", "Costa", "Selva", "Mar"):
            p = Path("assets/models/chaskis") / f"{region}.glb"
            self.assertTrue(p.exists(), f"Falta modelo optimizado {p}")
            g = load_glb(p)
            tris = len(g.vertices) // 3
            self.assertGreater(tris, 500)
            self.assertLessEqual(tris, 4000)
            self.assertIsNotNone(g.rgba_texture)
            parts = split_humanoid_parts(g)
            for pname in ("head", "torso", "arm_l", "arm_r", "leg_l", "leg_r"):
                self.assertIn(pname, parts)

    def test_chaski_procedural_rig_textures_and_attack_animations(self) -> None:
        from src.engine.rig_animator import compute_chaski_transforms
        from src.engine.textures import generate_material_rgba
        from src.game.player import ChaskiPlayer

        for mat in ("lanzon_stone", "chaski_skin", "chaski_Wayna", "chaski_Sierra", "chaski_Costa", "chaski_Selva", "chaski_Mar"):
            img = generate_material_rgba(mat, size=64)
            self.assertEqual(img.shape, (64, 64, 4))
            self.assertGreater(int(img[:, :, :3].std()), 1)

        player = ChaskiPlayer("Wayna")
        for kind in (
            "slash_lr", "slash_rl", "vertical_slam", "diagonal_dive", "linear_thrust",
            "low_sweep", "tidal_sweep", "dash_heavy_slam", "cone_wave", "ranged_cast",
            "spin_whirlwind", "granite_slam", "tidal_wave", "roots_bloom",
        ):
            player.attack_flash_timer = 0.14
            player.attack_anim_kind = kind
            mats = compute_chaski_transforms(player, now=1.2)
            self.assertEqual(len(mats), 12)
            for m in mats.values():
                self.assertEqual(m.shape, (4, 4))
                self.assertFalse(np.isnan(m).any())

    def test_bosses_procedural_textures_and_animations(self) -> None:
        from src.engine.rig_animator import compute_boss_transforms
        from src.engine.textures import generate_material_rgba
        from src.game.bosses import BossEntity

        for bkind in ("kay", "uku", "hanan", "puma"):
            img = generate_material_rgba(f"boss_{bkind}", size=64)
            self.assertEqual(img.shape, (64, 64, 4))
            self.assertGreater(int(img[:, :, :3].std()), 1)

            b = BossEntity(bkind, position=(0.0, 0.0, 0.0), max_hp=400.0, speed=4.0, color=(0.5, 0.5, 0.5), scale=(1.5, 2.2, 1.5))
            b.special_windup_timer = 0.4
            morph, mats = compute_boss_transforms(b, now=2.1)
            self.assertIn(morph, ("god_biped", "hanan", "puma"))
            self.assertGreaterEqual(len(mats), 3)

        from src.engine.character_meshes import SkinnedHumanoidMesh
        for r in ("Wayna", "Sierra", "Costa", "Selva", "Mar"):
            sm = SkinnedHumanoidMesh(r)
            self.assertGreater(len(sm.bind_verts), 500)
            self.assertEqual(len(sm.b0), len(sm.bind_verts))

    def test_creatures_procedural_textures_and_morph_animations(self) -> None:
        from src.engine.rig_animator import compute_creature_transforms
        from src.engine.textures import generate_material_rgba
        from src.game.creatures import Creature

        kinds = (
            "guardian", "condor", "colibri", "zorro", "llama",
            "murmullo", "warrior", "priest", "chini", "hawk", "beetle", "fardo",
        )
        for kind in kinds:
            img = generate_material_rgba(f"creature_{kind}", size=64)
            self.assertEqual(img.shape, (64, 64, 4))
            self.assertGreater(int(img[:, :, :3].std()), 1)

            c = Creature(
                name=kind,
                kind=kind,
                is_ally=kind in ("guardian", "condor", "colibri", "zorro", "llama"),
                position=(0.0, 0.0, 0.0),
                max_hp=50.0,
                speed=4.0,
                damage=10.0,
                color=(0.5, 0.5, 0.5),
                scale=(0.8, 1.0, 0.8),
            )
            c.attack_windup_timer = 0.25
            morph, mats = compute_creature_transforms(c, now=1.5)
            self.assertIn(morph, ("biped", "flyer", "quad", "fardo"))
            self.assertGreaterEqual(len(mats), 1)
            for m in mats.values():
                self.assertEqual(m.shape, (4, 4))
                self.assertFalse(np.isnan(m).any())

    def test_bosses_procedural_textures_and_animations(self) -> None:
        from src.engine.rig_animator import compute_boss_transforms
        from src.engine.textures import generate_material_rgba
        from src.game.bosses import BossEntity

        for bkind in ("kay", "uku", "hanan", "puma"):
            img = generate_material_rgba(f"boss_{bkind}", size=64)
            self.assertEqual(img.shape, (64, 64, 4))
            self.assertGreater(int(img[:, :, :3].std()), 1)

            b = BossEntity(bkind, position=(0.0, 0.0, 0.0), max_hp=400.0, speed=4.0, color=(0.5, 0.5, 0.5), scale=(1.5, 2.2, 1.5))
            b.special_windup_timer = 0.4
            morph, mats = compute_boss_transforms(b, now=2.1)
            self.assertIn(morph, ("god_biped", "hanan", "puma"))
            self.assertGreaterEqual(len(mats), 3)

    def test_full_game_session_rotation_and_victory(self) -> None:
        from src.game.full_game_session import FullGameSession

        s = FullGameSession(region_name="Wayna")
        self.assertEqual(s.status, "playing")
        self.assertFalse(s.victory)
        self.assertEqual(s.phase, "god_kay")
        self.assertEqual(s.active_boss.kind, "kay")
        self.assertEqual(len(s.enemies), 2)

        zero_move = np.zeros(3, dtype=np.float32)

        # Kay -> Uku
        s.active_boss.hp = 0.0
        s.update(0.05, zero_move, False, False)
        self.assertEqual(s.phase, "god_uku")
        self.assertEqual(s.active_boss.kind, "uku")
        self.assertAlmostEqual(s.god_reactivate_timer, 45.0, delta=0.2)

        # Uku -> Hanan
        s.active_boss.hp = 0.0
        s.update(0.05, zero_move, False, False)
        self.assertEqual(s.phase, "god_hanan")
        self.assertEqual(s.active_boss.kind, "hanan")

        # Hanan -> Puma Ancestral
        s.active_boss.hp = 0.0
        s.update(0.05, zero_move, False, False)
        self.assertEqual(s.phase, "puma")
        self.assertEqual(s.active_boss.kind, "puma")

        # Invocar aliado y elevar al Chaski antes de ganar para verificar caída por gravedad y limpieza de aliados
        s.summon_ally_slot(0)
        self.assertGreaterEqual(len(s.allies), 1)
        s.player.position[1] = 4.0
        s.player.grounded = False

        # Puma -> Victoria: mueren todas las criaturas, desaparecen aliados y Chaski cae por gravedad en pose de victoria
        s.active_boss.hp = 0.0
        s.update(0.05, zero_move, False, False)
        self.assertEqual(s.status, "victory")
        self.assertTrue(s.victory)
        self.assertTrue(s.player.victory_pose)
        self.assertEqual(len(s.enemies), 0)
        self.assertEqual(len(s.allies), 0)
        for _ in range(30):
            s.update(0.05, zero_move, False, False)
        self.assertTrue(s.player.grounded)

        # Derrota en el aire también sigue cayendo por gravedad hasta el suelo
        s2 = FullGameSession(region_name="Wayna")
        s2.player.position[1] = 4.0
        s2.player.grounded = False
        s2.player.hp = 0.0
        s2.update(0.05, zero_move, False, False)
        self.assertEqual(s2.status, "defeat")
        for _ in range(30):
            s2.update(0.05, zero_move, False, False)
        self.assertTrue(s2.player.grounded)

        # Niveles de dificultad ajustan tiempo, HP de jefes y parámetros de oleada
        s_easy = FullGameSession(region_name="Wayna", difficulty="Fácil")
        s_hard = FullGameSession(region_name="Wayna", difficulty="Difícil")
        self.assertGreater(s_easy.remaining_seconds, s_hard.remaining_seconds)
        self.assertLess(s_easy.active_boss.max_hp, s_hard.active_boss.max_hp)

        # Muerte del Chaski: no da vueltas y cae de rodillas
        from src.engine.rig_animator import compute_chaski_pose
        from src.game.player import ChaskiPlayer

        dead_p = ChaskiPlayer("Wayna")
        dead_p.hp = 0.0
        dead_p.knockback_vel_xz[:] = (8.0, 8.0)
        pose_a = compute_chaski_pose(dead_p, now=1.0)
        pose_b = compute_chaski_pose(dead_p, now=2.5)
        self.assertTrue(np.allclose(pose_a.model_mat, pose_b.model_mat, atol=1e-4))

    def test_continuous_manifold_pipeline_all_22_entities_and_animations(self) -> None:
        from collections import Counter
        from src.engine.character_meshes import get_rigged_entity_model
        from src.engine.rig_animator import compute_chaski_pose
        from src.engine.textures import generate_material_rgba
        from src.game.player import ChaskiPlayer

        all_keys = (
            "Wayna", "Sierra", "Costa", "Selva", "Mar",
            "guardian", "condor", "colibri", "zorro", "llama",
            "murmullo", "warrior", "priest", "chini", "hawk", "beetle", "fardo",
            "kay", "uku", "hanan", "puma", "dummy",
        )
        for key in all_keys:
            rig = get_rigged_entity_model(key)
            c = rig.compiled
            self.assertGreater(len(c.positions), 300, f"{key} tiene muy pocos vértices")
            self.assertFalse(np.isnan(c.positions).any(), f"{key} tiene NaN en posiciones")
            self.assertFalse(np.isnan(c.normals).any(), f"{key} tiene NaN en normales")
            self.assertFalse(np.isnan(c.uvs).any(), f"{key} tiene NaN en UVs")

            # Normales unitarias
            n_lens = np.linalg.norm(c.normals, axis=1)
            self.assertTrue(np.allclose(n_lens, 1.0, atol=1e-2), f"{key} normales no unitarias")

            # Pesos de 4 huesos suman 1.0
            w_sums = c.bone_weights.sum(axis=1)
            self.assertTrue(np.allclose(w_sums, 1.0, atol=1e-3), f"{key} pesos de hueso != 1.0")

            # Malla cerrada (manifold sin bordes abiertos al soldar por posición)
            pos_q = np.round(c.positions, 4)
            vmap: dict[tuple[float, float, float], int] = {}
            welded = np.empty(len(pos_q), dtype=np.int32)
            for vi, pt in enumerate(pos_q):
                t = (float(pt[0]), float(pt[1]), float(pt[2]))
                if t not in vmap:
                    vmap[t] = len(vmap)
                welded[vi] = vmap[t]
            edge_counts: Counter[tuple[int, int]] = Counter()
            tris = c.indices.reshape(-1, 3)
            for a, b, d in tris:
                wa, wb, wd = int(welded[a]), int(welded[b]), int(welded[d])
                for u, v in ((wa, wb), (wb, wd), (wd, wa)):
                    if u != v:
                        edge_counts[(u, v) if u < v else (v, u)] += 1
            open_edges = sum(1 for cnt in edge_counts.values() if cnt < 2)
            self.assertEqual(open_edges, 0, f"{key} tiene {open_edges} aristas abiertas")

        # Atlas 512x512 RGBA para todos los personajes y armas
        for tex_key in (
            "chaski_Wayna", "chaski_Sierra", "chaski_Costa", "chaski_Selva", "chaski_Mar",
            "creature_guardian", "creature_condor", "creature_colibri", "creature_zorro", "creature_llama",
            "creature_murmullo", "creature_warrior", "creature_priest", "creature_chini",
            "creature_hawk", "creature_beetle", "creature_fardo",
            "boss_kay", "boss_uku", "boss_hanan", "boss_puma", "weapon_atlas",
        ):
            rgba = generate_material_rgba(tex_key, size=512)
            self.assertEqual(rgba.shape, (512, 512, 4))
            self.assertGreater(int(rgba[:, :, :3].std()), 2)

        # Diferenciación de poses (reposo, [Q], guardia [Shift], combo 3 golpes, carga especial, CPU skinning)
        p = ChaskiPlayer("Wayna", (0.0, 0.0, 0.0))
        pose_idle = compute_chaski_pose(p, now=1.0)
        p.use_ranged_weapon = True
        pose_q = compute_chaski_pose(p, now=1.2)
        self.assertFalse(np.allclose(pose_idle.weapon_mat, pose_q.weapon_mat, atol=1e-2))

        p.use_ranged_weapon = False
        p.guarding = True
        pose_guard = compute_chaski_pose(p, now=1.4)
        self.assertFalse(np.allclose(pose_idle.weapon_mat, pose_guard.weapon_mat, atol=1e-2))

        p.guarding = False
        p.attack_flash_timer = 0.16
        p.attack_anim_duration = 0.24
        p.combo_step = 1
        p.attack_anim_kind = "slash_lr"
        pose_c1 = compute_chaski_pose(p, now=1.6)
        p.combo_step = 2
        p.attack_anim_kind = "slash_rl"
        pose_c2 = compute_chaski_pose(p, now=1.8)
        self.assertFalse(np.allclose(pose_c1.weapon_mat, pose_c2.weapon_mat, atol=1e-2))

        rig_w = get_rigged_entity_model("Wayna")
        deformed_pos, deformed_nrm = rig_w.gpu_mesh.evaluate_cpu(pose_c1.skin_mats)
        self.assertEqual(deformed_pos.shape, rig_w.compiled.positions.shape)
        self.assertFalse(np.isnan(deformed_pos).any())
        self.assertFalse(np.isnan(deformed_nrm).any())


if __name__ == "__main__":
    unittest.main()
