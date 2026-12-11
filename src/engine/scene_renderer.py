"""Renderizador de arena, personajes continuos en GPU, armas 3D dedicadas y efectos visuales."""

from __future__ import annotations
import math
import time
import numpy as np
import pygame
from OpenGL.GL import (
    GL_BLEND,
    GL_CULL_FACE,
    GL_FILL,
    GL_FRONT_AND_BACK,
    GL_LINE,
    GL_ONE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_SRC_ALPHA,
    glBlendFunc,
    glDepthMask,
    glDisable,
    glEnable,
    glIsEnabled,
    glPolygonMode,
    glUniform2f,
)

from src.engine.camera import ThirdPersonCamera
from src.engine.character_meshes import (
    create_lanzon_monolith_mesh,
    get_rigged_entity_model,
)
from src.engine.math3d import compose_model_mat4
from src.engine.mesh import (
    Mesh,
    create_box_mesh,
    create_cylinder_mesh,
    create_pyramid_mesh,
    create_skydome_mesh,
)
from src.engine.rig_animator import (
    compute_boss_pose,
    compute_chaski_pose,
    compute_creature_pose,
)
from src.engine.shader import ShaderProgram
from src.engine.textures import TextureLibrary
from src.engine.vfx_renderer import CombatVfxRenderer
from src.engine.weapon_meshes import (
    create_npc_weapon_mesh,
    create_primary_weapon_mesh,
    create_ranged_weapon_mesh,
)
from src.game.arena import ArenaWorld
from src.game.bosses import BossEntity, Shockwave
from src.game.constants import COLOR_LANZON
from src.game.creatures import Creature, Projectile
from src.game.lanzon import LanzonMonolith
from src.game.player import ChaskiPlayer


class ArenaSceneRenderer:
    """Dibuja la arena, los 21 modelos orgánicos continuos en GPU, el arsenal 3D y los VFX."""

    def __init__(self, shader: ShaderProgram) -> None:
        self.shader = shader
        self.peace_ratio = 0.0
        self.box = create_box_mesh()
        self.pyramid = create_pyramid_mesh()
        self.cylinder = create_cylinder_mesh(segments=28)
        self.skydome = create_skydome_mesh(radius=170.0)
        self.shadow_quad = Mesh(
            np.array(
                [[-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [-0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [-0.5, 0.0, 0.5]],
                dtype=np.float32,
            ),
            np.array([[0.0, 1.0, 0.0]] * 6, dtype=np.float32),
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        )
        self.quad_2d = Mesh(
            np.array(
                [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
                dtype=np.float32,
            ),
            np.array([[0.0, 0.0, 1.0]] * 6, dtype=np.float32),
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        )

        self._last_arena: ArenaWorld | None = None
        self._last_boss: BossEntity | None = None
        self._shadow_registered = False
        self._last_cam_eye = np.array([0.0, 4.0, 12.0], dtype=np.float32)

        self.textures = TextureLibrary()
        self._arena_mesh_cache: dict[int, dict[str, Mesh]] = {}
        self.lanzon_mesh = create_lanzon_monolith_mesh()

        # Precalentar mallas continuas de los 5 Chaskis y su arsenal 3D (principal + secundaria [Q])
        for r in ("Wayna", "Sierra", "Costa", "Selva", "Mar"):
            get_rigged_entity_model(r)
        self._chaski_weapons: dict[str, Mesh] = {
            r: create_primary_weapon_mesh(r) for r in ("Wayna", "Sierra", "Costa", "Selva", "Mar")
        }
        self._chaski_ranged_weapons: dict[str, Mesh] = {
            r: create_ranged_weapon_mesh(r) for r in ("Wayna", "Sierra", "Costa", "Selva", "Mar")
        }
        self._npc_weapons: dict[str, Mesh] = {
            k: create_npc_weapon_mesh(k) for k in ("warrior", "priest", "kay", "uku", "hanan")
        }

        self.vfx = CombatVfxRenderer(self.shader, self.textures)
        self.show_hitboxes = False  # Alternable en cualquier momento con la tecla [H]
        self.peace_ratio = 1.0

    def toggle_hitboxes(self) -> bool:
        self.show_hitboxes = not self.show_hitboxes
        return self.show_hitboxes

    def _draw_hitbox(
        self,
        center: tuple[float, float, float],
        scale: tuple[float, float, float],
        color: tuple[float, float, float] = (0.20, 1.0, 0.45),
        yaw_rad: float = 0.0,
    ) -> None:
        if not self.show_hitboxes:
            return
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        self._draw_mesh(
            self.box,
            center,
            scale,
            color,
            yaw_rad=yaw_rad,
            emissive_color=color,
            emissive_strength=0.95,
        )
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

    def begin_frame(self, camera: ThirdPersonCamera, peace_ratio: float = 1.0) -> None:
        self.shader.use()
        p = max(0.0, min(1.0, float(peace_ratio)))
        self.peace_ratio = p
        self._last_cam_eye = camera.eye.astype(np.float32)
        self._last_boss = None
        self.shader.set_mat4("view_mat", camera.view_matrix())
        self.shader.set_mat4("projection_mat", camera.projection)
        self.shader.set_vec3("view_pos", camera.eye)
        self.shader.set_vec3("light_dir", (-0.65 + 0.20 * p, -0.42 - 0.58 * p, -0.55 + 0.20 * p))
        self.shader.set_vec3(
            "light_color",
            (0.68 + (0.96 - 0.68) * p, 0.50 + (0.92 - 0.50) * p, 0.72 + (0.88 - 0.72) * p),
        )
        self.shader.set_int("use_skinning", 0)
        self.shader.set_int("use_texture", 0)
        self.shader.set_int("diffuse_tex", 0)
        self.shader.set_int("grass_tex", 1)
        self.shader.set_int("shadow_map", 2)
        self.shader.set_int("sky_chaos_tex", 3)
        self.shader.set_float("terrain_splat", 0.0)
        self.shader.set_float("pbr_atlas_mode", 0.0)
        self.shader.set_float("fresnel_rim", 0.0)
        self.shader.set_float("spec_strength", 0.08)
        self.shader.set_float("shininess", 12.0)
        self.shader.set_float("time_sec", float(time.monotonic() % 1000.0))
        self.shader.set_float("wind_sway", 0.0)
        self.shader.set_float("water_anim", 0.0)
        self.shader.set_float("alpha_cutoff", 0.0)
        self.shader.set_float("opacity", 1.0)
        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("fog_factor", 1.0)
        self.shader.set_float("use_shadow_map", 0.0)
        self.shader.set_float("blob_shadow", 0.0)
        self.shader.set_float("peace_ratio", p)
        self.shader.set_float("sky_crossfade", 0.0)
        self.shader.set_int("num_lights", 0)
        loc_uv = self.shader._loc("uv_offset")
        if loc_uv != -1:
            glUniform2f(loc_uv, 0.0, 0.0)

    def _draw_mesh(
        self,
        mesh: Mesh,
        pos: tuple[float, float, float] | np.ndarray,
        scale: tuple[float, float, float],
        color: tuple[float, float, float],
        yaw_rad: float = 0.0,
        emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        emissive_strength: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ) -> None:
        model = compose_model_mat4(
            pos,
            yaw_rad=yaw_rad,
            scale=scale,
            pitch_rad=pitch_rad,
            roll_rad=roll_rad,
        )
        self.shader.set_mat4("model_mat", model)
        self.shader.set_vec3("base_color", color)
        self.shader.set_vec3("emissive_color", emissive_color)
        self.shader.set_float("emissive_strength", emissive_strength)
        mesh.draw()

    def _draw_mat4(
        self,
        mesh: Mesh,
        model: np.ndarray,
        color: tuple[float, float, float],
        emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        emissive_strength: float = 0.0,
    ) -> None:
        self.shader.set_mat4("model_mat", model)
        self.shader.set_vec3("base_color", color)
        self.shader.set_vec3("emissive_color", emissive_color)
        self.shader.set_float("emissive_strength", emissive_strength)
        mesh.draw()

    def _draw_blob_shadow(
        self,
        x: float,
        y: float,
        z: float,
        radius: float = 0.72,
        grounded_floor_y: float | None = None,
    ) -> None:
        """Dibuja una sombra circular dinámica suavizada bajo una entidad."""
        if grounded_floor_y is not None:
            floor_y = grounded_floor_y
        elif self._last_arena is not None:
            floor_y = self._last_arena.floor_height_at(x, y, z, radius=radius * 0.45)
        else:
            floor_y = 0.0
        height_above = max(0.0, y - floor_y)
        scale_f = max(0.42, 1.0 - height_above * 0.12)
        alpha = max(0.14, 0.48 - height_above * 0.07)
        r_eff = radius * 2.0 * scale_f
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(False)
        self.shader.set_float("blob_shadow", 1.0)
        self.shader.set_float("opacity", alpha)
        self._draw_mesh(self.shadow_quad, (x, floor_y + 0.02, z), (r_eff, 1.0, r_eff), (0.0, 0.0, 0.0))
        self.shader.set_float("blob_shadow", 0.0)
        self.shader.set_float("opacity", 1.0)
        glDepthMask(True)
        glDisable(GL_BLEND)

    def _draw_andean_backdrop(self) -> None:
        """Dibuja bóveda equirectangular 360° continua."""
        cull_was_on = glIsEnabled(GL_CULL_FACE)
        if cull_was_on:
            glDisable(GL_CULL_FACE)
        glDepthMask(False)
        self.textures.bind("sky_andean", unit=0)
        self.textures.bind("sky_caos", unit=3)
        self.shader.set_int("use_texture", 1)
        self.shader.set_float("unlit", 1.0)
        self.shader.set_float("sky_crossfade", 1.0)
        self.shader.set_float("fog_factor", 0.0)
        self.shader.set_float("alpha_cutoff", 0.0)
        self._draw_mesh(
            self.skydome,
            (float(self._last_cam_eye[0]), float(self._last_cam_eye[1]), float(self._last_cam_eye[2])),
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        )
        glDepthMask(True)

        self.shader.set_float("sky_crossfade", 0.0)
        self.shader.set_float("unlit", 0.0)
        self.shader.set_float("fog_factor", 1.0)
        self.shader.set_int("use_texture", 0)
        if cull_was_on:
            glEnable(GL_CULL_FACE)

    def _configure_arena_lights(self, charge_ratio: float) -> None:
        now = time.monotonic()
        l_pos = np.zeros((24, 4), dtype=np.float32)
        l_col = np.zeros((24, 4), dtype=np.float32)
        l_pos[0] = (0.0, 3.8, 0.0, 24.0)
        l_col[0] = (1.0, 0.72, 0.34, 0.70 + 0.90 * charge_ratio)
        idx = 1
        for cardinal in (0.0, 90.0, 180.0, 270.0):
            rad = math.radians(cardinal)
            flicker = 0.92 + 0.14 * math.sin(now * 9.5 + idx * 1.3)
            l_pos[idx] = (math.cos(rad) * 41.2, 2.66, math.sin(rad) * 41.2, 16.5)
            l_col[idx] = (1.0, 0.58, 0.24, 1.05 * flicker)
            idx += 1
        for sx in (-4.6, 4.6):
            for sz in (-4.6, 4.6):
                flicker = 0.92 + 0.14 * math.sin(now * 9.0 + idx * 1.1)
                l_pos[idx] = (sx, 5.25, sz, 15.0)
                l_col[idx] = (1.0, 0.64, 0.26, 0.75 * flicker)
                idx += 1
        for p_i in range(8):
            rad = math.radians(22.5 + p_i * 45.0)
            flicker = 0.92 + 0.14 * math.sin(now * 10.2 + idx * 1.5)
            l_pos[idx] = (math.cos(rad) * 18.2, 3.45, math.sin(rad) * 18.2, 15.0)
            l_col[idx] = (1.0, 0.62, 0.25, 0.72 * flicker)
            idx += 1
        for ang in (22.5, 202.5):
            rad = math.radians(ang)
            l_pos[idx] = (math.cos(rad) * 25.0, 8.2, math.sin(rad) * 25.0, 15.0)
            l_col[idx] = (0.65, 0.88, 1.0, 0.50)
            idx += 1
        self.shader.set_int("num_lights", idx)
        self.shader.set_vec4_array("light_positions[0]", l_pos)
        self.shader.set_vec4_array("light_colors[0]", l_col)

    def draw_arena(self, arena: ArenaWorld, lanzon: LanzonMonolith | None = None) -> None:
        """Dibuja la arena y el Lanzón Monolítico."""
        self._last_arena = arena
        charge_ratio = lanzon.ratio if lanzon is not None else 0.15
        self._configure_arena_lights(charge_ratio)
        self._draw_andean_backdrop()
        if getattr(arena, "render_submeshes", None):
            if not self._shadow_registered:
                from src.game.colosseum_builder import generate_colosseum_shadow_map

                self.textures.register_rgba("colosseum_shadow", generate_colosseum_shadow_map(512))
                self._shadow_registered = True
            self.textures.bind("colosseum_shadow", unit=2)
            self.shader.set_float("use_shadow_map", 1.0)
            aid = id(arena)
            if aid not in self._arena_mesh_cache:
                self._arena_mesh_cache[aid] = {
                    mat: Mesh(v, n, u) for mat, (v, n, u) in arena.render_submeshes.items()
                }
            mat_styles = {
                "ground": ((0.86, 0.84, 0.80), (0.0, 0.0, 0.0), 0.0, 0.02, 4.0),
                "grass": ((0.55, 1.38, 0.48), (0.0, 0.0, 0.0), 0.0, 0.03, 6.0),
                "thatch": ((1.02, 0.96, 0.74), (0.0, 0.0, 0.0), 0.0, 0.04, 6.0),
                "altar": ((0.92, 0.96, 1.04), (0.0, 0.0, 0.0), 0.0, 0.08, 12.0),
                "terrace": ((0.88, 0.88, 0.92), (0.0, 0.0, 0.0), 0.0, 0.08, 10.0),
                "ramp": ((0.86, 0.90, 0.96), (0.0, 0.0, 0.0), 0.0, 0.07, 10.0),
                "wall": ((0.76, 0.82, 0.90), (0.0, 0.0, 0.0), 0.0, 0.07, 9.0),
                "wood": ((1.05, 0.94, 0.84), (0.0, 0.0, 0.0), 0.0, 0.12, 16.0),
                "bark": ((0.92, 0.88, 0.84), (0.0, 0.0, 0.0), 0.0, 0.04, 7.0),
                "foliage": ((0.76, 1.18, 0.64), (0.0, 0.0, 0.0), 0.0, 0.04, 6.0),
                "leaf_cluster": ((1.05, 1.25, 0.92), (0.0, 0.0, 0.0), 0.0, 0.04, 6.0),
                "ichhu": ((1.05, 1.02, 0.78), (0.0, 0.0, 0.0), 0.0, 0.04, 6.0),
                "grass_edge": ((0.55, 1.38, 0.48), (0.0, 0.0, 0.0), 0.0, 0.03, 6.0),
                "metal": ((1.08, 0.88, 0.56), (0.0, 0.0, 0.0), 0.0, 0.72, 48.0),
                "water_heal": ((0.20, 0.64, 0.72), (0.06, 0.24, 0.28), 0.05, 0.55, 42.0),
                "water_toxic": (
                    (0.14 + 0.12 * self.peace_ratio, 0.16 + 0.44 * self.peace_ratio, 0.15 + 0.52 * self.peace_ratio),
                    (0.03 + 0.03 * self.peace_ratio, 0.06 + 0.16 * self.peace_ratio, 0.05 + 0.20 * self.peace_ratio),
                    0.04,
                    0.56,
                    44.0,
                ),
            }
            for mat, mesh_obj in self._arena_mesh_cache[aid].items():
                col, em, em_str, spec_s, shine = mat_styles.get(mat, ((0.85, 0.85, 0.85), (0.0, 0.0, 0.0), 0.0, 0.08, 10.0))
                self.textures.bind(mat, unit=0)
                self.shader.set_int("use_texture", 1)
                self.shader.set_float("spec_strength", spec_s)
                self.shader.set_float("shininess", shine)
                self.shader.set_float("alpha_cutoff", 0.0)
                if mat == "ground":
                    self.textures.bind("grass", unit=1)
                    self.shader.set_float("terrain_splat", 1.0)
                else:
                    self.shader.set_float("terrain_splat", 0.0)
                if mat in ("foliage", "leaf_cluster", "ichhu"):
                    cull_was_on = glIsEnabled(GL_CULL_FACE)
                    if cull_was_on:
                        glDisable(GL_CULL_FACE)
                    self.shader.set_float("alpha_cutoff", 0.35 if mat in ("leaf_cluster", "ichhu") else 0.0)
                    self.shader.set_float("wind_sway", 0.16)
                    self.shader.set_float("water_anim", 0.0)
                    self._draw_mesh(mesh_obj, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), col, emissive_color=em, emissive_strength=em_str)
                    if cull_was_on:
                        glEnable(GL_CULL_FACE)
                    continue
                if mat in ("water_heal", "water_toxic"):
                    glEnable(GL_BLEND)
                    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                    self.shader.set_float("wind_sway", -0.025)
                    self.shader.set_float("water_anim", 1.0)
                    self.shader.set_float("opacity", 0.86)
                    self.shader.set_float("spec_strength", 0.72)
                    self.shader.set_float("shininess", 56.0)
                    self._draw_mesh(mesh_obj, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), col, emissive_color=em, emissive_strength=em_str)
                    self.shader.set_float("opacity", 1.0)
                    glDisable(GL_BLEND)
                    continue
                self.shader.set_float("wind_sway", 0.0)
                self.shader.set_float("water_anim", 0.0)
                self._draw_mesh(mesh_obj, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), col, emissive_color=em, emissive_strength=em_str)

            self.shader.set_int("use_texture", 0)
            self.shader.set_float("terrain_splat", 0.0)
            self.shader.set_float("spec_strength", 0.08)
            self.shader.set_float("shininess", 12.0)
            self.shader.set_float("wind_sway", 0.0)
            self.shader.set_float("water_anim", 0.0)
            self.shader.set_float("alpha_cutoff", 0.0)
            self.shader.set_float("use_shadow_map", 0.0)

            altar_top = arena.platforms[0].max_y if arena.platforms else 1.6
            self.textures.bind("lanzon_stone", unit=0)
            self.shader.set_int("use_texture", 1)
            self.shader.set_float("spec_strength", 0.14)
            self.shader.set_float("shininess", 18.0)
            self._draw_mesh(
                self.lanzon_mesh,
                (0.0, altar_top, 0.0),
                (1.0, 1.0, 1.0),
                (0.95, 0.92, 0.88),
                emissive_color=(0.95, 0.28, 0.12),
                emissive_strength=0.10 + 0.85 * charge_ratio,
            )
            self.shader.set_int("use_texture", 0)
            self.shader.set_float("spec_strength", 0.08)
            self.shader.set_float("shininess", 12.0)

            now_t = time.monotonic()
            for idx_c, cardinal in enumerate((0.0, 90.0, 180.0, 270.0)):
                for t_off in (-4.5, 4.5):
                    tr = math.radians(cardinal + t_off)
                    flick = 1.0 + 0.14 * math.sin(now_t * 11.0 + idx_c * 2.1 + t_off)
                    self._draw_mesh(
                        self.pyramid,
                        (math.cos(tr) * 41.68, 2.66, math.sin(tr) * 41.68),
                        (0.18, 0.34 * flick, 0.18),
                        (1.0, 0.72, 0.24),
                        emissive_color=(1.0, 0.55, 0.14),
                        emissive_strength=0.95,
                    )
            for p_i, (sx, sz) in enumerate(((-4.6, -4.6), (-4.6, 4.6), (4.6, -4.6), (4.6, 4.6))):
                flick = 1.0 + 0.14 * math.sin(now_t * 10.5 + p_i * 1.9)
                self._draw_mesh(
                    self.pyramid,
                    (sx, 5.20, sz),
                    (0.24, 0.46 * flick, 0.24),
                    (1.0, 0.76, 0.28),
                    emissive_color=(1.0, 0.58, 0.16),
                    emissive_strength=0.95,
                )
            for p_i in range(8):
                rad = math.radians(22.5 + p_i * 45.0)
                flick = 1.0 + 0.14 * math.sin(now_t * 11.5 + p_i * 1.7)
                self._draw_mesh(
                    self.pyramid,
                    (math.cos(rad) * 18.2, 3.40, math.sin(rad) * 18.2),
                    (0.24, 0.46 * flick, 0.24),
                    (1.0, 0.76, 0.28),
                    emissive_color=(1.0, 0.58, 0.16),
                    emissive_strength=0.95,
                )
            return

        arena_r = float(getattr(arena, "arena_radius", 24.0))
        floor_span = arena_r * 2.15
        self._draw_mesh(self.box, (0.0, -0.25, 0.0), (floor_span, 0.5, floor_span), (0.18, 0.17, 0.16))

        tile_lim = int(arena_r) - 2
        step = 6 if arena_r > 30.0 else 5
        for gx in range(-tile_lim, tile_lim + 1, step):
            for gz in range(-tile_lim, tile_lim + 1, step):
                if (gx * gx + gz * gz) <= (arena_r - 1.5) ** 2 and (gx // step + gz // step) % 2 == 0:
                    self._draw_mesh(self.box, (float(gx), 0.005, float(gz)), (step * 0.9, 0.02, step * 0.9), (0.25, 0.23, 0.21))

        for idx, plat in enumerate(arena.platforms):
            color = (0.42, 0.34, 0.24) if idx == 0 else (0.36, 0.32, 0.28)
            self._draw_mesh(self.box, (plat.center_x, plat.center_y, plat.center_z), (plat.half_w * 2.0, plat.half_h * 2.0, plat.half_d * 2.0), color)

        for ramp in getattr(arena, "ramps", []):
            b = ramp.bounds
            dy = ramp.y_high - ramp.y_low
            mid_y = (ramp.y_low + ramp.y_high) * 0.5 - 0.08
            if ramp.direction in ("+x", "-x"):
                span = b.half_w * 2.0
                slope_len = math.hypot(span, dy)
                roll = math.atan2(dy, span) * (1.0 if ramp.direction == "+x" else -1.0)
                self._draw_mesh(self.box, (b.center_x, mid_y, b.center_z), (slope_len, 0.18, b.half_d * 2.0), (0.45, 0.38, 0.29), roll_rad=roll)
            else:
                span = b.half_d * 2.0
                slope_len = math.hypot(span, dy)
                pitch = math.atan2(dy, span) * (-1.0 if ramp.direction == "+z" else 1.0)
                self._draw_mesh(self.box, (b.center_x, mid_y, b.center_z), (b.half_w * 2.0, 0.18, slope_len), (0.45, 0.38, 0.29), pitch_rad=pitch)

        for idx, block in enumerate(arena.cover_blocks):
            if idx == 0:
                continue
            self._draw_mesh(self.box, (block.center_x, block.center_y, block.center_z), (block.half_w * 2.0, block.half_h * 2.0, block.half_d * 2.0), (0.48, 0.44, 0.38))

        for ch in arena.channels:
            b = ch.bounds
            col, em = ((0.12, 0.76, 0.88), (0.10, 0.65, 0.80)) if ch.kind == "healing" else ((0.55, 0.14, 0.62), (0.58, 0.12, 0.68))
            self._draw_mesh(self.box, (b.center_x, b.center_y, b.center_z), (b.half_w * 2.0, b.half_h * 2.0, b.half_d * 2.0), col, emissive_color=em, emissive_strength=0.40)

        altar_top = arena.platforms[0].max_y if arena.platforms else 0.5
        self._draw_mesh(
            self.lanzon_mesh,
            (0.0, altar_top, 0.0),
            (1.0, 1.0, 1.0),
            COLOR_LANZON,
            emissive_color=(0.95, 0.24, 0.12),
            emissive_strength=0.12 + 0.88 * charge_ratio,
        )

    def draw_player(self, player: ChaskiPlayer) -> None:
        """Dibuja al Chaski continuo en GPU con armas principal/secundaria acopladas y efectos sincronizados."""
        now = time.monotonic()
        px, py, pz = float(player.position[0]), float(player.position[1]), float(player.position[2])
        self._draw_blob_shadow(
            px,
            py,
            pz,
            radius=max(0.65, player.radius * 1.32),
            grounded_floor_y=py if player.grounded else None,
        )
        self._draw_hitbox(
            (px, py + player.height * 0.5, pz),
            (player.radius * 2.0, player.height, player.radius * 2.0),
            color=(0.25, 0.95, 0.55),
        )

        charging = player.bow_charging or player.mar_charging or player.special_charging
        if player.hit_flash_timer > 0.0:
            em_col = (0.85, 0.25, 0.95) if player.poison_timer > 0.0 else (1.0, 0.28, 0.25)
            em_str = 0.65
            tint = (1.0, 0.88, 0.88)
        elif charging:
            pulse = 0.22 + 0.18 * math.sin(now * 10.0)
            em_col, em_str, tint = player.profile.color, pulse, (1.0, 1.0, 1.0)
        elif player.is_exposed:
            em_col, em_str, tint = (1.0, 0.45, 0.20), 0.18, (1.0, 0.96, 0.92)
        elif player.guarding:
            em_col, em_str, tint = (0.25, 0.78, 0.95), 0.16, (0.96, 0.99, 1.0)
        else:
            em_col, em_str, tint = player.profile.color, 0.03, (1.0, 1.0, 1.0)

        chaski_name = player.profile.name
        pose = compute_chaski_pose(player, now)
        rig = get_rigged_entity_model(chaski_name)

        # 1. Cuerpo continuo con skinning de 4 huesos en GPU y atlas 512x512 PBR
        self.textures.bind(f"chaski_{chaski_name}", unit=0)
        self.shader.set_int("use_texture", 1)
        self.shader.set_float("pbr_atlas_mode", 1.0)
        self.shader.set_vec3("base_color", tint)
        self.shader.set_vec3("emissive_color", em_col)
        self.shader.set_float("emissive_strength", em_str)
        rig.gpu_mesh.draw_skinned(self.shader, pose.skin_mats, pose.model_mat)

        # 2. Arma activa en mano + arma secundaria/principal enfundada en espalda/cadera
        self.textures.bind("weapon_atlas", unit=0)
        primary_m = self._chaski_weapons.get(chaski_name, self._chaski_weapons["Wayna"])
        ranged_m = self._chaski_ranged_weapons.get(chaski_name, self._chaski_ranged_weapons["Wayna"])
        active_weapon = ranged_m if player.use_ranged_weapon else primary_m
        holstered_weapon = primary_m if player.use_ranged_weapon else ranged_m

        if player.guarding and getattr(player, "guard_block_timer", 0.0) > 0.0:
            w_em, w_str = (0.65, 0.96, 1.0), 0.88
        elif player.guarding:
            w_em, w_str = (0.28, 0.88, 1.0), 0.42
        elif player.attack_flash_timer > 0.0 or charging:
            w_em, w_str = player.profile.color, 0.35
        else:
            w_em, w_str = player.profile.color, 0.06

        if pose.weapon_mat is not None:
            self._draw_mat4(active_weapon, pose.weapon_mat, (1.0, 1.0, 1.0), emissive_color=w_em, emissive_strength=w_str)
        if pose.offhand_mat is not None:
            self._draw_mat4(primary_m, pose.offhand_mat, (1.0, 1.0, 1.0), emissive_color=w_em, emissive_strength=w_str)
        if pose.holster_mat is not None:
            self._draw_mat4(holstered_weapon, pose.holster_mat, (0.92, 0.92, 0.92), emissive_color=(0.0, 0.0, 0.0), emissive_strength=0.0)

        self.shader.set_float("pbr_atlas_mode", 0.0)
        self.shader.set_int("use_texture", 0)

        # 3. Estelas curvas, auras de carga y escudo de granito
        w_ref = pose.weapon_mat if pose.weapon_mat is not None else pose.model_mat
        self.vfx.draw_player_slash_and_auras(player, w_ref, now)

    @staticmethod
    def _compute_spawn_transform(
        kind: str,
        fly_height: float,
        spawn_timer: float,
        spawn_duration: float,
        base_scale: tuple[float, float, float],
    ) -> tuple[float, float, tuple[float, float, float], float]:
        """Desplazamiento Y, giro, escala y brillo de aparición según la naturaleza."""
        if spawn_timer <= 0.0:
            return 0.0, 0.0, base_scale, 0.0
        prog = max(0.0, min(1.0, 1.0 - (spawn_timer / max(spawn_duration, 0.1))))
        if kind in ("guardian", "beetle", "kay", "fardo"):
            y_off = -(1.0 - prog) * base_scale[1]
            return y_off, 0.0, base_scale, (1.0 - prog) * 0.7
        if fly_height > 0.0 or kind in ("condor", "colibri", "chini", "hawk", "hanan"):
            y_off = (1.0 - prog) * 5.5
            s = 0.4 + 0.6 * prog
            return y_off, 0.0, (base_scale[0] * s, base_scale[1] * s, base_scale[2] * s), (1.0 - prog) * 0.6
        if kind in ("uku", "priest", "murmullo", "warrior"):
            s = 0.15 + 0.85 * prog
            yaw_spin = (1.0 - prog) * 4.0 * math.pi
            return 0.0, yaw_spin, (base_scale[0] * s, base_scale[1] * s, base_scale[2] * s), (1.0 - prog) * 0.85
        bounce = 1.0 + 0.25 * math.sin(prog * math.pi)
        s = (0.3 + 0.7 * prog) * bounce
        y_off = math.sin(prog * math.pi) * 0.85
        return y_off, 0.0, (base_scale[0] * s, base_scale[1] * s, base_scale[2] * s), (1.0 - prog) * 0.9

    def draw_creatures(self, creatures: list[Creature]) -> None:
        """Dibuja aliados, enemigos y bots como mallas orgánicas continuas en GPU + Almas activas."""
        if not creatures:
            return
        now = time.monotonic()
        for c in creatures:
            cx, cy, cz = float(c.position[0]), float(c.position[1]), float(c.position[2])
            self._draw_blob_shadow(
                cx,
                cy,
                cz,
                radius=max(0.55, max(c.scale[0], c.scale[2]) * 0.65),
                grounded_floor_y=cy if getattr(c, "grounded", False) else None,
            )

            hb_scale = (c.scale[0], 0.40, c.scale[1]) if c.is_knocked_down else c.scale
            hb_y = cy + (0.20 if c.is_knocked_down else c.scale[1] * 0.5)
            self._draw_hitbox((cx, hb_y, cz), hb_scale, color=(0.30, 0.90, 1.0) if c.is_ally else (1.0, 0.35, 0.45))

            flashing = c.hit_flash_timer > 0.0
            if flashing:
                em_col, em_str, tint = (1.0, 1.0, 1.0), 0.72, (1.0, 0.92, 0.92)
            elif c.is_stunned:
                em_col, em_str, tint = (1.0, 0.88, 0.18), 0.42, (1.0, 0.98, 0.85)
            elif getattr(c, "attack_windup_timer", 0.0) > 0.0:
                em_col, em_str, tint = (1.0, 0.25, 0.16), 0.52, (1.0, 0.94, 0.92)
            elif getattr(c, "attack_flash_timer", 0.0) > 0.0:
                em_col, em_str, tint = c.color, 0.38, (1.0, 1.0, 1.0)
            else:
                em_col = (0.15, 0.85, 0.75) if c.is_ally else (0.75, 0.15, 0.45)
                em_str, tint = 0.06, (1.0, 1.0, 1.0)

            sp_y, sp_yaw, sp_scale, sp_glow = self._compute_spawn_transform(
                c.kind, c.fly_height, getattr(c, "spawn_timer", 0.0), getattr(c, "spawn_duration", 0.85), c.scale
            )
            pose = compute_creature_pose(c, now, sp_y=sp_y, sp_yaw=sp_yaw, sp_scale=sp_scale)
            rig = get_rigged_entity_model(pose.entity_key)

            self.textures.bind(f"creature_{pose.entity_key}", unit=0)
            self.shader.set_int("use_texture", 1)
            self.shader.set_float("pbr_atlas_mode", 1.0)
            self.shader.set_vec3("base_color", tint)
            self.shader.set_vec3("emissive_color", em_col)
            self.shader.set_float("emissive_strength", max(em_str, sp_glow))
            rig.gpu_mesh.draw_skinned(self.shader, pose.skin_mats, pose.model_mat)

            if pose.weapon_mat is not None and c.kind in self._npc_weapons:
                self.textures.bind("weapon_atlas", unit=0)
                self._draw_mat4(self._npc_weapons[c.kind], pose.weapon_mat, (1.0, 1.0, 1.0), emissive_color=em_col, emissive_strength=max(em_str, 0.12))

        self.shader.set_float("pbr_atlas_mode", 0.0)
        self.shader.set_int("use_texture", 0)
        self.vfx.draw_creature_soul_marks_and_telegraphs(creatures, now)

    def draw_boss(self, boss: BossEntity) -> None:
        """Dibuja al jefe activo continuo en GPU, su arma monumental, herencia elemental y telegrafías."""
        if not boss.alive:
            return
        self._last_boss = boss
        now = time.monotonic()
        bx, by, bz = float(boss.position[0]), float(boss.position[1]), float(boss.position[2])
        self._draw_blob_shadow(bx, by, bz, radius=max(1.25, max(boss.scale[0], boss.scale[2]) * 0.68))
        self._draw_hitbox((bx, by + boss.scale[1] * 0.5, bz), boss.scale, color=(1.0, 0.65, 0.15))

        sp_windup = getattr(boss, "special_windup_timer", 0.0) > 0.0
        leap_windup = getattr(boss, "leap_windup_timer", 0.0) > 0.0
        atk_windup = getattr(boss, "attack_windup_timer", 0.0) > 0.0
        staggered = getattr(boss, "grounded_stagger_timer", 0.0) > 0.0
        flashing = boss.hit_flash_timer > 0.0

        if flashing:
            em_col, em_str, tint = (1.0, 1.0, 1.0), 0.72, (1.0, 0.90, 0.90)
        elif sp_windup or leap_windup:
            em_col = (1.0, 0.30, 0.14)
            em_str = 0.48 + 0.26 * math.sin(now * 18.0)
            tint = (1.0, 0.96, 0.92)
        elif staggered:
            em_col, em_str, tint = (1.0, 0.85, 0.25), 0.45 + 0.20 * math.sin(now * 10.0), (1.0, 0.98, 0.88)
        elif atk_windup:
            em_col, em_str, tint = (1.0, 0.52, 0.16), 0.42, (1.0, 0.96, 0.92)
        elif getattr(boss, "exhausted_timer", 0.0) > 0.0:
            em_col, em_str, tint = (1.0, 0.92, 0.30), 0.38 + 0.18 * math.sin(now * 10.0), (1.0, 0.98, 0.86)
        elif getattr(boss, "siphon_timer", 0.0) > 0.0:
            em_col, em_str, tint = (0.88, 0.25, 1.0), 0.55 + 0.25 * math.sin(now * 14.0), (1.0, 0.92, 1.0)
        elif boss.kind == "puma" and boss.hp < boss.max_hp * 0.5:
            em_col, em_str, tint = (1.0, 0.38, 0.14), 0.24 + 0.12 * math.sin(now * 6.0), (1.0, 0.95, 0.90)
        else:
            em_col, em_str, tint = boss.color, 0.08, (1.0, 1.0, 1.0)

        sp_y, sp_yaw, sp_scale, sp_glow = self._compute_spawn_transform(
            boss.kind, getattr(boss, "fly_height", 0.0), getattr(boss, "spawn_timer", 0.0), getattr(boss, "spawn_duration", 1.15), boss.scale
        )
        pose = compute_boss_pose(boss, now, sp_y=sp_y, sp_yaw=sp_yaw, sp_scale=sp_scale)
        rig = get_rigged_entity_model(pose.entity_key)

        self.textures.bind(f"boss_{pose.entity_key}", unit=0)
        self.shader.set_int("use_texture", 1)
        self.shader.set_float("pbr_atlas_mode", 1.0)
        self.shader.set_vec3("base_color", tint)
        self.shader.set_vec3("emissive_color", em_col)
        self.shader.set_float("emissive_strength", max(em_str, sp_glow))
        rig.gpu_mesh.draw_skinned(self.shader, pose.skin_mats, pose.model_mat)

        if pose.weapon_mat is not None and boss.kind in self._npc_weapons:
            self.textures.bind("weapon_atlas", unit=0)
            self._draw_mat4(self._npc_weapons[boss.kind], pose.weapon_mat, (1.0, 1.0, 1.0), emissive_color=em_col, emissive_strength=max(em_str, 0.18))

        self.shader.set_float("pbr_atlas_mode", 0.0)
        self.shader.set_int("use_texture", 0)

        # Manifestación visual de poderes heredados en el Puma Ancestral y tríada elemental de Hanan Pacha
        inherited = tuple(getattr(boss, "inherited_powers", ()))
        if (boss.kind == "puma" and inherited) or boss.kind == "hanan" or sp_windup or leap_windup:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glDepthMask(False)
            self.shader.set_float("unlit", 1.0)
            self.shader.set_float("opacity", 0.78)

            if boss.kind == "puma" and inherited:
                p_colors = {"kay": (0.98, 0.72, 0.22), "uku": (0.78, 0.24, 1.0), "hanan": (0.38, 0.92, 1.0)}
                for idx_p, pk in enumerate(inherited):
                    ang = now * 2.6 + idx_p * (2.0 * math.pi / max(len(inherited), 1))
                    pc = p_colors.get(pk, (1.0, 0.4, 0.2))
                    self.vfx._draw(
                        self.vfx.chakana,
                        (bx + math.cos(ang) * 1.45, by + 1.55 + 0.12 * math.sin(now * 5.0 + idx_p), bz + math.sin(ang) * 1.45),
                        (0.68, 0.68, 0.68),
                        pc,
                        yaw=ang,
                        em_str=1.05,
                    )

            if boss.kind == "hanan":
                elem_cols = [(1.0, 0.45, 0.12), (0.38, 0.90, 1.0), (0.78, 0.98, 0.86)]
                ec = elem_cols[int(getattr(boss, "element_cycle", 0)) % 3]
                self.vfx._draw(self.vfx.torus, (bx, by + 1.45, bz), (2.2, 1.0, 2.2), ec, yaw=now * 3.2, roll=0.35, em_str=1.0)

            if sp_windup or leap_windup:
                warn_pos = getattr(boss, "pending_special_pos", None)
                if warn_pos is not None:
                    wx, wy_raw, wz = float(warn_pos[0]), float(warn_pos[1]), float(warn_pos[2])
                    wy = self._last_arena.floor_height_at(wx, wy_raw + 0.5, wz, 0.5) if self._last_arena else wy_raw
                else:
                    wx, wy, wz = bx, by, bz
                puls = 3.6 + 0.85 * math.sin(now * 14.0)
                self.vfx._draw(self.vfx.torus, (wx, wy + 0.08, wz), (puls, 1.4, puls), (1.0, 0.28, 0.14), yaw=now * 3.0, em_str=1.15)
                self.vfx._draw(self.vfx.chakana, (wx, wy + 0.10, wz), (1.8, 1.8, 1.8), (1.0, 0.55, 0.18), pitch=math.pi * 0.5, yaw=-now * 2.5, em_str=1.0)

            self.shader.set_float("unlit", 0.0)
            self.shader.set_float("opacity", 1.0)
            glDepthMask(True)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDisable(GL_BLEND)

    def draw_projectiles(self, projectiles: list[Projectile]) -> None:
        self.vfx.draw_projectiles(projectiles, self._chaski_ranged_weapons["Sierra"], time.monotonic())

    def draw_ground_zones(self, ground_zones: list) -> None:
        self.vfx.draw_ground_zones(ground_zones, time.monotonic())

    def draw_shockwaves(self, shockwaves: list[Shockwave]) -> None:
        self.vfx.draw_shockwaves_and_lightning(shockwaves, self._last_boss, time.monotonic())

    def dispose(self) -> None:
        for m in (self.box, self.pyramid, self.cylinder, self.skydome, self.shadow_quad, self.quad_2d, self.lanzon_mesh):
            m.dispose()
        for sub_dict in self._arena_mesh_cache.values():
            for m in sub_dict.values():
                m.dispose()
        self._arena_mesh_cache.clear()
        for m in self._chaski_weapons.values():
            m.dispose()
        for m in self._chaski_ranged_weapons.values():
            m.dispose()
        for m in self._npc_weapons.values():
            m.dispose()
        self.vfx.dispose()
        self.textures.dispose()
        from .character_meshes import clear_rig_cache
        from .rig_animator import clear_pose_cache
        clear_rig_cache()
        clear_pose_cache()


def draw_hud_text(surface: pygame.Surface, font: pygame.font.Font, text: str, pos: tuple[int, int], color=(240, 240, 240)) -> None:
    """Dibuja texto con sombra suave para lectura clara sobre cualquier fondo 3D."""
    shadow = font.render(text, True, (10, 10, 14))
    label = font.render(text, True, color)
    surface.blit(shadow, (pos[0] + 1, pos[1] + 1))
    surface.blit(label, pos)
