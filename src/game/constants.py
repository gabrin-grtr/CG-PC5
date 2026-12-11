"""Constantes globales de balance, los cinco perfiles de Chaski y colores."""

from dataclasses import dataclass

MAX_MATCH_SECONDS = 300.0  # 5 minutos máximo por rúbrica
GRAVITY = 26.0
ARENA_RADIUS = 24.0

# Colores RGB normalizados para distinguir roles de forma inmediata
COLOR_CHASKI_WAYNA = (0.82, 0.50, 0.32)
COLOR_CHASKI_SIERRA = (0.85, 0.62, 0.25)
COLOR_CHASKI_COSTA = (0.94, 0.80, 0.34)
COLOR_CHASKI_SELVA = (0.22, 0.75, 0.38)
COLOR_CHASKI_MAR = (0.18, 0.68, 0.85)

COLOR_ALLY_HEALTHY = (0.20, 0.82, 0.72)
COLOR_ALLY_CONDOR = (0.38, 0.88, 0.92)
COLOR_ALLY_COLIBRI = (0.36, 0.94, 0.56)
COLOR_ALLY_ZORRO = (0.95, 0.68, 0.28)
COLOR_ALLY_LLAMA = (0.96, 0.44, 0.24)
COLOR_CORRUPT_DARK = (0.58, 0.16, 0.38)
COLOR_CORRUPT_PRIEST = (0.48, 0.18, 0.68)
COLOR_CORRUPT_CHINI = (0.42, 0.14, 0.45)
COLOR_CORRUPT_HAWK = (0.70, 0.14, 0.25)
COLOR_CORRUPT_BEETLE = (0.34, 0.28, 0.38)
COLOR_CORRUPT_FARDO = (0.44, 0.32, 0.22)
COLOR_MURMULLO = (0.72, 0.20, 0.55)
COLOR_DUMMY = (0.55, 0.58, 0.64)
COLOR_DUMMY_LARGE = (0.42, 0.44, 0.52)
COLOR_KAY_PACHA = (0.55, 0.42, 0.22)
COLOR_UKU_PACHA = (0.36, 0.14, 0.52)
COLOR_HANAN_PACHA = (0.92, 0.76, 0.24)
COLOR_PUMA = (0.90, 0.22, 0.15)
COLOR_LANZON = (0.45, 0.46, 0.52)

ENERGY_NAME = "Qallpa"
GUARDIAN_COST_EE = 35.0

SYNERGY_EFFECTS: dict[frozenset[str], tuple[str, float]] = {
    frozenset({"Sierra", "Mar"}): ("Presión Glacial (ralentiza)", 14.0),
    frozenset({"Costa", "Selva"}): ("Torbellino Vivo (área)", 22.0),
    frozenset({"Sierra", "Costa"}): ("Impacto Sísmico (derriba)", 20.0),
    frozenset({"Mar", "Selva"}): ("Marea Regeneradora (cura)", 12.0),
}


@dataclass(frozen=True)
class AllySpec:
    """Especificación de una criatura sana invocable con Qallpa."""

    key: str
    name: str
    role: str
    cost: float
    ability_summary: str


ALLY_CATALOG: dict[str, AllySpec] = {
    "guardian": AllySpec("guardian", "Guardián de Piedra", "Tanque / Aturdidor", 35.0, "Golpe pesado que aturde"),
    "condor": AllySpec("condor", "Cóndor Espiritual", "Volador / Distancia", 30.0, "Plumas de luz aéreas"),
    "colibri": AllySpec("colibri", "Colibrí Sagrado", "Volador / Soporte", 25.0, "Cura +8 HP y limpia veneno"),
    "zorro": AllySpec("zorro", "Zorro Andino", "Veloz / Derribo", 28.0, "Embestida que derriba"),
    "llama": AllySpec("llama", "Llama Solar", "Artillero / Área", 40.0, "Bolas ígneas explosivas"),
}
DEFAULT_ALLY_TRIO: tuple[str, str, str] = ("guardian", "condor", "colibri")


@dataclass(frozen=True)
class DifficultySpec:
    """Parámetros de balance por nivel de dificultad."""

    key: str
    enemy_hp_mult: float
    enemy_dmg_mult: float
    boss_hp_mult: float
    wave_interval: float
    max_enemies: int
    match_seconds: float
    description: str


DIFFICULTY_PRESETS: dict[str, DifficultySpec] = {
    "Fácil": DifficultySpec("Fácil", 0.78, 0.75, 0.80, 9.0, 4, 360.0, "Enemigos más frágiles y oleadas pausadas (6 min)"),
    "Normal": DifficultySpec("Normal", 1.00, 1.00, 1.00, 7.0, 6, 300.0, "Experiencia equilibrada del Coliseo (5 min)"),
    "Difícil": DifficultySpec("Difícil", 1.30, 1.25, 1.28, 5.5, 7, 270.0, "Oleadas intensas y dioses fortalecidos (4:30 min)"),
}
DIFFICULTY_ORDER: tuple[str, ...] = ("Fácil", "Normal", "Difícil")


@dataclass(frozen=True)
class RegionProfile:
    """Propiedades base de un Chaski según ABILITY_MATRIX.md."""

    name: str
    role: str
    max_hp: float
    move_speed: float
    basic_damage: float
    basic_cooldown: float
    basic_range: float
    special_damage: float
    special_cooldown: float
    ranged_damage: float
    ranged_cooldown: float
    color: tuple[float, float, float]

    @property
    def role_label(self) -> str:
        return self.role

    @property
    def element_mark(self) -> str | None:
        return None if self.name == "Wayna" else self.name


REGIONS: dict[str, RegionProfile] = {
    "Wayna": RegionProfile(
        name="Wayna",
        role="Balanceado",
        max_hp=105.0,
        move_speed=8.2,
        basic_damage=13.0,
        basic_cooldown=0.34,
        basic_range=2.8,
        special_damage=22.0,
        special_cooldown=2.8,
        ranged_damage=8.0,
        ranged_cooldown=0.52,
        color=COLOR_CHASKI_WAYNA,
    ),
    "Sierra": RegionProfile(
        name="Sierra",
        role="Tanque",
        max_hp=140.0,
        move_speed=6.9,
        basic_damage=19.0,
        basic_cooldown=0.46,
        basic_range=3.0,
        special_damage=26.0,
        special_cooldown=4.0,
        ranged_damage=10.0,
        ranged_cooldown=0.90,
        color=COLOR_CHASKI_SIERRA,
    ),
    "Costa": RegionProfile(
        name="Costa",
        role="Rápido",
        max_hp=80.0,
        move_speed=9.8,
        basic_damage=9.0,
        basic_cooldown=0.24,
        basic_range=2.4,
        special_damage=26.0,
        special_cooldown=2.8,
        ranged_damage=4.0,
        ranged_cooldown=0.48,
        color=COLOR_CHASKI_COSTA,
    ),
    "Selva": RegionProfile(
        name="Selva",
        role="Largo alcance",
        max_hp=85.0,
        move_speed=7.8,
        basic_damage=6.0,
        basic_cooldown=0.30,
        basic_range=2.2,
        special_damage=5.0,
        special_cooldown=5.0,
        ranged_damage=8.0,
        ranged_cooldown=0.44,
        color=COLOR_CHASKI_SELVA,
    ),
    "Mar": RegionProfile(
        name="Mar",
        role="Táctico",
        max_hp=92.0,
        move_speed=8.2,
        basic_damage=10.0,
        basic_cooldown=0.36,
        basic_range=2.9,
        special_damage=22.0,
        special_cooldown=3.5,
        ranged_damage=10.0,
        ranged_cooldown=0.55,
        color=COLOR_CHASKI_MAR,
    ),
}
