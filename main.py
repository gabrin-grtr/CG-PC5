"""Lanzador unificado para acceder a cada nivel de prueba del MVP."""

from __future__ import annotations
import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Selector de pruebas del MVP — Tres voces, un puma")
    parser.add_argument(
        "--test",
        choices=["unit", "camera", "platform", "attacks", "combat", "arena", "chaos", "game", "lobby"],
        help="Nivel de prueba a ejecutar directamente.",
    )
    parser.add_argument(
        "--region",
        choices=["Wayna", "Sierra", "Costa", "Selva", "Mar"],
        default="Wayna",
        help="Personaje/región del Chaski para las pruebas.",
    )
    parser.add_argument(
        "--difficulty",
        choices=["Fácil", "Normal", "Difícil"],
        default="Normal",
        help="Nivel de dificultad para la partida completa.",
    )
    args = parser.parse_args()

    choice = args.test
    if not choice:
        print("=== Tres voces, un puma — Escenarios de prueba (MVP) ===")
        print("1. Pruebas unitarias (sin GUI)")
        print("2. Prueba 01: Motor OpenGL + Cámara orbital + Relieves")
        print("3. Prueba 02: Chaski + Plataformeo + Cobertura + Canales de agua")
        print("4. Prueba 02B: Laboratorio de Ataques (5 Chaskis + Bots inmortales)")
        print("5. Prueba 03: Integración media (Combate, Guardián, Lanzón, Kay Pacha -> Puma)")
        print("6. Prueba 04: Arena de Invocación (Enemigos, Jefes y Trío de Aliados)")
        print("7. Prueba 05: Transición Caos -> Paz (Victoria)")
        print("8. Partida Completa: Tres Voces, Un Puma (Cinemática + 3 Dioses + Puma)")
        print("9. Sala de Espera Gráfica (Chaski, 3 Criaturas, Dificultad y Menú ESC)")
        mapping = {"1": "unit", "2": "camera", "3": "platform", "4": "attacks", "5": "combat", "6": "arena", "7": "chaos", "8": "game", "9": "lobby"}
        sel = input("Selecciona una opción [1-9]: ").strip()
        choice = mapping.get(sel, "attacks")
        if choice in ("combat", "arena", "game"):
            print(f"\n=== Selecciona tu Chaski para {choice.upper()} ===")
            print("1. Wayna (Balanceado)")
            print("2. Sierra (Tanque)")
            print("3. Costa (Rápido)")
            print("4. Selva (Largo alcance)")
            print("5. Mar (Táctico)")
            reg_map = {"1": "Wayna", "2": "Sierra", "3": "Costa", "4": "Selva", "5": "Mar"}
            reg_sel = input("Selecciona un personaje [1-5, default 1]: ").strip()
            args.region = reg_map.get(reg_sel, "Wayna")

    trio = None
    if choice in ("arena", "game") and not args.test:
        from src.game.constants import ALLY_CATALOG, DEFAULT_ALLY_TRIO
        keys_list = list(ALLY_CATALOG.keys())
        print("\n=== Configura tu Trío de 3 Criaturas Aliadas (pueden repetirse) ===")
        for idx, k in enumerate(keys_list, start=1):
            sp = ALLY_CATALOG[k]
            print(f"{idx}. {sp.name} ({sp.role}, {sp.cost:.0f} Qallpa) — {sp.ability_summary}")
        chosen: list[str] = []
        for slot in range(1, 4):
            s = input(f"Slot {slot} [1-5, Enter=default]: ").strip()
            if s.isdigit() and 1 <= int(s) <= len(keys_list):
                chosen.append(keys_list[int(s) - 1])
            else:
                chosen.append(DEFAULT_ALLY_TRIO[slot - 1])
        trio = (chosen[0], chosen[1], chosen[2])

    if choice == "unit":
        raise SystemExit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]))
    if choice == "camera":
        from scenes.test_01_engine_camera import run
        run()
    elif choice == "platform":
        from scenes.test_02_player_platforming import run
        run()
    elif choice == "attacks":
        from scenes.test_02b_attacks_dummies import run
        run(region_name=args.region)
    elif choice == "combat":
        from scenes.test_03_combat_medium import run
        run(region_name=args.region)
    elif choice == "arena":
        from scenes.test_04_arena_spawner import run
        if trio is not None:
            run(region_name=args.region, ally_trio=trio)
        else:
            run(region_name=args.region)
    elif choice == "chaos":
        from scenes.test_05_caos_paz import run
        run(region_name=args.region)
    elif choice == "game":
        from scenes.full_game import run
        from src.game.constants import DEFAULT_ALLY_TRIO
        run(region_name=args.region, ally_trio=trio or DEFAULT_ALLY_TRIO, difficulty=args.difficulty)
    elif choice == "lobby":
        from scenes.lobby import run
        run(initial_region=args.region, initial_difficulty=args.difficulty)


if __name__ == "__main__":
    main()
