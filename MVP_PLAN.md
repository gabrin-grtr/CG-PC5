# Plan de MVP — Tres voces, un puma

Objetivo: obtener una versión **mínima pero completamente jugable** de principio a fin (movimiento, combate en arena con relieves, alimentación del Lanzón, jefe, victoria y derrota) para probar sensaciones, cámara y rendimiento antes de añadir contenido.

---

## 1. Objetivos de implementación primordiales

1. **Motor gráfico base (`src/engine/` y `src/shaders/`):**
   * Ventana `PyGame` + contexto `PyOpenGL` 3.30 core con control de `dt` (delta time).
   * *Shaders* base (iluminación difusa + tinte de color + canal emisivo para distinguir aliados, corruptos y ataques telegrafiados).
   * Cargador ligero de `.obj` + primitivas procedurales (cubos, rampas, cilindros/prismas) para no depender de *assets* externos pesados al inicio.
   * Cámara orbital dinámica en tercera persona controlada con ratón y suavizado de seguimiento.
   * Capa HUD 2D mínima en pantalla (HP, Energía Espiritual, barra del Lanzón, reloj `05:00` y guía rápida de teclas).

2. **Arena andina mínima con relieves (`src/game/arena.py`):**
   * Suelo principal con la **Chakana** y el **Lanzón Monolítico** en el centro.
   * Dos plataformas/terrazas elevadas con rampas o escalones para probar **plataformeo y diferencias de altura**.
   * Dos bloques de cobertura táctica (estelas/muros) para bloquear línea de visión.
   * Un canal de agua que requiera **saltar con `Espacio`** (modo daño simple o curación simple para validar colisión de zonas).

3. **Jugador y controles núcleo (`src/game/player.py`):**
   * Movimiento `WASD` relativo a la cámara, salto con gravedad y colisión con plataformas, y guardia con `Shift`.
   * Ataque básico (`Clic izquierdo`), habilidad especial (`Clic derecho` con *cooldown*) y cambio a disparo a distancia (`Q`).
   * Implementación inicial con **1 arquetipo de *Chaski*** (por ejemplo, *Sierra* o *Mar*) para validar el *game feel* antes de multiplicar variantes.

4. **Bucle de combate e IA mínima (`src/game/creatures.py`, `src/game/bosses.py`):**
   * **1 criatura sana invocable (`1`):** *Guardián de Piedra* (cuerpo a cuerpo, persigue enemigos).
   * **2 criaturas corruptas:** *Murmullo* (corre hacia el Lanzón y suma carga al llegar) y *Guerrero corrupto* (persigue al jugador/aliado).
   * **Flujo de jefes reducido para pruebas:** 1 dios activo (*Kay Pacha* terrestre con golpe pesado y onda en el suelo) → al derrotarlo o llenarse el Lanzón al `100 %`, aparece el **Puma Ancestral** (versión base con zarpazo y salto).

5. **Estados de partida (`src/game/states.py`):**
   * Inicio directo en arena (sin *lobby* de red aún).
   * Temporizador regresivo de `05:00` minutos.
   * Pantalla clara de **Victoria** (Puma derrotado) y **Derrota** (HP en `0` o tiempo agotado) con opción de reinicio rápido.

---

## 2. Criterios de aceptación del MVP

* Se ejecuta sin errores con `python main.py` a FPS estables.
* Un jugador nuevo entiende qué hacer en menos de 30 segundos mirando el HUD.
* Es posible saltar entre plataformas, cubrirse detrás de un monolito, invocar un aliado, frenar *Murmullos* y ganar o perder la partida.
