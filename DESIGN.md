# Tres voces, un puma — Documento de diseño y arquitectura

Proyecto de videojuego 3D en tercera persona desarrollado con `PyGame` y `PyOpenGL` (GLSL 330 core) sobre la temática del proverbio «Tres hombres hacen un tigre» adaptada a la cosmovisión andina y culturas preincaicas del Perú.

---

## 1. Requisitos de la rúbrica y alcance

* **Pilar técnico:** `PyGame` + `PyOpenGL` + `NumPy` (misma base que el curso).
* **Duración máxima de partida:** `05:00` minutos (cinemática inicial de `6 s` en el mismo escenario, saltable con `Espacio`).
* **Condición de victoria:** derrotar al **Puma Ancestral** antes de que el reloj alcance `05:00`.
* **Condición de derrota:** la vida del jugador llega a `0` o se agota el tiempo (`05:00`).
* **Modos de juego:** **sala de espera para 1 a 4 jugadores**. Antes de entrar a la arena, cada jugador elige su región de *Chaski* y su **trío de criaturas sanas** (ranuras `1`, `2`, `3`), pudiendo combinar distintas especies o repetir la misma según su estrategia. Siempre habrá criaturas en la arena, pero la **intensidad, cantidad de enemigos y dificultad escalan automáticamente según el número de jugadores**.
* **Usabilidad:** controles estándar visibles en pantalla y lectura visual inmediata para cualquier jugador nuevo.
* **Distribución:** repositorio en GitHub con `requirements.txt` y empaquetado ligero multiplataforma (`PyInstaller` para Linux, Windows y macOS).

---

## 2. Diseño de escenario: plataformeo, relieves y cultura peruana

La arena es un santuario andino con **relieves y niveles de altura** pensados para cubrirse, saltar y concentrar o dividir el combate:

* **Terrazas escalonadas y plataformas elevadas:** permiten ganar altura para enfrentar al dios volador (*Hanan Pacha*) o escapar de enemigos terrestres.
* **Cobertura táctica:** muros con **Cabezas Clavas** (brillo emisivo reactivo al estado del combate), **Estelas Raimondi** (altares de los tres dioses) y **pirámides truncas** en los bordes que bloquean las maldiciones a distancia del *Uku Pacha*.
* **Altar central:** plataforma con una **Chakana** luminosa y el **Lanzón Monolítico** en el centro. **Todas las criaturas corruptas y cada dios alimentan continuamente al Lanzón**; eliminarlas corta ese flujo y frena el despertar del Puma.
* **Canales de piedra (*Tipón* / *Cumbe Mayo*):** zanjas amplias que atraviesan la arena y obligan a **saltar con `Espacio`** o rodear:
  * **Agua cristalina:** regeneración lenta (`+3 HP/s`).
  * **Agua contaminada:** daño continuo durante fases de corrupción.
* **Soportes e ítems:** **Fardos Funerarios** (invocan *Murmullos* si no se destruyen), **Tumi** (arma/emblema del Modo Inti) y **Reliquia de Trepanación** (limpia veneno y restaura vida al caer un soporte o dios).

---

## 3. Reglas de combate y controles

| Acción | Entrada | Comportamiento |
| :--- | :--- | :--- |
| **Moverse** | `WASD` | Desplazamiento relativo a la cámara (laterales y retroceso mantienen vista al frente). |
| **Cámara** | Ratón | Órbita dinámica en tercera persona con ajuste de altura y colisión. |
| **Ataque básico** | `Clic izquierdo` | Cadena cuerpo a cuerpo (o disparo rápido con arma secundaria). |
| **Ataque especial** | `Clic derecho` | Toque rápido (habilidad regional con *cooldown*) o carga mantenida. |
| **Cubrirse** | `Shift` | Reduce `70 %` del daño frontal básico; no bloquea veneno ni maldición cercana. |
| **Saltar** | `Espacio` | Salto para plataformas, canales de agua y ondas sísmicas (+ ataque aéreo). |
| **Arma secundaria** | `Q` | Alterna entre arma principal y distancia (*warak'a* / proyectil regional). |
| **Invocar criaturas** | `1`, `2`, `3` | Consume Energía Espiritual (`EE`) para invocar aliados sanos. |
| **Alternar *Chaski*** | `Tab` | Cambia entre los 2 *Chaskis* elegidos para combinar regiones. |
| **Modo Inti (Ulti)** | `R` | Al `100 %` de carga: `10 s` de velocidad, daño extra e inmunidad al derribo. |

### Protocolo de derribo (*knockdown*) y llaves
* **Normales / pequeños** (*Chaski*, *Murmullos*, guerreros estándar, cóndor, colibrí): **derribables** (`1,2 s` en el suelo + `0,5 s` de inmunidad al levantarse).
* **Grandes** (3 dioses, Puma Ancestral, Guardián de Piedra): **no derribables**.
* **Llave / Remate:** `Clic izquierdo + Clic derecho` cerca de un enemigo normal aturdido o de espaldas (`2,5×` daño y `+25` EE).

---

## 4. Regiones del Perú, propiedades y sinergias

En la sala de espera (hasta 4 jugadores), cada participante elige su *Chaski* regional. Cada tipo posee **propiedades físicas, ataques, animaciones y metáforas culturales propias** (repetir región es válido por estrategia, pero anula las sinergias combinadas):

| Región | Metáfora cultural | Perfil y movilidad | Habilidad principal (`Clic derecho`) | Arma secundaria (`Q`) |
| :--- | :--- | :--- | :--- | :--- |
| **Mar** (*Mama Cocha*) | Fluidez y purificación | Ágil, alcance medio | *Oleaje Purificador:* empuja y **limpia veneno del suelo**. | Proyectil de agua rápido. |
| **Costa** (Desierto / Paracas) | Viento costero y rapidez | Muy veloz, menor HP | *Ráfaga de Arena:* *dash* ofensivo y reduce precisión enemiga. | *Warak'a* (honda) de tiro veloz. |
| **Sierra** (Andes / Chavín) | Roca y firmeza andina | Mayor HP, golpes pesados | *Escudo de Granito:* rompe postura y otorga escudo temporal. | Lanza pesada arrojadiza. |
| **Selva** (Amazonía) | Vitalidad y espesura | Equilibrado, soporte | *Raíces Vivas:* inmoviliza enemigos y regenera HP leve. | Dardos espirituales continuos. |

**Sinergias:** *Mar + Sierra* (ralentización `40 %`), *Costa/Mar + Selva* (daño continuo en área), *Sierra + Costa* (impacto sísmico con derribo garantizado).

---

## 5. Rotación de dioses, criaturas y Puma final

* **Criaturas sanas y corruptas (perfiles diferenciados):** cada criatura posee atributos, ataques y animaciones propias (por ejemplo: *Guardián de Piedra* pesado y lento como tanque, *Cóndor Espiritual* aéreo de ataque a distancia, *Colibrí Sagrado* ágil de soporte; frente a *Murmullos* veloces y *Guerreros corruptos* de choque). Cada jugador equipa su propio **trío de criaturas** en la sala de espera (con opción de repetir) y las invoca con `1`, `2` y `3` usando Energía Espiritual.
* **Alimentación al Lanzón:** tanto las criaturas corruptas como el dios activo transfieren energía al **Lanzón Monolítico** mientras sigan vivos; eliminarlos detiene esa carga.
* **Escalamiento por jugadores:** la frecuencia de oleadas, cantidad de criaturas corruptas y vida de los jefes escalan según la cantidad de jugadores activos (`1` a `4`).
* **Orden fijo de activación de dioses:**
  1. **1.º *Kay Pacha* (Vivos):** golpes pesados y ondas sísmicas en el suelo.
  2. **2.º *Uku Pacha* (Muerte — tirador ritual de obsidiana):** descargas de maldición a distancia (rompen guardia y derriban de cerca) + nube tóxica volumétrica al sentirse acorralado.
  3. **3.º *Hanan Pacha* (Cielo):** vuela sobre la arena. Lanza **fuego, hielo y huracanes** en área media de forma **sostenida**, además de **rayos inmediatos** (potencia media o alta) en posiciones aleatorias previamente telegrafiadas durante breves milisegundos. Desciende brevemente al recibir daño a distancia.
* **Protocolo de rotación:** solo 1 dios está activo a la vez mientras los otros 2 permanecen sellados en sus Estelas. Al derrotar al activo, entra en recarga (`45 s`) y despierta el siguiente. Si no se vence al siguiente antes de `45 s`, el anterior se reactiva al `50 %` de vida.
* **Puma Ancestral (jefe final):** entidad **Grande (no derribable)** que concentra el poder de los tres planos. Combina ataques propios (*zarpazo doble*, *salto depredador* con onda expansiva y *rugido* invocador) con habilidades heredadas de los dioses que no fueron purificados a tiempo (ondas sísmicas, veneno, fuego/hielo/huracanes y rayos telegrafiados). Purificar a los 3 dioses a tiempo lo debilita al `60 %` de HP; si el Lanzón llega al `100 %`, nace con todo su arsenal al `100 %`.

---

## 6. Estructura del proyecto

```text
Grafica-GameJam/
├── DESIGN.md                  # Este documento de diseño y arquitectura
├── requirements.txt           # Dependencias base (pygame, PyOpenGL, numpy)
├── main.py                    # Punto de entrada y bucle de estados
├── assets/
│   ├── models/                # Modelos low-poly .obj (arena, monolitos, personajes, puma)
│   ├── textures/              # Texturas PNG ligeras (256x256 / 512x512)
│   └── audio/                 # Efectos y música (pygame.mixer)
└── src/
    ├── engine/                # Motor OpenGL 3.30 core (evolución de glApp)
    │   ├── app.py             # Ventana PyGame + contexto OpenGL + delta time
    │   ├── camera.py          # Cámara orbital en 3.ª persona + modo cinemática
    │   ├── mesh.py            # VAO/VBO, instanciación ligera y carga .obj
    │   ├── shader.py          # Compilación GLSL y gestión de uniformes
    │   ├── texture.py         # Carga de texturas PNG/JPG a GPU
    │   ├── math3d.py          # Matrices MVP, rotaciones y colisiones AABB/altura
    │   └── hud.py             # Renderizado de HUD 2D legible sobre OpenGL
    ├── shaders/               # Archivos .vert y .frag (Blinn-Phong + emisivo + tinte)
    └── game/                  # Lógica del juego desacoplada del render
        ├── constants.py       # Balance, tiempos, costos de EE y regiones
        ├── states.py          # Menú/selección, cinemática 6s, combate, victoria/derrota
        ├── player.py          # Chaski, combos, guardia, salto, arma secundaria, Modo Inti
        ├── arena.py           # Terrazas, plataformas, coberturas y canales de agua
        ├── creatures.py       # IA de criaturas sanas y corruptas
        └── bosses.py          # Rotación de los 3 dioses, fardos y Puma Ancestral
```
