# Matriz definitiva de enemigos normales y jefes

Especificación completa de enemigos comunes, élites y jefes del proyecto, alineada con [DESIGN.md](file:///home/gartur/Downloads/Grafica-GameJam/DESIGN.md) y [ABILITY_MATRIX.md](file:///home/gartur/Downloads/Grafica-GameJam/ABILITY_MATRIX.md). Todos los enemigos alimentan al **Lanzón Monolítico** mientras permanecen activos; eliminarlos corta ese flujo y frena el despertar al `100 %` del **Puma Ancestral**.

---

## 1. Enemigos normales y élites

Cada oleada combina enemigos terrestres, a distancia, voladores y de soporte para obligar al jugador a alternar entre combate cuerpo a cuerpo, arma secundaria (`Q`), salto (`Espacio`) y coberturas.

### Tabla comparativa de atributos base

| Enemigo | Rol y categoría | Movilidad y plano | HP base | Velocidad | Derribable | Aporte al Lanzón |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Murmullo** | Enjambre veloz | Terrestre rápido | `28` | `6,2` | Sí (`1,2 s`) | `+8,0` al llegar (se sacrifica) |
| **Guerrero Corrupto** | Choque cuerpo a cuerpo | Terrestre estándar | `52` | `4,6` | Sí (`1,2 s`) | `+0,3/s` mientras vive |
| **Sacerdote de Ceniza** | Tirador mágico / soporte | Terrestre táctico (mantiene distancia) | `42` | `4,0` | Sí (`1,2 s`) | `+0,4/s` mientras vive |
| ***Ch'iñi* Corrupto** | Hostigador aéreo | **Volador** (`2,2`–`3,5 u` de altura) | `34` | `5,8` | Sí (cae al suelo) | `+0,3/s` mientras vive |
| **Halcón de Obsidiana** | Asesino en picada | **Volador alto** (`4,5 u`) + picada | `46` | `6,8` | Sí (si cae en picada) | `+0,4/s` mientras vive |
| **Escarabajo de Basalto** | Tanque acorazado | Terrestre pesado + embestida | `95` | `3,1` | No (**Grande**) | `+0,5/s` mientras vive |
| **Fardo Funerario** | Invocador de oleada | Estático (anclado al suelo) | `70` | `0,0` | No (estructura) | `+0,6/s` mientras vive |

### Habilidades, ataques y contramedidas por enemigo

| Enemigo | Tipo de ataque y alcance | Comportamiento y habilidades | Debilidad y contramedida |
| :--- | :--- | :--- | :--- |
| **Murmullo** | Cuerpo a cuerpo ligero (`1,7 u`, `5` de daño). | Corre directo hacia el **Lanzón** esquivando combate si es posible; al tocar el monolito explota y lo carga `+8 %`. | Muy frágil (`28 HP`); ideal para interceptar con ataques en área (*Costa*, *Mar*) o tiros rápidos (`Q`). |
| **Guerrero Corrupto** | Cuerpo a cuerpo frontal (`1,8 u`, `11` de daño, cadencia `1,35 s`). | Persigue al jugador o al aliado más cercano; ejecuta estocadas frontales y presiona en grupo. | Bloqueable con guardia frontal (`Shift`); vulnerable a derribo, aturdimiento y sinergias de área. |
| **Sacerdote de Ceniza** | **Lejano** (`10`–`16 u`, proyectil oscuro `12` de daño, cadencia `2,1 s`). | Mantiene distancia y retrocede si el jugador se acerca a `< 6 u`. Cada `7 s` emite un pulso breve que cura `+10 HP` a corruptos cercanos (`4 u`). | Poca vida (`42 HP`); las Estelas y muros bloquean sus proyectiles. Vulnerable a cierre rápido (*doble W* de *Costa*/*Mar*) o francotirador (*Selva*). |
| ***Ch'iñi* Corrupto** | **Aéreo a distancia** (`8`–`13 u`, ráfaga de `2` dardos sónicos de `6` de daño, cadencia `1,9 s`). | Vuela sobre plataformas y canales ignorando obstáculos bajos del suelo; orbita al jugador mientras dispara. | Inalcanzable con barridos rasantes; requiere arma secundaria (`Q`), salto previo (`Espacio + clic`) o maldición fijada de *Mar*. |
| **Halcón de Obsidiana** | **Aéreo en picada** (telegrafiado `0,6 s`, impacto `16` de daño en radio `2,0 u`). | Sobrevuela en círculos a `4,5 u`. Al fijar objetivo brilla en carmesí `0,6 s` y desciende en diagonal veloz. | Si falla la picada o recibe un disparo (`Q`) durante el descenso, queda expuesto en tierra `0,8 s` para castigo cuerpo a cuerpo. |
| **Escarabajo de Basalto** | Cuerpo a cuerpo pesado (`2,2 u`, `16` de daño) + **embestida lineal** (`8 u`, `20` de daño + derribo). | Su caparazón frontal reduce `60 %` el daño básico frontal. Cada `5,5 s` raspa el suelo (`0,7 s` de aviso) y embiste en línea recta. | Atacar por los flancos/espalda, usar ruptura de postura (*Sierra*), explosiones de *Mar* o esquivar lateralmente para que choque contra un muro (`1,5 s` aturdido). |
| **Fardo Funerario** | Pulso tóxico cercano (`3,0 u`, `8` de daño, no bloqueable, cada `4,5 s`). | Aparece en bordes de la arena e invoca `2` *Murmullos* cada `8 s` hasta ser destruido. | Prioridad táctica; no persigue al jugador y cae rápido ante foco sostenido a distancia o combos completos. |

---

## 2. Jefes principales (dioses en rotación y jefe final)

Todos los jefes pertenecen a la categoría **Grande (inmunes al derribo)**. Los tres dioses siguen una **rotación fija** (*Kay Pacha* -> *Uku Pacha* -> *Hanan Pacha*): solo `1` dios está activo a la vez mientras los otros permanecen sellados en sus Estelas. Al derrotar a un dios entra en recarga de `45 s`; si no se derrota al siguiente dentro de ese plazo, el anterior se reactiva al `50 %` de vida.

### Tabla comparativa de jefes

| Jefe | Plano y orden | Movilidad | HP base | Velocidad | Fortaleza principal |
| :--- | :--- | :--- | :---: | :---: | :--- |
| ***Kay Pacha*** *(Dios de los Vivos)* | 1.º dios (tierra) | Terrestre pesado | `420` | `4,0` | Control de área amplio (`12,5 u`), salto aplastante y ondas sísmicas. |
| ***Uku Pacha*** *(Dios de la Muerte)* | 2.º dios (inframundo) | Terrestre ágil + paso sombrío | `360` | `4,6` | Presión a distancia (`20` daño) y nube tóxica volumétrica (`6,8 u`). |
| ***Hanan Pacha*** *(Dios del Cielo)* | 3.º dios (cielo) | **Vuelo dinámico en `3` alturas** | `380` | `6,0` | Órbita aérea, bajada rasante y rayos telegrafiados amplios (`5,6 u`). |
| **Puma Ancestral** | Jefe final (Lanzón) | Terrestre veloz + **saltos aéreos** | `460` (debilitado) / `620` (`100 %`) | `6,2` | Combina ataques propios de depredador con poderes heredados de dioses no purificados. |

### Arsenal detallado de cada jefe

#### 1. *Kay Pacha* — Dios de los Vivos *(Terrestre / cuerpo a cuerpo)*
* **Golpe telúrico y ruptura alternada:** alterna golpes frontales bloqueables (`18` de daño) con golpes cargados lentos (`1,0 s` de aviso) que **rompen la guardia (`Shift`)** (`24` de daño).
* **Onda sísmica radial:** telegrafía `1,05 s`; expande un anillo por el suelo hasta `12,5 u` (`22` de daño, no bloqueable). Se esquiva **saltando con `Espacio`**.
* **Salto aplastante:** si el objetivo se aleja más de `10 u`, telegrafía `0,85 s` con marcador en el suelo y salta hacia su posición con impacto en área (`4,0 u`, `20` de daño).
* **Contramedida:** lento al girar tras fallar el salto; usar plataformas elevadas y castigar por la espalda.

#### 2. *Uku Pacha* — Dios de la Muerte *(Lejano / maldición y veneno)*
* **Descarga de maldición alternada (tirador ritual de obsidiana):** alterna disparos rápidos bloqueables (`14` de daño) con descargas pesadas lentas (`0,95 s` de aviso, `22` de daño) que **rompen guardia** y derriban si impactan a menos de `6 u`.
* **Ulti — Doble radio de veneno y paso sombrío (solo acorralado, *cooldown* `16 s`):** al sentirse acorralado (`<= 4,5 u` o `<= 7,0 u` con `<= 50 %` HP), libera dos radios alrededor suyo y ejecuta un **paso sombrío hacia atrás (`7 u`)**:
  * **1.º radio (`6,8 u`, persistente `4,5 s`):** nube volumétrica nociva (`8/s` dentro en pulsos discretos) que además mantiene el efecto temporal de veneno; los *Murmullos* cercanos aceleran.
  * **2.º radio (`12,5 u`, instantáneo):** onda tóxica de un solo uso que aplica el estado temporal de veneno (`2,5 s`, `2,2` por pulso cada `0,85 s`) a quienes estén dentro en ese instante.
* **Paso sombrío:** cada `7 s`, si recibe presión continua cuerpo a cuerpo, se desliza hacia atrás `8 u` dejando un charco venenoso en su posición anterior.
* **Contramedida:** usar muros de **Cabezas Clavas** y **Estelas** para cortar línea de visión; **Mar** limpia sus charcos de veneno con *Oleaje Purificador* o su ataque aéreo.

#### 3. *Hanan Pacha* — Dios del Cielo *(Volador / elemental y rayos)*
* **Vuelo dinámico en tres alturas:** alterna en órbita dinámica entre **bajada rasante** (`0,25 u`, accesible cuerpo a cuerpo), **flote medio** (`2,6 u`, alcanzable en salto) y **flote alto** (`5,6 u`, fuera del alcance de salto).
* **Rotación elemental:** sus proyectiles alternan **fuego** (deja zona breve de quemadura rápida cada `0,35 s`), **hielo** (ralentiza `40 %` por `2,5 s`) y **huracán** (empuje fuerte).
* **Rayos escalonados en flote alto:** en flote alto descarga hasta `3` rayos telegrafiados desfasados `0,35 s` (`5,6 u`, `24` de daño, no bloqueables).
* **Ventana de castigo:** al acumular `45` de daño a distancia, cae al suelo `2,6 s` con brillo dorado vulnerable (inmunidad `8 s` tras recuperarse).

#### 4. Puma Ancestral — Jefe final *(Híbrido / depredador)*
* **Zarpazo doble con pausa de castigo:** cadena de `2` cortes frontales (`14` + `16` de daño) seguida de una pausa de recuperación de `0,7 s` para contraatacar.
* **Salto depredador:** si el objetivo se aleja `> 10 u`, marca su punto de aterrizaje (`0,85 s` de aviso) y cae con onda expansiva (`5,5 u`).
* **Rugido del Lanzón:** empuja en radio medio (`5,0 u`) e invoca `2` *Murmullos* cada `12 s`.
* **Herencia de los tres planos:**
  * Si **Kay Pacha** no fue purificado a tiempo: añade **onda sísmica radial** (`7,5 u`).
  * Si **Uku Pacha** no fue purificado a tiempo: deja **charcos de veneno** al aterrizar del salto depredador.
  * Si **Hanan Pacha** no fue purificado a tiempo: invoca **rayos telegrafiados** durante el combate.
  * **Estado debilitado (`60 %` HP):** si los tres dioses cayeron dentro de la rotación, nace con `190 HP` (en lugar de `260 HP`) y sin poderes heredados.

---

## 3. Reglas de escalamiento (1 a 4 jugadores)

| Parámetro | 1 jugador | 2 jugadores | 3 jugadores | 4 jugadores |
| :--- | :---: | :---: | :---: | :---: |
| **Multiplicador de HP de jefes** | `1,0×` | `1,6×` | `2,2×` | `2,8×` |
| **Máximo de enemigos normales simultáneos** | `7` | `10` | `13` | `16` |
| **Intervalo entre oleadas** | `7,0 s` | `5,8 s` | `4,8 s` | `4,0 s` |
| **Aporte al Lanzón por enemigo** | `1,0×` | `1,15×` | `1,30×` | `1,45×` |
