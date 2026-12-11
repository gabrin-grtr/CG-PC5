# Matriz definitiva y balanceada de habilidades

Especificación final implementada y verificada para los cinco perfiles definidos en [CHARACTERS.md](file:///home/gartur/Downloads/Grafica-GameJam/CHARACTERS.md). Los campos marcados con `—` quedan vacíos de forma intencional para preservar el balance y la identidad de cada rol.

---

## 1. Resumen de atributos base

| Personaje | Rol | HP máx. | Velocidad | Fortaleza principal | Debilidad de balance |
| :--- | :--- | :---: | :---: | :--- | :--- |
| ***Wayna*** *(Foráneo)* | Balanceado | `105` | `8,2` | Versátil y especial instantáneo accesible. | Sin picos altos ni marca de sinergia. |
| **Sierra** *(Amaru-Rumi)* | Tanque | `140` | `6,9` | Resistencia, escudo y ruptura. | Lentitud, lanza débil (`Q`) y exposición alta. |
| **Costa** *(Killa)* | Rápido | `80` | `9,8` | Máxima movilidad, carrera `doble W` y combos veloces. | Vida y fuerza por golpe bajas; sufre en choque directo. |
| **Selva** *(Sacha)* | Largo alcance | `85` | `7,8` | Único tirador real de largo alcance y soporte en suelo. | Cuerpo a cuerpo solo para empujar (`6` daño); vida baja. |
| **Mar** *(Yaku)* | Táctico | `92` | `8,2` | Control de zona, esferas de agua con rebote y maldición fijada. | Cuerpo a cuerpo moderado-bajo (`10`); exposición breve tras fijar. |

---

## 2. Matriz definitiva de habilidades

### *Wayna* — Foráneo *(Balanceado)*
| Acción | Forma y alcance | Nivel de daño | Condiciones y limitaciones |
| :--- | :--- | :--- | :--- |
| **Básico (`Clic izq.`)** | Cuerpo a cuerpo frontal (`2,8 u`). | Medio (`13`, combo `1,0× / 1,2× / 1,5×`, horizontal y vertical). | Cadencia `0,34 s`; sin exposición; no aturde. |
| **Especial (`Clic der.`)** | Cono frontal expansivo (`3,5 u`, `0,52 s`), **instantáneo**. | Medio-alto (`22`). | *Cooldown* `2,8 s`. Empuje leve a normales; exposición `0,55 s`. |
| **Secundaria (`Q` — Honda)** | Proyectil parabólico (`gravity = 8,8`, `ttl = 1,65 s`). | Bajo (`8`). | Cadencia `0,52 s`; solo apoyo frente a enemigos lejanos. |
| **Doble avance + `Clic izq.`** | Aventón lineal corto (`3,5 u`). | Bajo (`10`). | No aturde; exposición breve (`0,38 s`, incluye desplazamiento fluido). |
| **Doble avance + `Clic der.`** | Aventón lineal corto (`3,5 u`). | Medio (`18`). | Aturde `0,8 s` a normales; exposición (`0,46 s`). |
| **Salto previo (`Espacio` + clic)** | Corte vertical frontal en salto (`2,6 u`). | Bajo-medio (`12`). | Solo frontal en el aire; breve exposición (`0,25 s`). |

### Sierra (*Amaru-Rumi*) *(Tanque)*
| Acción | Forma y alcance | Nivel de daño | Condiciones y limitaciones |
| :--- | :--- | :--- | :--- |
| **Básico (`Clic izq.`)** | Cuerpo a cuerpo amplio (`3,0 u`). | Muy alto (`19`, ritmo lento). | Cadencia `0,46 s`; sin exposición. |
| **Especial (`Clic der.`)** | Anillo sísmico (`3,8 u`, `0,70 s`) + escudo propio. | Medio-alto (`26`). | **Con armado (`0,55 s`, inmóvil `0 %`)** y sin *cooldown* posterior. **Derriba** normales y **solo da escudo (`20` por `3,5 s`) si conecta con `>= 1` enemigo**; exposición `0,80 s`. |
| **Secundaria (`Q` — Lanza)** | Proyectil balístico pesado (`gravity = 10,0`, `ttl = 1,65 s`). | Bajo (`10`). | Cadencia lenta (`0,90 s`); solo hostigamiento o interrupción puntual. |
| **Doble avance + `Clic izq.`** | Aventón corto pesado (`2,8 u`). | Medio (`14`). | Empuje leve; exposición moderada (`0,42 s`, incluye desplazamiento fluido). |
| **Doble avance + `Clic der.`** | Aventón corto pesado (`2,8 u`). | Alto (`24`). | Rompe guardia y aturde `1,0 s`; exposición (`0,52 s`). |
| **Salto previo (`Espacio` + clic)** | Aplastamiento sísmico radial (`3,0 u`). | Medio (`16`). | Aturde `0,5 s` sin derribar; exposición (`0,35 s`). |

### Costa (*Killa*) *(Rápido)*
| Acción | Forma y alcance | Nivel de daño | Condiciones y limitaciones |
| :--- | :--- | :--- | :--- |
| **Básico (`Clic izq.`)** | Cuerpo a cuerpo corto (`2,4 u`). | Bajo (`9`, muy veloz). | Cadencia `0,24 s`; sin exposición. |
| **Especial (`Clic der.`)** | **Torbellino de Arena** giratorio (`3,8 u`, `0,55 s`), **instantáneo**. | Alto (`26`). | *Cooldown* `2,8 s`. Múltiples cortes con empuje; exposición `0,45 s`. |
| **Secundaria (`Q` — *Warak'a*)** | **Ráfaga en abanico (`3` proyectiles cortos, `gravity = 6,5`, `ttl = 0,62 s`)**. | Muy bajo (`4` por proyectil). | Cadencia `0,48 s`. Solo cobertura cercana o remate. |
| **Doble avance + `Clic izq.`** | Deslizamiento rasante fluido (`5,0 u`). | Bajo-medio (`12`). | Carrera previa `1,38×` en `doble W`; barrido capaz de **derribar** normales; exposición `0,36 s`. |
| **Doble avance + `Clic der.`** | `—` | `—` | *Sin acción ni animación residual.* |
| **Salto previo (`Espacio` + clic)** | Corte aéreo diagonal a `45°` (`2,6 u`). | Bajo (`10`). | Breve exposición (`0,22 s`); no derriba. |

### Selva (*Sacha*) *(Largo alcance)*
| Acción | Forma y alcance | Nivel de daño | Condiciones y limitaciones |
| :--- | :--- | :--- | :--- |
| **Básico (`Clic izq.`)** | Daga corta defensiva (`2,2 u`). | Muy bajo (`6`, empuje fuerte). | Pensada para **abrir espacio y apartar enemigos**; sin exposición. |
| **Especial (`Clic der.`)** | **Semilla arrojadiza (hasta `12 u`) -> *Raíces Vivas* (`4,0 u` radio, `3,0 s`)** + cura condicional (`+6 HP`). | Bajo continuo (`5/s`). | **Con armado (`0,55 s`, inmóvil `0 %`)** y sin *cooldown* posterior. Inmoviliza normales (`2,5 s`) y **solo cura si atrapa `>= 1` enemigo**; exposición `0,80 s`. |
| **Secundaria (`Q` — Cerbatana de chonta)** | `Clic izq.`: dardo rápido corto-medio (`gravity = 1,8`, `ttl = 0,90 s`, `~18 u`). `Clic der.`: **dardo espiritual cargado (`0,62 s`, `ttl = 1,45 s`, `~49 u`)**. | `Clic izq.`: `8`. `Clic der.`: muy alto (`34` completo). | **Único de largo alcance real.** Retícula permanente; el tiro cargado supera ampliamente en daño y alcance al rápido (`0,44 s`), caminando al `42 %`. Recarga inmediata (`0,10 s`) tras soltar. |
| **Doble avance + `Clic izq.`** | `—` | `—` | *Sin ataque de iniciación.* |
| **Doble avance + `Clic der.`** | `—` | `—` | *Sin ataque de iniciación.* |
| **Salto previo (`Espacio` + clic)** | Corte aéreo con daga (en modo `Q`: disparo de cerbatana). | Bajo (`6`, empuje `1,4`). | Empuja en el aire con arma primaria o dispara en caída en modo `Q`. |

### Mar (*Yaku*) *(Táctico / estrategia)*
| Acción | Forma y alcance | Nivel de daño | Condiciones y limitaciones |
| :--- | :--- | :--- | :--- |
| **Básico (`Clic izq.`)** | Barrido medio con báculo (`2,9 u`). | Bajo (`10`). | Cadencia `0,36 s`; sin exposición. |
| **Especial (`Clic der.`)** | **Oleaje Purificador** frontal (`5,5 u`, `0,62 s`). | Medio-alto (`22`). | **Con armado (`0,55 s`, vel. `25 %`)** y sin *cooldown* posterior. Empuja, aturde `0,6 s` y **limpia veneno**; exposición `0,60 s`. |
| **Secundaria (`Q` — Esferas de agua y maldición)** | `Clic izq.`: **esfera de agua viva** (`2` rebotes en suelo y paredes, estalla a `1,35 s` en área `3,2 u`). `Clic der.`: **2 orbes perseguidores (`26 u`)**. | `Clic izq.`: `10` (área). `Clic der.`: `13` × 2. | `Clic izq.` cadencia `0,55 s`. `Clic der.` exige apuntar a una entidad al presionar y **mantener contacto en la mira (`0,68 s`, vel. `42 %`)**; retícula **azul** (cargando), **verde** (lista para soltar), **roja** (sin objetivo o contacto perdido). Breve exposición (`0,22 s`) tras lanzar. |
| **Doble avance + `Clic izq.`** | Pulso rasante lineal (`5,0 u`). | Medio (`16`). | Atraviesa guardia frontal y **derriba** normales; exposición `0,40 s`. |
| **Doble avance + `Clic der.`** | `—` | `—` | *Sin acción ni animación residual.* |
| **Salto previo (`Espacio` + clic)** | Impacto de agua radial al aterrizar (`2,8 u`). | Bajo (`11`). | Empuja levemente (no limpia veneno); exposición (`0,25 s`). |

---

## 3. Almas del Imperio y sinergias balanceadas

En lugar de marcas genéricas, los *Chaskis* imbuyen a los objetivos con las **Almas del Imperio**, cada una con su especificación regional (*Alma de los Andes*, *Alma del Océano*, *Alma del Desierto* y *Alma de los Bosques*).

### Qué son y cómo se activan (sin azar)
* **Qué son:** improntas espirituales temporales (`6,0 s` de duración) visibles como un brillo/aura de color sobre el enemigo o la zona afectada.
* **Cuándo se aplican (determinista, según la acción):**
  * **Ataque básico (`Clic izq.`):** **no aplica** Alma por defecto (salvo durante el **Modo Inti (`R`)**, donde cada golpe la imbuye).
  * **Habilidad especial (`Clic der.`):** aplica siempre el Alma del personaje.
  * **Ataques de compromiso / cargados:** el **3.º golpe de combo**, el **tiro cargado (`Selva`)**, la **maldición fijada (`Mar`)**, el **salto previo** y el **doble avance + `Clic der.`** también aplican el Alma.
  * **Criaturas sanas:** aplican su Alma afín cada `4,0 s` al golpear.
* **Cómo resuenan:** un enemigo conserva **1 Alma activa**. Si recibe un **Alma distinta**, ambas se consumen al instante y detonan la sinergia correspondiente (con `1,5 s` de enfriamiento por objetivo para evitar abusos). Si recibe la **misma Alma**, solo reinicia el temporizador de `6,0 s`.

| Personaje | Alma del Imperio (derivado) | Color visual |
| :--- | :--- | :--- |
| **Sierra** *(Amaru-Rumi)* | **Alma de los Andes** | Ocre / dorado pétreo |
| **Mar** *(Yaku)* | **Alma del Océano** | Turquesa luminoso |
| **Costa** *(Killa)* | **Alma del Desierto** | Ámbar / arena brillante |
| **Selva** *(Sacha)* | **Alma de los Bosques** | Verde esmeralda |
| ***Wayna*** *(Foráneo)* | *Sin Alma fija (neutral)* | `—` |

### Tabla de sinergias entre Almas

| Combinación de Almas | Reacción | Efecto táctico |
| :--- | :--- | :--- |
| **Andes + Océano** *(Sierra + Mar)* | **Presión Glacial** | Ralentiza `40 %` por `4 s` (`20 %` en jefes); facilita acertar golpes pesados de *Sierra*. |
| **Desierto + Bosques** *(Costa + Selva)* | **Torbellino Vivo** | Expande las esporas/raíces en área, causando daño continuo (`10/s` por `3 s`). |
| **Andes + Desierto** *(Sierra + Costa)* | **Impacto Sísmico** | Detona daño extra (`+18`) y **derribo garantizado** a enemigos normales. |
| **Océano + Bosques** *(Mar + Selva)* | **Marea Regeneradora** | Limpia veneno en radio amplio (`5,0 u`) y cura `+15 HP` a aliados sanos cercanos. |
| ***Wayna* (Foráneo)** | *Neutral* | No genera ni bloquea sinergias; diseñado para rendimiento autónomo. |

---

## 4. Reglas transversales de cámara, guardia y estado

* **Cámara, mira y puntería:**
  * Desplazamiento lateral y retroceso mantienen la mirada al frente (retroceso al `65 %`, *strafe* lateral al `90 %`).
  * Libertad vertical de cámara (`-65°` a `+75°`) con acercamiento automático sobre el piso (*spring-arm*) al mirar hacia arriba.
  * Cámara sobre el hombro en modo arrojable (`Q`) y permanente en *Selva*, con convergencia por *raycast* desde la retícula.
* **Guardia (`Shift`):**
  * Al cubrirse **sigue la dirección de la cámara con giro pesado (`3,2 rad/s`)** y no se puede atacar ni cargar habilidades.
  * Anula por completo (`0` de daño) los ataques básicos ligeros frontales (`<= 12`); reduce al `30 %` los ataques básicos medianos o fuertes frontales (`> 12`) aplicando empuje proporcional a su intensidad; los ataques indefendibles (`unblockable` o especiales) aplican daño completo y empuje según el tipo de ataque. No protege de flancos ni espalda.
* **Especiales instantáneos vs. con carga (`Clic der.`):**
  * **Instantáneos (*Costa* y *Wayna*):** disparan al instante con **vulnerabilidad posterior + *cooldown* obligatorio**.
  * **Con carga previa (*Sierra*, *Mar* y *Selva*):** armado de `0,55 s` (cancelable sin costo si se suelta antes), **vulnerabilidad posterior (`0,60 s`–`0,80 s`)** y **sin *cooldown* adicional**.
* **Recuperación de derribo (*knockdown*):** levantamiento automático tras `1,2 s` (`0,5 s` de inmunidad al incorporarse). **Pulsar `Clic izquierdo` repetidamente** acelera el levantamiento (`~0,45 s` por clic) ejecutando un contraataque rápido.
* **Inmunidad de entidades grandes:** los 3 dioses, el Puma Ancestral, el Guardián de Piedra aliado y los bots grandes son inmunes al derribo.
