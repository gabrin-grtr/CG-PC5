# Prioridades de las siguientes iteraciones

Una vez validado el bucle jugable en el MVP, el desarrollo avanza en dos iteraciones enfocadas en profundidad mecánica, identidad cultural y entrega final para el **viernes 11 de diciembre**.

---

## Iteración 2 — Mecánicas completas, rotación de dioses y línea gráfica

### Prioridad alta (jugabilidad núcleo)
1. **Rotación completa de los tres dioses:**
   * **1.º *Kay Pacha* (Vivos):** consolidar golpes pesados y ondas sísmicas.
   * **2.º *Uku Pacha* (Muerte — tirador ritual de obsidiana):** maldición mágica a distancia (rompe guardia y derriba de cerca) + nube de veneno defensiva no bloqueable.
   * **3.º *Hanan Pacha* (Cielo):** vuelo sobre la arena, ataques sostenidos en área media (fuego, hielo, huracanes) y rayos inmediatos telegrafiados previamente en el suelo.
   * Temporizador de `45 s` de reactivación de dioses derrotados y herencia de habilidades en el **Puma Ancestral**.
2. **Las cuatro regiones y sinergias:**
   * Implementar los 4 *Chaskis* (*Mar*, *Costa*, *Sierra*, *Selva*) con propiedades físicas, animaciones y ataques propios.
   * Activar sinergias combinadas (por ejemplo, limpieza de veneno con *Mar*, ralentización, ruptura y daño en área).
3. **Trío de criaturas sanas y selección previa:**
   * Completar **Cóndor Espiritual** (aéreo/distancia) y **Colibrí Sagrado** (soporte curativo), además del selector de trío (`1`, `2`, `3`) antes de entrar.
4. **Mecánicas tácticas avanzadas:**
   * Sistema de **derribo (*knockdown*)** diferenciado por tamaño (normales vs. grandes).
   * **Modo Inti (`R`)**, llaves/remates, doble `W` (*dash*) y ataque aéreo en salto.

### Prioridad media (cultura y ambientación)
5. **Cinemática exprés (`6 s`):** recorrido de cámara sobre la arena y activación de los tres monolitos (saltable con `Espacio`).
6. **Elementos culturales interactivos:** **Cabezas Clavas** reactivas al color del dios activo, **Estelas Raimondi**, **Fardos Funerarios** destructibles, **Tumi** y **Reliquia de Trepanación**, además de diferenciar canales de agua sanadora vs. contaminada.

---

## Iteración 3 — Multijugador, pulido y entrega oficial

1. **Sala de espera (1 a 4 jugadores) y escalamiento:**
   * *Lobby* para elegir región y trío de criaturas.
   * Sincronización cliente-servidor ligera en Python + escalamiento automático de cantidad de criaturas y HP de jefes según el número de jugadores.
2. **Audio y retroalimentación visual:**
   * Efectos de impacto, invocación, alertas de rayos/veneno y música ambiental andina con `pygame.mixer`.
   * Texturas PNG ligeras (`256×256` / `512×512`) y pulido de modelos `.obj`.
3. **Pruebas con jugador externo y empaquetado:**
   * Prueba real con una persona ajena al proyecto para validar que el juego se entienda sin explicaciones previas.
   * Generación de ejecutables ligeros (`PyInstaller` para Linux, Windows y macOS en *GitHub Releases*).
   * Grabación del video *gameplay* demo y preparación de la exposición de `8` minutos.
