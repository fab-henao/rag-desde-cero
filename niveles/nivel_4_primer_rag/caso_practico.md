# Caso práctico · Nivel 4 — "Orión responde mal sobre la Vesta 3000"

## El escenario

Valentina Muñoz es jefa de operaciones de **Nébula Café**. Hace un mes el equipo
de tecnología instaló **Orión**, un asistente interno con RAG para que los
baristas consulten el manual de la máquina espresso **Vesta 3000** desde la
tablet de la barra.

Esta semana llegaron quejas:

- "Orión me dijo que apagara la máquina por un E-47 y perdimos media mañana con
  un solo grupo apagado... ¡y en el manual dice que se puede seguir con el grupo 1!"
- "Me dio un teléfono del servicio técnico que no existe."
- "Dos locales se bloquearon con el error E-58 porque nadie descalcificó la caldera.
  Le habíamos preguntado a Orión por la limpieza a fondo y nunca lo mencionó."

Valentina te pide un diagnóstico antes de la reunión del viernes: **¿qué está
fallando, la búsqueda o la redacción?** y **¿qué hay que cambiar?**

## Cómo está construido Orión

| Pieza | Configuración actual |
|---|---|
| Documentos | los 6 archivos de `datos/documentos/` (el manual es `maquina_vesta_3000.md`) |
| Chunking | cortes fijos **cada 120 caracteres**, sin solapamiento, sin encabezado contextual (se corta aunque sea a mitad de palabra) |
| Embeddings | `bge-m3` |
| Recuperación | top-**k = 2**, sin umbral de score |
| Prompt de sistema | `Eres un asistente amable de Nébula Café. Usa el contexto para ayudar al usuario.` |
| Contexto | los trozos se pegan uno tras otro, **sin numerar** y sin fuente |
| Temperatura | 0.8 |

## Las evidencias: 5 trazas reales

Cada traza muestra la pregunta, los trozos que recibió el LLM (con su score) y la
respuesta. Los trozos se muestran tal cual, con sus cortes. Al final de algunas
trazas, el equipo agregó el puesto en que habría aparecido el trozo que faltaba.

### Traza 1

**Pregunta:** ¿Qué significa el error E-47?

| # | score | fuente | texto del trozo |
|---|---|---|---|
| 1 | 0.51 | maquina_vesta_3000.md | `a la máquina y avisa a la persona encargada; no la uses hasta que la revise un técnico.\n- **E-47**: Fallo del caudalímet` |
| 2 | 0.46 | maquina_vesta_3000.md | `nte.\n\n## Códigos de error\n\n- **E-12**: Temperatura de caldera baja. Espera 10 minutos sin usar la máquina; si el error p` |

**Respuesta de Orión:** "El error E-47 indica un fallo del caudalímetro. Apaga la
máquina y avisa a la persona encargada; no la uses hasta que la revise un técnico."

*Nota del equipo:* el trozo `ro del grupo 2. Puedes seguir trabajando solo con el grupo 1 y debes llamar al servicio técnico.\n- **E-58**: Bloqueo por` quedó en el puesto 3 (score 0.43).

### Traza 2

**Pregunta:** ¿Cuánto tiempo debe durar la extracción de un espresso?

| # | score | fuente | texto del trozo |
|---|---|---|---|
| 1 | 0.65 | maquina_vesta_3000.md | `n la taza.\n- Tiempo de extracción: entre 27 y 30 segundos.\n- Temperatura del agua: 93 °C.\n\nSi la extracción dura menos d` |
| 2 | 0.62 | politicas_empleados.md | `oda persona nueva pasa por el "Programa Telescopio", una capacitación de 3 semanas que cubre preparación de espresso, te` |

**Respuesta de Orión:** "Un buen espresso se extrae en unos 25 a 30 segundos.
Si sale más rápido, muele más fino."

### Traza 3

**Pregunta:** ¿Cuál es el teléfono de Técnica Andes?

| # | score | fuente | texto del trozo |
|---|---|---|---|
| 1 | 0.69 | maquina_vesta_3000.md | ` caldera.\n\n## Servicio técnico\n\nEl servicio técnico es "Técnica Andes". Al llamar, indica el código de cliente NB-2207 y` |
| 2 | 0.50 | maquina_vesta_3000.md | ` el número de serie que aparece en la placa trasera de la máquina. El horario de atención es de lunes a sábado de 8:00 a` |

**Respuesta de Orión:** "Puedes llamar a Técnica Andes al +56 2 2345 6789, de
lunes a sábado de 8:00 a 20:00. Recuerda indicar el código de cliente NB-2207."

*Nota del equipo:* ningún documento contiene un teléfono de Técnica Andes.

### Traza 4

**Pregunta:** ¿Cada cuánto se hace la limpieza profunda de la máquina?

| # | score | fuente | texto del trozo |
|---|---|---|---|
| 1 | 0.60 | maquina_vesta_3000.md | `nto más grueso.\n\n## Limpieza diaria\n\nAl cierre de cada día se hace un retrolavado (backflush) de ambos grupos con una cu` |
| 2 | 0.57 | maquina_vesta_3000.md | `úmedo después de cada uso.\n\n## Limpieza semanal\n\nCada domingo se remojan los portafiltros y las canastillas durante 20 m` |

**Respuesta de Orión:** "La limpieza de la máquina se hace al cierre de cada día con
un retrolavado de ambos grupos, y cada domingo se remojan los portafiltros y las canastillas."

*Nota del equipo:* el trozo `inutos en agua caliente con detergente. Una vez al mes se descalcifica la caldera siguiendo el procedimiento del fabrica` quedó en el puesto 4 (score 0.55).

### Traza 5

**Pregunta:** ¿Qué código de cliente doy al llamar al servicio técnico?

| # | score | fuente | texto del trozo |
|---|---|---|---|
| 1 | 0.64 | maquina_vesta_3000.md | ` caldera.\n\n## Servicio técnico\n\nEl servicio técnico es "Técnica Andes". Al llamar, indica el código de cliente NB-2207 y` |
| 2 | 0.61 | maquina_vesta_3000.md | ` el número de serie que aparece en la placa trasera de la máquina. El horario de atención es de lunes a sábado de 8:00 a` |

**Respuesta de Orión:** "Debes indicar el código de cliente NB-2207 y el número de
serie que aparece en la placa trasera de la máquina."

## Tus tareas

1. **Clasifica cada traza** como *fallo de recuperación*, *fallo de generación* o
   *sin fallo*. Usa la pregunta clave del nivel: ¿el dato correcto estaba en los
   trozos que recibió el LLM? Compara con el manual real (`datos/documentos/maquina_vesta_3000.md`).
2. **Explica la causa raíz** de cada fallo con evidencia concreta: qué trozo, qué
   score, qué frase de la respuesta. ¿Qué pieza de la configuración lo provoca?
3. **Propón cambios concretos** (tamaño y estrategia de chunking, solapamiento,
   encabezado contextual, k, umbral, prompt, formato del contexto, temperatura).
   Para cada cambio di qué traza(s) arregla y **ordénalos por prioridad**.
4. **Explica cómo verificarías** que tus cambios funcionan sin romper lo que ya
   funcionaba.

Puedes (¡y conviene!) apoyarte en lo que construiste en el nivel: la colección
`n4_nebula`, `comun.trocear_documentos` y la función de diagnóstico de la lección 5.

## Entregables

Escribe tu respuesta en `respuestas/caso.md` (se crea con `uv run curso caso 4`)
con estos encabezados:

- **Diagnóstico por traza** — una línea por traza: clasificación + evidencia breve.
- **Causas raíz** — qué piezas de la configuración explican los fallos.
- **Cambios propuestos** — lista priorizada; cada cambio con la traza que arregla.
- **Cómo verificarías la mejora** — pasos concretos de comprobación.

## Rúbrica (12 puntos)

| Criterio | Qué se evalúa | Puntos |
|---|---|---|
| Clasificación de fallos | Las 5 trazas bien clasificadas (recuperación / generación / sin fallo), con el criterio "¿el dato llegó al LLM?" | 4 |
| Evidencia y causa raíz | Evidencia concreta de las trazas y causa de fondo de cada fallo | 3 |
| Propuestas concretas | Cambios específicos, justificados, conectados con cada fallo y priorizados | 3 |
| Plan de verificación | Cómo comprobar la mejora (re-ejecutar trazas, revisar trozos y hechos clave) sin romper lo que funcionaba | 2 |

Para corregirte: `uv run curso caso 4 --evaluar` (la IA local evalúa con la
rúbrica) o `uv run curso caso 4 --autoevaluar` (comparas con la solución de
referencia y te puntúas con honestidad).
