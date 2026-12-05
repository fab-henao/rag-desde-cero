# Caso práctico · Nivel 5 · "¿Qué RAG llevamos a los locales?"

## El escenario

**Rocío Fuentes** es la encargada de innovación de **Nébula Café**. Su equipo armó un asistente RAG para que baristas y encargados resuelvan dudas sin llamar a la oficina: códigos de error de la Vesta 3000, precios, políticas del equipo, preguntas de clientes.

La base de documentos creció: además de los 6 documentos originales, ahora incluye manuales de otras máquinas (molinos, hornos, lavavajillas) con **más de 200 códigos de error** muy parecidos entre sí (E-12, E-21, E-34, E-43, E-47, M-07, H-12...), actas de reuniones y circulares internas.

Antes de llevar el asistente a los 7 locales, Rocío pidió un experimento. Su equipo armó un **conjunto de evaluación de 40 preguntas**:

- **16** de *códigos y nombres propios* ("¿Qué significa E-47?", "¿Quién es Técnica Andes?", "¿Qué código de cliente doy al soporte?").
- **18** en *lenguaje natural* ("¿Con cuánto aviso pido un cambio de turno?", "¿Dónde encuentro la contraseña de internet?").
- **6** *fuera de dominio* ("¿Cuál es el horario de la farmacia de al lado?", "¿Quién ganó el último Mundial?").

Se probaron **tres configuraciones**, todas con **k = 4**. Las respuestas las genera `gemma3:4b` y la fidelidad la puntúa **el mismo `gemma3:4b`** como juez (escala 1 a 5, un solo prompt con rúbrica).

Rocío te pide a ti, como ingeniero/a de RAG, una recomendación por escrito.

## Evidencias

### Tabla 1 · Métricas globales (34 preguntas dentro de dominio)

| Config. | Búsqueda | Chunk (solap.) | hit rate@4 | MRR | precision@4 | Fidelidad media (juez 1-5) | Tokens de contexto por pregunta | Latencia de búsqueda |
|---|---|---|---|---|---|---|---|---|
| **A** | vectorial | 300 (50) | 0.82 (28/34) | 0.66 | 0.31 | 4.1 | ~420 | 120 ms |
| **B** | vectorial | 800 (100) | 0.88 (30/34) | 0.71 | 0.24 | 4.4 | ~1.050 | 125 ms |
| **C** | híbrida (RRF, 20 candidatos por buscador) | 600 (100) | 0.94 (32/34) | 0.80 | 0.29 | 4.5 | ~800 | 160 ms |

### Tabla 2 · hit rate@4 por categoría

| Config. | Códigos y nombres propios (16) | Lenguaje natural (18) |
|---|---|---|
| **A** | 0.69 (11/16) | 0.94 (17/18) |
| **B** | 0.75 (12/16) | 1.00 (18/18) |
| **C** | 1.00 (16/16) | 0.89 (16/18) |

### Tabla 3 · Preguntas fuera de dominio (6)

Se aplicó un umbral de **0.45** sobre el score del mejor trozo: si es menor, el sistema responde "No lo encuentro en los documentos".

| Config. | Rechazadas correctamente | Comentario del equipo |
|---|---|---|
| **A** | 4 de 6 | |
| **B** | 4 de 6 | |
| **C** | 0 de 6 | "Con la híbrida el umbral no funciona: el mejor score nunca pasa de 0.033, así que lo desactivamos." |

### Fallos seleccionados (con los trozos recuperados)

**Fallo 1 · Configuración A** — Pregunta: *"Me salió el E-34 en la Vesta, ¿qué hago?"*

Top 4 recuperados por A (vectorial, chunk 300; con trozos tan chicos, cada trozo de la lista de códigos trae solo uno o dos códigos):
1. `maquina_vesta_3000.md › Códigos de error` (score 0.55): "…**E-47**: Fallo del caudalímetro del grupo 2. Puedes seguir trabajando solo con el grupo 1…"
2. `manual_molino_m2.md › Códigos de error` (0.54): "…**E-43**: Motor del molino sobrecalentado…"
3. `manual_horno_h1.md › Alarmas` (0.53): "…**H-34**: Puerta mal cerrada…"
4. `maquina_vesta_3000.md › Limpieza semanal` (0.51): "Cada domingo se remojan los portafiltros…"

El trozo con *"E-34: Presión de bomba sobre 11 bar. Apaga la máquina y avisa a la persona encargada"* quedó en la posición 9. El asistente respondió: *"Puedes seguir trabajando solo con el grupo 1 y llamar al servicio técnico."*

**Fallo 2 · Configuración C** — Pregunta: *"¿En qué fecha nació la empresa?"*

En la lista vectorial el trozo correcto (*"Nébula Café fue fundada el 14 de marzo de 2019 en el Cerro Alegre de Valparaíso…"*) estaba en la **posición 3**. En la lista BM25 no aparece entre los 20 primeros (no comparte palabras importantes con la pregunta). Top 4 tras la fusión RRF:
1. `actas_2025.md › Reunión de marzo` — "…la empresa revisó la fecha de apertura del local de…"
2. `historia.md › Expansión` — "2021: se abre el segundo local en Viña del Mar…"
3. `circular_07.md` — "…la fecha de pago de las propinas…"
4. `historia.md › Nombre y logo` — "…diseñado por la ilustradora Camila Soto en 2019…"

El asistente respondió: *"No lo encuentro en los documentos."*

**Fallo 3 · Configuración B** — Pregunta: *"¿Cuánto cuesta el Agujero Negro?"*

El trozo recuperado en la **posición 1** (chunk de 800 caracteres) contiene toda la sección de bebidas de autor: *"Café Aurora: … Precio: $3.900. Eclipse: … Precio: $3.600. Polvo de Estrellas: … Precio: $3.700. Agujero Negro: doble espresso con un toque de chocolate amargo 85 %. Precio: $3.200."*

El asistente respondió: *"El Agujero Negro cuesta $3.900 [1]."* El juez le dio **fidelidad 5** ("la respuesta usa información del contexto").

**Fallo 4 · Configuración C** — Pregunta fuera de dominio: *"¿Cuál es el horario de la farmacia de al lado?"*

Top 1 recuperado: `maquina_vesta_3000.md › Servicio técnico` — "…El horario de atención es de lunes a sábado de 8:00 a 20:00." El asistente respondió: *"La farmacia atiende de lunes a sábado de 8:00 a 20:00 [1]."*

### Una nota del equipo

> "Revisamos a mano 10 respuestas al azar. En 2 de ellas el juez dio fidelidad 5 a respuestas con un dato equivocado."

## Tus tareas

1. **Elige una configuración** para llevar a los locales y justifícala con cifras de las tablas. Considera la calidad global, la calidad por categoría y el costo (tokens de contexto y latencia). Di también qué **condición** pondrías antes de lanzarla.
2. **Diagnostica cada uno de los 4 fallos.** Para cada uno indica: ¿es un fallo de **recuperación**, de **generación** o de **falta de umbral / detección de fuera de dominio**? ¿Cuál es la causa técnica? ¿Qué evidencia de los trozos lo muestra? Explica también el comentario del equipo en la Tabla 3.
3. **Propón un plan de mejora medible** con al menos **3 cambios**. Para cada uno: hipótesis, métrica que debería mejorar, cómo lo medirás (experimento A/B con el mismo conjunto, cambiando una sola cosa) y criterio de éxito con un número.
4. **Señala los límites de esta evaluación**: ¿cuánto te fías de estas cifras y por qué? (tamaño del conjunto, el juez, el riesgo de sobreajustar).

## Entregables

Responde en `respuestas/caso.md` (se crea con `uv run curso caso 5`) con estos encabezados:

1. **Configuración elegida**
2. **Diagnóstico de los fallos**
3. **Plan de mejora medible**
4. **Límites de la evaluación**

## Rúbrica (14 puntos)

| Criterio | Puntos | Qué se espera |
|---|---|---|
| Decisión basada en datos | 3 | Eliges una configuración y la justificas con cifras concretas (globales **y** por categoría), considerando tokens de contexto y latencia, y pones condiciones al lanzamiento. |
| Diagnóstico de fallos | 4 | Clasificas los 4 fallos (recuperación / generación / umbral) y explicas la causa técnica con evidencia: códigos parecidos para los embeddings, sinónimos sin palabras en común para BM25, trozo con demasiados precios, score RRF que no es una similitud. |
| Plan de mejora medible | 4 | Al menos 3 cambios con hipótesis, métrica, experimento A/B cambiando una sola variable y criterio de éxito numérico. |
| Pensamiento crítico sobre la evaluación | 3 | Reconoces que una pregunta mueve ~3 puntos de hit rate, los sesgos del juez (autopreferencia, modelo pequeño), la necesidad de revisión humana y el riesgo de sobreajustar al conjunto. |

Cuando termines: `uv run curso caso 5 --evaluar` (te corrige la IA local) o `uv run curso caso 5 --autoevaluar` (te corriges tú comparando con la solución de referencia). Ya sabes, después de este nivel, que un juez pequeño puede equivocarse: si su nota te parece injusta, compárala con la referencia.
