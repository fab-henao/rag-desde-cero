# Respuesta de referencia · Proyecto final

> Esta es una respuesta modelo con un tema de ejemplo (**el club de ciclismo "Pedal Austral"**, inventado para esta referencia). Los números de las secciones 2-4 son **ilustrativos**: los tuyos serán distintos porque tus documentos y preguntas son otros. Lo que importa es la **estructura**: medir, explicar los fallos y decidir con evidencia.
>
> Al final hay una sección de **calibración** con números reales medidos sobre el corpus de Nébula Café, para que compares con los tuyos.

## 1. Tema y documentos

**Tema:** asistente para los socios del club de ciclismo "Pedal Austral", donde participo. Cada temporada se repiten las mismas preguntas en el grupo de mensajería (cuotas, rutas, seguro, préstamo de bicicletas), así que un asistente sobre los documentos oficiales ahorra tiempo a la directiva.

| Documento | Formato | Tamaño aprox. | Trozos (600/100) |
|---|---|---|---|
| reglamento_club.pdf | PDF (texto, 6 páginas) | 14.000 caracteres | 28 |
| calendario_rutas_2026.md | Markdown con tabla | 4.500 caracteres | 9 |
| seguro_y_emergencias.md | Markdown | 3.200 caracteres | 7 |
| prestamo_bicicletas.txt | Texto plano | 2.100 caracteres | 4 |
| preguntas_frecuentes_socios.md | Markdown | 3.800 caracteres | 10 |

Total: 5 documentos, 58 trozos, colección `n6_proyecto`.

**Debería responder:** cuotas y plazos de pago, requisitos para cada ruta, qué cubre el seguro y a quién llamar, reglas del préstamo de bicicletas, sanciones del reglamento.
**Queda fuera:** consejos de mecánica general, clima del día, resultados de carreras (no están en los documentos). Para eso el asistente debe decir "No lo encuentro en los documentos."

## 2. Mi set de evaluación (10 preguntas)

| id | Tipo | Pregunta | Fuente | debe_contener |
|---|---|---|---|---|
| m01 | dato exacto | ¿Cuánto es la cuota mensual de socio? | reglamento_club.pdf | $15.000 |
| m02 | dato exacto | ¿Qué número llamo si tengo un accidente en ruta? | seguro_y_emergencias.md | +56 9 4455 1200 |
| m03 | dato exacto | ¿Cuántos kilómetros tiene la ruta Cuesta Las Chilcas? | calendario_rutas_2026.md | 86 km |
| m04 | paráfrasis | ¿Qué pasa si no pago a tiempo? | reglamento_club.pdf | suspensión temporal |
| m05 | paráfrasis | ¿Me pueden prestar una bici si no tengo? | prestamo_bicicletas.txt | préstamo de bicicletas |
| m06 | paráfrasis | ¿Es obligatorio el casco? | reglamento_club.pdf | uso obligatorio de casco |
| m07 | seguimiento | (historial: préstamo de bicicletas) "¿Y por cuántos días?" | prestamo_bicicletas.txt | máximo 3 días |
| m08 | seguimiento | (historial: ruta Cuesta Las Chilcas) "¿Y qué nivel se necesita?" | calendario_rutas_2026.md | nivel avanzado |
| m09 | dato exacto | ¿Qué cubre el seguro en caso de robo de la bicicleta? | seguro_y_emergencias.md | no cubre robo |
| m10 | fuera de dominio | ¿Quién ganó el Tour de Francia 2024? | — | — |

## 3. Resultados de hit@k

Medido con la lección 7: 7 preguntas evaluables sin historial (m01-m06 y m09). Las 2 de seguimiento (m07, m08) se evalúan aparte, con y sin reformular, y la m10 es fuera de dominio.

| Configuración | hit@1 | hit@3 | hit@5 |
|---|---|---|---|
| Semántica, trozos 600/100 | 5/7 (71 %) | 6/7 (86 %) | 7/7 (100 %) |
| Híbrida, trozos 600/100 | 6/7 (86 %) | 7/7 (100 %) | 7/7 (100 %) |
| Semántica, trozos 300/75 | 4/7 (57 %) | 6/7 (86 %) | 6/7 (86 %) |
| Semántica, trozos 1200/100 | 5/7 (71 %) | 6/7 (86 %) | 7/7 (100 %) |

**Preguntas de seguimiento (hit@3):** sin reformular 0/2; reformulando 2/2. La m07 se reformuló como "¿Por cuántos días se pueden pedir prestadas las bicicletas del club?".

**Análisis de fallos:**

- **m02 (teléfono de emergencias)** falla en semántica (posición 5) y acierta con híbrida (posición 1): el número `+56 9 4455 1200` es un dato exacto que la búsqueda por palabras clave encuentra mejor; el embedding de "¿qué número llamo?" se parece más a otros trozos que hablan de "llamar a la directiva".
- **m03 (kilómetros de la ruta)** falla con trozos de 300: la tabla del calendario quedó partida y el nombre de la ruta quedó en un trozo y los kilómetros en otro.
- **m09 (robo)** aparece en posición 2: el trozo dice "no cubre robo", pero el trozo con "cobertura" (palabra de la pregunta) gana el primer lugar. No es grave con k ≥ 3.

**Prueba de respuestas (paso 7)** con la configuración final: 8 de 10 respuestas correctas y con cita; 1 respuesta incompleta (m08: dijo "nivel intermedio o avanzado", mezclando dos rutas); m10 respondió correctamente "No lo encuentro en los documentos.". Ninguna inventó cifras.

## 4. Decisiones de diseño

**Registro de decisiones** (ordenado de la más cara a la más barata de revertir):

| Decisión | Elegí | Alternativa descartada | Evidencia | Costo de revertirla |
|---|---|---|---|---|
| Modelo de embeddings / dimensión | `bge-m3`, 1024 dims | `nomic-embed-text`, 768 dims | Con la prueba de regresión de la lección 7 sobre Nébula Café, nomic (con sus prefijos) dio hit@3 = 63 % vs 100 % de bge-m3; mis documentos están en español y bge-m3 es multilingüe. | **Muy alto**: recalcular los 58 embeddings y re-indexar; con miles de documentos, horas. Guardo modelo + digest en el payload para no mezclar. |
| Métrica de distancia | Coseno | Producto punto | No medido: Ollama entrega vectores de norma 1, así que coseno y producto punto ordenan igual. | **Alto**: la métrica se fija al crear la colección → colección nueva y re-indexar. |
| Cuantización | Ninguna (float32) | int8 escalar | Calculado: 58 × 1024 × 4 bytes ≈ 0,24 MB. No hay problema de memoria que justifique perder precisión. | Medio: se puede activar después en la colección, pero hay que volver a medir hit@k. |
| Troceado | 600 / 100 | 300 / 75 y 1200 / 100 | Con 300, hit@1 bajó de 71 % a 57 % (la tabla del calendario se partía); con 1200, igual hit@k y prompts más largos (~1 s más por respuesta). | Medio: re-trocear y re-indexar (mismo modelo). |
| k | 3 | 1 y 5 | Con híbrida hit@3 = 100 %; k = 5 no sumó aciertos y alargó el prompt; k = 1 deja fuera la m09. | Bajo: un parámetro, sin re-indexar. |
| Búsqueda híbrida | Sí | Solo semántica | hit@1 71 % → 86 % y hit@3 86 % → 100 % (sobre todo teléfonos y montos). | Bajo: un interruptor en la barra lateral. |
| Reranking | No | Cross-encoder | No medido: no tengo un reranker local en Ollama y hit@3 ya es 100 %; agregaría latencia sin beneficio visible en este set. | Bajo: se agrega como un paso extra después de buscar. |
| Umbral de score | No (lo decide el prompt) | Umbral ≈ 0,45 para responder "no lo sé" sin llamar al LLM | La m10 obtuvo 0,41 y la pregunta del tema con menor score, 0,52: hay brecha, pero con 1 sola pregunta fuera de dominio es poca evidencia. | Bajo: un número en el código; lo activaré cuando tenga 5+ preguntas fuera de dominio. |
| LLM | `gemma3:4b` | `llama3.1:8b` | Probé 5 preguntas: mismas respuestas correctas (4/5 vs 4/5) y gemma ~2× más rápido en mi PC. | Bajo: se cambia en la barra lateral, sin re-indexar. |

Lo importante del registro: **las dos primeras filas son las caras** (viven en la colección y en cada vector), así que las decidí primero y con más evidencia; las últimas cinco se pueden ajustar cualquier día sin re-indexar.

Detalle de las decisiones con más evidencia:

- **Chunking: 600 caracteres con solapamiento 100.** Con 300, la tabla del calendario se partía (m03 cae del top-5) y hit@1 bajó de 71 % a 57 %. Con 1200 no hubo mejora en hit@k y los trozos metían mucho texto irrelevante en el prompt (respuestas más lentas, ~1 s más por pregunta). 600 es el mejor equilibrio medido.
- **Búsqueda híbrida: sí.** Mejoró hit@1 de 71 % a 86 % y hit@3 de 86 % a 100 %, sobre todo en datos exactos (teléfonos, montos). Mis documentos tienen muchos números y códigos de ruta, a diferencia del corpus de Nébula Café, donde la semántica funcionó mejor (ver calibración).
- **k = 3.** Con híbrida, hit@3 = 100 %: k = 3 asegura el dato en el contexto. k = 5 no aportaba aciertos y alargaba el prompt; k = 1 deja fuera la m09.
- **Prompt:** personalicé la primera línea de `SISTEMA_APP` (en `app/logica.py`) a "Eres el asistente del club de ciclismo Pedal Austral": con el prompt genérico, a veces respondía "según tus documentos" de forma vaga, y con el nombre del club las respuestas quedaron más naturales. Mantuve la frase exacta de "No lo encuentro en los documentos." porque funcionó con la m10. En el reformulador mantuve el ejemplo *few-shot*: sin él, la m07 y la m08 no se reformulaban.
- **Reformulación activada**, porque sin ella las 2 preguntas de seguimiento fallaban (0/2 → 2/2).

## 5. Limitaciones y próximos pasos

**Limitaciones observadas:**

1. **Tablas en PDF:** `pypdf` extrae las tablas del reglamento como texto desordenado; dos montos de multas quedaron pegados a la columna equivocada.
2. **Modelo pequeño (gemma3:4b):** en la m08 mezcló información de dos rutas que venían en el contexto; también vi que una vez "pegó" el tema anterior a una pregunta que cambiaba de tema.
3. **Latencia:** con reformulación, cada respuesta tarda unos 3-4 s en total (el primer texto aparece a ~1,5 s). Aceptable, pero se nota.
4. **Ingesta por nombre de archivo:** si alguien sube el mismo reglamento con otro nombre, se duplica el contenido.
5. **Set de evaluación chico:** 10 preguntas sirven para comparar configuraciones, pero no dan una medida muy precisa.

**Próximos pasos (por prioridad):**

1. Convertir las tablas del PDF a Markdown a mano (o con una herramienta de extracción de tablas) y re-medir m03 y las multas.
2. Probar un modelo más grande (`gemma3:12b` o `qwen2.5:7b`) solo para la generación y comparar la prueba de respuestas; mantener `gemma3:4b` para reformular (es rápido).
3. Ampliar el set a 25 preguntas con ayuda de socios reales, incluyendo más seguimientos.
4. Detectar duplicados por hash aunque cambie el nombre del archivo.
5. Empaquetar app + Qdrant + Ollama en `docker compose` para que la directiva lo use en el computador del club; más adelante, evaluar LlamaIndex para no mantener el código de ingesta a mano.

---

## Calibración: números reales con Nébula Café

Medidos con la lección 7 y el set `datos/evaluacion.json` (19 preguntas evaluables + 1 fuera de dominio), trozos de 600/100 (40 trozos):

| Configuración | hit@1 | hit@3 | hit@5 |
|---|---|---|---|
| Semántica | 17/19 (89 %) | 19/19 (100 %) | 19/19 (100 %) |
| Híbrida | 13/19 (68 %) | 17/19 (89 %) | 18/19 (95 %) |

Con trozos de 300 la semántica dio hit@1 = 17/19 y con 1200, 18/19 (hit@3 = 100 % en ambos casos).

Lecciones que deja este corpus: **la híbrida no siempre gana**. En Nébula Café la semántica es mejor porque las preguntas son mayormente paráfrasis ("¿En qué fecha nació la empresa?" vs "fue fundada el 14 de marzo de 2019"), y BM25 empuja hacia abajo esos trozos (la e06 queda fuera del top-5 en híbrida). Por eso cada proyecto debe **medir con su propio set**. La pregunta fuera de dominio ("¿Cuál es la capital de Francia?") obtuvo un mejor score coseno de 0,327, frente a un mínimo de 0,444 entre las preguntas del tema: un umbral cercano a 0,40 permitiría decir "no lo sé" sin llamar al LLM (validándolo con más preguntas).

**Cómo se puntuaría esta referencia:** Corpus y alcance 2/2 · Set de evaluación 3/3 · Medición hit@k 3/3 · Decisiones justificadas 4/4 · Limitaciones y próximos pasos 3/3.
