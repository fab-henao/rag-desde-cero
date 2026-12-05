# Solución de referencia · Caso práctico del nivel 5

> Hay más de una respuesta válida. Lo que se evalúa es que la decisión esté apoyada en cifras, que cada fallo se explique con su causa técnica, que el plan sea medible y que reconozcas los límites de la evaluación.

## Configuración elegida

**Recomiendo la configuración C (híbrida con RRF, chunk 600, k=4), con condiciones antes de lanzarla.**

Justificación con datos:

- **Mejor calidad global de recuperación:** hit rate@4 de 0.94 (32/34) frente a 0.88 (B) y 0.82 (A); MRR de 0.80 frente a 0.71 y 0.66. No solo encuentra más veces el trozo correcto: lo pone más arriba.
- **Gana justo donde está el riesgo del negocio:** en *códigos y nombres propios* acierta 16/16 (1.00), frente a 12/16 (B) y 11/16 (A). Con más de 200 códigos de error parecidos, una respuesta equivocada sobre un código puede dañar una máquina (confundir E-34, "apaga la máquina", con E-47, "sigue con el grupo 1", es grave). Esa es la ventaja de BM25: tokens raros como `e-34` tienen IDF alto.
- **Costo razonable:** ~800 tokens de contexto por pregunta, menos que B (~1.050). La latencia de búsqueda sube de ~120 a 160 ms: imperceptible frente a lo que tarda el LLM en generar.
- **Su debilidad es conocida y acotada:** baja a 0.89 (16/18) en lenguaje natural, frente a 1.00 de B. Son 2 preguntas; el fallo 2 muestra el mecanismo (BM25 mete ruido cuando no hay palabras en común).

Por qué no las otras: **A** tiene el peor hit rate y falla 5 de 16 preguntas de códigos. **B** es excelente en lenguaje natural, pero falla 4 de 16 códigos y usa más tokens (~1.050 frente a ~800). El fallo 3 (trozo con muchos precios) **no** sirve como argumento contra B: esa sección mide unos 465 caracteres y cabe entera también en un trozo de 600, así que C tiene el mismo riesgo y hay que resolverlo igual (cambio 3 del plan).

**Condiciones para lanzar C:**
1. Reactivar la detección de fuera de dominio, que hoy está **desactivada** (0 de 6). Sin eso, C inventa respuestas como la de la farmacia (fallo 4). El umbral debe aplicarse al **coseno del mejor candidato vectorial** o al puntaje de un reranker, no al puntaje RRF.
2. Mostrar siempre las citas al usuario y, para preguntas de códigos de error, el texto literal del manual.

## Diagnóstico de los fallos

**Fallo 1 (A) · "Me salió el E-34" → fallo de RECUPERACIÓN.**
- Causa: para un modelo de embeddings, "E-34", "E-43", "E-47" y "H-34" son casi lo mismo ("un código de error de una máquina"). Los scores del top 4 están apretadísimos (0.55, 0.54, 0.53, 0.51): el modelo no distingue. El trozo correcto quedó 9.º, fuera de k=4.
- Consecuencia: el LLM respondió fielmente con lo que recibió (lo del E-47). La generación hizo su trabajo; el problema fue que le dieron el trozo equivocado. Y es peligroso: E-34 exige apagar la máquina.
- Por qué C lo resuelve: BM25 compara el token exacto `e-34`, que aparece en muy pocos trozos (IDF alto), y lo sube en la fusión.

**Fallo 2 (C) · "¿En qué fecha nació la empresa?" → fallo de RECUPERACIÓN causado por la FUSIÓN.**
- Causa: la pregunta no comparte palabras importantes con el trozo correcto ("nació la empresa" vs. "fue fundada… Nébula Café"). BM25 no lo encuentra y, peor, trae ruido que sí comparte palabras ("empresa", "fecha": actas y circulares). En RRF, el trozo correcto solo suma por la lista vectorial (posición 3 → 1/63 ≈ 0.0159), mientras que los trozos de ruido que aparecen en ambas listas suman dos términos y lo superan; incluso el 1.º o el 2.º de BM25, aunque estén en una sola lista (1/61 ≈ 0.0164 y 1/62 ≈ 0.0161), quedan por encima. Queda fuera del top 4.
- La respuesta "No lo encuentro" fue correcta dado el contexto (el LLM fue fiel); el fallo está en la búsqueda.
- Evidencia: en la lista vectorial sí estaba (posición 3); la fusión lo hundió. Es el caso típico donde la híbrida pierde frente a la vectorial.

**Fallo 3 (B) · "¿Cuánto cuesta el Agujero Negro?" → fallo de GENERACIÓN (infidelidad), y además fallo del JUEZ.**
- La recuperación fue perfecta: el trozo correcto quedó en la posición 1 (hit y RR = 1).
- Causa: el trozo trae cuatro bebidas con cuatro precios ($3.900, $3.600, $3.700, $3.200). El modelo pequeño confundió el precio del Café Aurora ($3.900, el primero y el más destacado) con el del Agujero Negro ($3.200). Los trozos con muchos datos parecidos aumentan este riesgo. Ojo: la sección entera cabe en un trozo de 600 caracteres, así que C (chunk 600) tiene el mismo problema. Lo que lo resuelve no es elegir entre 600 y 800, sino trocear las listas de precios ítem por ítem (cambio 3 del plan).
- El juez le dio fidelidad 5 porque "usa información del contexto": $3.900 sí aparece en el contexto, pero asociado a otra bebida. Un juez holístico de 4B, el mismo modelo que generó la respuesta (autopreferencia), no verificó la afirmación concreta.
- Evidencia: la métrica de recuperación dice "perfecto" y la respuesta está mal. Por eso recuperación y generación se miden por separado.

**Fallo 4 (C) · "¿Horario de la farmacia de al lado?" → falta de UMBRAL / detección de fuera de dominio.**
- Causa: la búsqueda siempre devuelve k trozos. El trozo de servicio técnico contiene la palabra "horario", y sin un filtro el LLM armó una respuesta inventada mezclando la pregunta con el contexto (además, es un fallo de fidelidad del LLM, que debió decir "No lo encuentro").
- **El comentario de la Tabla 3:** el puntaje RRF no es una similitud. Vale como máximo 2 × 1/(60+1) ≈ 0.033 (si un trozo es 1.º en ambas listas), sin importar si la pregunta tiene relación con los documentos. Un umbral de 0.45 sobre ese puntaje rechaza todo, así que el equipo lo desactivó y quedó sin protección. La solución correcta es aplicar el umbral al **coseno del mejor resultado vectorial** (que sí mide parecido) o al puntaje de un **reranker**.

## Plan de mejora medible

Todos los experimentos usan el **mismo** conjunto de 40 preguntas (congelado), cambian **una sola cosa** respecto de C y se comparan con la tabla de siempre: hit@4, MRR, precision@4, fidelidad y tokens.

| # | Cambio | Hipótesis | Métrica objetivo | Criterio de éxito |
|---|---|---|---|---|
| 1 | **Umbral sobre el coseno del mejor candidato vectorial** dentro de la híbrida, elegido con una tabla de rechazos falsos vs. fugas (probar 0.35 a 0.55) | Recuperamos la detección de fuera de dominio sin rechazar preguntas válidas | Fuera de dominio rechazadas; rechazos falsos dentro de dominio | ≥ 5 de 6 rechazadas y ≤ 1 rechazo falso en las 34 válidas |
| 2 | **Reranking** de los 10 mejores candidatos de la híbrida (cross-encoder `bge-reranker` o el LLM como juez) | El reranker lee pregunta y trozo juntos y rescata casos como el fallo 2 (el correcto estaba en la lista vectorial) | hit@4 en lenguaje natural; MRR global | Lenguaje natural ≥ 17/18, MRR ≥ 0.85, sin bajar códigos de 16/16, latencia total < 2 s |
| 3 | **Chunks más pequeños para listas de precios y códigos** (un ítem por trozo con encabezado contextual), manteniendo 600 en el resto | Menos datos parecidos por trozo = menos confusiones de generación (fallo 3) y mejor precision | Fidelidad verificada a mano; precision@4 | 0 errores de precio en 10 preguntas de precios revisadas a mano; precision@4 ≥ 0.35 |
| 4 | **Juez v2**: fidelidad por afirmaciones (SI/NO frase a frase), con un modelo distinto al generador (p. ej. `llama3.1:8b`), y una comprobación automática de cifras | Un juez con preguntas pequeñas y sin autopreferencia detecta errores como el del fallo 3 | Concordancia del juez con la revisión humana | El juez coincide con la revisión humana en ≥ 9 de 10 respuestas revisadas |
| 5 | **Ampliar el conjunto de evaluación** a ~100 preguntas (más casos de códigos parecidos, coloquiales y fuera de dominio cercanos) y reservar 20 como conjunto de prueba final | Con más preguntas, las diferencias de 1-2 preguntas dejan de decidir | Intervalo de cambio por pregunta | Una pregunta pasa a valer ~1 punto de hit rate en vez de ~3 |

Orden sugerido: 1 (bloquea el lanzamiento) → 4 (sin un juez confiable no podemos medir bien la generación) → 2 → 3 → 5 en paralelo.

## Límites de la evaluación

- **Conjunto pequeño:** con 34 preguntas dentro de dominio, una pregunta vale 1/34 ≈ 0.029 (casi 3 puntos de hit rate). La diferencia global entre B y C son 2 preguntas; la diferencia por categoría (16/16 vs. 12/16 en códigos) es más clara y además tiene una explicación técnica, por eso confío más en ella. En lenguaje natural (18 vs. 16 de 18) también son solo 2 preguntas.
- **El juez no es confiable todavía:** es el mismo `gemma3:4b` que genera (autopreferencia), usa un único prompt holístico y el propio equipo encontró 2 errores en 10 revisiones (20 %). Las fidelidades 4.1 / 4.4 / 4.5 no permiten distinguir configuraciones; el fallo 3 muestra que puede dar 5 a una respuesta con el precio equivocado.
- **Las preguntas fuera de dominio son solo 6:** no sabemos cómo se comporta el sistema con preguntas "cercanas" (que mencionan lugares o temas de la empresa).
- **Riesgo de sobreajuste:** si ajustamos umbral, chunk y k mirando estas mismas 40 preguntas, podemos terminar con una configuración que "memoriza" el conjunto. Hay que confirmar con preguntas nuevas (reservadas) y con preguntas reales de los locales después del lanzamiento.
- **Métrica de relevancia automática:** "contiene el fragmento esperado" puede dar falsos positivos (el fragmento aparece en un trozo que no responde) o falsos negativos (el trozo responde con otras palabras). Conviene revisar a mano una muestra de los aciertos y fallos.
- **Falta medir la experiencia completa:** latencia total (búsqueda + reranking + generación) y la satisfacción de los baristas en un piloto en 1 o 2 locales antes de los 7.
