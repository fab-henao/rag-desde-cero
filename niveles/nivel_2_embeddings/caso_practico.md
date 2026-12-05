# Caso práctico · Nivel 2: La mesa de ayuda que confundía "sí" con "no"

## El escenario

**Valentina Ríos** es la encargada de operaciones de **Nébula Café**. La cadena ya tiene 7 locales y 84 empleados, y cada vez llegan más turistas a Valparaíso y Viña del Mar que escriben en **inglés** y **portugués**.

Valentina quiere montar la **"Mesa Nébula"**: un asistente que reciba mensajes de clientes y del equipo, busque el documento interno más parecido (menú, preguntas frecuentes, manual de la Vesta 3000, políticas) y lo muestre. Un practicante armó un prototipo en una tarde usando el modelo de embeddings `nomic-embed-text`, porque era "el más liviano". Antes de seguir, Valentina te pide revisar los números.

### Restricciones del proyecto

- Todo debe correr **en local** en el notebook de la oficina: **8 GB de RAM y sin GPU**. Los mensajes del equipo incluyen datos personales y no pueden salir de la empresa.
- Idiomas: **español** (la mayoría), **inglés** y **portugués**.
- Volumen: unos **2.000 textos** para indexar (trozos de documentos y respuestas tipo) y unos 300 mensajes al día.
- Presupuesto para servicios en la nube: **$0**.

## Evidencia 1 · Matriz de similitud con `bge-m3`

Valentina probó 6 mensajes reales de la última semana con `bge-m3`:

| Id | Mensaje |
|---|---|
| M1 | ¿Se puede ir con mascotas al local? |
| M2 | Quiero mi latte con leche de avena. |
| M3 | Can I bring my dog to the café? |
| M4 | No quiero leche de avena en mi latte. |
| M5 | La Vesta 3000 muestra el código E-47. |
| M6 | La Vesta 3000 muestra el código E-74. |

Similitud coseno (`bge-m3`, redondeada a 2 decimales):

|    | M1 | M2 | M3 | M4 | M5 | M6 |
|----|----|----|----|----|----|----|
| M1 | 1.00 | 0.42 | 0.78 | 0.36 | 0.29 | 0.31 |
| M2 | 0.42 | 1.00 | 0.43 | 0.82 | 0.40 | 0.42 |
| M3 | 0.78 | 0.43 | 1.00 | 0.42 | 0.23 | 0.27 |
| M4 | 0.36 | 0.82 | 0.42 | 1.00 | 0.31 | 0.33 |
| M5 | 0.29 | 0.40 | 0.23 | 0.31 | 1.00 | 0.92 |
| M6 | 0.31 | 0.42 | 0.27 | 0.33 | 0.92 | 1.00 |

Recuerda lo que dice el manual de la Vesta 3000: **E-47** es "Fallo del caudalímetro del grupo 2" (se puede seguir trabajando solo con el grupo 1 y hay que llamar al servicio técnico). El código **E-74 no existe** en el manual.

## Evidencia 2 · La misma matriz con `nomic-embed-text` (el prototipo)

> **Nota sobre prefijos.** El practicante embebió los mensajes **sin** los prefijos que `nomic-embed-text` espera (`search_query: ` / `search_document: `); Ollama no dio ningún aviso. Valentina repitió la prueba poniendo `search_query: ` delante de los 6 mensajes: M1-M3 subió solo de 0.45 a 0.49 (y M1-M2, sin relación, quedó en 0.58), M2-M4 pasó de 0.92 a 0.94 y M5-M6 de 0.94 a 0.96. Los prefijos no arreglan el problema principal de este modelo con el español, pero cualquier comparación justa entre modelos debe usarlos.

|    | M1 | M2 | M3 | M4 | M5 | M6 |
|----|----|----|----|----|----|----|
| M1 | 1.00 | 0.51 | 0.45 | 0.53 | 0.51 | 0.52 |
| M2 | 0.51 | 1.00 | 0.37 | 0.92 | 0.53 | 0.53 |
| M3 | 0.45 | 0.37 | 1.00 | 0.37 | 0.30 | 0.33 |
| M4 | 0.53 | 0.92 | 0.37 | 1.00 | 0.52 | 0.51 |
| M5 | 0.51 | 0.53 | 0.30 | 0.52 | 1.00 | 0.94 |
| M6 | 0.52 | 0.53 | 0.33 | 0.51 | 0.94 | 1.00 |

## Evidencia 3 · Modelos candidatos

| Opción | Modelo | Dimensiones | Idiomas | Tamaño / RAM aprox. | Dónde corre | Costo |
|---|---|---|---|---|---|---|
| A | `bge-m3` (Ollama) | 1024 | multilingüe (+100 idiomas) | ~1,2 GB | local, CPU funciona | $0 |
| B | `nomic-embed-text` (Ollama) | 768 | pensado sobre todo para inglés | ~0,3 GB | local | $0 |
| C | API de embeddings en la nube (genérica) | 3072 | multilingüe | no ocupa RAM local | servidores externos | pago por uso |
| D | Modelo multilingüe "mini" (hipotético) | 384 | multilingüe | ~0,5 GB | local | $0, pero en una prueba interna encontró el documento correcto en 7 de cada 10 preguntas, frente a 9 de cada 10 de `bge-m3` |

## Tus tareas

1. **Lee la matriz de `bge-m3`.** ¿Por qué la diagonal vale 1? ¿Por qué la tabla es simétrica? ¿Cuál es el par de mensajes **distintos** más parecido y cuál el menos parecido (con sus valores)?
2. **Detecta las anomalías.** Hay al menos tres pares que merecen comentario: uno donde el modelo acierta de forma impresionante y dos donde un valor alto es **engañoso**. Para cada uno: qué pasa, por qué pasa (con los conceptos del nivel) y qué consecuencia tendría en la Mesa Nébula. Usa también la Evidencia 2 para comparar los dos modelos.
3. **Elige el modelo de embeddings** para la Mesa Nébula entre las opciones A-D. Justifica con las restricciones (idiomas, RAM, privacidad, costo) y compara con al menos otras dos opciones. Incluye un cálculo de cuánto ocuparían los 2.000 vectores en memoria con el modelo elegido (cada número ocupa 4 bytes en `float32`).
4. **Plan de migración y riesgos.** El prototipo ya tiene los 2.000 textos indexados con `nomic-embed-text`. Explica qué hay que hacer para cambiar de modelo, qué pasaría si solo cambias el modelo de las consultas (¿y si alguien "lo arregla" recortando los vectores a 768?), y propón cómo mitigar las limitaciones que encontraste en la tarea 2 y cómo comprobarías que el cambio realmente mejoró la búsqueda. Considera también que el equipo escribe a menudo mensajes de una sola palabra como *"Constelación"* (la app de turnos), que `bge-m3` arma con las piezas `Con` + `stel` + `ación` y asocia con astronomía.

## Entregables

Escribe tu respuesta en `niveles/nivel_2_embeddings/respuestas/caso.md` (la crea `uv run curso caso 2`) con estos encabezados:

1. **Lectura de la matriz de similitud**
2. **Anomalías detectadas y su causa**
3. **Elección del modelo de embeddings**
4. **Plan de migración y riesgos**

## Cómo se evalúa (rúbrica, 13 puntos)

| Criterio | Qué se evalúa | Puntos |
|---|---|---|
| Lectura de la matriz | Interpretas bien la diagonal, la simetría y los pares más y menos parecidos, citando números concretos. | 3 |
| Detección de anomalías | Identificas la negación (M2-M4), el falso parecido por código (M5-M6) y el sinónimo multilingüe bien capturado (M1-M3), y explicas la causa de cada uno. | 4 |
| Elección del modelo | Tu elección es coherente con las restricciones y la justificas con dimensiones, idiomas, RAM y costo, comparando al menos dos opciones. | 3 |
| Migración y riesgos | Explicas que hay que recalcular **todos** los embeddings (no se mezclan modelos), propones mitigaciones para negación y códigos, y una forma de medir la mejora. | 3 |

Corrige con la IA local: `uv run curso caso 2 --evaluar`, o compárate con la referencia: `uv run curso caso 2 --autoevaluar`.
