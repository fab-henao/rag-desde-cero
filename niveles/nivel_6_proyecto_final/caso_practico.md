# Caso práctico · Proyecto final: tu propio "chat con tus documentos"

## El escenario

Durante todo el curso trabajaste para **Nébula Café**. Inés Carvajal, la cofundadora, quedó tan contenta con el asistente que te hace una propuesta:

> "Me encantaría mostrarle esto a otras personas, pero no con nuestro café: con **algo que te importe a ti**. Arma tu propio asistente sobre un tema que conozcas, pruébalo en serio y cuéntame qué decidiste, qué funcionó y qué no. Si me convences, lo usamos como plantilla para otros equipos."

Tu misión es aplicar la app de este nivel (`app/app.py`) a **tus propios documentos**, medir qué tan bien funciona con **tus propias preguntas** y documentar tus decisiones como lo haría un equipo profesional.

⏱️ **Tiempo estimado:** unos 60 minutos (la mayor parte se va en elegir los documentos y escribir tus 10 preguntas; la medición la hace la lección 7 en un par de minutos). Si eliges documentos que ya tienes a mano, terminarás antes.

## Ideas de tema (elige uno que te interese)

- Los apuntes de una materia o curso que estés estudiando.
- El reglamento de tu edificio, club, liga deportiva o comunidad.
- Manuales de aparatos de tu casa (en PDF).
- Tus recetas favoritas o la guía de cuidado de tus plantas.
- La documentación de un proyecto de software tuyo o de tu trabajo (**sin datos sensibles de terceros**).
- Las bases de un concurso, beca o trámite que te toque hacer.

**Requisitos mínimos del corpus:** al menos **4 documentos** (.md, .txt o .pdf) y en total unas **3 páginas** de texto o más. Que tengan datos concretos (números, nombres, fechas, procedimientos), porque son los que mejor ponen a prueba la búsqueda.

> 🔒 Todo corre en tu PC, pero igual: no uses documentos con datos personales de otras personas.

## Lo que tienes que hacer

1. **Prepara tus documentos.** Ponlos en una carpeta (por ejemplo `mis_documentos/`). Si son PDF escaneados (imágenes), no tendrán texto: conviértelos o elige otros.
2. **Indexa y prueba la app.** Arranca `uv run streamlit run app/app.py`, cambia la colección a una propia (por ejemplo `n6_proyecto`), sube tus archivos con el botón de la barra lateral y conversa un rato. Prueba al menos una conversación con preguntas de seguimiento.
3. **Escribe tu set de evaluación (10 preguntas).** Usa la plantilla que genera la lección 7 (`salidas/n6_mi_evaluacion_plantilla.json`) y guárdala como `niveles/nivel_6_proyecto_final/respuestas/mi_evaluacion.json`. Para cada pregunta: `pregunta`, `fuente` esperada, `debe_contener` (fragmento **literal** del documento) y `respuesta_ideal`. Incluye:
   - al menos 3 de **datos exactos** (números, códigos, nombres),
   - al menos 2 **paráfrasis** (palabras distintas a las del documento),
   - al menos 2 de **seguimiento** (con `historial`),
   - al menos 1 **fuera de dominio**.
4. **Mide hit@k.** En la lección 7 cambia `CARPETA_DOCUMENTOS` y `ARCHIVO_EVAL` y ejecútala (lee .md, .txt y .pdf igual que la app). Anota hit@1, hit@3 y hit@5 con búsqueda **semántica** y **híbrida** (una sola ejecución te da ambas). Luego cambia `TAMANO_TROZO` a **otro valor** (300 o 1200), vuelve a ejecutarla y anota los números: así tendrás evidencia para decidir el chunking.
5. **Analiza los fallos.** Para cada pregunta que falló en el top-3, explica por qué crees que falló (vocabulario distinto, dato partido entre trozos, tabla mal leída del PDF, pregunta ambigua…).
6. **Decide la configuración final** con evidencia: tamaño de trozo, k, semántica o híbrida, y si cambiaste algo del prompt (por ejemplo, el `SISTEMA_APP` de `app/logica.py` para tu tema o el ejemplo del reformulador `SISTEMA_REFORMULAR`). Anótalo todo en el **registro de decisiones** del entregable 4, incluidas las decisiones que tomaste "por defecto" (modelo, métrica, cuantización, reranking, umbral, LLM).
7. **Prueba las respuestas** (no solo la búsqueda): haz en la app al menos 5 de tus preguntas (incluida la de fuera de dominio y una de seguimiento) con tu configuración final y anota cuántas respuestas fueron correctas, cuántas inventaron algo y qué hizo con la pregunta fuera de dominio.
8. **Cierra con limitaciones y próximos pasos**, priorizados.

## Entregables

Escribe tu respuesta en `niveles/nivel_6_proyecto_final/respuestas/caso.md` (se crea con `uv run curso caso 6`) con estos encabezados:

1. **Tema y documentos** — qué tema elegiste y por qué; lista de documentos (nombre, formato, tamaño aproximado, nº de trozos); qué preguntas *debería* responder la app y cuáles quedan fuera.
2. **Mi set de evaluación (10 preguntas)** — tabla o JSON con las 10 preguntas, su tipo, fuente esperada y `debe_contener`.
3. **Resultados de hit@k** — tabla con hit@1/3/5 para al menos dos configuraciones, más el análisis de las preguntas que fallaron y el resultado de la prueba de respuestas (paso 7).
4. **Decisiones de diseño** — una tabla de **registro de decisiones** con una fila por cada decisión: **modelo de embeddings y dimensión**, **métrica de distancia**, **cuantización**, **troceado** (tamaño/solapamiento), **k**, **búsqueda híbrida**, **reranking**, **umbral de score** y **LLM**. Para cada fila anota:
   - **Elegí**: qué dejaste.
   - **Alternativa descartada**: qué otra opción probaste o consideraste.
   - **Evidencia**: el número o la observación que te hizo decidir (hit@k, latencia, memoria, una respuesta mala…). Si no lo mediste, escríbelo ("no medido: elegí el valor por defecto").
   - **Costo de revertirla**: qué tendrías que rehacer si mañana cambias de opinión.

   | Decisión | Elegí | Alternativa descartada | Evidencia | Costo de revertirla |
   |---|---|---|---|---|
   | Modelo de embeddings / dimensión | bge-m3, 1024 | … | … | **Alto**: re-calcular TODOS los embeddings y re-indexar |
   | Métrica de distancia | coseno | … | … | **Alto**: se fija al crear la colección → colección nueva + re-indexar |
   | … | | | | |

   > 💡 Fíjate en el costo: **la dimensión (el modelo) y la métrica son las decisiones más caras de revertir**, porque viven en la colección y en cada vector. k, híbrida, reranking, umbral y el LLM se cambian con un parámetro y **sin re-indexar**. El troceado obliga a re-indexar, pero no a cambiar de modelo. Por eso las decisiones caras se toman primero y con más evidencia.
5. **Limitaciones y próximos pasos** — lo que no funcionó o te preocupa (modelo pequeño, latencia, formatos, privacidad…) y 3 a 5 próximos pasos concretos ordenados por prioridad (por ejemplo: reranking, modelo más grande, LangChain/LlamaIndex, agentes con herramientas, GraphRAG, despliegue con Docker).

## Rúbrica (15 puntos)

| Criterio | Máx. | Qué se espera para el puntaje completo |
|---|---|---|
| Corpus y alcance | 2 | Tema propio y bien descrito; documentos listados con formato y tamaño; alcance claro (qué sí y qué no). |
| Set de evaluación | 3 | 10 preguntas propias con fuente y `debe_contener` literal; cubre datos exactos, paráfrasis, seguimiento y fuera de dominio. |
| Medición hit@k | 3 | Números concretos de hit@k para ≥ 2 configuraciones y análisis de cada fallo (no solo el porcentaje). |
| Decisiones justificadas | 4 | Registro de decisiones con las 9 filas (modelo/dimensión, métrica, cuantización, troceado, k, híbrida, reranking, umbral, LLM), cada una con alternativa descartada, **evidencia** de tus mediciones (o "no medido", dicho con honestidad) y costo de revertirla; reconoce que dimensión y métrica son las más caras de cambiar. |
| Limitaciones y próximos pasos | 3 | Limitaciones observadas de verdad (no genéricas) y próximos pasos concretos, priorizados y conectados con esas limitaciones. |

Cuando termines: `uv run curso caso 6 --evaluar` (corrige la IA local con esta rúbrica) o `uv run curso caso 6 --autoevaluar` (te comparas con la respuesta de referencia).

¡Este es tu proyecto de graduación del curso! 🎓 No busques números perfectos: lo que más vale es que **midas, entiendas por qué y decidas con evidencia**.
