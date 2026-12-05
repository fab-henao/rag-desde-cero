# Cobertura del curso: auditoría final

Auditoría hecha el 2026-11-26 sobre el material real del repositorio. Para cada uno de los **198 conceptos** de `docs/mapa_conceptos.json` se buscó evidencia con búsquedas de texto en `niveles/` (README, lecciones, preguntas.json, ejercicios, soluciones y casos prácticos), `laboratorio/static/js/estaciones/` y `datos/glosario.json`. Después se revisó a mano cada caso dudoso: no se dio nada por bueno solo porque lo dijera un informe. El detalle de cada concepto está en la columna *Cobertura* de `docs/MAPA_DE_CONCEPTOS.md` y en el campo `cobertura` de `docs/mapa_conceptos.json`.

Qué cuenta en cada columna:

- **Enseñado 📘**: hay una explicación en el README del nivel o una celda de lección que lo trabaja, no una mención de paso.
- **Evaluado ❓**: al menos una pregunta de quiz, examen o diagnóstico lo pregunta directamente.
- **Practicado 🛠**: un ejercicio calificado (`curso ejercicio`) o el caso práctico del nivel lo exige. Las lecciones también son código que se ejecuta, pero aquí no cuentan como práctica.
- **Visualizado 🧪**: una estación del laboratorio lo muestra de forma interactiva.
- **Definido 📖**: tiene su propio término en el glosario (`uv run curso glosario <término>`).

## Resumen por nivel

| Nivel | Conceptos | Enseñados | Evaluados | Practicados (ejercicio/caso) | Visualizados (laboratorio) | Definidos (glosario) |
|---|---|---|---|---|---|---|
| 0 · Preparación del laboratorio | 14 | 14 | 14 | 5 | 11 | 14 |
| 1 · Fundamentos | 12 | 12 | 12 | 4 | 12 | 12 |
| 2 · Embeddings | 33 | 33 | 33 | 18 | 33 | 32 |
| 3 · Bases vectoriales | 39 | 39 | 39 | 10 | 38 | 37 |
| 4 · Primer RAG | 24 | 24 | 24 | 14 | 24 | 23 |
| 5 · RAG avanzado | 51 | 51 | 51 | 12 | 46 | 45 |
| 6 · Proyecto final | 25 | 25 | 25 | 9 | 16 | 25 |
| **Total** | **198** | **198** (100 %) | **198** (100 %) | **72** (36 %) | **180** (90 %) | **188** (94 %) |

Todos los conceptos se enseñan y se evalúan. 196 de 198 se enseñan en su propio nivel. Los otros 2 (N5.47, N6.10) se enseñan antes, en el nivel 3, junto al tema de Qdrant en el que encajan, y se evalúan allí (n3-e24 y n3-q25).

### Lo que se cubrió en esta auditoría

Al auditar aparecieron conceptos que solo existían en el laboratorio o que no tenían ninguna pregunta. Se cubrieron antes de certificar:

- **N5 README, §14 nuevo (🔎 opcional, "nueve preguntas que el laboratorio responde con números")**: N5.11 coincidencia entre modelos (Jaccard@5 0,28, Spearman 0,30), N5.15 presupuesto de bytes (int8 frente a truncar frente a PCA frente a binaria a igual cantidad de bytes), N5.17/N5.18 centrado, dimensiones atípicas y *hubs*, N5.19 Procrustes (hit@5 0,16 → 0,89), N5.33 curva de abstención (umbral 0,50: 17/19 válidas y 0/11 de fuera de dominio), N5.35 `group_by`, N5.48 recomendación con positivos y negativos, N5.26 combinar modelos (concatenar 0,947 y RRF 0,797 frente a bge-m3 solo 0,974) y N5.36 de pequeño a grande (padre-hijo). Todas las cifras se midieron en esta máquina con el laboratorio en marcha.
- **N6 README §11, bloque nuevo "🔎 QPS y concurrencia"**: N6.19, medido con 1, 4, 16 y 32 clientes contra Qdrant.
- **13 preguntas de quiz nuevas**: n5-q45…n5-q55, n3-q44 (cuantización binaria, N3.33) y n6-q45 (QPS).
- **Correcciones**: el texto de la estación *Del texto al vector* en `catalogo.js` y la fila del N3 README que la cita seguían diciendo que "no se puede volver del vector al texto". Ahora dicen que no hay descifrado exacto pero sí fuga de información (corrección sugerida en el mapa, N3.39).

## Comparaciones clave (110)

Una comparación cuenta como **✅ cubierta** cuando todos sus conceptos se enseñan y el material la muestra lado a lado, con cifras medidas. Cuenta como **🟡 parcial** cuando falta alguna variante; el motivo está al final de la tabla. *Dónde* da la lección o sección principal y la estación del laboratorio.

| # | Comparación | Lado a lado | Dónde se ve | Estado |
|---|---|---|---|---|
| 1 | Modelos de embeddings | bge-m3 (1024 dims, ~568 M parámetros) vs nomic-embed-text (768 dims, ~137 M) | N0 README 🔎 La ficha del modelo (ollama show) · N0 lección 04 · N2 README §6 · #comparar-modelos, #rag, #qdrant | ✅ |
| 2 | Dimensión vs calidad | una dimensión suelta vs la matriz de cosenos completa | N2 README §6 · N2 lección 02 · #comparar-modelos, #qdrant | ✅ |
| 3 | Embedder dedicado vs LLM como embedder | bge-m3 (1024) y nomic (768) vs gemma3:4b (2560) y llama3.1:8b (4096) | N2 README 🔎 Profundizar: encoder frente a decode… · #rag, #similitud | ✅ |
| 4 | Mezclar espacios | mismo modelo vs nomic contra bge-m3 truncado a 768 vs nomic rellenado con ceros a 1024 | N2 README Errores comunes · N2 lección 03 · N3 README 🔎 Profundizar: varios vectores por pun… · #comparar-modelos, #mapa | ✅ |
| 5 | Alinear espacios | sin mapear vs mapeo lineal W (Procrustes) vs mismo modelo | N5 README §14 · #comparar-modelos, #mapa | ✅ |
| 6 | Truncado Matryoshka | 1024 / 768 / 512 / 256 / 128 / 64 dims, bge-m3 (sin MRL) vs nomic (con MRL), con y sin r… | N3 README 🔎 Quedarse con menos dimensiones: trun… · N3 extras/duelo_de_modelos.py · #comparar-modelos | ✅ |
| 7 | Formas de reducir dimensiones | truncar vs PCA ajustada vs proyección aleatoria | N3 README 🔎 Quedarse con menos dimensiones: trun… · N3 extras/duelo_de_modelos.py · #comparar-modelos | ✅ |
| 8 | Presupuesto de bytes | PCA 256 vs truncado 256 vs int8 1024 vs binaria 1024 (y nomic 256) | N5 README §14 · #comparar-modelos | ✅ |
| 9 | Prefijos de tarea | sin prefijos vs ambos correctos vs invertidos vs solo consulta; en nomic y en bge-m3 | N2 README §6 · N2 lección 06 · N5 README §11 · #comparar-modelos, #similitud | ✅ |
| 10 | Idiomas | español vs inglés vs portugués; bge-m3 vs nomic | N2 README §6 · N2 lección 03 · N5 README §11 · #comparar-modelos, #similitud | ✅ |
| 11 | Tokenizadores | bge-m3 (SentencePiece ~250k) vs nomic (WordPiece ~30k) vs gemma3 vs llama3.1 | N1 README 🔎 Profundizar: ¿de dónde salen los tok… · N1 lección 02 · N2 README ¿Qué pasa dentro de bge-m3? · #comparar-modelos, #texto-vector | ✅ |
| 12 | Mayúsculas, tildes y Unicode | 'café' / 'cafe' / 'CAFÉ', NFC vs NFD; bge-m3 (cased) vs nomic (uncased) | N2 README §2 · N2 lección 02 · #comparar-modelos, #texto-vector | ✅ |
| 13 | Pooling | texto entero vs promedio de los embeddings de sus frases | N2 README ¿Qué pasa dentro de bge-m3? · N2 lección 02 · #texto-vector, #comparar-modelos | ✅ |
| 14 | Estático vs contextual | aritmética rey − hombre + mujer en bge-m3 vs nomic | N2 README 🔎 Profundizar: la historia de los embe… · N2 lección 05 · #similitud, #comparar-modelos | ✅ |
| 15 | Determinismo | misma frase sola vs en lote, GPU vs CPU, con y sin espacio final | N2 lección 02 · #texto-vector, #rag | ✅ |
| 16 | Anisotropía | cosenos al azar en bge-m3 vs nomic vs vectores gaussianos | N2 README §3 · N2 lección 03 · #similitud, #comparar-modelos | ✅ |
| 17 | Centrado del espacio | original vs sin dimensiones atípicas vs centrado vs centrado + blanqueo | N5 README §14 · #comparar-modelos, #mapa | ✅ |
| 18 | Combinar modelos | bge-m3 vs nomic vs concatenado (1:1 y 2:1) vs RRF de ambos | N5 README §14 · #comparar-modelos | ✅ |
| 19 | Visualización | PCA vs t-SNE (perplexity 5 y 30), bge-m3 vs nomic | N2 README §7 · N2 lección 04 · #mapa, #comparar-modelos | ✅ |
| 20 | Métricas de similitud | coseno vs producto punto vs euclidiana vs Manhattan (vectores normalizados y sin normali… | N2 README §3 · N2 lección 01 · N2 README §4 · #similitud, #qdrant, #comparar-modelos | ✅ |
| 21 | Qué guarda Qdrant | colección Cosine vs Dot al insertar [3, 4] | N3 README §8 · N3 lección 04 · #qdrant, #comparar-modelos | ✅ |
| 22 | Endpoints de Ollama | /api/embed vs /api/embeddings (legado) | N2 README §4 · N2 lección 02 · #comparar-modelos, #texto-vector | ✅ |
| 23 | Precisión numérica | float16 vs float32 vs float64 | N2 README §1 · N2 lección 01 · #comparar-modelos, #similitud | ✅ |
| 24 | Bucle vs vectorizado | bucle Python vs numpy / multiplicación de matrices | N2 README §1 · N2 lección 01 · N2 lección 03 · #similitud, #comparar-modelos, #texto-vector | ✅ |
| 25 | Dimensionalidad | d = 2, 10, 100, 768, 1024 aleatorios vs embeddings reales | N3 README 🔎 Profundizar: la maldición de la dime… · N3 lección 03 · #comparar-modelos | ✅ |
| 26 | Velocidad de búsqueda vs dimensión | N ∈ {10k, 100k, 500k} × d ∈ {64, 256, 768, 1024} | N3 README §3 · N3 lección 03 · #qdrant, #mapa | ✅ |
| 27 | Memoria | {1024, 768, 512, 256} dims × {float32, float16, int8, binario} × N | N3 README §4 · N3 lección 03 · #comparar-modelos, #qdrant | ✅ |
| 28 | Exacta vs aproximada | exact=True vs HNSW, N creciente, 1024 vs 768 | N3 README §6 · N3 lección 03 · #qdrant, #comparar-modelos | ✅ |
| 29 | Datos de benchmark | vectores aleatorios vs embeddings reales o agrupados | N3 README §6 · N3 lección 03 · #comparar-modelos, #qdrant | ✅ |
| 30 | Tipos de índice | plano vs IVF vs LSH vs HNSW (y FAISS Flat/IVF/PQ/HNSW) | N3 README 🔎 Profundizar: centroides, k-means e I… · N3 lección 03 · N3 README 🔎 Profundizar: LSH, un "hash" que junt… · #qdrant, #mapa, #comparar-modelos | 🟡 parcial |
| 31 | IVF | nlist × nprobe (1, 4, 16, 64) | N3 README 🔎 Profundizar: centroides, k-means e I… · N3 lección 03 · #qdrant, #mapa | ✅ |
| 32 | HNSW m | m = 4, 8, 16, 32, 64; 1024 vs 768 | N3 README 🔎 HNSW por dentro · N3 lección 03 · #qdrant, #comparar-modelos | ✅ |
| 33 | HNSW ef_construct | 16 … 512 con m fijo | N3 README 🔎 Profundizar: HNSW por dentro (búsque… · N3 lección 04 · #qdrant | ✅ |
| 34 | HNSW ef bajo vs alto | hnsw_ef = 4 … 512; 1024 vs 768 | N3 README 🔎 Profundizar: HNSW por dentro (búsque… · N3 lección 04 · #qdrant | ✅ |
| 35 | Recall del índice vs recall del RAG | ef de 128 a 4; luego cambiar de modelo con ef fijo | N5 README §3 · #qdrant | ✅ |
| 36 | Umbral de indexado | colección pequeña vs tandas crecientes; 1024 vs 768 | N3 README §7 · N3 lección 04 · #qdrant | ✅ |
| 37 | Cuantización de vectores | float32 vs int8 vs binaria vs PQ; con y sin rescore; oversampling 1–8; 1024 vs 768 bits | N3 README 🔎 Comprimir vectores: cuantización esc… · N3 lección 03 · N3 README 🔎 Profundizar: LSH, un "hash" que junt… · #comparar-modelos, #texto-vector, #progreso | ✅ |
| 38 | Cuantización de pesos | GGUF Q4_K_M vs Q8 vs F16 | N0 lección 04 · N3 README 🔎 Comprimir vectores: cuantización esc… · N3 extras/duelo_de_modelos.py · #comparar-modelos | 🟡 parcial |
| 39 | Filtrar | postfiltro en Python vs query_filter en Qdrant | N3 README §8 · N3 lección 05 · #qdrant | ✅ |
| 40 | Índice de payload | sin índice vs tipo correcto vs tipo equivocado; creado antes vs después del HNSW; select… | N3 README §8 · N3 lección 05 · #qdrant | ✅ |
| 41 | Payload | mínimo vs completo; with_payload True / False / campos | N3 README §8 · N3 lección 05 · #qdrant, #texto-vector | 🟡 parcial |
| 42 | Ids | uuid4 vs uuid5; upsert vs set_payload | N3 README §8 · N3 lección 05 · N4 README §6 · #qdrant, #texto-vector | ✅ |
| 43 | Transporte | REST vs gRPC; una a una vs lotes | N3 README 🔎 Profundizar: REST vs. gRPC · N3 lección 04 · N5 README 🔎 Profundizar: latencia con percentile… · #qdrant, #trocear | ✅ |
| 44 | Persistencia | restart vs down vs down -v vs kill; servidor vs ':memory:' | N0 README §4 · N0 lección 03 · N3 README 🔎 Profundizar: ¿dónde viven los datos?… · #qdrant, #rag | 🟡 parcial |
| 45 | RAM vs disco | todo en RAM vs vectores en disco vs disco + int8 en RAM vs todo en disco | N6 README 🔎 Profundizar: operar Qdrant como en p… · N6 lección 12 · #comparar-modelos | 🟡 parcial |
| 46 | Bases vectoriales | Qdrant vs Chroma vs FAISS vs pgvector (vs Milvus) | N3 README §9 · N3 extras/medir_antes_de_elegir.py · N5 README 🔎 Profundizar: más allá del nivel (lec… · #qdrant | 🟡 parcial |
| 47 | Operadores de pgvector | índice con clase correcta vs equivocada | N5 README 🔎 Profundizar: más allá del nivel (lec… · #qdrant | 🟡 parcial |
| 48 | Multi-inquilino | 200 colecciones vs 1 colección con is_tenant | N6 README §7.1 · N6 lección 09 · #qdrant, #rag | 🟡 parcial |
| 49 | GPU vs CPU | num_gpu por defecto vs 0, en LLM y embedder | N0 README §5 · N0 lección 04 · N3 README 🔎 Duelo de costos entre modelos · #comparar-modelos, #rag, #qdrant | ✅ |
| 50 | Frío vs caliente | primera llamada vs siguientes; keep_alive 0 vs 30m | N0 README 🔎 En frío frente a en caliente (load_d… · N0 lección 02 · N4 README §10 · #rag, #comparar-modelos | ✅ |
| 51 | Tamaño de lote | 1, 8, 32, 128 textos por llamada; lotes Qdrant 1–1024; wait True/False | N3 README 🔎 Duelo de costos entre modelos · N3 extras/duelo_de_modelos.py · N4 README §10 · #comparar-modelos, #qdrant | ✅ |
| 52 | Longitud del prompt | 200 vs 1000 vs 3000 vs 6000 tokens | N1 README 🔎 Profundizar: leer y escribir (prefil… · N1 lección 03 · #rag, #comparar-modelos | ✅ |
| 53 | Caché KV | prefijo estable vs pregunta al principio | N5 lección 10 · #rag | ✅ |
| 54 | Concurrencia | 1, 4, 16, 64 clientes; 1024 vs 768; con y sin int8 | N6 README 🔎 Profundizar: QPS y concurrencia (ren… | 🟡 parcial |
| 55 | Combinaciones embedder + LLM | bge-m3 + gemma3:4b vs nomic + gemma3:4b vs bge-m3 + llama3.1:8b | N4 lección 04 · N4 README §10 · #comparar-modelos, #rag | ✅ |
| 56 | Codificación | UTF-8 correcto vs texto roto | N4 README §2 · N4 lección 01 · #texto-vector | ✅ |
| 57 | PDF | texto crudo vs limpio | N4 README §2 · N4 lección 01 · #texto-vector, #trocear | ✅ |
| 58 | Tablas | aplanada vs Markdown vs fila como frase vs fila con encabezado | N4 lección 02 · #qdrant, #comparar-modelos | ✅ |
| 59 | Duplicados | corpus con duplicados vs deduplicado | N4 README §6 · N4 lección 03 · N5 README 🔎 MMR · #mapa, #qdrant | ✅ |
| 60 | Truncado del embedder | frase clave al inicio/medio/final; num_ctx chico vs grande; truncate True vs False | N4 README 🔎 Profundizar: el trozo demasiado larg… · N4 lección 02 · #mapa, #comparar-modelos | ✅ |
| 61 | Dilución | 1, 2, 4, 8, 16 párrafos de relleno; documento entero vs párrafos | N4 README 🔎 Profundizar: el trozo demasiado larg… · N4 lección 02 · #trocear, #texto-vector | ✅ |
| 62 | Tamaño de trozo | chunk 200 vs 600 vs 1200 (y grilla 200–1500 × solapamiento 0/50/150 × modelo) | N4 README §4 · N4 lección 02 · N5 lección 06 · #trocear, #comparar-modelos | ✅ |
| 63 | Estrategia de troceado | fijo vs párrafos vs solapamiento vs Markdown vs semántico | N4 README §4 · N4 lección 02 · N4 lección 02 (🔎 C) · #trocear, #comparar-modelos | ✅ |
| 64 | Contexto del trozo | crudo vs encabezado fijo vs contexto generado por LLM | N4 README §4 · N4 lección 02 · N5 README 🔎 Profundizar: más allá del nivel (lec… · #trocear, #comparar-modelos | ✅ |
| 65 | Granularidad | trozo 600 vs frases vs frases + padre vs multivector | N5 README §14 · N5 README 🔎 Profundizar: más allá del nivel (lec… · N5 lección 10 · #trocear, #mapa | ✅ |
| 66 | Palabras vs significado | búsqueda por palabras vs semántica | N3 README §1 · N3 lección 01 · #mapa, #rag | ✅ |
| 67 | Vectorial vs BM25 vs híbrida | denso bge vs denso nomic vs BM25/disperso vs RRF (Python y Qdrant) vs DBSF vs α | N5 README 🔎 Profundizar: la fórmula completa de … · N5 lección 02 · N5 README 🔎 Profundizar: fusión lineal α·denso +… · #mapa, #comparar-modelos, #rag | ✅ |
| 68 | Parámetros de BM25 | k1 ∈ {0,5, 1,2, 2} × b ∈ {0, 0,75, 1}; con y sin stopwords/tildes | N5 README 🔎 Profundizar: la fórmula completa de … · N5 lección 02 · #mapa, #comparar-modelos | ✅ |
| 69 | Constante de RRF | 10 vs 60 vs 200 | N5 README 🔎 Profundizar: fusión lineal α·denso +… · N5 lección 02 · #mapa, #rag | ✅ |
| 70 | Errores de tipeo | 0, 1, 2, 3 errores; bge-m3 vs nomic vs BM25 | N5 lección 04 · #mapa, #comparar-modelos | ✅ |
| 71 | k | k = 1, 3, 5, 10, 20 | N4 README §8 · N4 lección 05 · #mapa, #similitud | ✅ |
| 72 | Umbral | umbral de bge-m3 vs de nomic vs del reranker; umbral de un modelo aplicado al otro | N4 README §8 · N4 lección 05 · N5 README §14 · #mapa, #similitud, #rag | ✅ |
| 73 | Con y sin reranking | sin reranking vs LLM juez por puntos (4B y 8B) vs por lista | N5 README §6 · N5 lección 03 · #rag, #similitud | ✅ |
| 74 | Consulta | original vs reescrita vs multi-query vs HyDE (4B y 8B) | N5 README §8 · N5 lección 04 · #rag, #similitud | ✅ |
| 75 | Varios saltos | recuperación única vs descompuesta vs agente | N5 README 🔎 Profundizar: más allá del nivel (lec… · N5 lección 10 · N6 README 🔎 Profundizar: router, caché y agentes… | ✅ |
| 76 | Autoconsulta | sin filtro vs filtro extraído por el LLM | N5 README 🔎 Profundizar: más allá del nivel (lec… · N5 lección 10 | ✅ |
| 77 | Diversidad | sin MMR vs λ = 0,7 / 0,5 / 0,3 vs group_by | N5 README 🔎 MMR · N5 lección 03 · N5 README §14 · #mapa, #qdrant | ✅ |
| 78 | Asimetría | hecho vs paráfrasis y hecho vs pregunta | N5 README §8 · N5 lección 04 · #comparar-modelos | ✅ |
| 79 | Router | RAG siempre vs router por LLM vs router por coseno | N6 README 🔎 Profundizar: router, caché y agentes… · N6 lección 13 · #rag, #glosario | ✅ |
| 80 | Recomendación | solo positivo vs positivo + negativo; average_vector vs best_score | N5 README §14 · #qdrant | ✅ |
| 81 | Con y sin RAG | LLM solo vs LLM con el documento o los trozos | N1 README §8 · N1 lección 03 · N4 README §8 · #rag, #comparar-modelos | ✅ |
| 82 | Generadores | gemma3:4b vs llama3.1:8b | N1 README ¿Qué significan 4B y 8B? El tamaño de … · N1 lección 02 · N4 README §8 · #comparar-modelos, #rag | ✅ |
| 83 | Temperatura | temperatura 0 vs 0,7 vs 1,2, con y sin seed; top_p | N1 README §4 · N1 lección 01 · N4 README 🔎 Profundizar: temperatura y seed · #rag, #mapa | ✅ |
| 84 | Mensaje de sistema e historial | con vs sin sistema; con vs sin historial | N1 README §5 · N1 lección 01 · #rag | ✅ |
| 85 | num_ctx | 2048 vs 4096 vs 8192 (y 16384 con todo el corpus) | N1 README §3 · N1 lección 02 · N4 README §5 · #rag, #comparar-modelos | ✅ |
| 86 | Plantilla del prompt | texto plano vs numerada vs etiquetas con fuente vs pregunta repetida | N4 README 🔎 Profundizar: plantillas, delimitador… · N4 lección 04 · #rag, #progreso | ✅ |
| 87 | Instrucción de citar / 'no lo sé' | prompt con y sin instrucción de citar; con y sin regla 'no lo sé'; con y sin umbral | N4 README §8 · N4 lección 05 · #rag, #comparar-modelos | ✅ |
| 88 | Contexto largo vs RAG | todo el corpus en el prompt vs k = 4 (y corpus × 5) | N4 README §3 · N4 lección 04 · #rag | ✅ |
| 89 | Posición del trozo | principio vs medio vs final; 5, 10, 20 trozos | N5 README §3 · #rag | ✅ |
| 90 | Salida estructurada | texto libre vs format JSON schema | N5 README §6 · N5 lección 03 | ✅ |
| 91 | Memoria del chat | historial completo vs últimos 2 turnos vs resumen | N6 README ¿Cuánta memoria? Tres estrategias, med… · N6 lección 02 · #progreso, #rag | ✅ |
| 92 | Conflictos | sin fecha vs fecha visible + instrucción vs filtro por fecha | N6 README §6 · N6 lección 08 · #qdrant | ✅ |
| 93 | Métricas de recuperación | hit@k vs recall@k vs precision@k vs MRR vs nDCG | N5 README §3 · N5 lección 07 · N5 README 🔎 Profundizar: nDCG, cuando "relevante… · #comparar-modelos, #trocear | ✅ |
| 94 | Métricas de respuesta | contiene vs F1 vs coseno vs juez | N5 README §9 · N5 lección 05 · #mapa, #texto-vector | ✅ |
| 95 | Juez | gemma3:4b vs llama3.1:8b; orden (A, B) vs (B, A); respuestas largas | N5 README §9 · N5 lección 05 · #rag, #progreso | ✅ |
| 96 | Tamaño del set | 20 preguntas vs 5 preguntas | N5 README §10 · N5 lección 07 · #comparar-modelos | ✅ |
| 97 | Set de ajuste vs prueba | mejor configuración en ajuste vs su puntaje en prueba | N5 README 🔎 Profundizar: más allá del nivel (lec… · N5 lección 09 · #rag | ✅ |
| 98 | Set humano vs sintético | evaluacion.json vs preguntas generadas vs paráfrasis | N5 README 🔎 Profundizar: más allá del nivel (lec… · N5 lección 09 · #qdrant | ✅ |
| 99 | Benchmark público vs propio | MTEB vs evaluacion.json por subconjunto | N5 README 🔎 Profundizar: MTEB y MMTEB, para pres… | 🟡 parcial |
| 100 | Fallos silenciosos | configuración base vs cada fallo inyectado | N5 README §12 · N5 lección 08 · #rag, #progreso | ✅ |
| 101 | Caché | sin caché vs caché de embeddings; caché semántica 0,98 / 0,93 / 0,85 | N6 README §4 · N6 lección 03 · N6 README 🔎 router, caché y agentes · #similitud | ✅ |
| 102 | Actualizar documentos | solo añadir vs upsert sin borrar vs borrar por fuente + upsert | N6 README §4 · N6 lección 03 · #qdrant | ✅ |
| 103 | Migrar de modelo | nomic 768 → bge-m3 1024 con alias vs borrar y recrear | N6 README 🔎 Profundizar: operar Qdrant como en p… · N6 lección 12 · #glosario | ✅ |
| 104 | Respaldo | restaurar snapshot vs reindexar | N6 README 🔎 Profundizar: operar Qdrant como en p… · N6 lección 12 | ✅ |
| 105 | Seguridad | sin vs con API key; puerto en 0.0.0.0 vs 127.0.0.1 | N6 README §7.2 · N6 lección 09 · #texto-vector | ✅ |
| 106 | Defensas contra inyección | sin defensas vs plantilla + aviso vs filtro de ingesta; 4B vs 8B | N6 README §7.3 · N6 lección 10 · #rag | ✅ |
| 107 | Acceso por rol | sin filtro vs instrucción en el prompt vs filtro en Qdrant | N6 README §7.1 · N6 lección 09 · #qdrant, #rag | ✅ |
| 108 | Privacidad del vector | vector completo vs truncado a 128 vs binario; mismo modelo vs otro modelo | N3 README 🔎 ¿Un vector es anónimo? · #texto-vector | ✅ |
| 109 | Redacción de PII | regex vs LLM | N6 README 🔎 Profundizar: tapar datos personales … · N6 lección 09 · #texto-vector, #inicio | ✅ |
| 110 | Errores de servicio | sin manejo vs timeout + reintentos + mensaje | N6 README §8 · N6 lección 11 · #progreso, #mapa | ✅ |

**100 de 110 cubiertas por completo y 10 parciales.** Ninguna comparación queda sin cubrir.

## Lo que queda parcial (y por qué)

**Comparaciones parciales**

- **30 · Tipos de índice**: Plano, IVF, LSH y HNSW se miden (N3 lección 03 y la estación #qdrant). FAISS (Flat/IVF/PQ/HNSW) solo se explica: `faiss-cpu` no viene en el entorno del curso.
- **38 · Cuantización de pesos**: La cuenta de bytes por peso (F16, Q8_0, Q4_K_M) se hace en N0 lección 04 con el modelo instalado. Comparar variantes reales exigiría descargar más modelos, y eso necesita tu permiso.
- **41 · Payload**: Se mide el peso en bytes del payload con y sin texto y se muestran las opciones de `with_payload` (N3 lección 05). La RAM y la latencia según el tamaño del payload no se miden.
- **44 · Persistencia**: restart, stop, down, down -v y un contenedor sin volumen se prueban (N0 lección 03, #qdrant). `docker kill` no se prueba.
- **45 · RAM vs disco**: `on_disk`/mmap frente a RAM se mide con 10 000 vectores (N6 lección 12). La variante disco + int8 en RAM no se mide.
- **46 · Bases vectoriales**: Qdrant frente a numpy se mide (N3 extras/medir_antes_de_elegir.py), y Chroma solo si está instalada. pgvector y Milvus solo se explican: haría falta descargar imágenes de Docker.
- **47 · Operadores de pgvector**: Los operadores y las clases de operador de pgvector se explican (N5 README), pero `EXPLAIN ANALYZE` no se ejecuta: no hay imagen de pgvector instalada.
- **48 · Multi-inquilino**: El filtro por rol o inquilino en Qdrant se mide (N6 lección 09, #qdrant). La comparación de 200 colecciones frente a una con `is_tenant` solo se explica.
- **54 · Concurrencia**: QPS y p50/p95 con 1, 4, 16 y 32 clientes, medido sobre lab_nebula (N6 README §11). No se repite con 768 frente a 1024 ni con int8.
- **99 · Benchmark público vs propio**: MTEB/MMTEB se explica (N5 README §13) y se contrasta con evaluacion.json. El benchmark público no se ejecuta.

**Conceptos sin estación del laboratorio** (18). Son temas de terminal, operación o proyecto, y se trabajan en las lecciones:

N0.03 Terminal, uv y entorno virtual (.venv), N0.05 Configuración con variables de entorno (.env y comun.config), N0.09 Nombre, etiqueta y digest de un modelo (gemma3 vs gemma3:4b, :latest), N3.12 LSH y proyecciones aleatorias, N5.12 Benchmarks (MTEB/MMTEB) vs evaluación en tus datos, N5.20 Adaptar el espacio al dominio, N5.29 Descomposición de consultas y preguntas de varios saltos, N5.30 Salida estructurada, N5.31 Autoconsulta, N6.02 Streamlit, N6.04 Ingesta incremental, N6.09 Snapshots y copias de seguridad, N6.17 RAG con agente, N6.19 QPS y concurrencia, N6.20 Sharding (fragmentación) a nivel conceptual, N6.21 Replicación y consistencia de escritura a nivel conceptual, N6.23 Pruebas de regresión del RAG, N6.25 Documentar decisiones.

**Conceptos sin término propio en el glosario** (10). Son prácticas o decisiones más que palabras técnicas, y cada uno está explicado en su lección:

N2.28 Lo que un vector no distingue, N3.07 Vectores sintéticos vs embeddings reales al medir, N3.37 Memoria real de una colección, N4.22 Diagnóstico, N5.05 Análisis manual de errores, N5.15 Presupuesto de memoria, N5.26 Combinar modelos, N5.35 Agrupar resultados por documento (group_by), N5.38 Barrido de tamaño de trozo y solapamiento por modelo, N5.51 Elegir modelo y dimensión según el problema.

**Conceptos sin ejercicio calificado ni caso práctico** (126 de 198). Hay 27 ejercicios calificados y 7 casos prácticos, así que la práctica calificada se concentra en lo esencial de cada nivel. Los demás conceptos se practican ejecutando las celdas y los bloques "Experimenta" de las lecciones (todas pasan `curso validar N --lecciones`), pero eso no se califica. Es lo más débil de la cobertura. Si quieres reforzarlo, empieza por estos, que tienen pregunta pero no ejercicio: N2.10 (estadística), N3.10 (exacta frente a ANN), N4.23 (latencia por etapa), N5.06 (bootstrap) y N6.22 (reintentos).

**Otros matices**

- Las cifras del laboratorio varían entre corridas, sobre todo los tiempos y el QPS: la GPU y la CPU se comparten con otros procesos. Cada lección y cada panel mide en vivo y no copia números fijos.
- Las preguntas nuevas de §14 son de **quiz**, no de examen: §14 es opcional y no debe pesar en el 90 % que exige aprobar el nivel.

## Cómo se verificó

- `uv run --no-sync curso validar N` y `uv run --no-sync curso validar N --lecciones` dan **OK** en los niveles 0 a 6. Se probaron todos los ejercicios con Ollama y Qdrant encendidos, y se ejecutaron todas las lecciones de principio a fin.
- Laboratorio: `node --check` pasa en los 66 archivos .js y los 212 imports relativos resuelven a un archivo y a una exportación que existen. `/api/_routers` carga los 13 routers sin fallos. Las 10 estaciones (incluida *comparar-modelos*) se sirven con 200, están en `catalogo.js` y se montan en el navegador sin errores de consola.
- Endpoints: un barrido de 106 rutas no dio ningún error 500: los GET devuelven 200, y los POST vacíos 200 o un 400/422 que avisa del dato que falta. Además se hicieron peticiones reales a los endpoints nuevos (alinear, reducir, cuantización, geometría, combinar, tipeo, grupos, recomendar, hubs, de pequeño a grande, semántico, presupuesto y el RAG en streaming).
- Glosario: 227 términos con ids únicos. Los 878 enlaces `[[id]]`, `terminoGlosario`, `data-termino` y `curso glosario` del laboratorio y de los niveles resuelven a un término; las únicas coincidencias sin resolver son listas de Python dentro de código.
