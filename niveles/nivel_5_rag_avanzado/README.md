# Nivel 5 · RAG avanzado: medir y mejorar

En el nivel 4 construiste tu primer RAG: trocear → indexar → buscar → responder. Funciona... pero ¿qué tan bien? ¿Mejora si cambias el tamaño de los trozos? ¿Y si agregas búsqueda por palabras clave? En este nivel dejas de "probar un par de preguntas a ver qué tal" y empiezas a **medir con números**. Después aprendes las técnicas que usan los equipos profesionales para mejorar un RAG, y a decidir cuál conviene **con experimentos**.

> Lo que no se mide no se mejora. Y lo que se mide mal, se mejora en la dirección equivocada.

## En este nivel

Al terminar sabrás:

- Por qué un RAG se evalúa con un **conjunto de evaluación** (`datos/evaluacion.json`) y no con impresiones.
- Calcular **hit rate@k, recall@k, precision@k y MRR**, a mano y en código.
- La intuición de **BM25** (búsqueda por palabras clave con IDF) y cuándo le gana a la búsqueda vectorial.
- Combinar rankings con **Reciprocal Rank Fusion (RRF)** para hacer **búsqueda híbrida**.
- **Reranquear** resultados con un LLM como juez y usar un **umbral de score** para detectar preguntas fuera de dominio.
- Mejorar la consulta con **reescritura**, **multi-query** y **HyDE**.
- Evaluar respuestas (**fidelidad** y **relevancia**) con **LLM-as-judge**, conociendo sus sesgos.
- Diseñar un **experimento A/B** y elegir una configuración con una tabla comparativa, con **intervalos de confianza** (bootstrap) y **preguntas reservadas**.
- Comparar **modelos de embeddings** midiendo calidad y costo (bge-m3 1024 vs nomic 768), y elegir modelo y dimensión con criterio.
- Reconocer **errores silenciosos**: fallos que no lanzan ninguna excepción pero bajan la calidad.

Además, cada sección tiene bloques **🔎 Profundizar** opcionales (nDCG, fórmula de BM25, vectores dispersos, fusión en el servidor, MMR, kappa de Cohen, percentiles de latencia, MTEB...). Puedes saltarlos: el examen principal no depende de ellos, aunque algunas preguntas los miden.

## Teoría en 10 minutos

### 1. Por qué medir: el termómetro del RAG

Imagina que eres barista en Nébula Café y cambias la molienda. ¿El espresso quedó mejor? Si solo lo pruebas tú, una vez, depende de tu ánimo. El manual de la Vesta 3000 lo resuelve con números: *18 g de café, 36 g en la taza, entre 27 y 30 segundos*. Con un número puedes comparar antes y después.

Con un RAG pasa lo mismo. Un RAG tiene **dos partes que pueden fallar**, y conviene medirlas por separado:

```
            ┌───────────────── RAG ─────────────────┐
pregunta ──►│  1. RECUPERACIÓN    ──►  2. GENERACIÓN  │──► respuesta
            │  (buscar trozos)         (LLM redacta)  │
            └───────────┬──────────────────┬─────────┘
                        │                  │
              ¿trajo el trozo        ¿la respuesta es fiel
               correcto? ¿en qué      al contexto y responde
               posición?              lo que se preguntó?
                        │                  │
              hit@k, recall@k,       fidelidad (faithfulness),
              precision@k, MRR       relevancia (LLM-as-judge)
```

Si la recuperación no trae el trozo correcto, ni el mejor LLM del mundo puede responder bien. Por eso **primero se mide la búsqueda**.

### 2. El conjunto de evaluación

Es una lista fija de preguntas con su "respuesta correcta conocida". El nuestro está en `datos/evaluacion.json`: 20 preguntas. Cada una dice en qué archivo está la respuesta (`fuente`) y un fragmento literal que debe aparecer en el trozo correcto (`debe_contener`):

```json
{"id": "e04", "pregunta": "La máquina muestra el código E-47, ¿qué significa?",
 "fuente": "maquina_vesta_3000.md", "debe_contener": "caudalímetro"}
```

Un trozo recuperado es **relevante** si viene de esa `fuente` **y** contiene ese fragmento. La pregunta `e20` ("¿Cuál es la capital de Francia?") es **fuera de dominio**: no tiene trozo correcto, y lo que queremos es que el sistema diga "no lo encuentro".

Regla de oro: el conjunto se **congela**. Si lo cambias entre experimentos, ya no puedes comparar.

### 3. Métricas de recuperación

Supón que para una pregunta el buscador devuelve 4 trozos y el relevante es el segundo:

```
posición:   1        2        3        4
           [ ✗ ]    [ ✔ ]    [ ✗ ]    [ ✗ ]
```

| Métrica | Pregunta que responde | En el ejemplo (k=4) |
|---|---|---|
| **hit@k** | ¿Hay **al menos un** relevante en los k primeros? (1 o 0) | 1 |
| **recall@k** | ¿Qué **fracción de todos los relevantes** apareció en los k primeros? | 1/1 = 1.0 |
| **precision@k** | De los k trozos que traje, ¿qué fracción es relevante? | 1/4 = 0.25 |
| **RR** (rango recíproco) | 1 / posición del **primer** relevante (0 si no aparece) | 1/2 = 0.5 |

> El **recall@k** ya apareció en el nivel 3, para medir cuánto se pierde con la búsqueda aproximada (HNSW) frente a la exacta. La idea es la misma, "¿qué fracción de lo que debía aparecer apareció en los k primeros?"; solo cambia qué "debía aparecer": allá, los k vecinos de la búsqueda exacta; aquí, los trozos **relevantes** para la pregunta.
>
> Son **dos recall distintos** y conviene no mezclarlos:
>
> | | recall del índice (nivel 3) | recall de recuperación (nivel 5) |
> |---|---|---|
> | compara contra | la búsqueda **exacta** con el mismo modelo | los trozos que **de verdad responden** la pregunta |
> | mide | si HNSW encontró los mismos vecinos que la fuerza bruta | si el sistema (modelo + índice + trozos) trae la respuesta |
> | se arregla con | parámetros de HNSW (`ef`, `m`) | mejor modelo, chunking, híbrida, reranking... |
>
> Un índice **perfecto** (recall del índice = 1.0) puede devolver trozos **irrelevantes** si el modelo de embeddings es malo: encuentra con total exactitud los vecinos... de un espacio que no entiende tu dominio. Regla: **no ajustes HNSW cuando el problema es el embedding**. Primero mide el recall de recuperación con búsqueda exacta; si ya es malo, el índice no tiene la culpa.

**Hit rate@k** es el promedio de hit@k sobre todas las preguntas, y **MRR** (*Mean Reciprocal Rank*) es el promedio de los RR. MRR premia que el relevante salga **arriba**: no es lo mismo encontrarlo en la posición 1 que en la 4.

Ejemplo con 4 preguntas (k=4):

```
pregunta   posición del 1er relevante   hit@4   RR
   A                 1                    1     1.00
   B                 3                    1     0.33
   C            no aparece                0     0.00
   D                 2                    1     0.50
                                     ───────  ──────
                       hit rate@4 = 3/4 = 0.75   MRR = 1.83/4 ≈ 0.46
```

Analogía: buscas tu libro en una biblioteca. *Hit* es "¿estaba en el carrito que me trajeron?". *MRR* es "¿estaba arriba del carrito o tuve que revolver?". *Precision* es "¿cuánta basura venía en el carrito?" (basura que el LLM tendrá que leer y que puede confundirlo).

Ojo con el **compromiso entre k, recall y precision**: si subes k, el recall sube (o se queda igual), pero la precision suele bajar y el prompt se llena de texto irrelevante.

Y hay un efecto más sutil: **"perdido en el medio"** (*lost in the middle*, Liu et al., 2023). Los LLM aprovechan mejor la información que está al **principio** o al **final** del contexto y peor la que queda **en el medio**. Si subes k de 4 a 20, el trozo correcto puede quedar enterrado en la posición 10 de 20: el recall@20 es perfecto, pero la respuesta **empeora**. Por eso subir k no es gratis aunque el recall suba: el orden (MRR) y el reranking importan.

```
contexto con k=20:  [T1][T2][T3] ... [T10 ✔] ... [T18][T19][T20]
                     ▲ el LLM mira bien    ▲ zona "ciega"     ▲ el LLM mira bien
```

#### 🔎 Profundizar: nDCG, cuando "relevante" tiene grados

Hit y MRR dicen "relevante sí/no". Si etiquetas grados (2 = respuesta completa, 1 = ayuda algo, 0 = no sirve), la métrica es **nDCG** (Järvelin y Kekäläinen, 2002):

```
DCG@k = Σ relevancia(i) / log2(i + 1)      IDCG@k = DCG del orden ideal      nDCG@k = DCG / IDCG

A = [1, 2, 0, 0, 0]   DCG = 1/1 + 2/1.585 = 2.262
B = [1, 0, 0, 0, 2]   DCG = 1/1 + 2/2.585 = 1.774
ideal [2, 1, 0, 0, 0] IDCG = 2/1 + 1/1.585 = 2.631
→ hit@5 = 1 y RR = 1 en ambos, pero nDCG(A) = 0.860 y nDCG(B) = 0.674
```

El ideal se calcula con **todos** los trozos de la colección, no solo con los recuperados. Lo calculas a mano y con scikit-learn al final de la lección 1, que además te enseña a **etiquetar cada fallo** (código exacto, número, sinónimo, trozo partido, pregunta ambigua, dato ausente) y a elegir la técnica según la etiqueta más frecuente.

### 4. BM25: la búsqueda por palabras clave que no pasa de moda

La búsqueda vectorial entiende **significado**: sabe que "contraseña de internet" y "clave del wifi" son lo mismo. Pero a veces lo que importa es la **palabra exacta**: un código como `E-47`, `NB-2207` o un nombre propio como "Técnica Andes". Para un modelo de embeddings, `E-47` y `E-34` son "parecidos" (ambos son códigos de error); para ti son errores totalmente distintos.

**BM25** es el algoritmo clásico de los buscadores. Su intuición tiene dos ingredientes:

1. **TF (frecuencia en el trozo):** si la palabra de la pregunta aparece en el trozo, suma puntos (con rendimientos decrecientes: aparecer 10 veces no vale 10 veces más).
2. **IDF (rareza en la colección):** las palabras **raras valen más**. "de" aparece en casi todos los trozos → casi no aporta. "e-47" aparece en un solo trozo → aporta muchísimo.

```
IDF ≈ log( total de trozos / trozos que contienen la palabra )     (cifras reales de la lección 2, chunk 600)

   "de"     aparece en 40 de 40 trozos  →  IDF ≈ log(40/40) = 0      (no aporta nada)
   "cafe"   aparece en 27 de 40 trozos  →  IDF ≈ log(40/27) ≈ 0.39   (casi nada)
   "e-47"   aparece en  1 de 40 trozos  →  IDF ≈ log(40/1)  ≈ 3.7    (¡oro!)
```

(`log` es el logaritmo natural: `math.log` en Python. BM25 usa una variante un poco más elaborada, pero la idea es la misma.)

Analogía: si buscas a alguien en una fiesta diciendo "tiene dos ojos", no ayuda (todos los tienen). Si dices "lleva un sombrero de astronauta", lo encuentras enseguida. BM25 premia los "sombreros de astronauta" de tu pregunta.

| | Vectorial (embeddings) | BM25 (palabras clave) |
|---|---|---|
| Entiende sinónimos ("contraseña" ≈ "clave") | ✔ | ✘ |
| Códigos exactos (E-47, NB-2207) | a veces los confunde | ✔ |
| Nombres propios raros | a veces | ✔ |
| Preguntas en lenguaje natural sin palabras en común | ✔ | ✘ |

#### 🔎 Profundizar: la fórmula completa de BM25

```
                        f(q,D) · (k1 + 1)
BM25(D,Q) = Σ IDF(q) · ───────────────────────────────────────      IDF(q) = log((N − df + 0.5) / (df + 0.5))
            q∈Q        f(q,D) + k1 · (1 − b + b · |D| / largo_medio)

k1 (≈ 1.2-2): saturación del TF. Con k1 = 0 solo importa si la palabra está; con k1 grande cada repetición suma.
b  (0 a 1):   normalización por largo. b = 1 castiga del todo a los trozos largos; b = 0 ignora el largo.
```

BM25 (*Best Matching 25*) viene del modelo probabilístico de Robertson y Spärck Jones y del sistema Okapi (City University de Londres, años 90); hoy es el ranking por defecto de Lucene, Elasticsearch y OpenSearch. En la lección 2 la escribes a mano (da los mismos 40 puntajes que `rank_bm25`) y barres k1 ∈ {0,5; 1,2; 2} × b ∈ {0; 0,75; 1}: con nuestros trozos de largo parecido, todas las combinaciones quedan a una pregunta de distancia (hit@3 entre 0.85 y 0.87). Quitar *stopwords* y recortar palabras a su raíz (*stemming*) subió hit@3 a 0.92 en esta máquina.

**Vectores dispersos.** BM25 también puede vivir **dentro de Qdrant** como vector disperso (`{índice_de_palabra: peso}`, casi todo ceros): en la lección 2 creas `n5_sparse` con `modifier=IDF` (Qdrant calcula el IDF) y comparas tamaños: un trozo ocupa 75 pares × 8 bytes = 600 bytes como disperso, frente a 1024 × 4 = 4.096 bytes como denso. El modelo `bge-m3` original tiene **tres salidas** (densa, dispersa aprendida y multivector estilo ColBERT), pero **Ollama solo expone la densa**.

En la lección 2 verás algo interesante: con nuestro corpus pequeño y un modelo tan bueno como `bge-m3`, la búsqueda vectorial acierta casi todas las preguntas del conjunto de evaluación. Pero si buscas **solo** un código o un nombre ("NB-2207", "Camila Soto"), la vectorial puede traer el trozo equivocado y con un score bajísimo, mientras que BM25 lo encuentra con un puntaje claro. En corpus grandes, con cientos de códigos parecidos, BM25 marca la diferencia.

### 5. Búsqueda híbrida y Reciprocal Rank Fusion (RRF)

¿Por qué elegir? Hacemos las dos búsquedas y **fusionamos** los rankings. El problema: sus puntajes no son comparables (coseno entre 0 y 1; BM25 puede valer 7.3). La solución elegante es **RRF**, que ignora los puntajes y solo mira **posiciones**:

```
                   ┌──► búsqueda vectorial ──► [T3, T1, T7, T2]
pregunta ──────────┤
                   └──► BM25 ─────────────────► [T1, T9, T3, T4]
                                         │
                                         ▼
          RRF(trozo) = Σ  1 / (constante + posición)     (constante = 60)

   T1: 1/(60+2) + 1/(60+1) = 0.01613 + 0.01639 = 0.03252   ← 1.º
   T3: 1/(60+1) + 1/(60+3) = 0.01639 + 0.01587 = 0.03227   ← 2.º
   T9:            1/(60+2) = 0.01613                       ← 3.º
   T7: 1/(60+3)            = 0.01587                       ← 4.º
   T2 y T4: 1/(60+4)       = 0.01563 cada uno (5.º, empatados)
```

Un trozo que sale **bien posicionado en las dos listas** sube al primer lugar. La constante 60 suaviza: evita que el 1.º de una sola lista aplaste a todo lo demás.

Importante: el puntaje RRF **no es una similitud**. Vale unas centésimas y no sirve para decir "esto se parece poco a la pregunta".

#### 🔎 Profundizar: fusión lineal α·denso + (1 − α)·BM25

La alternativa a RRF es sumar puntajes con un peso: `puntaje = α · coseno + (1 − α) · bm25`. **Hay que normalizar** antes (por ejemplo min-max por consulta, `(x − mín) / (máx − mín)`), porque el coseno vive entre ~0.3 y ~0.7 y BM25 puede valer 12: sin normalizar, BM25 aplasta al coseno aunque α = 0.5. En la lección 2, separando consultas **exactas** (códigos, cifras, nombres) y de **paráfrasis**, el mejor α no es el mismo:

```
 α     MRR exactas   MRR paráfrasis        (esta máquina)
0.0       0.90           0.51         ← solo BM25
0.5       0.95           0.82
0.8       0.95           0.96
1.0       0.77           1.00         ← solo vectorial
sin normalizar, α = 0.5 → paráfrasis 0.52 (BM25 manda)
```

RRF evita elegir α y normalizar; la fusión lineal da un mando más fino si tienes datos (de ajuste) para fijarlo.

**La híbrida en el servidor.** Qdrant puede hacer la búsqueda densa, la dispersa y la fusión en **una** petición (Query API: `prefetch` + `RrfQuery` o `FusionQuery(fusion=DBSF)`). Detalle medido en la lección 2: Qdrant cuenta las posiciones **desde 0**, así que su `Rrf(k=61)` equivale a nuestra constante 60 (con esa corrección coincidió con `comun.fusion_rrf` en 39 de 39 preguntas). **DBSF** normaliza cada lista con su media y desviación estándar y suma.

### 6. Reranking: un segundo filtro más fino

La búsqueda (vectorial o híbrida) es rápida pero gruesa: compara la pregunta con miles de trozos en milisegundos. El **reranking** toma solo los mejores candidatos (por ejemplo 10) y los **vuelve a ordenar** con un modelo más lento pero más preciso, que lee la pregunta y el trozo **juntos**.

```
miles de trozos ──► búsqueda rápida ──► 10 candidatos ──► reranker (lento, fino) ──► top 4 al LLM
                     (embeddings)                          lee pregunta + trozo
```

Analogía: un proceso de selección. Primero filtras 1.000 currículos por palabras clave (rápido), y después entrevistas en persona a los 10 mejores (lento, pero mucho más certero).

Dos formas de reranquear:
- **LLM como juez de relevancia:** le pides al LLM "del 0 al 10, ¿cuánto ayuda este trozo a responder esta pregunta?". Lo haremos con `gemma3:4b`.
- **Cross-encoders** como `bge-reranker`: modelos entrenados solo para esto, mucho más rápidos que un LLM. Son lo más usado en producción (Ollama no los sirve directamente, por eso aquí usamos el LLM).

```
bi-encoder (la búsqueda con embeddings de siempre):
   pregunta ──► vector A ─┐
                          ├─► coseno(A, B)        rápido: el vector del trozo ya está guardado en Qdrant
   trozo    ──► vector B ─┘

cross-encoder (reranker):
   [pregunta + trozo juntos] ──► modelo ──► puntaje de relevancia     preciso, pero hay que ejecutarlo par por par
```

**Que el programa entienda al juez.** Si pides la nota en texto libre y la sacas con una regex, a veces falla (en 50 pares, 5 respuestas sin "Puntaje: N" legible, y una regex ingenua `\d+` leyó un número equivocado en 18). Hay tres niveles:

| pides | Ollama garantiza | no garantiza |
|---|---|---|
| texto libre | nada | que aparezca el número, ni dónde |
| `format="json"` | JSON válido | qué claves trae (el modelo devolvió "puntuación": "10", texto) |
| `format={esquema JSON}` | JSON con las claves y tipos del esquema | que la nota tenga sentido ni que sea consistente |

Regla: **si un programa va a leer la salida del LLM, pide un esquema.** (El esquema elimina errores de formato, no la varianza del juez.)

#### 🔎 Profundizar: MMR, trozos relevantes pero no repetidos

**MMR** (*Maximal Marginal Relevance*, Carbonell y Goldstein, 1998) elige los trozos uno a uno con `λ · sim(pregunta, d) − (1 − λ) · max sim(d, ya_elegidos)`. Con λ = 1 es el top-k de siempre; al bajar λ, entran trozos de más secciones y documentos (menos redundancia), a costa de relevancia. En la lección 3 lo implementas a mano sobre 20 candidatos con λ ∈ {1; 0,7; 0,5; 0,3}.

### 7. Umbral de score: saber decir "no sé"

La búsqueda **siempre** devuelve k trozos, aunque la pregunta sea "¿cuál es la capital de Francia?". Si se los pasas al LLM, puede inventar una respuesta mezclando cosas. Un **umbral** corta: si el mejor score es menor que, digamos, 0.40, el sistema responde "No lo encuentro en los documentos" sin siquiera llamar al LLM.

```
score coseno:  0.0 ─────────── 0.33 ─── 0.40 ─────── 0.44 ───────── 1.0
                          capital de    umbral   "¿En qué fecha
                           Francia                nació la empresa?"
                        (fuera de dominio)          (dentro)
```

El umbral se elige **mirando datos**: los scores de preguntas dentro y fuera de dominio. Si es muy alto, rechazas preguntas válidas; si es muy bajo, dejas pasar las de fuera. Y solo tiene sentido con un score comparable (coseno o el del reranker), **no con el puntaje RRF**.

Ojo con las preguntas **cercanas**: "¿Cuál es el horario de la farmacia de Barrio Italia?" menciona un local real y puede sacar un score tan alto como una pregunta válida. El umbral es un primer filtro barato, no una solución perfecta: por eso el prompt del nivel 4 también le pide al LLM responder "No lo encuentro en los documentos" cuando el contexto no sirve.

### 8. Reescritura de consultas

Los usuarios escriben como hablan: *"oye y si la máquina tira un error q dice q falta mantención q hago"*. Antes de buscar, el LLM puede mejorar la consulta:

| Técnica | Qué hace | Cuándo ayuda |
|---|---|---|
| **Reescritura** (query rewriting) | Convierte la pregunta en una consulta clara y completa | Preguntas coloquiales, con errores o ambiguas |
| **Multi-query** | Genera 3 versiones distintas, busca con cada una **y también con la pregunta original**, y fusiona las 4 listas con RRF | Cuando hay muchas formas de decir lo mismo. Incluir la original la hace más estable: si las variantes se desvían, la original sigue aportando su ranking |
| **HyDE** (*Hypothetical Document Embeddings*) | El LLM escribe una **respuesta hipotética** y se busca con ella | Preguntas cortas; una respuesta "se parece" más a un trozo que una pregunta |

```
HyDE:  "¿qué pasa con el E-58?"
          │ LLM inventa una respuesta plausible (puede tener datos falsos, ¡no importa!)
          ▼
       "El error E-58 indica un bloqueo por falta de mantenimiento de la máquina..."
          │ embedding de ESTE texto
          ▼
       búsqueda vectorial → trozo real del manual
```

**Búsqueda asimétrica vs simétrica.** Buscar "¿qué pasa con el E-58?" (7 palabras) entre trozos de 600 caracteres es una búsqueda **asimétrica**: la consulta y los documentos tienen forma muy distinta. Buscar un párrafo entre párrafos parecidos es **simétrica**. Hay dos formas de lidiar con la asimetría, y ya las conoces las dos: **HyDE** convierte la pregunta en algo con forma de documento (vuelve la búsqueda casi simétrica), y los **prefijos de instrucción** de algunos modelos (`search_query: ` / `search_document: ` en `nomic-embed-text`, la instrucción de `qwen3-embedding`) le avisan al modelo de qué lado está cada texto para que los ubique bien en el espacio. Los veremos en la lección 7.

Con HyDE la respuesta inventada **nunca se muestra** al usuario: solo se usa para buscar. Y cada técnica cuesta una llamada extra al LLM **antes** de buscar. Una búsqueda vectorial tarda centésimas de segundo, y una llamada al LLM tarda alrededor de un segundo: casi toda la latencia extra viene de esa llamada. Por eso también hay que medir si vale la pena (en la lección 4 verás que la reescritura incluso puede **empeorar** la búsqueda).

Y HyDE no ayuda igual a todas las preguntas (lección 4, §6):

| tipo de pregunta | qué pasó con HyDE en esta máquina |
|---|---|
| **vaga** ("algo pa no quedarme dormido") | ayudó: el trozo correcto pasó de no aparecer a la posición 2 |
| **exacta** ("¿Cuánto cuesta el Polvo de Estrellas?") | dañó: inventó "$8.500 por taza grande" y ese dato falso arrastró la búsqueda a la tabla de cafés clásicos (el trozo correcto bajó al 2.º lugar) |
| **fuera de dominio** ("¿Quién ganó el Mundial de 2014?") | rompió el umbral: el párrafo inventado "habla de Nébula Café" y el score subió de 0.30 a 0.60 |

Si usas HyDE, aplica el **umbral** al score de la pregunta **original**.

### 9. Evaluar respuestas: LLM-as-judge

Medir la búsqueda no basta: el LLM puede tener el trozo correcto y aun así equivocarse. Dos métricas clave:

- **Fidelidad (faithfulness):** ¿todo lo que dice la respuesta está respaldado por el contexto? Si dice "el Café Aurora cuesta $4.500" y el contexto dice $3.900, es **infiel** (alucinación).
- **Relevancia de la respuesta:** ¿responde lo que se preguntó? Una respuesta puede ser fiel pero no contestar la pregunta.

Revisar cientos de respuestas a mano es lento, así que se usa otro LLM como **juez** con una rúbrica ("puntúa de 1 a 5 y justifica"). Es útil, pero tiene **sesgos** que debes conocer:

| Sesgo | Qué pasa | Mitigación |
|---|---|---|
| Autopreferencia | El juez favorece textos de su mismo modelo | Usar un juez distinto (o más grande) que el generador |
| Verbosidad | Premia respuestas largas aunque no sean mejores | Rúbrica explícita: "la longitud no suma puntos" |
| Posición | Al comparar A vs B, favorece la que aparece primero | Evaluar en los dos órdenes |
| Inconsistencia | La misma pregunta puede recibir notas distintas | Temperatura 0, salida en JSON, promediar |
| Juez pequeño | Un modelo de 4B se equivoca en casos sutiles | Revisar a mano una muestra de sus notas |

**Métricas contra la respuesta ideal.** Si tienes una `respuesta_ideal`, hay reglas automáticas, cada una con su punto ciego (lección 5, §6):

| métrica | punto ciego (medido) |
|---|---|
| **contiene** el dato literal | castiga la paráfrasis correcta ("200 pesos" en vez de "$200") |
| **F1 por tokens** (solapamiento de palabras) | da por buena "$9.300" (F1 0.67) y castiga una respuesta larga correcta |
| **coseno** con la ideal | "El Café Aurora cuesta $9.300" tiene coseno **0.936** con la ideal "$3.900": casi idénticas para un embedding, y es falsa |

**¿Cuánto le creemos al juez?** Se compara con etiquetas **humanas**. El acuerdo bruto engaña (con mitad y mitad, una moneda acierta 50 %); la **kappa de Cohen** descuenta el azar: `κ = (acuerdo − acuerdo_por_azar) / (1 − acuerdo_por_azar)`. En la lección 5, con 16 respuestas etiquetadas a mano: acuerdo 88 %, κ = 0.75 (sustancial), con 2 respuestas falsas que el juez dio por buenas. Y la **prueba de orden**: si al intercambiar A y B cambia el veredicto, hay sesgo de posición.

**¿Dónde se pierden las respuestas?** Cruza recuperación (¿llegó el trozo?) con respuesta (¿es correcta?) en una matriz 2×2: "recuperó bien y respondió mal" es un fallo de **generación**; "no recuperó" es de **recuperación**. Dos métricas de contexto: **precisión de contexto** (trozos útiles / trozos enviados) y **recall de contexto** (fracción de los datos necesarios que llegaron). Y `verificar_citas` comprueba que cada [n] **existe** y que el trozo n **respalda** la frase.

El juez es un **instrumento de medición imperfecto**: úsalo para comparar configuraciones, no como verdad absoluta. Dos trucos que lo hacen mucho más confiable (los verás en la lección 5): **calibrarlo** con respuestas trampa cuya nota ya conoces, y hacerle **preguntas pequeñas** ("¿el contexto respalda esta frase? SI/NO", frase por frase) en vez de un solo prompt largo con toda la rúbrica.

### 10. Experimentos A/B

Para decidir entre configuraciones, cambias **una sola cosa a la vez** y mides con el **mismo** conjunto de evaluación:

```
                   chunk   búsqueda    k   │ hit@4   MRR   tokens de contexto
   A (base)         600    vectorial   4   │  ...    ...        ...
   B                300    vectorial   4   │  ...    ...        ...   ← solo cambia el chunk
   C                600    híbrida     4   │  ...    ...        ...   ← solo cambia la búsqueda
```

Y luego decides mirando **varias columnas**: calidad (hit, MRR, fidelidad) y costo (tokens, latencia). Con un conjunto pequeño (19 preguntas dentro de dominio), **una sola pregunta mueve el hit rate más de 5 puntos**: no celebres diferencias pequeñas.

**Bootstrap pareado: ¿la diferencia es real?** Remuestrea tus preguntas con reemplazo 1.000 veces, recalcula la diferencia A − B en cada remuestreo (sobre las **mismas** preguntas para A y B) y quédate con el percentil 2.5 y el 97.5: ese es el **intervalo de confianza del 95 %**. En la lección 6, vectorial vs híbrida (chunk 600, k=4): diferencia de hit@4 +0.105 con IC [0.00, +0.26] sobre 19 preguntas. Si el intervalo toca o cruza el 0, no puedes descartar que sean iguales. Con 5 preguntas el intervalo se ensancha muchísimo: más preguntas, más certeza.

**Preguntas reservadas.** Si eliges la mejor de 12 configuraciones mirando las mismas preguntas con que la reportas, el número sale **optimista** (sesgo de selección). Separa un conjunto de **ajuste** (para elegir) y uno de **prueba** (preguntas reservadas, `datos/evaluacion_reservada.json`, que se miran **una sola vez** al final). Ojo: si la prueba sale mejor que el ajuste, puede que sea más fácil; ambos conjuntos deben tener tipos de preguntas parecidos.

**El costo de verdad.** Además de tokens de contexto, cuenta **llamadas al LLM**, tokens de **entrada** y **salida** y segundos por consulta, y extrapola: con 10.000 consultas/día, un reranking de 6 candidatos (7 llamadas por consulta) lee ≈ 1.400 tokens de entrada por consulta frente a ≈ 580 de la vectorial con k=4. Si no sube la calidad, es gasto puro.

#### 🔎 Profundizar: latencia con percentiles

La **media** esconde la cola lenta. Reporta **p50** (mediana), **p95** y **p99**, descarta un **calentamiento** y separa el tiempo en embedding, búsqueda y red. En la lección 6 (500 consultas): la búsqueda en Qdrant tardó ≈ 0.3 ms; el embedding ≈ 24 ms (p50) con picos de cientos de ms en el p99; y la "red" era de ≈ 44 ms con `localhost` frente a ≈ 1.5 ms con `127.0.0.1` (Windows prueba antes IPv6). gRPC bajó la búsqueda vía cliente de ≈ 15 ms a ≈ 1 ms, y los embeddings en lotes de 32 fueron más baratos por texto.

### 11. Duelo de modelos: ¿más dimensiones es mejor?

**No por defecto.** La dimensión dice cuánto **ocupa** un vector, no cuánto **entiende** el modelo. En la lección 7 guardas los embeddings de `bge-m3` (1024) y `nomic-embed-text` (768) en la **misma colección** con *named vectors* (varios vectores con nombre por punto) y los mides con 39 preguntas:

```
modelo (dims)            hit@5   MRR    GB por 1M trozos      (esta máquina)
all-minilm (384)          0.69   0.47        1.5
nomic-embed-text (768)    0.85   0.69        3.1
bge-m3 (1024)             1.00   0.99        4.1
qwen3-embedding (2560)    1.00   0.95       10.2     ← 2,5 veces la memoria y no gana
```

`nomic-embed-text` necesita **prefijos** (`search_query: ` en la pregunta, `search_document: ` en el trozo): fue entrenado así. Si los olvidas **no hay error**: solo cambia la calidad, en silencio. En nuestras preguntas en español el efecto fue pequeño y mixto (el intervalo del bootstrap cruza el 0), y la peor combinación fue la **mezclada** (trozos con prefijo, pregunta sin él), que es el error típico cuando el indexado y la búsqueda los escribe gente distinta. La lección termina con una **ficha de una página** (`salidas/n5_ficha_duelo.md`) con calidad, intervalos y costo.

### 12. Errores silenciosos

Los peores fallos no lanzan excepciones: el sistema responde, solo que peor. En la lección 8 los **inyectas a propósito** y mides:

| fallo | ¿da error? | hit@5 antes | hit@5 después | cómo detectarlo |
|---|---|---|---|---|
| prefijo olvidado en la consulta (nomic) | no | 0.85 | 0.82 (MRR 0.69 → 0.67) | comparar la consulta real con el manual del modelo; set de evaluación |
| `Dot` con vectores sin normalizar (endpoint antiguo de Ollama, normas ≈ 25) | no | 1.00 | 1.00 (MRR 0.99 → 0.97) | distancia de la colección y `np.linalg.norm(v) ≈ 1` |
| ids aleatorios (`uuid4`) + re-indexar → todo duplicado | no | 1.00 | 1.00, pero el top-5 trae 3 trozos distintos y la precision@5 **sube** de 0.21 a 0.41 (métrica que miente) | `count()` vs número de trozos; ids repetidos en el top-k |
| umbral de bge-m3 (0.40) copiado a nomic | no | 0.85 | 0.85, pero pasan 5 de 5 preguntas de fuera | recalibrar el umbral con scores dentro/fuera de cada modelo |
| `num_ctx` = 32 al indexar (trozos recortados sin aviso) | no | 1.00 | 0.90 (MRR 0.99 → 0.79) | `prompt_eval_count` vs tokens esperados; `truncate=False` |

(Cifras de una corrida en esta máquina.) Defensa: un **test de humo** al arrancar (normas ≈ 1, número de puntos correcto, tokens leídos completos) y un hit rate de referencia que no debe caer.

### 13. Elegir modelo y dimensión

Un árbol de decisión para cerrar el nivel. Recórrelo de arriba abajo:

```
1. ¿En qué idioma están tus documentos y preguntas?
      español u otros  → modelos multilingües (bge-m3, qwen3-embedding). Descarta los entrenados solo en inglés.
2. ¿Cuánta memoria necesitas?   memoria = N trozos × d dimensiones × bytes por número
      1.000.000 × 1024 × 4 B (float32) ≈ 4.1 GB  ·  × 768 ≈ 3.1 GB  ·  int8 (1 B) ≈ 1.0 GB  ·  2560 × 4 B ≈ 10.2 GB
      ¿No cabe? → menos dimensiones, cuantización o truncado.
3. ¿El modelo fue entrenado con MRL (Matryoshka)?
      sí → puedes truncar el vector (p. ej. 1024 → 256) perdiendo poca calidad  ·  no → truncar lo destroza
      (compruébalo en la estación comparar-modelos del laboratorio, no lo supongas)
4. ¿Cabe el modelo en tu GPU (VRAM) y aguantas su latencia de indexado?
      qwen3-embedding:4b tarda mucho más en indexar que bge-m3; nomic es el más rápido de los tres.
5. ¿Tus consultas tienen códigos, cifras y nombres exactos? → añade búsqueda híbrida (BM25), sea cual sea el modelo.
6. Decide con TU conjunto de evaluación: hit@k y MRR con intervalo de confianza (bootstrap).
      Si los intervalos se solapan → empate técnico → gana el más barato (memoria, latencia).
```

#### 🔎 Profundizar: MTEB y MMTEB, para preseleccionar

**MTEB** (*Massive Text Embedding Benchmark*, Muennighoff et al., 2022) es una tabla pública que mide cientos de modelos de embeddings en decenas de tareas (búsqueda, clasificación, agrupamiento, similitud...). **MMTEB** (2025) la amplió a más de 250 idiomas y 500 tareas. Es muy útil para hacer una **lista corta**, pero tiene límites:

- **El promedio esconde la tarea que te importa:** un modelo puede ser 1.º en promedio y 10.º en recuperación en español.
- **Contaminación:** algunos modelos se entrenaron con datos parecidos (o iguales) a los del benchmark, e inflan su puntaje.
- **Dominio distinto:** los textos de MTEB no son manuales de cafetería chilena con códigos como NB-2207.

Regla: **preselecciona con MTEB, decide con tu set.** La lección 7 es exactamente eso.

### 14. 🔎 Profundizar: nueve preguntas que el laboratorio responde con números

Este apartado es **opcional**: no hace falta para el examen principal, pero cierra nueve cabos sueltos. Cada punto dice *si haces esto → pasa esto*, con cifras medidas en esta máquina sobre los 40 trozos de `lab_nebula` y las 19 preguntas con respuesta de `evaluacion.json`, y te manda a la estación del laboratorio donde lo ves moverse.

**1. ¿Cuánto coinciden dos modelos?** (`uv run curso glosario jaccard`, `uv run curso glosario spearman`)
Que dos modelos tengan un MRR parecido **no** significa que traigan los mismos trozos. Hay dos formas de medirlo, pregunta por pregunta:
- **Jaccard@k** = trozos en común ÷ trozos distintos entre los dos top-k. 1 = mismas listas, 0 = ninguna en común.
- **Spearman** = correlación entre los dos **órdenes completos** (1 = mismo orden, 0 = sin relación).

*Si comparas* bge-m3 con nomic-embed-text (con sus prefijos) *→ pasa esto:* Jaccard@5 medio **0,28** (va de 0,00 a 0,67 según la pregunta), Spearman medio **0,30**, y el mismo trozo en el puesto 1 solo en **11 de 19** preguntas. Ven el mismo texto de forma bastante distinta, y por eso **combinarlos** (fusionar rankings con RRF, §5) puede sumar: cada uno encuentra cosas que el otro no ve. 🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos), panel «Calidad: ¿cuál busca mejor?» (histograma de Jaccard).

**2. A igual cantidad de bytes, ¿qué conviene?**
Para ahorrar memoria tienes cuatro palancas: truncar (Matryoshka), PCA, bajar la precisión (int8) o cuantizar a 1 bit (binaria). La comparación justa es **a igual presupuesto de bytes por vector**, no a igual número de dimensiones:

| presupuesto | opción | MRR (bge-m3) |
|---|---|---|
| 4096 B | 1024 dims en float32 (original) | 0,974 |
| 1024 B | 1024 dims en **int8** | **0,974** (recall@10 0,94; con *rescore* 1,00) |
| 1024 B | **truncar** a 256 dims en float32 | 0,886 |
| 1024 B | **PCA** a 256 dims en float32 | 0,974 |
| 128 B | **binaria** (1 bit × 1024) sin rescore | 0,947 |
| 128 B | binaria + rescore ×2 | 0,974 |

*Si truncas* bge-m3 *→* pierdes más que si conservas todas las dimensiones con menos precisión. La PCA rinde bien aquí, pero se ajustó con solo 298 textos de este mismo corpus: con datos nuevos hay que volver a ajustarla. 🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos), paneles «Recortar dimensiones (Matryoshka)» y «Cuantización».

**3. Dimensiones atípicas, centrado y *hubs*** (`uv run curso glosario centrado-y-blanqueo`, `uv run curso glosario hubness`)
Los embeddings reales no están centrados en 0: el coseno **medio** entre dos trozos cualesquiera es 0,40 en bge-m3 y 0,65 en nomic (nivel 2, anisotropía). Además hay unas pocas posiciones del vector con valores enormes (**dimensiones atípicas**). Para **centrar** se resta a cada vector el vector medio del corpus y se vuelve a normalizar.
- *Si centras* nomic *→* hit@3 sube de **0,58 a 0,84** (MRR 0,61 → 0,66). En bge-m3 el MRR no cambia (0,974), pero la distancia entre el trozo correcto y el siguiente pasa de 0,10 a 0,17: separa mejor.
- **Hubness**: con 80 preguntas y top-5, cada trozo debería salir unas 10 veces de media, pero uno salió **30 veces** (3 veces lo esperado). Centrando, el máximo baja a 24. Un *hub* es un trozo "comodín" que se cuela en resultados que no le corresponden.

🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos) (geometría), [similitud](http://localhost:8000/#similitud) (anisotropía) y [mapa](http://localhost:8000/#mapa) (hubs).

**4. Incompatibles, pero relacionados: Procrustes** (`uv run curso glosario procrustes`)
En el nivel 2 viste que un vector de nomic **no** se puede buscar en una colección de bge-m3. Pero con pares de textos embebidos con los dos modelos se puede **aprender una traducción lineal** W (768 → 1024): la idea de Procrustes es buscar la rotación o matriz que mejor lleva un espacio al otro.
*Si haces esto* con 200 textos de ejemplo *→ pasa esto:* preguntas en nomic contra trozos en bge-m3 sin traducir dan hit@5 **0,16** (el azar es 0,125); con W, **0,89**; y con bge-m3 en los dos lados, 1,00. Sirve para migrar sin re-embeber todo de golpe, pero **no** iguala al modelo original. 🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos), panel «¿Y si traduzco un espacio al otro?».

**5. El score no es una probabilidad: la curva de abstención** (`uv run curso glosario umbral-de-score`)
Un coseno de 0,60 **no** significa "60 % de seguridad". Para elegir el umbral del §7 se dibuja la **curva de abstención**: para cada umbral, cuántas preguntas válidas sigues respondiendo y cuántas de fuera de dominio dejas pasar. Con bge-m3, 19 preguntas válidas y 11 de fuera de dominio (algunas "cercanas", como la farmacia de Barrio Italia):

| umbral | responde válidas | deja pasar de fuera |
|---|---|---|
| 0,40 | 19/19 | 6/11 |
| 0,45 | 18/19 | 5/11 |
| **0,50** | **17/19** | **0/11** |
| 0,55 | 15/19 | 0/11 |

*Si subes* el umbral de 0,40 a 0,50 *→* dejas de contestar 2 preguntas válidas, pero ya no se cuela ninguna de fuera. **Calibrar** es elegir el punto con datos según qué error te cuesta más. Además, el umbral calibrado para bge-m3 **no sirve** para otro modelo, porque cada uno tiene su propio rango de cosenos. 🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos), panel «El umbral de score depende del modelo».

**6. Un resultado por documento: `group_by`**
*Si preguntas* "¿Qué puedo tomar si no quiero lácteos?" *→* el top-5 normal trae **4 trozos de `menu.md`** y 1 de otro archivo (2 fuentes distintas). Con `query_points_groups(..., group_by="fuente", group_size=1)` Qdrant devuelve el mejor trozo **de cada documento**: **5 fuentes distintas**. Es la forma barata de pedir diversidad de fuentes; MMR (lección 10) la consigue mirando el contenido. 🧪 [qdrant](http://localhost:8000/#qdrant), panel 09.

**7. Buscar por ejemplos: recomendación** (`uv run curso glosario recomendacion`)
En lugar de una pregunta, le das a Qdrant **ejemplos**: "más como esto" (positivo) y "menos como esto" (negativo).
*Si das* solo el positivo "latte de avena" *→* sale primero "Leches vegetales" (0,59) y luego Bebidas de autor y Cafés clásicos. *Si añades* el negativo "café negro" *→* "Cafés clásicos" desaparece del top-5. Con la estrategia `average_vector` (promedio de positivos menos negativos) los scores bajan a 0,40; con `best_score` (compara cada candidato con cada ejemplo) el orden cambia otra vez. 🧪 [qdrant](http://localhost:8000/#qdrant), panel 10.

**8. Combinar dos modelos: concatenar o fusionar rankings**
Hay dos maneras de usar bge-m3 y nomic juntos:
- **Concatenar** los dos vectores normalizados en uno de 1024 + 768 = 1792 números. El coseno del vector unido es la **suma ponderada** de los dos cosenos.
- **Fusionar los rankings** con RRF (§5): cada modelo busca por su cuenta y se suman 1/(60 + posición).

| opción | bytes por trozo | MRR |
|---|---|---|
| bge-m3 solo | 4096 | **0,974** |
| nomic solo (con prefijos) | 3072 | 0,612 |
| concatenado 1:1 (1792 dims) | 7168 | 0,947 |
| RRF de los dos rankings | 7168 (dos colecciones) | 0,797 |

*Si combinas* un modelo fuerte con uno débil *→* pagas casi el doble de memoria y quedas **por debajo** del fuerte solo. Combinar ayuda cuando los dos modelos son parecidos en calidad y se equivocan en preguntas distintas (punto 1). Si uno es mucho mejor, no ayuda. 🧪 [comparar-modelos](http://localhost:8000/#comparar-modelos), panel «Combinar modelos, analogías y sesgos».

**9. De pequeño a grande: buscar con frases y entregar la sección** (`uv run curso glosario pequeno-a-grande`)
Una frase corta da un vector muy **preciso** (no se diluye, nivel 4), pero al LLM le falta contexto. La técnica *padre-hijo* indexa **frases** (los hijos), cada una con el `parent_id` de su sección (el padre), y al responder entrega la **sección completa**.
*Si haces esto* sobre los mismos documentos (134 frases, 39 secciones padre) *→ pasa esto:*

| modo | hit@5 | MRR | tokens al LLM |
|---|---|---|---|
| trozos de 600 caracteres | 19/19 | 0,974 | ≈ 425 |
| frases sueltas | 18/19 | 0,816 | ≈ 95 |
| frase → sección padre | 19/19 | 0,842 | ≈ 299 |

Con secciones cortas y bien tituladas como las de Nébula, los trozos de 600 ya funcionan muy bien. La técnica de pequeño a grande compensa en documentos largos, donde un trozo grande mezcla temas. 🧪 [trocear](http://localhost:8000/#trocear), panel «De pequeño a grande: buscar la frase, entregar su sección».

### 🔎 Profundizar: más allá del nivel (lecciones 9 y 10, opcionales)

- **Preguntas sintéticas (lección 9):** el LLM escribe una pregunta por trozo para tener volumen. Copian palabras del trozo (≈ 50 % de solapamiento léxico frente a ≈ 38 % de las paráfrasis humanas), lo que **favorece a BM25**: por hit@5, el orden de los buscadores se **invirtió** entre preguntas sintéticas y oficiales. Úsalas para volumen, no como única verdad.
- **Adaptador lineal (lección 9):** aprender W (1024 × 1024) con mínimos cuadrados para acercar preguntas a sus trozos. Sin regularización, hit@5 = 1.00 en entrenamiento y 0.70 en las reservadas: **sobreajuste** de libro. Pariente simple del ajuste fino (`uv run curso glosario fine-tuning`).
- **Dos saltos (lección 10):** preguntas que necesitan dos trozos ("Café Aurora con termo" = precio + descuento). Descomponer con el LLM cuesta 1 llamada y ~2 búsquedas más, y la descomposición también se equivoca.
- **Autoconsulta (lección 10):** el LLM (`llama3.1:8b`) extrae `{tipo, año}` en JSON validado y se convierte en un filtro de Qdrant, con plan B (relajar el filtro) si salen 0 resultados.
- **Recuperación contextual (Anthropic, 2024):** un LLM escribe 1-2 frases que sitúan cada trozo en su documento. Aquí costó 40 llamadas y ≈ 26.000 tokens y no superó al encabezado fijo del nivel 4 (MRR 0.96 vs 0.99): con documentos cortos y bien titulados, no compensa.
- **Multivector y MaxSim:** un vector por frase (`MultiVectorConfig(comparator=MAX_SIM)`, colección `n5_multi`); `MaxSim = Σ_q max_d coseno(q, d)`. En preguntas sobre detalles enterrados, hit@1 0.70 → 0.90 con 4,5 veces la memoria.
- **Caché del prefijo:** lo fijo primero (instrucciones, documentos), lo variable al final (la pregunta), para que el motor reutilice lo ya procesado.

**Otras bases vectoriales, en una línea (sin instalarlas):**

- **FAISS** (Meta) es una librería, no un servidor. Sus índices se nombran con una "receta": `"Flat"` (fuerza bruta, exacta), `"HNSW32"` (grafo HNSW con 32 vecinos por nodo), `"IVF1024,PQ32"` (1.024 grupos por *k-means* + vectores comprimidos en 32 bytes). Los índices IVF y PQ necesitan `train()` con vectores de ejemplo **antes** de `add()`. Para coseno se usa `IndexFlatIP` (producto interno) con vectores **normalizados**. Se instala con `pip install faiss-cpu` (no viene en el entorno del curso).
- **pgvector** agrega vectores a PostgreSQL. Operadores: `<->` distancia euclidiana, `<#>` producto interno **negativo**, `<=>` distancia coseno. El índice se crea con la **clase de operador** que coincide con el operador de tus consultas (`vector_l2_ops`, `vector_ip_ops`, `vector_cosine_ops`); si no coinciden, PostgreSQL ignora el índice y recorre toda la tabla, cosa que `EXPLAIN ANALYZE` deja ver (`Index Scan` frente a `Seq Scan`). Requiere descargar una imagen de Docker (`pgvector/pgvector`) que el curso no instala.

## Conceptos clave

- **Conjunto de evaluación:** preguntas fijas con su respuesta conocida, para medir siempre igual.
- **Relevante:** trozo que contiene la información correcta (aquí: misma `fuente` y contiene `debe_contener`).
- **hit@k / hit rate@k:** ¿hay al menos un relevante en los k primeros? / su promedio.
- **recall@k:** fracción de todos los relevantes que aparecen en los k primeros.
- **precision@k:** fracción de los k recuperados que son relevantes.
- **MRR:** promedio de 1/posición del primer relevante.
- **BM25:** búsqueda por palabras clave; premia palabras raras (IDF).
- **IDF:** cuán rara es una palabra en la colección; más rara = más valiosa.
- **Búsqueda híbrida:** combinar vectorial + BM25.
- **RRF:** fusión de rankings sumando 1/(constante + posición).
- **Reranking:** reordenar pocos candidatos con un modelo más preciso.
- **Bi-encoder:** convierte pregunta y trozo en vectores por separado y los compara con coseno (la búsqueda con embeddings).
- **Cross-encoder:** modelo que lee pregunta y trozo juntos y da un puntaje de relevancia (ej. `bge-reranker`).
- **Umbral de score:** score mínimo para considerar que hay información útil.
- **Query rewriting / multi-query / HyDE:** técnicas para mejorar la consulta antes de buscar.
- **Fidelidad (faithfulness):** la respuesta solo afirma lo que está en el contexto.
- **LLM-as-judge:** usar un LLM para puntuar respuestas con una rúbrica.
- **Experimento A/B:** comparar dos configuraciones cambiando una sola variable.
- **nDCG:** métrica de orden con relevancia graduada (0/1/2), descontando por posición.
- **Perdido en el medio:** los LLM aprovechan peor la información del medio de un contexto largo.
- **Bootstrap pareado / intervalo de confianza:** remuestrear las preguntas para saber cuánto se puede fiar una diferencia.
- **Preguntas reservadas (ajuste / prueba):** elegir con unas, reportar con otras que no se miraron.
- **Fusión lineal (α):** suma ponderada de puntajes normalizados de dos buscadores.
- **Vector disperso:** vector enorme casi todo en ceros que se guarda como pares `{índice: peso}` (BM25 en Qdrant).
- **Named vectors:** varios vectores con nombre en un mismo punto de Qdrant.
- **Prefijos de instrucción:** texto que algunos modelos esperan delante de preguntas y documentos (`search_query: `).
- **Búsqueda asimétrica:** consulta corta contra documentos largos (HyDE y los prefijos la atacan).
- **Salida estructurada (esquema JSON):** obligar al LLM a responder con claves y tipos fijos.
- **MMR:** elegir trozos relevantes pero poco redundantes entre sí.
- **Kappa de Cohen:** acuerdo entre juez y persona descontando el azar.
- **Precisión / recall de contexto:** cuánto de lo enviado sirve / cuánto de lo necesario llegó.
- **Error silencioso:** fallo que no lanza excepción pero baja la calidad.
- **MTEB:** tabla pública de modelos de embeddings; sirve para preseleccionar, no para decidir.
- **p50 / p95 / p99:** percentiles de latencia; el p95 mide la cola lenta.

## Errores comunes

- **Evaluar con 2 o 3 preguntas "a ojo".** Siempre que puedas, usa el conjunto completo y mira las métricas.
- **Cambiar varias cosas a la vez.** Si cambias chunk y k juntos y mejora, no sabes cuál de los dos ayudó.
- **Confundir hit rate con recall.** Hit pregunta "¿al menos uno?"; recall pregunta "¿qué fracción de todos?".
- **Creer que la híbrida siempre gana.** En nuestro corpus, a veces BM25 mete ruido y la híbrida queda por debajo de la vectorial. Por eso se mide.
- **Aplicar un umbral al puntaje RRF.** Ese puntaje mide posiciones, no parecido. El umbral va sobre el coseno o sobre el reranker.
- **Mostrar al usuario el documento hipotético de HyDE.** Es solo para buscar; puede tener datos inventados.
- **Creerle ciegamente al LLM juez.** Revisa una muestra a mano y conoce sus sesgos.
- **Ajustar el sistema hasta que el conjunto de evaluación salga perfecto.** Eso es sobreajuste: guarda algunas preguntas nuevas para comprobar al final.
- **Subir k "porque el recall sube".** El trozo correcto puede quedar perdido en el medio de un contexto largo.
- **Ajustar HNSW cuando el problema es el modelo de embeddings.** Mide primero con búsqueda exacta.
- **Elegir el modelo con más dimensiones "porque es mejor".** Mide con tu set: más dimensiones = más memoria, no más calidad.
- **Olvidar los prefijos de un modelo que los necesita** (o ponerlos solo al indexar). No da error.
- **Copiar un umbral de score de un modelo a otro.** Cada modelo tiene su escala de coseno.
- **Leer la nota del juez con una regex ingenua.** Pide un esquema JSON.
- **Aplicar el umbral al score de HyDE.** El párrafo inventado "suena" al dominio y sube el score.

## Tu ruta en este nivel

1. Lee esta teoría: `uv run curso leer 5`
2. Haz las lecciones en orden (en VS Code, celda a celda, o con `uv run python niveles/nivel_5_rag_avanzado/lecciones/01_medir_la_busqueda.py`):
   - `01_medir_la_busqueda.py` · `02_bm25_e_hibrida.py` · `03_reranking.py` · `04_reescritura_de_consultas.py` · `05_evaluar_respuestas.py` · `06_experimentos_ab.py` · `07_duelo_1024_vs_768.py` · `08_errores_silenciosos.py`
   - 🔎 Opcionales: `09_profundizar_sinteticas_y_adaptador.py` · `10_profundizar_recuperacion_avanzada.py`
3. Comprueba lo aprendido: `uv run curso quiz 5`
4. Programa: `uv run curso ejercicios 5` y corrige con `uv run curso ejercicio 5.1` (¿atascado? `uv run curso pista 5.1`)
5. Resuelve el caso práctico: `uv run curso caso 5`
6. Demuestra lo que sabes: `uv run curso examen 5`

Necesitas encendidos **Ollama** (con `bge-m3` y `gemma3:4b`; la lección 7 necesita `nomic-embed-text`, y la 10 usa `llama3.1:8b` si está) y **Qdrant** (`docker compose up -d`). Las lecciones crean colecciones con el prefijo `n5_`.

## 🧪 Míralo en el laboratorio

Arranca el laboratorio (`uv run laboratorio`, o `INICIAR.bat`) y abre cada estación:

| estación | experimento | qué observar |
|---|---|---|
| [texto-vector](http://localhost:8000/#texto-vector) | Convierte "E-47" y luego "E-34" y mira sus tokens y su vector | Para el modelo son dos textos cortos casi iguales (mismos tokens salvo un número): por eso la vectorial confunde códigos y BM25 ayuda (§4). Compruébalo midiendo su coseno en la estación similitud o en el mapa. |
| [similitud](http://localhost:8000/#similitud) | Arrastra un vector para alargarlo sin cambiar su dirección | El coseno no cambia, el producto punto sí: el error silencioso de `Dot` sin normalizar (§12). |
| [mapa](http://localhost:8000/#mapa) | Escribe "NB-2207" y luego "¿Qué código de cliente doy al soporte?"; mira el panel BM25 y el de fuera de dominio | Con el código solo, el punto cae lejos de su trozo y el panel BM25 muestra el IDF alto del token raro. Prueba "¿Cuál es la capital de Francia?": igual salen k vecinos (§7). |
| [trocear](http://localhost:8000/#trocear) | Cambia el tamaño de trozo entre 300 y 800 y el solapamiento | Con nuestras secciones cortas, 600 y 800 casi no cambian los trozos (lección 6); un dato puede quedar "partido" entre dos trozos (§3, etiqueta "trozo partido"). |
| [rag](http://localhost:8000/#rag) | Misma pregunta con k = 1, 4 y 8, en modo vectorial e híbrido | Más k = más contexto y más ruido ("perdido en el medio", §3); compara si la respuesta cita bien sus fuentes (§9). |
| [qdrant](http://localhost:8000/#qdrant) | Inserta un texto, mira su id y su payload en la tabla, y abre el panel del filtro por payload | Piensa qué pasaría si cada re-indexado generara un id aleatorio: puntos duplicados sin ningún error (§12). La petición REST real del filtro es lo mismo que construye la autoconsulta (lección 10). |
| [comparar-modelos](http://localhost:8000/#comparar-modelos) | Compara bge-m3 (1024), nomic (768), all-minilm (384) y qwen3-embedding (2560); prueba truncar y cuantizar | Más dimensiones no garantiza más calidad; memoria = N × d × bytes; qué modelos aguantan el truncado (MRL) (§11 y §13). |
| [progreso](http://localhost:8000/#progreso) | Después de `uv run curso quiz 5` y `uv run curso examen 5` | Aciertos por tema: ¿fallas más en métricas, juez o experimentos? Necesitas 90 % en el examen. |

## Para saber más

- Qdrant · Búsqueda híbrida: https://qdrant.tech/articles/hybrid-search/
- Cormack et al. (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- BAAI · bge-reranker (cross-encoder): https://huggingface.co/BAAI/bge-reranker-v2-m3
- Gao et al. (2022), *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE): https://arxiv.org/abs/2212.10496
- Liu et al. (2023), *Lost in the Middle: How Language Models Use Long Contexts*: https://arxiv.org/abs/2307.03172
- Anthropic (2024), *Introducing Contextual Retrieval*: https://www.anthropic.com/news/contextual-retrieval
- MTEB (tabla de modelos de embeddings): https://huggingface.co/spaces/mteb/leaderboard
- Qdrant · Query API e híbrida en el servidor: https://qdrant.tech/documentation/concepts/hybrid-queries/
