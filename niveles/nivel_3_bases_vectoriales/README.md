# Nivel 3 · Búsqueda semántica y bases de datos vectoriales

En el nivel 2 aprendiste a convertir un texto en un vector (un embedding) y a medir si dos vectores se parecen con la similitud coseno. Ahora toca el siguiente paso: **buscar**. Ya no vas a comparar dos frases, sino una pregunta contra cientos, miles o millones de textos, y quedarte con los más parecidos en milisegundos.

## En este nivel

Al terminar sabrás:

- Explicar con un ejemplo por qué **buscar por palabras** falla donde **buscar por significado** acierta (y al revés).
- Qué es el **top-k** y cómo se calcula con una **búsqueda exacta por fuerza bruta**.
- Construir tu propia **mini base vectorial** con numpy.
- Estimar el **coste de buscar** (N × d operaciones) y la **memoria** que ocupan tus vectores (N × d × 4 bytes).
- Por qué existen las **bases de datos vectoriales**: persistencia, escala, filtros y búsqueda aproximada (**ANN**).
- La intuición de **HNSW** y el trato **recall vs. velocidad**.
- Usar **Qdrant**: colección, punto (id + vector + payload), métrica, `upsert`, `query_points`, filtros, `scroll`, actualizar, borrar y el panel `/dashboard`.
- Elegir entre **Qdrant, Chroma, pgvector, FAISS, Milvus y Weaviate**.
- Qué se puede cambiar en una colección y qué no (`size` y métrica, nunca), y cómo elegir ids y payload sin sorpresas.

> **Cómo leer este nivel:** el camino principal son las secciones 1 a 9 sin los bloques **🔎 Profundizar**. Esos bloques (y las celdas 🔎 de las lecciones) responden el "¿y por qué?" con más detalle: puedes saltarlos la primera vez y volver cuando quieras. Al final tienes **🧪 Míralo en el laboratorio** con experimentos visuales.

> Aún **no** hacemos RAG ni cortamos documentos en trozos (eso es el nivel 4). Aquí trabajamos con fichas cortas que ya vienen preparadas, como las preguntas frecuentes de Nébula Café.

---

## Teoría en 10 minutos

### 1. Buscar por palabras vs. buscar por significado

Imagina que un cliente de Nébula Café escribe en la app:

> "¿Puedo llevar a mi perro?"

En las preguntas frecuentes la respuesta está bajo el título **"¿Puedo ir con mi mascota?"**, y dice *"Se admiten perros y gatos con correa..."*.

Un buscador **por palabras** compara letras. Primero quita las **palabras vacías** (las que aparecen en todas partes y no dicen nada del tema, como "a", "mi" o "puedo") y se queda con `llevar` y `perro`. Luego cuenta cuántas de esas palabras aparecen en cada ficha:

- En la ficha de mascotas pone `perros` (en plural) y `mascota`, pero nunca `perro`. Para la computadora, `perro` y `perros` son palabras distintas: **0 coincidencias**.
- Peor aún: la ficha **"¿Los locales son accesibles?"** termina con *"el equipo puede **llevar** el pedido a la terraza"*. Comparte `llevar`, así que suma 1 y queda **primera**. Coincidir en una palabra no significa hablar de lo mismo.

Un buscador **semántico** compara **significados**: convierte la pregunta y cada ficha en vectores (embeddings) y busca el vector más cercano. "Perro" y "mascota" viven cerca en el espacio de significados, así que **acierta**.

```
  Búsqueda por PALABRAS                      Búsqueda SEMÁNTICA
  ---------------------                      ------------------
  consulta: {llevar, perro}                  embed("¿Puedo llevar a mi perro?")
                                                      │
  ficha de mascotas:     0 coincidencias              ▼   compara con todos los vectores
  ficha de accesibilidad: 1 ("llevar") <- top-1  [0.67] ¿Puedo ir con mi mascota?   <- top-1
                         ¡equivocada!            [0.45] ¿Qué medios de pago aceptan?
                                                 [0.43] ¿Se puede trabajar con el computador?
```

¿Entonces las palabras no sirven? ¡Sí sirven! Son muy buenas para **códigos exactos y nombres propios**: si un barista busca `E-47` (un código de error de la máquina Vesta 3000), quiere exactamente ese código, no "algo parecido" como `E-34`. En el nivel 5 combinarás ambas (búsqueda híbrida).

En la lección 1 lo mides con un marcador (FAQ + fichas de la máquina, top-1 / top-3 por tipo de consulta):

| Tipo de consulta | Ejemplo | Palabras | Semántica |
|---|---|---|---|
| Paráfrasis | "La máquina dice que le falta agua" → ficha E-21 | Falla casi siempre (las palabras no coinciden) | Acierta casi siempre |
| Código que existe | "E-47" | Coincidencia **exacta** | Suele acertar, pero por **poco margen** (E-47 0,48 vs. E-34 0,43) |
| Código que **no** existe | "E-48" | No devuelve nada (¡correcto!) | Devuelve igual 3 códigos "parecidos" |

### 2. El top-k

Buscar = **ordenar todos los textos por parecido y quedarte con los k primeros**. A eso se le llama **top-k**.

- `k = 1` → solo el mejor resultado.
- `k = 3` → los tres mejores (lo habitual cuando después se los pasarás a un LLM).

Ojo: el top-k **siempre devuelve k resultados**, aunque ninguno tenga que ver con la pregunta. Si preguntas "¿Cuál es la capital de Francia?" a la FAQ de Nébula, también te devolverá 3 fichas... con puntajes bajos. Por eso a veces se usa un **umbral** de similitud mínima.

### 3. Búsqueda exacta por fuerza bruta (y cuánto cuesta)

La forma más simple de buscar es comparar la consulta con **todos** los vectores, uno por uno:

```
consulta ──►  vector 1   → 0.12
              vector 2   → 0.67   ◄── el mejor
              vector 3   → 0.45
              ...
              vector N   → 0.08
```

Cada comparación (producto punto) necesita **d multiplicaciones**, donde **d** son las dimensiones del vector (1024 con `bge-m3`). Con **N** vectores:

```
coste de una búsqueda exacta  ≈  N × d  multiplicaciones
```

| N vectores | d | Multiplicaciones por búsqueda |
|---|---|---|
| 8 (la FAQ de Nébula) | 1024 | 8.192 |
| 100.000 | 1024 | 102.400.000 |
| 10.000.000 | 1024 | 10.240.000.000 |

Es **exacta** (nunca se equivoca) y con unos miles de vectores es rapidísima. Pero el coste crece **en línea recta** con N: el doble de vectores, el doble de tiempo. Con millones de vectores y muchas consultas por segundo, se vuelve lenta y cara.

**¿Qué significa O(N·d)?** Los informáticos resumen "cómo crece el costo" con la notación **O(·)** (se lee "orden de"). No da segundos: dice qué le pasa al trabajo cuando crecen los datos.

| Notación | Si los datos se duplican, el trabajo... | Ejemplo |
|---|---|---|
| O(1) | no cambia | leer un punto por su id |
| O(log N) | sube un paso más | buscar en una lista ordenada |
| O(N) | se duplica | revisar una lista entera |
| **O(N·d)** | se duplica si duplicas N **o** si duplicas d | **la búsqueda por fuerza bruta** |

O sea, hay **dos palancas**: cuántos vectores tienes (N) y cuántas dimensiones tiene cada uno (d). Para 1.000.000 de vectores:

| d (modelo típico) | Multiplicaciones por búsqueda | Comparado con 1024 |
|---|---|---|
| 384 (`all-minilm`) | 384.000.000 | 37,5 % |
| 768 (`nomic-embed-text`) | 768.000.000 | 75 % → **25 % menos trabajo** |
| 1024 (`bge-m3`) | 1.024.000.000 | 100 % |
| 2560 (`qwen3-embedding:4b`) | 2.560.000.000 | 250 % |

En la lección 3 lo mides: una recta por cada d, y la razón tiempo(1024) / tiempo(768) sale cerca de 1024 / 768 ≈ 1,33.

**Buscar no es lo mismo que embeber.** Una consulta tiene dos costos que dependen de cosas distintas:

```
 pregunta ──► [ EMBEBER ]  ──► vector ──► [ BUSCAR ] ──► top-k
              depende del MODELO:          depende de N × d
              tamaño (parámetros), tokens, (cuántos vectores
              lote y GPU o CPU             y cuántas dimensiones)
```

Con la FAQ de Nébula, embeber la pregunta tarda unos **milisegundos** y buscarla, **microsegundos** (lo mides en la lección 2). Un modelo más chico embebe más rápido; un modelo de menos dimensiones hace más barata la búsqueda. Son palancas distintas.

### 4. ¿Cuánta memoria ocupan los vectores?

Cada número de un embedding es un `float32`, que ocupa **4 bytes**. Entonces:

```
memoria ≈ N × d × 4 bytes
```

- La FAQ de Nébula (8 fichas × 1024 × 4) = 32.768 bytes. Nada.
- 100.000 vectores × 1024 × 4 = 409.600.000 bytes ≈ **410 MB**.
- 1.000.000 de vectores × 1024 × 4 ≈ **4,1 GB**.

**Los 4 bytes no son obligatorios.** Un número se puede guardar con menos precisión:

| Tipo de número | Bytes por número | Un vector de `bge-m3` (1024) | Un vector de `nomic` (768) |
|---|---|---|---|
| float32 (lo que entrega Ollama) | 4 | 4.096 B (4 KiB) | 3.072 B (3 KiB) |
| float16 | 2 | 2.048 B | 1.536 B |
| int8 | 1 | 1.024 B | 768 B |
| binario (1 bit) | 1/8 | 128 B | 96 B |

```
memoria de los vectores ≈ N × d × bytes por número
```

**Dimensión y precisión son palancas independientes**: 1024 dimensiones en float16 (2.048 B) ocupan **menos** que 768 en float32 (3.072 B). En la lección 3 guardas los mismos vectores con `np.save` en cada tipo y el tamaño del archivo coincide al byte con la cuenta (más 128 bytes de cabecera).

Qdrant puede guardar los vectores directamente en float16 o uint8 (`VectorParams(datatype=...)`). Ojo: así el original en float32 **se pierde**. La **cuantización** (🔎 más abajo) es distinta: guarda una copia comprimida **y conserva** el original.

**Y eso es solo la parte de los vectores.** Una colección real de Qdrant ocupa más:

```
memoria total ≈ vectores  +  grafo HNSW  +  payload e índices  +  margen
                N×d×4        ≈ N×m×2×4      (lo que guardes)       (Qdrant trabaja con copias
                                                                    temporales al reorganizarse)
```

Ejemplo con 1.000.000 de vectores de `bge-m3` (m = 16, el valor por defecto de Qdrant):

| Parte | Cuenta | Tamaño |
|---|---|---|
| Vectores | 1.000.000 × 1024 × 4 B | 4,10 GB |
| Grafo HNSW (capa 0 con 2·m = 32 enlaces de 4 B por punto) | 1.000.000 × 16 × 2 × 4 B | 0,13 GB |
| Payload + índices de payload (≈ 600 B por punto: un trozo de texto corto y sus metadatos) | 1.000.000 × 600 B | 0,60 GB |
| Margen (copias temporales mientras optimiza, versiones de puntos, etc.) | lo que falta | ~1,3 GB |
| **Total** | 4,10 × **1,5** | **≈ 6,14 GB** |

De ahí sale la regla práctica de la documentación de Qdrant: **vectores × 1,5**. No es una fórmula exacta: es un margen. Fíjate que el grafo pesa poco (≈ 3 %); lo que más puede crecer es el **payload** (si guardas textos largos, súmalo aparte).

### 5. Tu mini base vectorial

Con lo anterior ya puedes armar una base vectorial "de juguete" con numpy:

```
        textos                     matriz de vectores (normalizados)
  ┌──────────────────────┐        ┌────────────────────────────┐
  │0 ¿Puedo ir con mi... │        │ 0.01 -0.03  0.02 ...  0.04 │
  │1 ¿Hay wifi?          │        │-0.02  0.05  0.00 ... -0.01 │
  │2 ¿Se puede trabajar..│        │ 0.03  0.01 -0.04 ...  0.02 │
  └──────────────────────┘        └────────────────────────────┘
          agregar(textos, vectores)  → añade filas
          buscar(vector, k)          → matriz @ consulta, ordena, top-k
```

Funciona... pero tiene problemas serios en un proyecto real:

1. **Persistencia**: vive en la RAM. Cierras Python y se pierde todo.
2. **Escala**: busca por fuerza bruta. Con millones de vectores, lento.
3. **Filtros**: si quieres "solo fichas del menú que cuesten menos de $3.000", tienes que programarlo tú.
4. **Actualizar y borrar**: cambiar un dato o eliminar una ficha es incómodo.
5. **Varios usuarios a la vez**: no está pensada para servir a una app.

### 6. Por qué existen las bases de datos vectoriales

Una **base de datos vectorial** resuelve justamente esos cinco problemas: guarda los vectores en disco, los sirve por red a tu app, permite filtrar por datos extra y, sobre todo, busca **muy rápido** usando **búsqueda aproximada** (ANN, *Approximate Nearest Neighbors*).

La idea de ANN: **no comparar con todos**. Se acepta que, de vez en cuando, falte alguno de los verdaderos más cercanos a cambio de buscar cientos de veces más rápido.

Para medir cuánto se pierde se usa el **recall@k**:

```
recall@k = (cuántos de los k verdaderos más cercanos encontró) / k
```

Si la búsqueda exacta dice que los 10 mejores son A, B, C... J, y la aproximada encuentra 9 de esos 10, el recall@10 es 0,9.

> ⚠️ **El recall del índice no es el recall del RAG** (aunque se llamen igual). El de aquí compara la búsqueda aproximada con la **exacta**: mide cuánto pierde el atajo. En el nivel 5 verás el recall del RAG: ¿el trozo **correcto para la pregunta** salió entre los k primeros? Puedes tener un índice con recall 1,00 (búsqueda exacta) y un RAG que igual no encuentra la respuesta, porque el modelo de embeddings o el troceado no ayudan.

Y mídelo siempre con datos parecidos a los reales: con vectores **al azar**, el mismo índice parece mucho peor de lo que es (en la lección 3, un IVF pasa de recall 0,96 con datos con estructura a 0,40 con vectores al azar). Los vectores aleatorios sirven para medir **tiempo y memoria**, no recall.

Ojo: una base vectorial **no** da resultados "más inteligentes". Con los mismos embeddings, la búsqueda exacta de numpy ya da los vecinos ideales; la calidad del significado depende del **modelo de embeddings**. Y no siempre hace falta: si tienes unas decenas o unos miles de vectores, los usa un solo programa y casi no cambian, numpy (fuerza bruta + guardar la matriz en un archivo) alcanza de sobra. La base vectorial compensa cuando aparecen sus razones: muchos vectores, filtros, varios usuarios a la vez o datos que cambian seguido.

### 7. Intuición de HNSW: un mapa con atajos

**HNSW** (*Hierarchical Navigable Small World*) es el método de búsqueda aproximada que usa Qdrant (y muchas otras). Piensa en cómo llegas a una dirección en una ciudad que no conoces:

1. Primero tomas la **autopista** (pocos puntos, saltos largos) y te acercas a la zona.
2. Luego bajas a las **avenidas** (más puntos, saltos medianos).
3. Al final recorres las **calles** del barrio (todos los puntos, pasos cortos) hasta la puerta.

HNSW construye un **grafo**: cada vector está conectado con sus vecinos parecidos. Y arma varias capas, de la más rala (pocos vectores, "atajos" largos) a la más densa (todos los vectores):

```
Capa 2 (autopista)   A ───────────────────────── F
                     │                            │
Capa 1 (avenidas)    A ─────── C ─────── E ────── F
                     │         │         │        │
Capa 0 (calles)      A ─ B ─── C ─ D ─── E ─ ★ ── F ─ G
                                             ▲
                                  la consulta cae cerca de aquí
```

La búsqueda entra por arriba, salta hacia la zona correcta, baja de capa y refina. Así visita **unos cientos** de vectores en lugar de **millones**.

- **Más exploración** (más vecinos por nodo, más candidatos revisados) → más recall, pero más lento y más memoria.
- **Menos exploración** → más rápido, pero algún vecino real se puede escapar.

Ese es el trato **recall vs. velocidad**. En la lección 3 lo verás con números usando una versión de juguete (agrupar vectores y revisar solo los grupos cercanos: un índice **IVF**), y en la lección 4 con un HNSW de verdad dentro de Qdrant.

**¿Plano, HNSW o IVF?** Los tres "tipos de índice" que vas a encontrar:

| | Plano (fuerza bruta) | HNSW (grafo por capas) | IVF (celdas con centroide) |
|---|---|---|---|
| ¿Exacto? | Sí (recall = 1) | No; se ajusta con `ef` | No; se ajusta con `nprobe` |
| Tamaño ideal | Hasta decenas de miles de vectores | De cientos de miles a muchos millones | Muchos millones con poca RAM |
| RAM extra | Ninguna | El grafo (enlaces por vector) | Poca (los centroides) |
| Inserciones | Inmediatas | Sí, se agregan al grafo | Sí, pero si los datos cambian mucho hay que reentrenar |
| Entrenamiento | No | No | Sí (k-means) |
| Filtros muy restrictivos (pocos puntos cumplen) | **Gana**: compara solo esos pocos | Le cuesta: el grafo "salta" por puntos que no cumplen | Igual que HNSW |

**Con el corpus de Nébula, un ANN no aporta nada**: 8 fichas × 1024 = 8.192 multiplicaciones, unos microsegundos. Qdrant lo sabe y, con pocos puntos, ni siquiera construye el grafo (lo ves en la lección 4: `indexed_vectors_count = 0`).

#### 🔎 Profundizar: HNSW por dentro (búsqueda voraz, `m`, `ef_construct` y `hnsw_ef`)

*Opcional. Si es tu primera lectura, puedes saltarlo.*

HNSW (Malkov y Yashunin, 2016) junta dos ideas antiguas:

- **Redes de "mundo pequeño"**: el experimento de Milgram (1967), de donde viene lo de "seis grados de separación", y el modelo de Watts y Strogatz (1998) mostraron que unos pocos enlaces largos bastan para llegar a cualquier nodo en pocos saltos.
- **Skip lists** (Pugh, 1990): una lista con varios "pisos"; arriba pocas paradas (saltos largos), abajo todas.

La búsqueda es **voraz** (*greedy*): estás en un nodo, miras a sus vecinos y saltas al que esté más cerca de la consulta; repites hasta que ningún vecino mejora. Eso se hace en cada capa, de arriba abajo. En la **capa 0** no se conforma con un solo camino: mantiene una **lista de candidatos** de tamaño `ef` (los mejores vistos hasta ahora) y sigue explorando desde ellos, para no quedarse atascada en un "falso mínimo".

En la lección 3 (🔎) construyes un grafo navegable de 2.000 puntos en 2D y lo mides: con 2 vecinos por nodo la búsqueda voraz casi nunca llega al más cercano (se atasca); con 8 llega en ~94 % de los casos y con 16 en ~99 %; y una **capa de arriba** reduce casi a la mitad las distancias calculadas.

Los tres mandos de HNSW en Qdrant:

| Parámetro | Dónde se fija | Qué hace | Por defecto en Qdrant |
|---|---|---|---|
| `m` | Al crear la colección (`hnsw_config`) | Vecinos por nodo (la capa 0 guarda **2·m**). Más `m` = más recall, sobre todo en muchas dimensiones; grafo más grande (≈ N × m × 2 × 4 bytes) y construcción más lenta. **Cambiarlo obliga a reconstruir el grafo** | 16 |
| `ef_construct` | Al crear la colección (`hnsw_config`) | Candidatos que mira al **insertar** cada nodo. Más = grafo de mejor calidad (más recall con el mismo `hnsw_ef`) y construcción más lenta. **No cambia la memoria final ni el costo de buscar** | 100 |
| `hnsw_ef` | En **cada búsqueda** (`search_params=SearchParams(hnsw_ef=...)`) | Tamaño de la lista de candidatos al **buscar**. Más = más recall y más latencia. Se ajusta por consulta **sin reconstruir nada**; Qdrant usa **max(hnsw_ef, k)**. Es el mando principal en producción | igual a `ef_construct` |

En la lección 4 lo mides con 20.000 vectores: con `hnsw_ef` = 1 y = 10 el recall@10 es el mismo (~0,85-0,9, porque se usa max(ef, k) = 10), con 32 sube a ~0,99 y con 128 llega a 1,00. Y al bajar `m` a 4 (Qdrant reconstruye el grafo), el recall con `hnsw_ef = 10` cae a menos de la mitad (~0,4).

#### 🔎 Profundizar: centroides, k-means e IVF

*Opcional.*

Un **centroide** es el **promedio** de varios vectores: el "centro" de un grupo. Sirve para resumir (el centroide de todas las frases de un documento) o para clasificar (¿a qué centroide se parece más esta pregunta?). En la lección 3 (🔎), clasificar las preguntas de `datos/evaluacion.json` por el centroide de cada documento de Nébula acierta 16 de 19. Pero ojo: **el promedio de cosas muy distintas no representa a ninguna**. El centroide de "se admiten perros..." + "Café Aurora... $3.900" queda entre medio: para "¿Puedo llevar a mi perro?" la frase de mascotas gana (0,63) al centroide (0,58).

**k-means** (Lloyd, 1957; publicado en 1982) agrupa vectores **sin etiquetas**: elige k centroides, asigna cada vector al más cercano, mueve cada centroide al promedio de sus vectores, y repite.

Un índice **IVF** (*Inverted File*, archivo invertido) usa k-means para repartir los vectores en **`nlist`** celdas y, al buscar, revisa solo las **`nprobe`** celdas cuyo centroide se parece más a la consulta. Construir es barato y gasta poca memoria, pero hay que **entrenarlo** con datos representativos y el recall depende mucho de `nprobe`. Es el índice `IndexIVFFlat` de FAISS, `IVF_FLAT` de Milvus y `ivfflat` de pgvector (allí `lists` y `probes`). En la lección 3, con k-means las celdas quedan más parejas que con centroides al azar y se pierden menos vecinos con el mismo `nprobe`.

#### 🔎 Profundizar: LSH, un "hash" que junta lo parecido

*Opcional.*

**LSH** (*Locality-Sensitive Hashing*, Indyk y Motwani, 1998) es otra forma de no revisar todo. Se eligen `b` direcciones al azar y cada vector se resume en `b` bits: 1 si queda del lado positivo de cada dirección, 0 si no. Vectores parecidos tienen códigos parecidos (pocos bits distintos: **distancia de Hamming**). Al buscar, se miran los códigos más parecidos y solo esos se comparan de verdad. En la lección 3, revisando solo el 2 % de 20.000 vectores: con 16 bits el recall@10 es ~0,44; con 64 bits, ~0,87; con 256 bits, 1,00. Es la misma idea que la **cuantización binaria** (guardar el signo de cada dimensión).

#### 🔎 Profundizar: la maldición de la dimensionalidad

*Opcional.*

La expresión es de Richard **Bellman (1957)**. En muchas dimensiones pasan cosas raras:

- Dos vectores **al azar** quedan casi perpendiculares: su coseno se concentra en 0 con una desviación de ≈ **1/√d** (con d = 1024, ≈ 0,03).
- Desde un punto al azar, la distancia al más cercano y al más lejano casi no se diferencian: (máx − mín) / mín baja de ~763 con d = 2 a ~0,12 con d = 1024. "El más cercano" pierde sentido.

¿Por qué funciona entonces la búsqueda con embeddings? Porque **no son azar**: las frases de Nébula con `bge-m3` tienen coseno medio ~0,42 entre sí (no 0), viven agrupadas en una zona pequeña del espacio (tienen menos "dimensiones efectivas"). Y por eso los índices aproximados son difíciles: cuanto más se parecen los datos al azar, peor les va. Todo esto lo mides en la lección 3 (🔎).

### 8. Qdrant en pocas palabras

Qdrant es una base de datos vectorial de código abierto (escrita en Rust) que ya tienes corriendo en Docker en `http://localhost:6333`.

```
Qdrant
└── Colección "n3_faq"            (como una tabla; tiene tamaño de vector y métrica fijos)
    ├── Punto id=0
    │   ├── vector:  [0.01, -0.03, ..., 0.04]    (1024 números)
    │   └── payload: {"pregunta": "¿Hay wifi?", "fuente": "preguntas_frecuentes.md"}
    ├── Punto id=1
    └── ...
```

| Concepto | Qué es | En código (`qdrant_client`) |
|---|---|---|
| **Colección** | Conjunto de puntos con el mismo tamaño de vector y la misma métrica | `create_collection(..., vectors_config=VectorParams(size=1024, distance=Distance.COSINE))` |
| **Punto** | id + vector + payload | `PointStruct(id=0, vector=[...], payload={...})` |
| **Payload** | Datos extra en JSON: texto, fuente, precio, categoría... | `payload={"fuente": "menu.md", "precio": 3900}` |
| **Métrica** | Cómo se mide la distancia: `COSINE`, `DOT`, `EUCLID`, `MANHATTAN` | `distance=Distance.COSINE` |
| **upsert** | Inserta; si el id ya existe, lo **reemplaza** | `upsert(collection_name, points=[...])` |
| **query_points** | Busca los k vectores más parecidos (puede filtrar) | `query_points(collection_name, query=vector, limit=3, query_filter=...)` |
| **Filtro** | Condiciones sobre el payload | `Filter(must=[FieldCondition(key="fuente", match=MatchValue(value="menu.md"))])` |
| **scroll** | Recorre puntos por páginas, sin buscar | `scroll(collection_name, limit=100, scroll_filter=...)` |
| **Actualizar / borrar** | Cambiar el payload o eliminar puntos | `set_payload(...)`, `delete(...)` |

Sobre la **métrica**: los modelos de embeddings de texto como `bge-m3` se usan con **coseno** (lo que importa es la dirección del vector, no su largo). Con `COSINE`, Qdrant normaliza los vectores al guardarlos y el puntaje (`score`) va de -1 a 1: **más alto = más parecido**. Con `EUCLID` es al revés: es una distancia, y más bajo = más parecido.

Si haces esto → pasa esto (lección 4):

```
envías [3, 4] a una colección COSINE  ──►  retrieve(with_vectors=True) devuelve [0.6, 0.8]   (normalizado: largo 1)
envías [3, 4] a una colección DOT     ──►  retrieve(with_vectors=True) devuelve [3.0, 4.0]   (tal cual)
```

La métrica, igual que `size`, **se elige al crear la colección y no se puede cambiar después**. Si te equivocas, toca crear otra colección y volver a cargar.

**Qué se puede cambiar y qué no** en una colección ya creada:

| Se puede cambiar en caliente (`update_collection`) | **No** se puede cambiar (hay que crear otra colección) |
|---|---|
| Parámetros de HNSW (`m`, `ef_construct`): Qdrant reconstruye el grafo (estado `yellow` mientras tanto) | `size`: las dimensiones del vector (= el modelo de embeddings) |
| Cuantización (activarla, cambiarla) | La **métrica** (`COSINE`, `DOT`, `EUCLID`, `MANHATTAN`) |
| `on_disk` (vectores en RAM o en disco) y los optimizadores (por ejemplo `indexing_threshold`) | |

Por eso el modelo (que fija `size`) y la métrica hay que acertarlos desde el principio. En la lección 4 compruebas que `VectorParamsDiff` (lo que acepta `update_collection`) solo tiene `hnsw_config`, `quantization_config`, `on_disk` y `memory`.

**Ids estables:** si tu script de carga usa ids al azar (`uuid4`), cada vez que lo corres **se duplica todo** (en la lección 4: 16 puntos y fichas repetidas en el top-5 tras cargar dos veces 8 fichas). Con ids calculados a partir del contenido (`uuid5`), la segunda carga reemplaza a la primera (8 puntos).

**Filtrar dentro de la búsqueda** es clave. Si pides "las 3 bebidas más parecidas a *algo dulce* que cuesten $3.000 o menos", Qdrant filtra **mientras** busca y te devuelve 3 resultados que cumplen. Si buscaras primero el top-3 y filtraras después, podrías quedarte con 1 o con 0.

Un `Filter` tiene tres "cajones" de condiciones:

```
Filter(
    must=[A, B],      # deben cumplirse TODAS          (A Y B)
    should=[A, B],    # debe cumplirse AL MENOS UNA    (A O B)
    must_not=[A],     # no debe cumplirse NINGUNA      (NO A)
)
```

Cada condición es un `FieldCondition` sobre un campo del payload: `MatchValue(value="menu.md")` (igual a), `MatchAny(any=["clientes", "equipo"])` (igual a alguno de la lista) o `Range(gte=1000, lte=3000)` (rango numérico: `gt` = mayor que, `gte` = mayor o igual, `lt` = menor que, `lte` = menor o igual).

En colecciones grandes conviene crear un **índice de payload** para cada campo por el que filtras, indicando su tipo: `KEYWORD` para textos exactos (fuente, categoría, idioma), `INTEGER` o `FLOAT` para números (precio, año), `BOOL` para sí/no (disponible). El índice hace los filtros más **rápidos**; no cambia qué resultados salen.

- **Sin índice**, para evaluar el filtro Qdrant tiene que **leer el payload de cada candidato** y mirar el campo, uno por uno.
- **Con el tipo equivocado** (por ejemplo `KEYWORD`, que es para textos, sobre `precio`, que es un número), el índice queda **vacío** (0 puntos indexados): el filtro de rango sigue funcionando, pero sin acelerar, y lo que necesita un índice numérico (como ordenar con `order_by`) falla. Lo ves en la lección 5.
- **Cuándo crearlos:** mejor **antes de cargar los datos**, así se construyen junto con todo lo demás y Qdrant puede tenerlos en cuenta al armar el grafo HNSW.
- Y guarda los números **como números**: un precio guardado como texto (`"3900"`) no cumple un filtro `Range`.

**Qué guardar en el payload**: lo que necesites para **mostrar** (el texto) y para **filtrar y auditar**: `fuente`, `seccion`, `posicion`, un `hash` del texto (para saber si cambió), `modelo` y `dimension` (para detectar vectores hechos con otro modelo), `fecha` y `version_troceado`. El texto completo es cómodo pero **engorda** la colección (1.000.000 de trozos de ~2 KB ≈ 2 GB solo de texto). Al leer, `with_payload` acepta `True` (todo), `False` (nada) o una lista de campos (`["fuente"]`).

**Actualizar**: si solo cambian metadatos (por ejemplo "destacado" o "disponible"), usa `set_payload`: es barato, no toca el vector y **conserva** los demás campos. Si cambia el **texto**, cambia su significado: hay que recalcular el embedding y hacer `upsert` con el mismo id. Cuidado: `upsert` reemplaza el punto **entero**; un `upsert` sin payload **borra** el payload anterior. Y para **listar** puntos sin buscar por parecido (por ejemplo "todas las fichas del equipo") se usa `scroll`, que devuelve páginas de resultados.

#### 🔎 Profundizar: `order_by`, `count` estimado y por qué no paginar búsquedas

*Opcional.* `scroll(..., order_by="precio")` devuelve los puntos ordenados por un campo (necesita un índice numérico en ese campo). `count(..., exact=False)` estima usando los índices, mucho más rápido en colecciones enormes. Y paginar una búsqueda con `query_points(..., limit=10, offset=1000)` funciona, pero es caro: Qdrant tiene que encontrar los **offset + limit** = 1.010 mejores para devolverte los últimos 10. Para recorrer todo, `scroll`.

#### 🔎 Profundizar: ¿dónde viven los datos? WAL, volumen y `:memory:`

*Opcional.* Qdrant anota cada cambio primero en un **WAL** (*Write-Ahead Log*, un "diario" que permite recuperarse si se apaga de golpe) y luego lo pasa a los **segmentos**. Todo vive en `/qdrant/storage`, que en el curso es el volumen de Docker `qdrant_data`. `docker compose restart` y `down` + `up -d` conservan tus colecciones; **`down -v` las borra** (borra los volúmenes). `QdrantClient(":memory:")` o `QdrantClient(path=...)` es otra cosa: una versión local en Python, **sin servidor**, que busca por fuerza bruta; con `:memory:` todo se pierde al cerrar Python.

#### 🔎 Profundizar: REST vs. gRPC

*Opcional.* Qdrant atiende en **REST** (puerto **6333**, mensajes JSON: texto legible, lo que usan el dashboard y `curl`) y en **gRPC** (puerto **6334**, mensajes binarios **Protobuf**, más compactos). Un vector de 1024 números ocupa ~22.700 bytes escrito en JSON frente a 4.096 bytes en binario (~5,5 veces más). Por eso para cargar muchos vectores conviene `QdrantClient(url=..., prefer_grpc=True)` (en la lección 4, subir 1.000 vectores tardó la mitad por gRPC), y por eso una petición REST demasiado grande choca con el límite de 32 MB de Qdrant.

#### 🔎 Profundizar: varios vectores por punto (named vectors)

*Opcional.* Una colección puede declarar vectores **con nombre**, cada uno con su tamaño y métrica: `{"bge": VectorParams(size=1024, ...), "nomic": VectorParams(size=768, ...)}`. Cada punto guarda los dos y la búsqueda elige con `using="bge"`. Sirve para comparar modelos sobre los mismos ids y payload, y para **migrar poco a poco** de un modelo a otro. Lo haces en la lección 4 (colección `n3_duelo`).

**El panel web**: abre `http://localhost:6333/dashboard` en el navegador. Verás tus colecciones, podrás mirar los puntos con su payload e incluso ver un mapa 2D de los vectores.

### 9. El panorama: alternativas a Qdrant

| Herramienta | Qué es | Brilla cuando... | Ojo con... |
|---|---|---|---|
| **Qdrant** | Base vectorial dedicada (Rust), servidor con REST/gRPC | Quieres filtros potentes por payload, buen rendimiento y un panel web; desde un portátil hasta producción | Es un servicio más que mantener |
| **Chroma** | Base vectorial muy simple, se usa desde Python (incluso sin servidor) | Prototipos rápidos y proyectos pequeños | Menos opciones para escalar y operar en grande |
| **pgvector** | Extensión de PostgreSQL | Ya usas PostgreSQL: vectores y datos de negocio en la misma base, con SQL y transacciones | A gran escala vectorial, una base dedicada suele rendir mejor |
| **FAISS** | **Librería** de Meta para búsqueda de vectores (en memoria, con GPU opcional) | Necesitas máxima velocidad dentro de tu propio programa, investigación, lotes enormes | **No es una base de datos**: sin servidor, sin payload ni filtros "de serie"; la persistencia la manejas tú |
| **Milvus** | Base vectorial distribuida | Miles de millones de vectores y un equipo que opera clústeres | Más compleja de instalar y operar |
| **Weaviate** | Base vectorial con módulos (vectoriza por ti, búsqueda híbrida, GraphQL) | Quieres muchas funciones integradas | Más piezas que aprender |

Regla corta: **¿proyecto pequeño o prototipo?** Chroma o Qdrant. **¿Ya tienes PostgreSQL y unos cientos de miles de vectores?** pgvector. **¿Filtros complejos y crecer?** Qdrant (o Weaviate). **¿Miles de millones?** Milvus. **¿Solo necesitas un índice rápido en tu código?** FAISS.

#### 🔎 Profundizar: medir antes de elegir

*Opcional.* Las tablas comparativas de internet no sustituyen una medición con **tus** datos. El script `extras/medir_antes_de_elegir.py` carga el mismo corpus (las 68 frases de Nébula + 20.000 vectores sintéticos de 1024 dims), lanza las mismas 100 consultas y el mismo filtro en numpy y Qdrant (y en FAISS y Chroma **si los instalas**: el script no instala nada; pide permiso antes de descargar paquetes con `uv pip install faiss-cpu chromadb`). Mide tiempo de construcción, latencia p95, recall@10 con y sin filtro y qué pasa al reiniciar. Con 20.000 vectores, numpy (p95 ~2 ms) y Qdrant (~3 ms, la mayor parte es el viaje por red) empatan en recall (1,00): la diferencia está en filtrar, persistir y servir a varios programas.

### 10. 🔎 Profundizar (opcional): comprimir, recortar, comparar modelos y privacidad

*Nada de esta sección es necesario para el examen principal del nivel, pero responde preguntas que aparecen apenas usas una base vectorial en serio.*

#### 🔎 Comprimir vectores: cuantización escalar (int8), rescore y oversampling

La **cuantización escalar** convierte cada número float32 (4 bytes) en un entero de 8 bits (1 byte): se toma un rango [mín, máx] y se reparte en 256 escalones. Con `quantile=0.99` el rango ignora el 1 % de valores más extremos (si no, unos pocos valores raros estirarían el rango y desperdiciarían escalones). Resultado: **4 veces menos memoria** y distancias más rápidas, con una pequeña pérdida de precisión. Para recuperarla:

1. **oversampling**: se piden k × oversampling candidatos a la versión comprimida (por ejemplo 2 × 10 = 20);
2. **rescore**: se reordenan esos candidatos con los vectores **originales** y se devuelven los k mejores.

Por eso Qdrant **conserva los originales** (pueden ir a disco) y con `always_ram=True` deja la copia comprimida en RAM.

```
si buscas solo con int8              →  recall@10 ≈ 0,90 (numpy, lección 3) / 0,97 (Qdrant, lección 4)
si además haces rescore sin oversampling → igual: se reordenan los MISMOS 10 candidatos
si haces rescore con oversampling = 2    →  recall@10 ≈ 1,00
binario (1 bit, 32 veces menos memoria)  →  ≈ 0,31 solo; ≈ 0,79 con rescore y oversampling 10
```

**No confundas dos cuantizaciones:**

| | Cuantización de los **pesos del modelo** | Cuantización de los **vectores** |
|---|---|---|
| Qué se achica | El modelo (sus parámetros) | Lo que guardas en la base |
| Dónde la ves | `ollama show bge-m3` → F16; `qwen3-embedding:4b` → Q4_K_M | `quantization_config` de tu colección |
| Para qué | Que el modelo quepa en la VRAM y corra más rápido | Que la colección ocupe menos RAM |
| ¿Cambian los vectores? | Salen en float32 igual, pero un poquito distintos | Se guarda una copia comprimida; el original se conserva |

Y distinta de ambas: guardar directamente en float16/uint8 con `VectorParams(datatype=...)`, que **no** conserva el original.

#### 🔎 Quedarse con menos dimensiones: truncar, PCA o proyección aleatoria

Menos dimensiones = menos memoria y búsquedas más baratas. Tres formas:

- **Truncar**: quedarte con `v[:k]` y **renormalizar** (si no, el largo queda < 1 y el producto punto deja de ser el coseno). Solo debería funcionar bien si el modelo se entrenó para eso: **Matryoshka Representation Learning (MRL**, Kusupati y otros, 2022; el nombre viene de las muñecas rusas), que mete lo más importante en las primeras dimensiones. `nomic-embed-text` v1.5 se entrenó así (768/512/256/128/64); `bge-m3`, no.
- **PCA ajustada** a tus vectores (la viste en el nivel 2): sirve con cualquier modelo, pero hay que **guardar la matriz** de proyección y **aplicarla también a cada consulta**; y necesita al menos tantos textos como dimensiones quieras conservar.
- **Proyección aleatoria** (lema de **Johnson-Lindenstrauss**, 1984): multiplicar por una matriz al azar conserva aproximadamente las distancias, **sin entrenar** nada.

En `extras/duelo_de_modelos.py`, con las 68 frases de Nébula y las 19 preguntas de evaluación: `bge-m3` truncado a 128 dims todavía acierta 18 de 19 en el top-3 (19 con las 1024); bajando a 64, la PCA conserva 19 aciertos y truncar o proyectar al azar, 16. **La ventaja teórica de MRL no se vio clara con tan pocos datos**: compruébalo siempre con los tuyos.

#### 🔎 Duelo de costos entre modelos

Cada eje depende de algo distinto. Medido con `extras/duelo_de_modelos.py` en este computador (GPU AMD):

| Modelo | d | Indexar (textos/s) | Buscar 100k (ms) | 1 M vectores | Modelo en disco | Top-3 FAQ ES / EN |
|---|---|---|---|---|---|---|
| `all-minilm` | 384 | ~142 | ~3 | 1,54 GB | 46 MB | 7/8 · 5/8 |
| `nomic-embed-text` | 768 | ~87 | ~6 | 3,07 GB | 274 MB | 6/8 · 7/8 |
| `bge-m3` | 1024 | ~46 | ~8 | 4,10 GB | 1.158 MB | 8/8 · 8/8 |
| `qwen3-embedding:4b` | 2560 | ~24 | ~19 | 10,24 GB | 2.497 MB | 8/8 · 8/8 |

- **Indexar** depende del tamaño del modelo (23 M a 4.000 M de parámetros), no de d.
- **Buscar** y **memoria** dependen de d.
- **Idiomas**: `bge-m3` es multilingüe; un modelo entrenado sobre todo en inglés pierde en español.
- **Compatibilidad**: la colección queda fijada en `size = d` y los vectores de modelos distintos no se mezclan: cambiar de modelo = recalcular todo.
- La calidad "de verdad" se mide con un set de evaluación en el nivel 5; 8 preguntas solo dan una pista.

#### 🔎 ¿Un vector es anónimo?

**No.** Es tentador pensar que guardar solo el vector protege los datos ("son números, nadie los entiende"). Pero:

- Un vector no se "descifra" como un código, **pero se puede comparar**: quien tenga el vector y el mismo modelo puede embeber frases candidatas y ver cuál se parece más. Probado con `bge-m3`: el vector de *"El cliente Juan Pérez pidió un reembolso de $15.000"* contra 72 candidatas (6 nombres × 3 motivos × 4 montos) pone primera la frase exacta (similitud 1,00) y en el top-3 solo frases con "Juan Pérez" y "reembolso".
- Métodos como **vec2text** (Morris y otros, 2023, *"Text Embeddings Reveal (Almost) As Much As Text"*) entrenan un modelo para **reconstruir el texto** a partir del embedding; en su estudio recuperaron de forma exacta la mayoría de textos cortos.

Moraleja: **los embeddings no anonimizan**. Si tus textos tienen datos personales, protege la base vectorial igual que protegerías los textos (acceso, cifrado, borrado). Y matiz para el laboratorio: la estación *Texto → vector* dice que "no se puede volver del vector al texto"; es cierto que no hay una fórmula inversa exacta, pero sí hay **fuga de información**.

---

## Conceptos clave

- **Búsqueda por palabras clave**: encuentra textos que comparten palabras con la consulta. Exacta con códigos y nombres; ciega a sinónimos y plurales.
- **Búsqueda semántica**: compara embeddings; encuentra textos con **significado** parecido aunque usen otras palabras. Con códigos ("E-47") acierta, pero por poco margen, y nunca dice "no existe".
- **top-k**: los k resultados más parecidos, ordenados de mayor a menor similitud.
- **Fuerza bruta / búsqueda exacta**: comparar con todos los vectores. Coste **O(N·d)**: crece en línea recta con N y con d.
- **Notación O(·)**: describe cómo crece el costo cuando crecen los datos (no da segundos).
- **Memoria de los vectores**: N × d × bytes por número (4 en float32, 2 en float16, 1 en int8, 1/8 en binario). Una colección real ocupa ~1,5 veces eso.
- **Base de datos vectorial**: guarda vectores con datos extra y los busca rápido, con persistencia, filtros y búsqueda aproximada.
- **ANN (búsqueda aproximada)**: busca sin revisar todo; mucho más rápida, a cambio de un recall a veces menor que 1.
- **recall@k (del índice)**: fracción de los k vecinos que da la búsqueda exacta que también encontró la aproximada. No es el recall del RAG (nivel 5).
- **HNSW**: grafo de vecinos en capas, con "atajos" largos arriba y detalle abajo. Mandos: `m` (vecinos por nodo), `ef_construct` (calidad al construir) y `hnsw_ef` (exploración al buscar).
- **IVF**: reparte los vectores en `nlist` celdas con k-means y al buscar abre las `nprobe` más cercanas.
- **Centroide**: el promedio de un grupo de vectores. **k-means**: algoritmo que agrupa sin etiquetas moviendo centroides.
- **Colección**: grupo de puntos con el mismo tamaño de vector y la misma métrica (ninguno de los dos se puede cambiar después).
- **Punto**: id + vector + payload. Con ids estables (`uuid5`), reindexar no duplica.
- **Payload**: JSON con los datos extra del punto (texto, fuente, precio...). Sirve para mostrar resultados, filtrar y auditar.
- **upsert**: insertar o, si el id ya existe, reemplazar el punto entero (payload incluido).
- **query_points**: la búsqueda por similitud de Qdrant (con `limit` = k y filtro opcional).
- **scroll**: recorrer puntos por páginas sin hacer búsqueda por similitud.
- **Índice de payload**: estructura que acelera los filtros sobre un campo del payload; su tipo debe coincidir con el uso.
- **Umbral de indexado** (`indexing_threshold`): Qdrant no construye el grafo HNSW de un segmento hasta que sus vectores superan ese tamaño; antes busca por fuerza bruta.
- **Cuantización (de vectores)**: guardar una copia comprimida (int8, binaria) para ocupar menos; con rescore y oversampling se recupera la precisión.

## Errores comunes

- **Crear la colección con un tamaño de vector distinto al del modelo.** `bge-m3` da 1024 dimensiones: si creas la colección con `size=768`, el `upsert` falla. Calcula `size` a partir del embedding real.
- **Mezclar modelos de embeddings.** Si indexas con un modelo y buscas con otro, los vectores no son comparables aunque tengan las mismas dimensiones.
- **Creer que el top-k "sabe" cuándo no hay respuesta.** Siempre devuelve k resultados; mira el `score`.
- **Pensar que en coseno un score bajo es mejor.** Con `COSINE` (y `DOT`), más alto = más parecido. Con `EUCLID`, más bajo = más parecido.
- **Creer que se puede cambiar la métrica (o `size`) después.** No: hay que crear otra colección y volver a cargar.
- **Filtrar después de buscar.** Si pides top-3 y luego filtras en Python, puedes quedarte sin resultados. Usa `query_filter` para que Qdrant filtre durante la búsqueda.
- **Cambiar el texto con `set_payload` y olvidar el vector.** La búsqueda compara vectores, no el payload: si el texto cambia, recalcula el embedding y haz `upsert` con el mismo id.
- **Hacer `upsert` sin payload "para cambiar solo el vector".** `upsert` reemplaza el punto entero: el payload anterior se borra.
- **Confundir `must` con `should`.** `must` = se cumplen todas (Y); `should` = basta con una (O).
- **Usar ids que Qdrant no acepta.** Los ids deben ser enteros sin signo o UUID; un texto como `"faq-1"` da error.
- **Insertar dos veces y esperar duplicados (o no esperarlos).** `upsert` con el mismo id reemplaza el punto; con ids nuevos (por ejemplo `uuid4`), se acumulan.
- **Medir el recall de un índice con vectores al azar.** Sirven para tiempo y memoria; para recall, usa datos reales (o con estructura).
- **Confundir el recall del índice con el del RAG.** El primero compara con la búsqueda exacta; el segundo, con la respuesta correcta.
- **Crear un índice de payload del tipo equivocado** (`KEYWORD` para un número): queda vacío y no acelera nada.
- **Creer que guardar solo vectores anonimiza los datos.** Un vector filtra información del texto.
- **Olvidar que FAISS es una librería y no una base de datos.** No guarda payload ni filtra por ti.

## 🧪 Míralo en el laboratorio

Abre el laboratorio (`uv run laboratorio`, luego **http://localhost:8000**) y haz estos experimentos. Cada uno muestra en vivo algo de este nivel.

| Estación | Experimento | Qué observar |
|---|---|---|
| [Dentro de Qdrant](http://localhost:8000/#qdrant) | 1) Mira la colección como tabla y abre un punto. 2) En "Filtrar por payload", filtra por una fuente y mira la petición JSON real. 3) Inserta y borra un punto en vivo. 4) En "HNSW", mueve la consulta y sube el deslizador **ef** de 1 a 8. | Un punto = id + vector + payload. El filtro va **dentro** de la búsqueda. El contador de puntos sube y baja con `upsert`/`delete`. Con ef bajo HNSW a veces no encuentra el más cercano (punto rojo); con ef alto compara más puntos pero acierta casi siempre: el trato **recall vs. velocidad**. Compara los contadores de fuerza bruta (80) y HNSW. |
| [Mapa del significado](http://localhost:8000/#mapa) | Escribe "¿Puedo llevar a mi perro?" y luego "E-47". Después una pregunta fuera de tema ("capital de Francia"). | La pregunta "vuela" al mapa y se iluminan los **top-k**: con la paráfrasis acierta por significado; con el código, mira lo cerca que quedan otros códigos. Fuera de tema, igual devuelve k resultados: por eso existe el **umbral**. (El modo híbrido es del nivel 5.) |
| [¿Qué tan parecidos?](http://localhost:8000/#similitud) | En "De 2 a 1024 dimensiones", mira cómo la misma cuenta del coseno se hace con 1024 números. | Cada comparación son **d** multiplicaciones: con N vectores, N × d. Es exactamente el costo de la fuerza bruta. |
| [Del texto al vector](http://localhost:8000/#texto-vector) | Convierte una frase y sigue el camino hasta la fila de Qdrant (`upsert`). | El vector es lo que se guarda y se compara. La estación lo matiza: no hay fórmula inversa para volver al texto, pero sí fuga de información (su panel 05 hace un ataque por diccionario). Lee también el 🔎 *¿Un vector es anónimo?* de este nivel. |
| [Comparar modelos](http://localhost:8000/#comparar-modelos) *(en construcción)* | Compara `bge-m3` (1024), `nomic` (768), `all-minilm` (384) y `qwen3-embedding` (2560); prueba el truncado y la cuantización. | Memoria = N × d × bytes; velocidad de embeber (modelo) vs. de buscar (d); cuánto se pierde al truncar o cuantizar. Es la versión visual de `extras/duelo_de_modelos.py`. |
| [Cortar documentos](http://localhost:8000/#trocear) *(adelanto del nivel 4)* | Mueve el tamaño de trozo de 300 a 800. | Más trozos = más puntos (N) en la colección: más memoria y más trabajo por búsqueda. |
| [RAG en vivo](http://localhost:8000/#rag) *(adelanto del nivel 4)* | Haz una pregunta y mira el paso de **recuperación**. | La búsqueda en Qdrant que aprendiste aquí es el primer paso del RAG. |
| [Mi progreso](http://localhost:8000/#progreso) | Después del quiz y del examen, revisa tus notas del nivel 3. | Necesitas **90 %** en el examen para aprobar el nivel. |

Si un término no te queda claro, búscalo en el glosario: `uv run curso glosario hnsw` (o en la estación [Glosario](http://localhost:8000/#glosario)).

## Tu ruta en este nivel

1. **Lee** esta teoría: `uv run curso leer 3` (los bloques **🔎 Profundizar** son opcionales).
2. **Haz las lecciones** en VS Code (celda a celda) o completas con `uv run python niveles/nivel_3_bases_vectoriales/lecciones/01_palabras_vs_significado.py`. Necesitas Ollama (lecciones 1, 2, 4 y 5) y Qdrant (lecciones 4 y 5: `docker compose up -d`). Las celdas 🔎 de cada lección también son opcionales.
3. **Mira los experimentos en el laboratorio** (tabla de arriba).
4. **Practica** con el quiz: `uv run curso quiz 3`
5. **Programa** los ejercicios: `uv run curso ejercicios 3` y corrige cada uno con `uv run curso ejercicio 3.1` (pistas: `uv run curso pista 3.1`).
6. **Resuelve el caso práctico** (la base vectorial de una biblioteca): `uv run curso caso 3`
7. **Aprueba el examen** (90 %): `uv run curso examen 3`
8. *(Opcional)* Extras de profundización: `uv run python niveles/nivel_3_bases_vectoriales/extras/duelo_de_modelos.py` y `uv run python niveles/nivel_3_bases_vectoriales/extras/medir_antes_de_elegir.py`.

## Para saber más

- Documentación de Qdrant (conceptos: colecciones, puntos, payload, filtros): https://qdrant.tech/documentation/concepts/
- Qdrant, índices y cuantización: https://qdrant.tech/documentation/concepts/indexing/ y https://qdrant.tech/documentation/guides/quantization/
- Cliente de Python de Qdrant: https://python-client.qdrant.tech/
- Artículo original de HNSW (Malkov y Yashunin): https://arxiv.org/abs/1603.09320
- vec2text, "Text Embeddings Reveal (Almost) As Much As Text" (Morris y otros, 2023): https://arxiv.org/abs/2310.06816
- pgvector: https://github.com/pgvector/pgvector
