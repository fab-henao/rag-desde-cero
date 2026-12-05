# Nivel 2 · Embeddings: el significado convertido en números

En el nivel 1 viste que un LLM no conoce Nébula Café y que RAG consiste en **buscar** el trozo de documento correcto y dárselo al modelo. Pero ¿cómo busca un programa "el trozo que habla de lo mismo que mi pregunta" si las palabras no coinciden? Si alguien pregunta *"¿Puedo llevar a mi perro?"* y el documento dice *"Se admiten perros y gatos con correa"*, una búsqueda por palabras exactas se queda corta.

La respuesta son los **embeddings**: convertir cada texto en una lista de números de forma que **textos con significado parecido queden cerca**. Este nivel es el corazón matemático de todo el curso. Tranquilo: no hace falta saber álgebra, solo sumar, multiplicar y un poco de Pitágoras.

> **Cómo leer este README.** El camino principal es corto. Los bloques marcados **🔎 Profundizar** son opcionales: abren la caja negra para quien quiera saber *de dónde sale* cada cosa. Puedes saltarlos y aprobar el nivel igual.

## En este nivel

Al terminar sabrás:

- Qué es un **vector** y cómo dibujarlo como una flecha; qué es una matriz `(n, d)` en numpy.
- Qué es un **embedding**, de dónde sale (tokens → capas → *pooling*) y por qué `bge-m3` produce **1024 números** por cada texto.
- Calcular a mano la **similitud coseno**, el **producto punto** y las distancias **euclidiana** y **Manhattan**.
- Qué es **normalizar** y por qué, con vectores normalizados, coseno y producto punto dan lo mismo.
- Comparar frases reales (¡incluso en idiomas distintos!) y por qué hay que usar **el mismo modelo** para guardar y para buscar.
- **Medir** un modelo con una mini evaluación (top-1 / top-3) en vez de juzgarlo a ojo.
- Visualizar embeddings en 2D con **PCA**, sabiendo que se pierde información.
- Reconocer lo que los embeddings **no** entienden bien: negaciones, orden, números, fechas, códigos, palabras raras y palabras con varios significados.

## Teoría en 10 minutos

### 1. Un vector es una flecha (o una lista de números)

Imagina un mapa de Valparaíso. Para decir dónde está el local "La Cúpula" basta con dos números: cuántas cuadras al este y cuántas al norte desde la plaza. Esa pareja de números es un **vector**.

```
  norte
    ▲
  3 ┤         ● (4, 3)   ← "camina 4 al este y 3 al norte"
  2 ┤       ╱
  1 ┤    ╱
  0 ┼──╱──┬──┬──┬──┬──► este
    0  1  2  3  4
```

- En Python, un vector es simplemente una lista: `[4, 3]`. Con numpy: `np.array([4, 3])`.
- Cada número es una **componente** o **dimensión**. `[4, 3]` tiene 2 dimensiones.
- Su **largo** (la **norma**) se calcula con Pitágoras: `√(4² + 3²) = √25 = 5`.

Nada impide tener más dimensiones: `[4, 3, 7]` es una flecha en 3D, y un vector puede tener 1024 números aunque ya no podamos dibujarlo. Las cuentas son exactamente las mismas.

**De dónde salen las palabras.** La idea de ubicar un punto con números (coordenadas) es de **René Descartes (1637)**: por eso se habla de "coordenadas cartesianas". *Vector* viene del latín *vehere*, "transportar": un vector "lleva" de un punto a otro. Más en `uv run curso glosario vector`.

**Muchos vectores juntos = una matriz `(n, d)`.** Los embeddings de `n` textos se guardan en una tabla de `n` filas y `d` columnas (`shape = (n, d)`). numpy opera sobre la tabla entera sin bucles (en la lección 1 lo medirás: unas 200 veces más rápido que un bucle de Python). El `dtype` dice cuántos bytes ocupa cada número: `float32` = 4, `float16` = 2.

### 2. Un embedding: coordenadas de significado

Un **modelo de embeddings** es una red neuronal entrenada con millones de textos para hacer una sola cosa: recibir un texto y devolver un vector, de forma que **los textos que significan cosas parecidas reciban vectores que apuntan en direcciones parecidas**.

```
 "¿Puedo llevar a mi perro?"  ──►  [bge-m3]  ──►  [ 0.012, -0.043, 0.087, ... ]  (1024 números)
 "Se admiten perros y gatos"  ──►  [bge-m3]  ──►  [ 0.015, -0.038, 0.079, ... ]  (parecido)
 "El wifi es gratuito"        ──►  [bge-m3]  ──►  [-0.051,  0.022, 0.003, ... ]  (distinto)
```

Piensa en un **mapa de significados**: en una zona están los textos sobre mascotas, en otra los de precios, en otra los de la máquina espresso. Cada embedding es la "dirección" de un texto en ese mapa. Por eso a este nivel lo llamamos *cartografía de significados*.

**La idea de fondo en una frase (hipótesis distribucional):** los textos que se usan en contextos parecidos quedan cerca. "Perro" y "can" aparecen rodeados de palabras parecidas (correa, ladrar, veterinario), así que terminan en la misma zona del mapa.

**¿Cómo "sabe" el modelo qué es parecido?** No lo sabe: **lo aprendió con pares**. Durante el entrenamiento le mostraron millones de pares que deben quedar cerca (una pregunta y su respuesta, una frase y su traducción) y lo obligaron a alejar los demás. **"Similar" significa lo que el modelo vio como similar.** Si nunca vio "palta" junto a "aguacate", no tiene por qué acercarlos.

- `bge-m3` (el modelo que usamos) produce vectores de **1024 dimensiones**. Otro modelo, `nomic-embed-text`, produce 768.
- Ninguna dimensión suelta significa algo que podamos nombrar ("la 37 es lo perruno"). El significado está repartido en **todas** a la vez.
- **Mismo texto + mismo modelo + mismo programa → mismo vector.** Lo medimos en la lección 2: la frase sola o dentro de un lote de 32 da un vector idéntico, y un espacio final o un salto de línea tampoco lo cambian (el tokenizador los trata como separadores). Lo que **sí** lo mueve: cambiar mayúsculas, tildes o puntuación (coseno 0,94 en nuestra prueba), cambiar de versión del modelo, y en algunas máquinas aparecen diferencias diminutas (≈ 0,000001) por el orden de las sumas en la GPU. Por eso se compara con tolerancia y los vectores se calculan **una vez** y se guardan. Un LLM, en cambio, a temperatura 0,8 da una respuesta distinta cada vez.

#### ¿Qué pasa dentro de bge-m3?

Nada de reglas escritas a mano: son multiplicaciones de matrices aprendidas.

```
 "Se admiten perros"
        │ 1. tokenizador: corta en trozos de palabra
        ▼
 [<s>] [▁Se] [▁admit] [en] [▁per] [ros] [</s>]
        │ 2. tabla: cada token se cambia por un vector de 1024 números
        ▼
 ┌──────────── 3. 24 capas de ATENCIÓN ─────────────┐
 │  en cada capa, cada token "mira" a los demás y    │
 │  ajusta su vector según el contexto:              │
 │  "banco" junto a "plaza" ≠ "banco" junto a "cobró" │
 └───────────────────────────────────────────────────┘
        │ 4. resultado: UN vector por token (7 × 1024)
        ▼
        │ 5. POOLING: juntar todo en un solo vector
        ▼
   [ 0.012, -0.043, ... ]   ← el embedding del texto (1024)
```

Esta arquitectura se llama **Transformer** y viene del artículo *"Attention Is All You Need"* (Vaswani y otros, Google, **2017**). `bge-m3` tiene 24 capas, 1024 de ancho y unos 568 millones de parámetros (números aprendidos); lo puedes leer tú mismo con `ollama show bge-m3`. Míralo paso a paso en la estación **texto-vector** del laboratorio (http://localhost:8000/#texto-vector).

**Los tokens.** Cada modelo trae su tokenizador. `bge-m3` usa SentencePiece de XLM-RoBERTa (~250.000 piezas de +100 idiomas); `nomic-embed-text` usa WordPiece de BERT en inglés (~30.000 piezas, sin mayúsculas ni tildes: para él "café", "cafe" y "CAFÉ" son el mismo texto). Medido con `prompt_eval_count` (incluye 2 tokens especiales):

| Texto | tokens bge-m3 | tokens nomic | Comentario |
|---|---|---|---|
| Se admiten perros y gatos con correa. | 14 | 15 | español: algo más caro en nomic |
| Dogs and cats are welcome on a leash. | 14 | 11 | inglés: nomic lo parte menos |
| Constelación | 5 | 6 | palabra rara: `▁Con` + `stel` + `ación` |
| E-47 | 4 | 5 | código: `▁E` + `-47` |
| ☕ | 4 | 3 | en nomic es `[UNK]` (desconocido): ☕, 🍕 y 🐶 le dan el **mismo** vector |

**El pooling: de muchos vectores a uno.** `bge-m3` se queda con el vector del token especial inicial (**CLS**); `nomic-embed-text` **promedia** los vectores de todos los tokens (*mean pooling*). Consecuencia práctica, medida en la lección 2 con *"Se admiten perros. El wifi es gratis."*:

| Vector | vs "¿puedo ir con mi perro?" | vs "¿hay wifi?" |
|---|---|---|
| texto entero | 0,702 | 0,737 |
| promedio renormalizado de las dos frases | 0,662 | 0,755 |
| la frase justa, sola | **0,715** | **0,803** |

Un texto con dos temas queda "a medio camino" y pierde contra la frase que habla de un solo tema. Por eso en el nivel 4 vas a **trocear** los documentos en pedazos de un solo tema. (Y el embedding del texto entero no es el promedio de sus frases: coseno 0,944 entre ambos.)

#### 🔎 Profundizar: la historia de los embeddings

| Año | Hito | Idea |
|---|---|---|
| 1954 | Zellig Harris | Hipótesis distribucional: palabras en contextos parecidos tienen significados parecidos |
| 1957 | J. R. Firth | *"Conocerás una palabra por la compañía que mantiene"* |
| 1990 | LSA (Deerwester y otros) | Contar palabras por documento y comprimir la tabla: primeros "vectores de significado" |
| 2013 | word2vec (Mikolov, Google) | Un vector **fijo** por palabra aprendido con una red pequeña; famoso por *rey − hombre + mujer ≈ reina* |
| 2014 | GloVe (Stanford) | Vectores de palabra a partir de estadísticas de co-ocurrencia |
| 2018 | BERT (Google) | Transformer **contextual**: el vector de "banco" depende de la frase |
| 2019 | Sentence-BERT | BERT entrenado con pares para que el coseno entre **frases** tenga sentido: el abuelo de `bge-m3` (2024) |

Experimento "banco" (lección 5 y estación texto-vector): con una **bolsa de palabras** (contar palabras), "me senté en el banco de la plaza" y "el banco me cobró comisión" no comparten ninguna palabra con "asiento" ni con "dinero": coseno 0 con ambas, no sabe cuál "banco" es. Con `bge-m3`: la frase de la plaza queda más cerca de "asiento" (0,59 vs 0,50) y la de la comisión más cerca de "dinero" (0,56 vs 0,44). Eso es un embedding **contextual**. En la lección 5 verás además que el truco *rey − hombre + mujer* **no** funciona bien con `bge-m3`: gana la propia palabra "rey".

#### 🔎 Profundizar: cómo se entrena (aprendizaje contrastivo)

- En cada lote hay pares positivos (ancla, positivo) y el resto del lote hace de **negativos**.
- La pérdida **InfoNCE** es, en el fondo, una clasificación: "entre todos los candidatos del lote, ¿cuál es el positivo?". Se calcula con los cosenos divididos por una **temperatura** τ (≈ 0,01–0,05): con τ baja, pequeñas diferencias de coseno pesan muchísimo y el castigo se concentra en los negativos más parecidos.
- Los **negativos difíciles** (textos muy parecidos pero incorrectos, como "E-12" para una pregunta sobre "E-47") son los que enseñan los matices.
- **Sin negativos** el modelo encuentra un atajo: poner todo en el mismo punto (colapso).

Lo ves con tus ojos en la **lección 7 (opcional)**: un mini entrenamiento en numpy, en 2D, con fotos en los pasos 0, 20, 100 y 200, temperatura 0,05 frente a 1, y el colapso cuando quitas los negativos.

#### 🔎 Profundizar: encoder frente a decoder

Ambos son Transformers. Un **encoder** (familia BERT: `bge-m3`, `nomic-embed-text`, `all-minilm`) lee el texto completo en las dos direcciones y lo **resume en un vector**. Un **decoder** (familia GPT: `gemma3`, `llama3.1`, y también `qwen3-embedding`, que es un decoder adaptado que usa el vector del **último** token) está hecho para **predecir el siguiente token**. Más dimensiones o más parámetros **no** significan mejor búsqueda: en la mini evaluación de la lección 6, `qwen3-embedding:4b` (2560 dims, ~4.000 millones de parámetros) acertó lo mismo que `bge-m3` (1024 dims, ~568 millones): 80 % top-1. Lo que manda es **con qué pares y para qué tarea** se entrenó.

### 3. ¿Cómo medimos si dos vectores se parecen?

Hay tres medidas que verás por todas partes (y una cuarta de regalo):

```
          b
         ╱            Producto punto:  a·b = a₁·b₁ + a₂·b₂ + ...
        ╱  θ          Similitud coseno: cos(θ) = (a·b) / (|a|·|b|)
       ╱_______ a     Distancia euclidiana: |a − b| = largo de la flecha entre las puntas
     origen
```

**Similitud coseno** — mira solo el **ángulo** entre las flechas, no su largo.

| Ángulo | cos(θ) | Significa |
|---|---|---|
| 0° | 1 | misma dirección: "dicen lo mismo" |
| 90° | 0 | perpendiculares: sin relación |
| 180° | −1 | opuestas |

Ejemplo a mano con `a = [1, 2]` y `b = [2, 1]`:
`a·b = 1·2 + 2·1 = 4`, `|a| = |b| = √5`, así que `cos = 4 / 5 = 0.8`.

**Leer un score en grados.** Pasar el coseno a ángulo (`angulo_en_grados` de la lección 1: `np.degrees(np.arccos(x))`) ayuda a la intuición:

| coseno | 0,9 | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0 |
|---|---|---|---|---|---|---|---|---|
| ángulo | ≈ 26° | ≈ 37° | ≈ 46° | ≈ 53° | 60° | ≈ 66° | ≈ 73° | 90° |

En la lección 3, la pregunta "¿Puedo llevar a mi perro?" contra la frase de mascotas da 0,631 (≈ 51°) y contra el wifi 0,391 (≈ 67°). Hasta el mejor resultado forma un ángulo abierto.

En la práctica, con embeddings de texto casi nunca verás valores negativos: frases sin ninguna relación suelen dar entre 0.3 y 0.6 con `bge-m3`, una pregunta y su respuesta correcta suelen quedar entre 0.6 y 0.8, y dos frases que dicen casi lo mismo superan 0.85. **Lo que importa es el orden** (cuál se parece más), no el número absoluto.

**¿Por qué "sin relación" da 0,3-0,5 y no 0?** En la lección 1 (§8) dos vectores **al azar** de 1024 dimensiones daban ≈ 0. Los embeddings reales no se reparten por toda la esfera: se apiñan en un **cono** (todos apuntan "más o menos" hacia el mismo lado). Eso se llama **anisotropía** y lo describió Kawin Ethayarajh en **2019**. Medido en la lección 3 con 2.000 pares al azar de frases de Nébula: `bge-m3` da media **0,41** (desviación 0,07), mientras que vectores gaussianos al azar dan media **0,00** (desviación 0,03). Cada modelo tiene su propio rango: con trozos de los documentos de Nébula elegidos al azar, `bge-m3` promedia ≈ 0,49 y `nomic-embed-text` ≈ 0,71. Por eso un 0,6 en un modelo no significa lo mismo que en otro, y el score **no es un porcentaje** de certeza.

**Producto punto** — multiplica componente a componente y suma. Crece con el ángulo **y** con el largo de las flechas: si estiras una flecha ×3, el producto punto se triplica y el coseno no cambia.

**Distancia euclidiana (L2)** — la distancia "en línea recta" entre las puntas de las flechas. Aquí **menor es más parecido** (al revés que el coseno).

**Distancia Manhattan (L1)** — la suma de las diferencias de cada coordenada: como **caminar por cuadras** (no puedes atravesar los edificios). También **menor = más parecido**.

```
   (4,3) ●            de (0,0) a (4,3):
         ┃ ╱          L2 (vuelo de pájaro) = √(4² + 3²) = 5
         ┃╱           L1 (por cuadras)     = 4 + 3      = 7
   ━━━━━━┛
  (0,0)
```

Una analogía: dos personas caminan desde la plaza. El **coseno** pregunta *"¿van hacia el mismo lado?"*; la **distancia** pregunta *"¿terminaron cerca una de la otra?"*. Si una camina 1 cuadra y la otra 10 en la misma dirección, el coseno dice "idénticas" (1.0) pero la distancia dice "lejos" (9 cuadras).

### 4. Normalizar: todas las flechas de largo 1

**Normalizar** es dividir un vector por su propio largo. Apunta hacia el mismo lado pero mide exactamente 1.

```
  [3, 4]  (largo 5)   ──÷5──►   [0.6, 0.8]  (largo 1)
```

Con vectores normalizados pasa algo muy útil:

- `|a| = |b| = 1`, así que **coseno = producto punto** (el denominador vale 1).
- La distancia y el coseno ordenan igual: `|a − b|² = 2 − 2·cos(θ)`. Más coseno ⇔ menos distancia. (La Manhattan **no** tiene esta garantía: casi siempre ordena parecido, pero no siempre igual.)

Por eso muchas bases de datos vectoriales normalizan una vez al guardar y después solo hacen productos punto, que son rapidísimos.

**¿Quién normaliza?** No es "bge-m3": es el endpoint **`/api/embed`** de Ollama (el que usa `comun.embed` por debajo), que entrega los vectores ya de largo 1. El endpoint antiguo `/api/embeddings` devuelve el vector crudo del modelo: en la lección 2 medimos que mide ≈ 26 con `bge-m3`, con la **misma dirección** (coseno 1,000). Si mezclas vectores de ambos y usas producto punto, los largos "ganan" sin razón.

**Ojo: recortar o promediar rompe la normalización.** Truncar un vector de `bge-m3` a 256 números lo deja midiendo ≈ 0,5; promediar dos vectores, ≈ 0,8. Después de esas operaciones hay que **renormalizar**.

### 5. Mismo modelo para guardar y para buscar

Cada modelo construye **su propio mapa**. La coordenada 5 de `bge-m3` no tiene nada que ver con la coordenada 5 de `nomic-embed-text`. Comparar vectores de dos modelos distintos es como comparar una dirección escrita en cuadras de Valparaíso con otra escrita en kilómetros de Santiago: los números existen, pero compararlos no tiene sentido. A veces ni siquiera tienen el mismo tamaño (1024 vs 768) y el programa se cae.

```
  Indexar documentos ──► bge-m3 ──┐
                                  ├──► comparar ✔
  Pregunta del usuario ─► bge-m3 ─┘

  Indexar documentos ──► bge-m3 ──────────┐
                                          ├──► comparar ✘ (basura o error)
  Pregunta del usuario ─► nomic-embed-text ┘
```

Que el programa se caiga es lo **bueno**. Lo peligroso es "arreglarlo" recortando los vectores de `bge-m3` a 768 para que encajen: en la lección 3 la misma frase en nomic y en bge-m3 recortado da coseno ≈ 0 y la búsqueda acierta lo mismo que el azar, **sin ningún error**. Si cambias de modelo, **hay que recalcular los embeddings de todos los documentos** (y conviene guardar junto al índice el nombre del modelo que lo creó).

### 6. Elegir un modelo de embeddings

| Modelo | Dimensiones | Parámetros | Idiomas | Tamaño aprox. | Mini evaluación (lección 6) top-1 / top-3 |
|---|---|---|---|---|---|
| `all-minilm` | 384 | ~23 M | inglés | ~45 MB | 33 % / 53 % |
| `nomic-embed-text` | 768 | ~137 M | pensado sobre todo para inglés | ~0,3 GB | 40 % / 53 % (con prefijos: 40 % / 67 %) |
| `bge-m3` | 1024 | ~568 M | multilingüe (español, inglés y +100) | ~1,2 GB | **80 % / 87 %** |
| `qwen3-embedding:4b` | 2560 | ~4.000 M | multilingüe | ~2,5 GB | 80 % / 87 % |

**¿Qué significa de verdad 1024 vs 768?** La dimensión es el **ancho de la última capa** del modelo (su *hidden size*), y casi siempre se **hereda** del modelo base: `bge-m3` parte de XLM-RoBERTa-large (1024) y `nomic-embed-text` de BERT-base (768). **No es una nota de calidad**: la tabla muestra un modelo de 2560 que no supera a uno de 1024. Lo que sí cambia con la dimensión es la **memoria** de cada vector. La **velocidad** depende sobre todo de los **parámetros** (~568 M frente a ~137 M: `bge-m3` hace unas 4 veces más cuentas por token). Y la **calidad** depende del **entrenamiento** (qué pares, qué idiomas, qué tarea).

¿Cuánta memoria? Cada número se guarda normalmente como `float32`, que ocupa **4 bytes**. Entonces:

```
memoria de los vectores = cantidad de textos × dimensiones × 4 bytes
1.000 textos con bge-m3 = 1.000 × 1024 × 4 = 4.096.000 bytes ≈ 4,1 MB
```

Los vectores ocupan poco; lo que más memoria pide es el propio modelo (~1,2 GB en el caso de `bge-m3`). Para documentos en español (como los de Nébula Café) un modelo **multilingüe** es casi obligatorio: `bge-m3` pone "perro" muy cerca de "dog".

**Prefijos de tarea: el detalle que nadie te avisa.** Algunos modelos esperan una etiqueta delante del texto: `nomic-embed-text` quiere `"search_query: "` delante de las **preguntas** y `"search_document: "` delante de los **documentos**; la familia E5 usa `"query: "` y `"passage: "`; `bge-m3` **no** necesita nada. Olvidarlos **no da ningún error**: solo resultados peores (en la mini evaluación, nomic pasa de 53 % a 67 % en top-3 con prefijos). Y vuelve injusta cualquier comparación entre modelos.

### 7. Ver lo invisible: PCA

No podemos dibujar 1024 dimensiones. **PCA** (análisis de componentes principales, Karl Pearson 1901) busca las 2 direcciones en las que los puntos están más "desparramados" y proyecta todo sobre ellas, como la **sombra** de un objeto 3D sobre la pared.

```
   objeto 3D            sombra 2D
     ▲  ●               ●
    ╱│╲      ──luz──►     ●  ●     ← se ve la forma general,
   ● │ ●                  ●          pero se pierden detalles
```

Sirve para ver grupos (mascotas por aquí, precios por allá), pero **se pierde información**: dos puntos que parecen pegados en 2D pueden estar lejos en 1024D. Nunca tomes decisiones con las distancias del dibujo. Otras proyecciones famosas, **t-SNE** (2008) y **UMAP** (2018), conservan mejor los vecinos cercanos pero deforman las distancias lejanas y cambian con la semilla; el mapa del laboratorio también es una proyección (bloque 🔎 de la lección 4).

### 8. Lo que los embeddings NO entienden bien

Los embeddings capturan **de qué tema habla** un texto, no cada detalle lógico. El *pooling* comprime toda la frase en un vector y en esa compresión se pierde estructura.

- **Negación**: "Me gusta el café" y "No me gusta el café" salen muy parecidas (comparten casi todo).
- **Orden**: "El perro mordió al hombre" y "El hombre mordió al perro" dan 0,97 (frente a 0,42 con una frase de otro tema).
- **Números y fechas**: "El espresso cuesta $1.800" y "...$3.900" son casi idénticas para el modelo (más de 0.9). "Abre el 14 de marzo" vs "el 4 de marzo": 0,95. Buscar "¿Qué bebida cuesta $3.700?" puede traer primero la de $3.900.
- **Códigos exactos**: "E-47" y "E-74" se parecen mucho; buscar "E-47" en la lista de errores de la Vesta 3000 puede traer otro código primero.
- **Palabras raras o nombres propios**: "Constelación" (la app interna de turnos) también es una palabra de astronomía. El modelo no la tiene como palabra entera: la arma con piezas (`Con` + `stel` + `ación`) y la entiende por ellas. Si buscas solo esa palabra, el modelo "duda" y un texto sobre estrellas queda muy cerca; con más contexto ("¿cómo pido un cambio de turno en Constelación?") la duda desaparece.
- **Polisemia** (una palabra, varios significados): "cola" sola queda a medio camino entre "fila de espera", "animal" y "computador"; "hice cola para pagar" se va a "fila de espera" (0,77) y "el perro movió la cola" a "animal" (0,67). Moraleja: **da contexto a las consultas de una sola palabra**.

Una pista para leer estos resultados: no mires solo quién quedó primero, mira también el **margen** con el segundo. Un margen chico significa que el modelo no está seguro.

En el nivel 5 aprenderás a compensar esto con búsqueda por palabras clave (búsqueda híbrida). Por ahora, basta con saber que existe.

### 9. Leer experimentos

Casi todas las comparaciones del curso producen **muchos números**. Para leerlos:

- **Media** (el valor típico) y **desviación estándar** (cuánto se alejan los valores de la media).
- **Percentiles**: p50 (la mediana: la mitad está por debajo) y p95 (casi el peor caso).
- **Histograma**: cuántos valores caen en cada tramo; dos histogramas superpuestos comparan distribuciones (lo harás con la anisotropía).
- **Semilla** (`np.random.default_rng(42)`): fija los números "al azar" para que el experimento sea **reproducible**. Por eso la lección 1 §8 y la lección 3 §7 usan semilla 42: tú y el texto de la lección ven las mismas cifras.
- **Mini evaluación** (lección 6 y ejercicio 2.5): un set de preguntas con su respuesta correcta y el porcentaje de veces que queda primera (top-1) o entre las 3 primeras (top-3). Con 15 preguntas, cada una vale ~7 puntos: diferencias de una pregunta pueden ser azar.

### 🔎 Profundizar: los decimales del computador

Cada número de un embedding es de **punto flotante** (estándar IEEE 754): en `float32` hay unos 7 dígitos fiables. No son exactos: `0.1 + 0.2` da `0.30000000000000004`, y el coseno de un vector consigo mismo puede dar `1.0000001`, lo que rompe `arccos` (devuelve `nan`). Por eso se recorta con `np.clip(x, -1, 1)` y se compara con tolerancia (`np.allclose`). Lo provocas y lo arreglas en la lección 1.

## 🧪 Míralo en el laboratorio

Abre el laboratorio (doble clic en `INICIAR.bat` o `.\iniciar.ps1`; queda en http://localhost:8000) y prueba estos experimentos. En cada uno, primero **predice** qué pasará y después mira.

| Estación | Experimento | Qué observar |
|---|---|---|
| [texto-vector](http://localhost:8000/#texto-vector) | Escribe "Constelación", luego "¿Cómo pido un cambio de turno en Constelación?" y después "banco" en dos frases distintas. | Los **tokens** (las piezas de "Constelación"), que siempre salen **1024** números y que el vector normalizado mide 1. |
| [similitud](http://localhost:8000/#similitud) | Mueve las dos flechas: déjalas en la misma dirección con largos distintos y después en 90°. Luego compara "Me gusta el café" con "No me gusta el café". | Que el coseno no cambia al estirar una flecha, que 90° da 0, y que la negación queda altísima. |
| [mapa](http://localhost:8000/#mapa) | Escribe "¿Puedo llevar a mi perro?" y luego solo "cola". | Dónde cae tu pregunta entre los trozos de Nébula, el top-k y el aviso de que el mapa 2D es una **sombra** (PCA) que deforma distancias. |
| [trocear](http://localhost:8000/#trocear) | Corta `preguntas_frecuentes.md` con trozos grandes y luego chicos. | Que los trozos grandes mezclan temas: recuerda el experimento del *pooling* (texto con dos temas = vector "tibio"). |
| [rag](http://localhost:8000/#rag) | Pregunta "¿Qué hago si la máquina marca E-47?". | Qué trozos recupera la búsqueda por embeddings: ¿aparece otro código de error? |
| [qdrant](http://localhost:8000/#qdrant) | Abre un punto de la colección. | Que cada trozo guarda su vector de 1024 números y su texto: lo que construiste en este nivel, guardado en una base vectorial (nivel 3). |
| [comparar-modelos](http://localhost:8000/#comparar-modelos) | Compara `bge-m3` (1024), `nomic-embed-text` (768), `all-minilm` (384) y `qwen3-embedding` (2560); prueba truncar y cuantizar. | Memoria y velocidad de cada uno, y que más dimensiones no garantiza mejores aciertos. (Estación en construcción: si no aparece aún, usa la lección 6.) |
| [progreso](http://localhost:8000/#progreso) | Después del quiz y del examen. | Tus aciertos por tema del nivel 2 y qué conceptos repasar. |

## Conceptos clave

- **Vector**: lista ordenada de números; geométricamente, una flecha.
- **Dimensión**: cuántos números tiene el vector (bge-m3: 1024). Es el ancho de la última capa del modelo, no una medida de calidad.
- **Matriz `(n, d)`**: `n` vectores de `d` dimensiones; `shape`, `dtype` y `nbytes` en numpy.
- **Embedding**: vector que representa el significado de un texto, producido por un modelo.
- **Hipótesis distribucional**: los textos usados en contextos parecidos quedan cerca.
- **Token / tokenizador**: trozo de palabra que lee el modelo / programa que corta el texto en tokens.
- **Transformer / atención**: arquitectura de capas donde cada token ajusta su vector mirando a los demás.
- **Pooling**: juntar los vectores de todos los tokens en uno (CLS en bge-m3, promedio en nomic).
- **Aprendizaje contrastivo**: entrenar con pares que deben quedar cerca y negativos que deben quedar lejos.
- **Norma (largo)**: `√(suma de componentes²)`.
- **Producto punto**: `suma(aᵢ · bᵢ)`; depende del ángulo y del largo.
- **Similitud coseno**: producto punto dividido por el producto de los largos; mide solo el ángulo (−1 a 1).
- **Distancia euclidiana (L2)**: largo de `a − b`; **Manhattan (L1)**: suma de `|aᵢ − bᵢ|`. En ambas, menor = más parecido.
- **Normalizar**: dividir un vector por su norma para que mida 1.
- **Anisotropía**: los embeddings reales se apiñan en un cono, por eso "sin relación" da 0,3-0,5 y no 0.
- **Matriz de similitud**: tabla con la similitud de todos contra todos; diagonal = 1 y simétrica.
- **Prefijo de tarea**: etiqueta que algunos modelos esperan delante del texto (`search_query: `).
- **Top-1 / top-3**: porcentaje de preguntas cuya respuesta correcta queda primera / entre las 3 primeras.
- **PCA**: técnica para proyectar muchas dimensiones en pocas (2) para visualizar; pierde información.
- **Modelo multilingüe**: entiende varios idiomas en el mismo mapa ("perro" ≈ "dog").
- **Polisemia**: una palabra con varios significados ("cola", "banco").

## Errores comunes

- **Pensar que la similitud es un porcentaje de verdad**: 0.8 no significa "80 % correcto". Compara valores entre sí, con el mismo modelo.
- **Leer la distancia como si fuera similitud**: con distancia, el valor *más bajo* es el más parecido.
- **Mezclar modelos**: indexar con uno y consultar con otro. Da error de dimensiones o, peor, resultados sin sentido sin avisar (por ejemplo, si alguien recorta los vectores para que "encajen").
- **Olvidar el caso del vector cero**: su largo es 0 y el coseno divide por cero.
- **Usar producto punto con vectores sin normalizar** (o mezclar `/api/embed` con el legado `/api/embeddings`): los vectores largos ganan sin razón.
- **Recortar o promediar vectores y no renormalizar**.
- **Olvidar los prefijos** de `nomic-embed-text` (o de E5): no hay error, solo peores resultados.
- **Creer que más dimensiones = mejor modelo**: mide con una mini evaluación.
- **Confiar en el dibujo PCA**: es una sombra; las distancias reales están en 1024 dimensiones.
- **Esperar que el embedding distinga "sí" de "no"**, quién hizo qué a quién, o "E-47" de "E-74": para eso hacen falta otras técnicas.
- **Buscar con una sola palabra ambigua** ("cola", "Constelación"): dale contexto.
- **Comparar valores absolutos entre modelos**: un 0.6 en `bge-m3` y un 0.6 en `nomic-embed-text` no significan lo mismo.

## Tu ruta en este nivel

1. Lee esta teoría: `uv run curso leer 2`
2. Haz las lecciones 1 a 6 en VS Code (celda a celda) o con `uv run python niveles/nivel_2_embeddings/lecciones/01_vectores_sin_miedo.py` (la 7 es opcional)
3. Practica: `uv run curso quiz 2`
4. Programa: `uv run curso ejercicios 2` y corrige con `uv run curso ejercicio 2.1` (y 2.2, 2.3, 2.4, 2.5)
5. Aplica: `uv run curso caso 2`
6. Demuestra: `uv run curso examen 2` (necesitas 90 %)

Necesitas Ollama encendido con `bge-m3` (`ollama list` para comprobarlo). Las partes con `nomic-embed-text`, `all-minilm`, `qwen3-embedding:4b` o `gemma3:4b` son opcionales: si no los tienes, las lecciones se las saltan con un aviso.

## Para saber más

- Documentación de embeddings en Ollama: https://ollama.com/blog/embedding-models
- Ficha del modelo bge-m3: https://ollama.com/library/bge-m3
- Vaswani y otros (2017), *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Ethayarajh (2019), anisotropía de los embeddings contextuales: https://arxiv.org/abs/1909.00512
- PCA en scikit-learn: https://scikit-learn.org/stable/modules/decomposition.html#pca
