# Solución de referencia · Caso práctico del nivel 3

> Hay más de una respuesta buena. Lo importante es que cada decisión esté **justificada con los
> requisitos** de Marta y que los números estén bien calculados.

## 1. Qué guardo en cada punto

**Un punto por libro** (500.000 puntos). No hace falta trocear: el texto de cada libro es corto.

**Texto que se convierte en vector** (con `bge-m3`):

```
"{titulo}. {generos separados por coma}. {resumen}"
```

Por ejemplo: *"Más allá de la luna. novela juvenil, ciencia ficción. Sofía, una astronauta
adolescente, se embarca..."*. El título y el resumen cubren el requisito 1 (buscar por significado);
los géneros ayudan con consultas como "novela de ciencia ficción". El autor se puede incluir, pero
los nombres propios se buscan mejor por palabras clave, así que lo dejo sobre todo en el payload.

**Id:** Qdrant solo acepta enteros sin signo o UUID, así que el ISBN (`"978-956-0000-12-3"`) **no**
sirve directamente como id. Uso un UUID calculado a partir del ISBN (`uuid5(NAMESPACE_URL, isbn)`):
el mismo libro siempre tiene el mismo id, de modo que volver a indexarlo hace `upsert` y lo
**reemplaza** en lugar de duplicarlo. (También valdría el id numérico interno del catálogo.)

**Payload:**

| Campo | Ejemplo | Para qué |
|---|---|---|
| `isbn` | "978-956-0000-12-3" | Identificar el libro y enlazarlo con el sistema actual |
| `titulo`, `autor` | "Más allá de la luna", "Carla Méndez" | Mostrar resultados (requisito 6) |
| `anio` | 2018 | Mostrar y **filtrar por rango** (requisito 5) |
| `idioma` | "es" | **Filtrar** (requisito 2) |
| `generos` | ["novela juvenil", "ciencia ficción"] | Mostrar y filtrar si se necesita |
| `sucursales_con_copia` | ["Centro", "Viña"] | **Filtrar por sucursal** (requisito 4) |
| `disponible` | true | **Filtrar "solo disponibles"** (requisito 3) |
| `portada_url` | "https://..." | Mostrar la portada (requisito 6) |

Guardo también un `resumen` corto (o los primeros 300 caracteres) para mostrar un adelanto. Las
`paginas` no las necesito para buscar ni filtrar; puedo guardarlas porque ocupan poco, pero no les
creo índice.

Mejora opcional: en vez de `disponible` global, un campo `disponible_en: ["Centro"]` con las
sucursales donde **hay una copia libre ahora**. Así "disponible en Playa Ancha" es una sola condición.

## 2. Filtros e índices de payload

Los filtros los aplica Qdrant **durante** la búsqueda (`query_filter`), así siempre recibo k
resultados que cumplen. Para que sea rápido con 500.000 puntos, creo un **índice de payload** por
cada campo filtrable:

| Requisito | Campo | Condición | Índice |
|---|---|---|---|
| 2. Idioma | `idioma` | `MatchValue(value="es")` (o `MatchAny(any=["es", "pt"])`) | `keyword` |
| 3. Solo disponibles | `disponible` | `MatchValue(value=True)` | `bool` |
| 4. Sucursal | `sucursales_con_copia` | `MatchValue(value="Playa Ancha")` (en una lista, basta con que la contenga) | `keyword` |
| 5. Años | `anio` | `Range(gte=2016)` | `integer` |

Ejemplo de filtro combinado ("en español, disponibles, en Playa Ancha, desde 2016"):

```python
Filter(must=[
    FieldCondition(key="idioma", match=MatchValue(value="es")),
    FieldCondition(key="disponible", match=MatchValue(value=True)),
    FieldCondition(key="sucursales_con_copia", match=MatchValue(value="Playa Ancha")),
    FieldCondition(key="anio", range=Range(gte=2016)),
])
```

**Requisito 7 (la disponibilidad cambia cientos de veces al día):** cuando se presta o se devuelve
un libro, actualizo **solo el payload** con `set_payload(coleccion, payload={"disponible": False},
points=[id])`. El texto no cambió, así que **no** hay que recalcular el embedding ni reinsertar el
vector: es una operación barata. Si cambia el resumen o el título, entonces sí: nuevo embedding y
`upsert` con el mismo id. Si un libro se da de baja, `delete` por id.

## 3. Métrica de distancia

**Coseno** (`Distance.COSINE`). `bge-m3` es un modelo de embeddings de texto pensado para comparar
por similitud coseno: importa la **dirección** del vector (el significado), no su largo. Con coseno,
Qdrant normaliza los vectores al guardarlos y el `score` va de -1 a 1 (más alto = más parecido), lo
que además facilita poner un umbral mínimo de similitud. Como los vectores quedan normalizados, el
orden sería el mismo que con producto punto; euclídea sobre vectores normalizados también daría el
mismo orden, pero coseno es lo estándar y lo más fácil de interpretar.

## 4. Estimación de memoria

Cada vector: 1024 números `float32` × 4 bytes = 4.096 bytes.

**Hoy (500.000 libros):**

```
500.000 × 1024 × 4 = 2.048.000.000 bytes ≈ 2,05 GB (≈ 1,91 GiB)
```

**En 5 años** (+40.000 libros/año → 500.000 + 5 × 40.000 = 700.000):

```
700.000 × 1024 × 4 = 2.867.200.000 bytes ≈ 2,87 GB
```

**Además de los vectores** ocupan memoria o disco:

- El **grafo HNSW** (los "atajos" entre vecinos): con los valores por defecto de Qdrant cada vector
  guarda unos 32 enlaces en la capa de abajo, de unos 4 bytes cada uno (≈ 130 bytes por vector),
  más unos pocos en las capas de arriba. Para 500.000 libros son del orden de 65-100 MB: poco al
  lado de los 2 GB de vectores.
- El **payload**: con ~1 KB por libro (título, autor, resumen corto, URL...) ≈ 0,5 GB hoy. Qdrant
  puede guardar el payload en disco si hace falta.
- Los **índices de payload** (pequeños).

Con la regla práctica de la documentación de Qdrant (vectores × 1,5): ≈ 3,1 GB hoy y ≈ 4,3 GB en
5 años. **Cabe holgadamente en 16 GB**, dejando espacio para el sistema y Ollama.

Si algún día no cupiera: **cuantización** escalar (guardar cada número en 1 byte en vez de 4 reduce
los vectores ~4 veces: 2,05 GB → ~0,51 GB) o guardar los vectores originales en disco.

## 5. Tecnología elegida y por qué

**Elijo Qdrant**, en Docker en el servidor de la biblioteca.

| Opción | ¿Encaja? |
|---|---|
| **Qdrant** | ✅ Filtros por payload integrados en la búsqueda HNSW, índices de payload (keyword, integer, bool), `set_payload` barato para la disponibilidad, corre en Docker, 500.000–700.000 vectores caben de sobra en 16 GB y tiene panel web para revisar datos. |
| **pgvector** | ❌ en este caso: sería ideal tener vectores junto al catálogo en PostgreSQL, pero la base la administra una empresa externa y **no se pueden instalar extensiones** (requisito 9). Montar otro PostgreSQL solo para esto no aporta frente a Qdrant. |
| **Chroma** | Posible para un prototipo, pero para un servicio público con filtros combinados, actualizaciones constantes y crecimiento, Qdrant ofrece más control (índices de payload, operación como servidor). |
| **FAISS** | ❌ Es una librería, no una base de datos: no guarda payload ni filtra "de serie", y la persistencia y las actualizaciones constantes de disponibilidad las tendría que programar yo. |
| **Milvus** | Funciona, pero está pensado para miles de millones de vectores en clústeres: demasiado complejo para 500.000 libros y un solo servidor. |
| **Weaviate** | Alternativa válida (filtros, búsqueda híbrida, corre en Docker). Elijo Qdrant porque cubre todos los requisitos con menos piezas que aprender y operar (Weaviate trae módulos y GraphQL que aquí no se necesitan). |

Plan resumido: colección `catalogo` con `size=1024`, `distance=COSINE`; índices de payload en
`idioma`, `disponible`, `sucursales_con_copia` y `anio`; carga inicial con `upsert` por lotes;
`set_payload` en cada préstamo/devolución; `upsert` al editar fichas y `delete` al dar de baja.
Más adelante, para búsquedas por autor o ISBN exactos, conviene sumar búsqueda por palabras clave
(búsqueda híbrida, nivel 5).
