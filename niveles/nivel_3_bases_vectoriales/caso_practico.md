# Caso práctico · Nivel 3: la base vectorial de la Biblioteca Puerto Estrella

## El escenario

**Marta Fuentes** es la jefa de sistemas de la **Red de Bibliotecas Puerto Estrella**, una red
municipal (ficticia) con **4 sucursales**: Centro, Cerro Alegre, Playa Ancha y Viña. Marta es
clienta habitual de Nébula Café y, conversando con Inés Carvajal (una de las fundadoras), se enteró
de que la cadena está probando un buscador semántico. Ahora quiere uno para su catálogo.

Hoy el catálogo tiene **500.000 libros**, y el buscador del sitio web solo funciona por palabras:

> "Una lectora escribió *novela sobre una niña que viaja al espacio* y no apareció nada, porque
> el libro que buscaba tiene como título *Más allá de la luna* y su resumen habla de una
> 'astronauta adolescente'. Necesito que el buscador entienda lo que la gente quiere decir."

Marta te contrata para **diseñar** (todavía no programar) la base vectorial. Por ahora no hay RAG
ni chatbot: solo un buscador que devuelva los libros más parecidos a lo que la persona escribe.

## Los datos que tiene la biblioteca

Cada libro del catálogo tiene esta ficha (ejemplo real del sistema actual):

```json
{
  "isbn": "978-956-0000-12-3",
  "titulo": "Más allá de la luna",
  "autor": "Carla Méndez",
  "anio": 2018,
  "idioma": "es",
  "generos": ["novela juvenil", "ciencia ficción"],
  "resumen": "Sofía, una astronauta adolescente, se embarca en la primera misión escolar a la Luna...",
  "paginas": 312,
  "sucursales_con_copia": ["Centro", "Viña"],
  "disponible": true,
  "portada_url": "https://.../portadas/978-956-0000-12-3.jpg"
}
```

## Requisitos de Marta

1. Buscar por **significado** usando el título y el resumen.
2. Que se pueda filtrar por **idioma** (hay libros en español, inglés y portugués).
3. Que se pueda pedir **"solo los disponibles ahora"**.
4. Que se pueda filtrar por **sucursal** ("solo lo que hay en Playa Ancha").
5. Que se pueda filtrar por **rango de años** ("publicados después de 2015").
6. Mostrar en los resultados: título, autor, año y portada, **sin volver a consultar** otra base de datos.
7. La disponibilidad cambia **cientos de veces al día** (préstamos y devoluciones).
8. Cada año se suman unos **40.000 libros** nuevos.
9. Infraestructura: un servidor con **16 GB de RAM** y Docker. El sistema actual del catálogo usa
   **PostgreSQL**, pero lo administra una empresa externa y Marta no puede instalarle extensiones.
10. El modelo de embeddings será **`bge-m3`** (1024 dimensiones, multilingüe).

## Tus tareas

1. **Diseña el punto.** ¿Qué texto conviertes en vector? ¿Qué usarías como id? ¿Qué campos guardas
   en el payload y para qué sirve cada uno? ¿Hay alguno que NO guardarías?
2. **Diseña los filtros.** Para cada requisito de filtro (2 a 5), di qué campo del payload usas,
   qué tipo de condición (igualdad, varias opciones, rango) y qué índice de payload crearías
   (con su tipo: keyword, integer, bool...). Explica cómo manejarías el requisito 7.
3. **Elige la métrica de distancia** y justifícala.
4. **Estima la memoria** que ocuparán los vectores hoy y dentro de 5 años (muestra la cuenta
   N × d × 4 bytes). ¿Cabe en el servidor de 16 GB? Menciona qué más ocupa memoria además de los vectores.
5. **Elige la tecnología** (Qdrant, Chroma, pgvector, FAISS, Milvus o Weaviate). Compara al menos
   dos opciones y justifica tu elección con los requisitos de Marta.

## Entregables

Escribe tu respuesta en `respuestas/caso.md` (se crea con `uv run curso caso 3`) con estos encabezados:

1. **Qué guardo en cada punto**
2. **Filtros e índices de payload**
3. **Métrica de distancia**
4. **Estimación de memoria**
5. **Tecnología elegida y por qué**

No hace falta escribir código, pero puedes incluir fragmentos si te ayudan a explicar
(por ejemplo, cómo se vería un `Filter` de Qdrant).

## Cómo se evalúa (rúbrica)

| Criterio | Qué se mira | Puntos |
|---|---|---|
| Diseño del punto | Qué texto se vectoriza, qué id, qué campos de payload y para qué sirve cada uno | 3 |
| Filtros | Filtros correctos para cada requisito, en el payload, con índices del tipo adecuado; cómo se actualiza la disponibilidad | 3 |
| Métrica | Métrica coherente con el modelo de embeddings y bien justificada | 2 |
| Memoria | Cálculo N × d × 4 correcto (hoy y a 5 años) y considera el extra (índice, payload, crecimiento) | 3 |
| Elección de tecnología | Compara al menos dos alternativas y justifica con los requisitos del caso | 3 |

Total: **14 puntos**. Corrige con `uv run curso caso 3 --evaluar` (la IA local te evalúa) o
`uv run curso caso 3 --autoevaluar` (te comparas con la solución de referencia).
