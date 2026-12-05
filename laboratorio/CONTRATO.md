# Contrato del Laboratorio RAG

Guía para quien construye una estación. Si sigues este documento, tu estación encaja sin tocar
`servidor.py`, `app.js` ni `index.html`.

- App local: FastAPI en `http://localhost:8000` (`uv run laboratorio` o `uv run python -m laboratorio.servidor`).
- Frontend estático sin build: HTML + CSS + JS vanilla con módulos ES, SVG y Canvas. **Sin CDNs ni internet.**
- Fuentes del sistema: `"Cascadia Mono", Consolas, monospace` (datos/etiquetas) y `"Segoe UI", system-ui` (texto).

```
laboratorio/
  servidor.py            app FastAPI + autodescubrimiento de routers (no lo toques)
  compartido.py          utilidades Python para tus endpoints (ErrorLab, embed_uno, puntos_coleccion, ...)
  preparar.py            python -m laboratorio.preparar [--forzar]
  api/
    nucleo.py            endpoints comunes (abajo)
    <estacion>.py        TU router (opcional)
  static/
    index.html           barra superior, contenedor, cajón del glosario (no lo toques)
    css/estilo.css       sistema visual completo
    js/app.js            router por hash + ctx (no lo toques)
    js/api.js            get / post / streamSSE / leerStream / toast
    js/catalogo.js       lista de estaciones (título, icono, niveles, qué aprendes)
    js/componentes.js    librería visual (reexporta js/comp/*.js)
    js/estaciones/<id>.js   TU estación
```

---

## 1. Crear una estación

Rutas: `#inicio`, `#texto-vector`, `#similitud`, `#mapa`, `#trocear`, `#rag`, `#qdrant`, `#progreso`, `#glosario`.
El archivo es `laboratorio/static/js/estaciones/<id>.js`. Si no existe, el router muestra "En construcción";
si tiene un error de sintaxis, muestra el error sin romper el resto.

Los parámetros del hash llegan en `ctx.params`: `#mapa?modo=hibrido&q=horario` → `{ modo: 'hibrido', q: 'horario' }`.

### Plantilla completa

```js
// laboratorio/static/js/estaciones/mi-estacion.js
import { get, post, streamSSE } from '../api.js';
import {
  COLORES, colorFuente, h, panel, conGlosario, leyenda, lectura,
  antesMedioDespues, animadorPasos, experimento, barcodeVector, cargando, mostrarError,
} from '../componentes.js';

let anim = null;

export default {
  id: 'mi-estacion',
  titulo: 'Mi estación',
  icono: '⌬',

  /**
   * @param {HTMLElement} contenedor  div.estacion vacío (ya está en la página)
   * @param {object} ctx              ver "El objeto ctx"
   */
  async montar(contenedor, ctx) {
    // Cabecera de la estación
    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⌬'), 'Mi estación'),
        h('p', { class: 'subtitulo' }, conGlosario('Qué vas a ver aquí, con [[embedding|términos]] enlazados al glosario.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Nivel 2 · Embeddings')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    // 01 · ANTES → LO DEL MEDIO → DESPUÉS
    const p1 = panel({
      numero: 1, titulo: 'Del texto al vector',
      queVes: 'A la izquierda tu texto; en medio, lo que hace el modelo; a la derecha, los 1024 números.',
      ayuda: 'Explicación más larga para quien quiera profundizar. Admite **negrita**, `código` y [[vector|enlaces]].',
      clase: 'col-8',
    });
    rejilla.append(p1);
    const fases = antesMedioDespues(p1.cuerpo, { antes: '"hola"' });

    try {
      p1.ponerEstado('vivo');                                // "● EN VIVO"
      const r = await post('/api/embed', { texto: 'hola' }, { senal: ctx.senal });
      fases.medio.append('bge-m3 lo convierte en un vector');
      barcodeVector(fases.despues, r.vector, { alto: 90 });
      p1.ponerEstado(null);
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(p1.cuerpo, e, { reintentar: () => ctx.navegar(ctx.id) });
    }

    // 02 · experimento con predicción primero
    const p2 = panel({ numero: 2, titulo: 'Si haces esto…', clase: 'col-4', acento: 'consulta' });
    rejilla.append(p2);
    experimento(p2.cuerpo, {
      siHaces: 'Cambias "hola" por "HOLA".',
      opciones: ['El vector cambia por completo', 'Casi no cambia', 'Da error'],
      correcta: 1,
      explicacion: 'El [[embedding]] captura el significado; mayúsculas y minúsculas cambian muy poco.',
      ejecutar: async (resultado) => { /* pinta el "después" dentro de `resultado` */ },
    });

    // Timers que se limpian solos al salir
    ctx.intervalo(() => {}, 5000);
  },

  desmontar() {
    // Libera lo que no cuelgue del contenedor (animaciones globales, listeners en window...).
    anim?.destruir();
    anim = null;
  },

  // Opcional: si existe, al cambiar solo los parámetros del hash (#mi-estacion?x=1 → ?x=2)
  // se llama a esto en vez de desmontar y volver a montar.
  // alCambiarParams(params) {},
};
```

### El objeto `ctx`

| Campo | Qué es |
|---|---|
| `ctx.id` | id de la estación |
| `ctx.params` | parámetros del hash (`#mapa?modo=hibrido` → `{modo:'hibrido'}`) |
| `ctx.api` | el módulo `api.js` (`get`, `post`, `streamSSE`, `leerStream`, `toast`) |
| `ctx.componentes` | toda la librería visual (igual que importar `../componentes.js`) |
| `ctx.senal` | `AbortSignal` que se aborta al salir: pásalo como `{ senal: ctx.senal }` a `get/post/streamSSE` |
| `ctx.navegar(id, params?)` | cambia de estación |
| `ctx.toast(mensaje, {tipo})` | aviso abajo a la derecha (`info`, `ok`, `error`, `aviso`) |
| `ctx.abrirGlosario(id)` | abre el cajón del glosario |
| `ctx.estado()` | último `/api/estado` (objeto), `null` si el servidor no responde, `undefined` si aún no se consultó |
| `ctx.alEstado(fn)` | suscripción al estado (se refresca cada 10 s); se desuscribe sola al salir |
| `ctx.refrescarEstado()` | fuerza una consulta de `/api/estado` |
| `ctx.alSalir(fn)` | registra una limpieza |
| `ctx.intervalo(fn, ms)` / `ctx.temporizador(fn, ms)` | `setInterval` / `setTimeout` que se cancelan solos al salir |

Al salir de una estación el router: aborta `ctx.senal`, ejecuta las limpiezas, llama a `desmontar()` y vacía el contenedor.

---

## 2. Componentes (`js/componentes.js`)

Importa siempre desde `../componentes.js`. Cada función tiene JSDoc con un ejemplo en `js/comp/*.js`.
Todo string que aceptan `queVes`, `ayuda`, `explicacion`, `detalle`, etiquetas de leyenda, etc. pasa por
`conGlosario`: `[[id]]`, `[[id|texto visible]]`, `**negrita**`, `` `código` ``.

### Base

| Firma | Devuelve / notas |
|---|---|
| `COLORES` | `{vector, consulta, top, llm, bm25, error, positivo, negativo, texto, texto2, texto3, borde, borde2, panel, fondo}` |
| `PALETA_FUENTES` / `colorFuente(indiceOnombre, fuentes?)` | 6 tonos fijos por documento. Usa `fuente_indice` de la API |
| `alfa(hex, a)` | `'rgba(...)'` |
| `movimientoReducido()` | `true` si el sistema pide reducir animaciones |
| `esperar(ms, senal?)` | promesa cancelable |
| `suavizado.salida(t)`, `suavizado.entradaSalida(t)` | curvas de animación |
| `h(etiqueta, attrs, ...hijos)` | crea elementos; `'svg:circle'` para SVG; `onclick`, `style` (objeto), `dataset`, `class` |
| `aNodo(x)`, `vaciar(el)` | utilidades DOM |
| `conGlosario(texto)` | `DocumentFragment` con enlaces al glosario |
| `markdown(md)` | markdown mínimo seguro (títulos `###`, listas, ```código```, `$$fórmula$$`) |
| `terminoGlosario(id, texto)` | `<a class="termino">` que abre el cajón |
| `abrirGlosario(id)` | abre el cajón lateral |
| `mostrarTooltip(x, y, contenido)`, `ocultarTooltip()` | tooltip global. Atajo: cualquier elemento con `data-tip="texto"` |
| `panel({numero, titulo, queVes, ayuda, estado, acento, clase, sinRelleno})` | `section.panel` con `.cuerpo` y `.ponerEstado(texto, tipo)`; `ponerEstado('vivo')` → "● EN VIVO". `acento`: `consulta`·`top`·`llm`·`bm25`·`error`. `clase`: `col-4`, `col-6`, `col-8`... (rejilla de 12) |
| `lectura(texto)` | línea "↳ barras más altas = más parecido" bajo un gráfico |
| `leyenda(contenedor, [{color, etiqueta, forma}])`, `leyendaSemantica(contenedor, claves?)` | leyendas |
| `chip(texto, tipo)` | chip; tipo `vector`·`consulta`·`top`·`llm`·`bm25`·`error` |
| `cargando(contenedor, texto)` | vacía y muestra un girador |
| `mostrarError(contenedor, err, {reintentar, vaciarAntes})` | caja roja con "Cómo arreglarlo" |
| `formatear(n, decimales=3, {signo})` | `'0.734'`, `'+0.12'` |
| `segmentado(contenedor, [{valor, texto, tip}], {valor, alCambiar})` | `{el, valor(), poner(v)}` |
| `deslizador(contenedor, {etiqueta, min, max, paso, valor, formato, alCambiar, alSoltar})` | `{el, input, valor(), poner(v)}` |
| `tabla(contenedor, [{clave, titulo, clase, formato}], filas, {alClic, maxAlto})` | `{el, actualizar(filas)}` |
| `crearLienzo(contenedor, {alto, dibujar(ctx, ancho, alto)})` | canvas HiDPI que se redibuja al cambiar de tamaño |
| `toast(mensaje, {tipo, detalle, duracion})`, `toastError(err)` | reexportados de `api.js` |

### Gráficos

```js
barcodeVector(contenedor, vector, { alto: 120, resaltar: [], escala, color, lectura, animar: true })
  → { el, actualizar(vector, {resaltar}), resaltar(indices), destruir() }
// 1024 rayitas verticales (positivo arriba, negativo abajo, cian). Tooltip "dimensión i · valor".
// Fija `escala` igual en dos códigos de barras para compararlos.

heatmapVector(contenedor, vector, { columnas: 32, escala, lectura, animar: true, tamanoMax: 420 })
  → { el, actualizar(vector), destruir() }
// Rejilla 32×32 divergente: cian = positivo, naranja = negativo, oscuro = 0. Con leyenda de escala.

barras(contenedor, [{ etiqueta, valor, color, detalle, id }], { max, min, formato, animar: true, alClic, lectura })
  → { el, actualizar(datos) }
// Barras horizontales animadas. Con valores negativos (o min < 0) salen de una línea de cero.

medidor(contenedor, valor, { min: -1, max: 1, etiqueta: 'similitud coseno', decimales: 3, zonas })
  → { el, actualizar(valor) }
// Velocímetro. Zonas por defecto: rojo (−1..0 opuestos), ámbar (0..0.5), verde (0.5..1 muy parecidos).

chipsTokens(contenedor, tokens, { mostrarId: true, escalonado: 35, alPasar, alClic })
  → { el, actualizar(tokens), resaltar(i) }
// Acepta directamente r.tokens de /api/tokenizar. '▁' (inicio de palabra) se ve como '␣'.
```

### Dispersión (mapa 2D)

```js
const d = dispersion(contenedor, puntos /* [{id, x, y, color, etiqueta, radio, forma, mostrarEtiqueta}] */, {
  cuadrantes: true, ejes: { x: 'Eje 1 (PCA)', y: 'Eje 2 (PCA)' }, alto: 460, radio: 5,
  alPasar: (p) => `${p.etiqueta}`,     // texto del tooltip (opcional)
  alClic: (p) => {},
  nombresCuadrantes: ['I', 'II', 'III', 'IV'], mostrarEtiquetas: false,
});
d.ponerPuntos(puntos, { ajustar: true });
await d.agregarPunto({ id: 'consulta', x, y, color: COLORES.consulta, forma: 'estrella', radio: 9 }, { desde: 'arriba', duracion: 900 });
await d.moverPunto(id, { x, y }, 700);
d.quitarPunto(id); d.obtenerPunto(id);
await d.escanear(r.puntajes, { duracion: 1400, color: COLORES.consulta });  // brillo según puntaje (de /api/buscar)
d.ponerIntensidad(r.puntajes);   // opacidad ∝ puntaje (null para quitar)
d.resaltar(r.top.map(t => t.id), { color: COLORES.top });   // anillos; atenúa el resto. resaltar([]) limpia
d.lineas('consulta', r.top.map(t => t.id), { color: COLORES.top, pulso: true, textos: ['0.62', ...] });
d.limpiarLineas(); d.ajustar(); d.redibujar(); d.destruir();
```
Zoom con rueda, arrastre para mover, doble clic para encuadrar, botones + − ⟲. Formas: `circulo`, `estrella`, `diamante`, `cuadro`.

### Pedagogía

```js
tuberia(contenedor, [{ id, titulo, detalle, color, icono }], { alClicPaso, mostrarDetalle: true })
  → { el, activar(id), completar(id, resumen), error(id, msg), omitir(id, resumen), ponerDetalle(id, contenido), seleccionar(id), reiniciar() }
// Nodos clicables (muestran `detalle` + lo añadido con ponerDetalle) y partículas que viajan al paso activo.

prediccion(contenedor, { pregunta, opciones: [..], correcta: 1 /* o [1,2] */, explicacion, alRevelar: async (eleccion, acierto) => resultado, titulo })
  → { el, reiniciar() }
// "¿Qué crees que pasará?": eliges → se ejecuta alRevelar (el experimento real) → ✔/✖ + explicación.
// explicacion puede ser función (eleccion, acierto, resultado) => string|Node.

experimento(contenedor, { siHaces, pregunta, opciones, correcta, explicacion, ejecutar: async (resultadoEl) => {} })
  → { el, resultado, reiniciar() }
// Bloque "SI HACES ESTO → PASA ESTO" = predicción + zona de resultado.

antesDespues(contenedor, { antes, despues, etiquetas: ['ANTES', 'DESPUÉS'], posicion: 50, modo: 'deslizador' | 'lado' })
  → { el, ponerPosicion(pct), ponerContenido(antes, despues), ponerModo(m) }

antesMedioDespues(contenedor, { antes, medio, despues, etiquetas })
  → { el, antes, medio, despues }   // contenedores de cada fase: 1 · ANTES → 2 · LO DEL MEDIO → 3 · DESPUÉS

animadorPasos(contenedor, { pasos: [{ titulo, explicacion, ejecutar: ({ velocidad, indice, senal }) => {}, duracion: 1400 }], autoReproducir, alTerminar, alReiniciar, alCambiar })
  → { el, reproducir(), pausar(), siguiente(), irA(i), reiniciar(), indice(), velocidad(), destruir() }
// ⏯ ⟲ ⏭ + velocidad 0.5× / 1× / 2×. Cada paso es clicable. `ejecutar` debe ser IDEMPOTENTE (se puede saltar a cualquier paso).
// Divide tus duraciones de animación por `velocidad`.
```

---

## 3. Endpoints comunes (`api/nucleo.py`)

Todos devuelven JSON. Los errores tienen siempre esta forma:

```json
{ "error": "No puedo hablar con Ollama en http://localhost:11434. ¿Está abierto?",
  "como_arreglar": "Abre Ollama (menú Inicio → Ollama) o ejecuta 'ollama serve'...",
  "servicio": "ollama" }
```
Códigos: **503** falta Ollama/Qdrant o un modelo · **409** la colección `lab_nebula` no existe (hay que preparar) ·
**400/404/422** petición mal formada. `api.js` muestra un toast con `error` y `como_arreglar`.

### `GET /api/estado`
Nunca falla; informa de cada pieza.
```json
{ "servicios": { "ollama": {"ok": true, "ms": 15.2, "mensaje": "...", "url": "http://localhost:11434"},
                 "qdrant": {"ok": true, "ms": 11.0, "mensaje": "...", "url": "http://localhost:6333"} },
  "modelos": { "requeridos": [{"nombre": "bge-m3", "para": "embeddings", "instalado": true, "como_arreglar": "ollama pull bge-m3"}, ...],
               "instalados": ["gemma3:4b", "bge-m3:latest", ...] },
  "colecciones": [{"nombre": "lab_nebula", "puntos": 40, "del_laboratorio": true}, ...],
  "coleccion_lab": {"nombre": "lab_nebula", "existe": true, "puntos": 40},
  "config": {"modelo_embeddings": "bge-m3", "modelo_llm": "gemma3:4b", "ollama_url": "...", "qdrant_url": "..."},
  "tokenizador": {"estado": "listo" | "descargando" | "fallo" | "sin_iniciar", "bytes": 0, "total": 0, "aviso": null},
  "listo": true }
```

### `POST /api/tokenizar` `{ "texto": "hola mundo" }`
Tokens reales de bge-m3 (XLM-RoBERTa, SentencePiece). `▁` marca el inicio de una palabra.
```json
{ "tokens": [{"texto": "<s>", "id": 0, "inicio": 0, "fin": 0, "especial": true},
             {"texto": "▁hola", "id": 33600, "inicio": 0, "fin": 4, "especial": false}, ...,
             {"texto": "</s>", "id": 2, "inicio": 0, "fin": 0, "especial": true}],
  "n": 4, "aviso": null, "respaldo": false, "ms": 0.4, "tokenizador": "bge-m3 (XLM-RoBERTa, SentencePiece)" }
```
La primera vez el servidor descarga `tokenizer.json` (17 MB) a `datos/modelos/tokenizer_bge_m3.json` en segundo plano.
Mientras tanto (o sin internet) responde con un respaldo por palabras: `respaldo: true`, `id: null` y `aviso` explicándolo. **Muestra el aviso.**

### `POST /api/embed` `{ "texto": "hola" }`
```json
{ "vector": [0.0123, -0.0456, ... 1024 valores], "dimensiones": 1024, "norma": 1.0,
  "min": -0.19, "max": 0.30, "media": -0.0007, "ms": 14.1, "tokens": 3, "modelo": "bge-m3" }
```
bge-m3 devuelve vectores normalizados (norma 1), así que producto punto = coseno.

### `POST /api/embed_lote` `{ "textos": ["hola", "adiós"] }` (máx. 128)
```json
{ "vectores": [[...1024], [...1024]], "dimensiones": 1024, "normas": [1.0, 1.0], "ms": 31.6, "modelo": "bge-m3" }
```

### `POST /api/coleccion/preparar` `{ "forzar": false }`
Crea `lab_nebula` con `comun.trocear_documentos(cargar_documentos())` (600/100) + `comun.indexar`. Idempotente.
```json
{ "coleccion": "lab_nebula", "trozos": 40, "creada": true, "ms": 3914.1, "mensaje": "Indexé 40 trozos en 'lab_nebula'." }
```

### `GET /api/coleccion/puntos[?incluir_vectores=true]`
Todos los puntos ordenados por fuente, con coordenadas 2D por PCA (SVD de numpy; base cacheada).
```json
{ "coleccion": "lab_nebula", "n": 40, "dimensiones": 1024,
  "fuentes": ["historia.md", "maquina_vesta_3000.md", "menu.md", "politicas_empleados.md", "preguntas_frecuentes.md", "sostenibilidad.md"],
  "varianza_explicada": [0.1335, 0.0805],
  "puntos": [{ "id": "93dc9abe-...", "clave": "historia.md::Expansión::0", "fuente": "historia.md", "fuente_indice": 0,
               "seccion": "Expansión", "texto": "Historia de Nébula Café — Expansión\n...", "x": 0.278, "y": -0.129,
               "vector": [...] /* solo con incluir_vectores */ }] }
```
Los ejes están centrados en la media, así que (0,0) es "el trozo promedio" y los cuadrantes I–IV tienen sentido.
`varianza_explicada` = qué fracción de la información total conserva cada eje (aquí ~21 % entre los dos: el mapa es una sombra aproximada).

### `POST /api/proyectar` `{ "texto": "¿horario?" }`
```json
{ "vector": [...1024], "xy": [0.0729, 0.0304], "ms": 18.0, "varianza_explicada": [0.1335, 0.0805] }
```
Misma base PCA que `/api/coleccion/puntos` → puedes poner la consulta en el mismo mapa.

### `POST /api/buscar` `{ "pregunta": "...", "k": 4, "modo": "vectorial" | "bm25" | "hibrido" }`
```json
{ "pregunta": "...", "modo": "hibrido", "k": 4,
  "consulta": { "vector": [...1024], "xy": [x, y] },
  "puntajes": [{ "id": "...", "score": 0.0135, "rango": 20, "score_vectorial": 0.2144, "score_bm25": 2.386 }, ... /* TODOS los puntos, mismo orden que /api/coleccion/puntos */],
  "score_min": 0.0, "score_max": 0.0328,
  "top": [{ "id", "clave", "fuente", "fuente_indice", "seccion", "texto", "score", "rango": 1, "score_vectorial", "score_bm25" }, ...],
  "coincide_con_qdrant": true,
  "tiempos": { "ms_embed": 17.6, "ms_busqueda": 42.1, "ms_total": 59.7 } }
```
- `vectorial`: el top viene de Qdrant (`query_points`, distancia coseno); `score` = coseno. Los puntajes de todos se calculan igual con numpy (`coincide_con_qdrant` lo verifica).
- `bm25`: `score` = BM25 (sin tope, no es 0..1) con `comun.tokenizar`.
- `hibrido`: como `comun.buscar_hibrido`: top-20 de cada método fusionados con `comun.fusion_rrf` (RRF, constante 60). `score` = suma de 1/(60+posición); 0 si no entró en ningún top-20.
- Para colorear/animar normaliza con `score_min`/`score_max`.

### `POST /api/rag` (streaming) `{ "pregunta", "k": 4, "modo": "vectorial", "usar_contexto": true, "temperatura": 0.2 }`
Respuesta `text/event-stream`, una línea `data: {...}\n\n` por evento, en este orden:
```
data: {"paso": "embed", "ms": 14.0, "dimensiones": 1024, "xy": [x, y]}
data: {"paso": "busqueda", "ms": 27.1, "modo": "vectorial", "top": [{id, fuente, fuente_indice, seccion, texto, score, rango}]}
data: {"paso": "prompt", "mensajes": [{"role": "system", "content": "..."}, {"role": "user", "content": "CONTEXTO:\n[1] ...\n\nPREGUNTA: ..."}],
       "tokens_aprox": 512, "caracteres": 1900, "usar_contexto": true, "sistema_es_rag": true}
data: {"paso": "token", "texto": "Abri"}          ← muchos
data: {"paso": "fin", "respuesta": "...", "ms_total": 2310.5, "ms_generacion": 2200.1, "ms_primer_token": 310.2,
       "tokens_generados": 48, "tokens_prompt": 530, "tokens_por_segundo": 31.4, "modelo": "gemma3:4b", "usar_contexto": true}
data: {"paso": "error", "error": "...", "como_arreglar": "..."}   ← solo si algo falla a mitad
```
Con `usar_contexto: false` los pasos `embed` y `busqueda` llegan con `"omitido": true` y el prompt es solo la pregunta
(sistema sin contexto) → sirve para comparar ANTES (sin RAG) y DESPUÉS (con RAG).
`tokens_aprox` se cuenta con el tokenizador de bge-m3 (el LLM usa otro, por eso es aproximado).
Si la colección no existe, responde **409** antes de abrir el stream.

Lectura en el navegador:
```js
for await (const ev of streamSSE('/api/rag', { pregunta, k: 4, modo: 'vectorial', usar_contexto: true }, { senal: ctx.senal })) {
  if (ev.paso === 'token') salida.textContent += ev.texto;
}
```

### `POST /api/trocear` `{ "texto": "..." | "fuente": "menu.md", "tamano": 600, "solapamiento": 100, "estrategia": "fijo" | "parrafos" | "markdown" }`
```json
{ "fuente": "menu.md", "estrategia": "parrafos", "tamano": 300, "solapamiento": 50,
  "texto_original": "# Carta de Nébula Café...",
  "trozos": [{ "indice": 0, "texto": "...", "inicio": 0, "fin": 293, "longitud": 293, "exacto": true, "solapa_con_anterior": 0,
               "seccion": "Bebidas", "encabezado": "Carta... — Bebidas", "cuerpo": "..." /* estas 3 solo en markdown */ }],
  "estadisticas": { "n_trozos": 10, "caracteres_originales": 1836, "longitud_media": 228.8, "longitud_min": 61, "longitud_max": 345,
                    "caracteres_solapados": 410, "cobertura": 0.9995, "palabras_cortadas": 0, "ms": 0.1 } }
```
- `fijo`: ventanas ciegas de `tamano` caracteres con paso `tamano − solapamiento` (puede partir palabras: `palabras_cortadas`).
- `parrafos`: `comun.trocear` (junta párrafos, corta los largos sin partir palabras, arrastra el solapamiento).
- `markdown`: `comun.trocear_markdown` (respeta secciones y antepone el **encabezado contextual**; `inicio/fin` señalan el cuerpo).
- `inicio/fin` son posiciones en `texto_original` para pintar los trozos; `exacto: false` = ubicación aproximada.
- `cobertura` = fracción del texto original que cae en algún trozo (en markdown no llega a 1: los títulos van en el encabezado).

### `GET /api/documentos`
```json
{ "documentos": [{ "fuente": "historia.md", "fuente_indice": 0, "titulo": "Historia de Nébula Café", "caracteres": 1859, "texto": "..." }], "n": 6 }
```

### `GET /api/glosario`
Contenido de `datos/glosario.json` (`{"terminos": []}` si no existe). Campos que entiende el frontend:
`id, termino, alias[], nivel, categoria, frase, analogia, de_donde_sale, profundizar (markdown), codigo, ejemplo_visual,
errores_comunes, estacion, relacionados[]`. El lector tolera variantes (`en_una_frase`, `definicion`, `origen`, `ver_tambien`...).
Los ids usan guiones (`top-k`, `similitud`→`coseno`); la búsqueda ignora tildes, mayúsculas y `-`/`_`, y también mira `alias`.

### `GET /api/_routers`
Qué archivos de `laboratorio/api/` se cargaron y cuáles fallaron (y por qué). Documentación interactiva: `/api/docs`.

---

## 4. Endpoints propios de una estación

Crea `laboratorio/api/<estacion>.py` (sin guiones: `texto_vector.py`, `mi_estacion.py`). Se incluye solo bajo `/api`
al arrancar el servidor; un error en tu archivo no tumba el laboratorio (sale en `/api/_routers` y en la consola).

```python
"""Endpoints de la estación Dentro de Qdrant."""
from fastapi import APIRouter
from pydantic import BaseModel, Field

from laboratorio.compartido import (
    COLECCION_LAB, ErrorLab, cliente, con_qdrant, embed_uno, nombre_coleccion_lab, puntos_coleccion,
)

router = APIRouter(prefix="/qdrant", tags=["qdrant"])   # → /api/qdrant/...


class PeticionInsertar(BaseModel):
    texto: str = Field(..., min_length=1, max_length=2000)


@router.post("/insertar")
def insertar(p: PeticionInsertar):
    coleccion = nombre_coleccion_lab("demo_insercion")       # → "lab_demo_insercion"
    v = embed_uno(p.texto)                                   # ErrorLab 503 si Ollama falla
    with con_qdrant():                                       # traduce errores de Qdrant a ErrorLab
        ...
    return {"ok": True}
```

**Usa un prefijo propio** (`APIRouter(prefix="/<estacion>")`) para no chocar con los endpoints comunes.

### Utilidades de `laboratorio/compartido.py`

| Nombre | Qué hace |
|---|---|
| `COLECCION_LAB` | `"lab_nebula"` |
| `nombre_coleccion_lab(sufijo)` | `"lab_<sufijo>"` (obligatorio para cualquier colección nueva) |
| `ErrorLab(mensaje, como_arreglar, servicio, estado_http=503)` | error para el alumno; se convierte en JSON `{error, como_arreglar, servicio}` |
| `con_ollama()` / `con_qdrant()` | context managers que traducen fallos de conexión, modelo ausente o colección inexistente a `ErrorLab` |
| `embed_uno(texto)` → `np.ndarray (1024,)`, `embed_varios(textos)` → `(n, 1024)` | usan `comun.embed` |
| `estadisticas_vector(v)`, `cos(a, b)` | norma/min/max/media; coseno |
| `tokenizar_bge(texto)` → `(tokens, aviso)`, `contar_tokens(texto)` | tokenizador real de bge-m3 (con respaldo) |
| `cliente()` | `QdrantClient` compartido |
| `cliente_ollama()` | cliente de Ollama compartido (el mismo que usa `comun.llm`) |
| `preparar_coleccion(forzar=False)` | crea/asegura `lab_nebula` |
| `puntos_coleccion(coleccion=COLECCION_LAB)` | `{puntos, matriz (n,1024), fuentes, pca: {media, componentes, varianza}, xy (n,2)}` cacheado |
| `proyectar_vector(v)` → `[x, y]` | proyección en la misma base PCA |
| `trozos_documentos()` | los trozos tal como los indexa el laboratorio |
| `leer_glosario()` | contenido de `datos/glosario.json` |

Reutiliza `comun/` siempre que puedas (`comun.trocear`, `comun.fusion_rrf`, `comun.rag.construir_mensajes`, ...).
**No modifiques `comun/` ni `nucleo.py`.**

---

## 5. Regla de colecciones `lab_*`

- El laboratorio **solo** crea, modifica o borra colecciones de Qdrant cuyo nombre empieza por `lab_`.
- `lab_nebula` es la colección común (40 trozos de `datos/documentos`). No la borres ni le añadas puntos desde una estación:
  si necesitas insertar o experimentar, crea la tuya con `nombre_coleccion_lab("<estacion>_<algo>")`.
- Nunca toques `nebula_cafe` (app final) ni `n3_*`…`n6_*` (niveles del curso). Puedes **listarlas** (están en `/api/estado`).

---

## 6. Convenciones visuales

**Colores semánticos (fijos en todo el laboratorio; pon leyenda donde aparezcan):**

| Color | Variable CSS / `COLORES` | Significa |
|---|---|---|
| cian `#22d3ee` | `--c-vector` / `vector` | vectores, embeddings |
| ámbar `#f5b43c` | `--c-consulta` / `consulta` | la pregunta / consulta |
| verde `#3ddc84` | `--c-top` / `top` | resultados top-k, correcto |
| magenta `#e05cc8` | `--c-llm` / `llm` | LLM, generación |
| violeta `#8b7cf6` | `--c-bm25` / `bm25` | BM25, palabras clave |
| rojo `#ff5d5d` | `--c-error` / `error` | error, fallo |
| 6 tonos por documento | `--doc-0`…`--doc-5` / `colorFuente(fuente_indice)` | documento fuente |

Valores de vectores: `--c-positivo` (cian) / `--c-negativo` (naranja).
Fondo `#0a0e17`, paneles `#111827`, borde `#1f2a3d`, texto `#d7dee9`, secundario `#7d8aa3`.

**Estructura:** `div.estacion-cab` (h1 con `.icono` + `.subtitulo` + `.etiqueta-nivel`) → `div.rejilla` (12 columnas; paneles con
`clase: 'col-4'…'col-9'`; por debajo de 1100 px todo se apila) → paneles numerados 01, 02, 03… en orden de lectura.

**Clases útiles:** `.btn`, `.btn-primario` (cian), `.btn-consulta` (ámbar, para "Buscar/Preguntar"), `.btn-llm`, `.btn-fantasma`,
`.btn-chico`, `.btn-icono`, `.campo-consulta` (input de la pregunta, borde ámbar), `.segmentado`, `.chip-*`, `.fila`, `.fila-entre`,
`.pila`, `.caja-info`, `.caja-aviso`, `.caja-error`, `.progreso` (+`.indeterminado`), `.esqueleto`, `.mono`, `.secundario`, `.etiqueta`.

**Reglas:**
- Claridad antes que espectáculo. Cada gráfico: ejes/etiquetas en español, unidades y una frase de lectura (`lectura('...')`).
- Encabezado de panel con número + TÍTULO + estado; `ponerEstado('vivo')` mientras anima o espera al servidor.
- Debajo, "Qué estás viendo:" (`queVes`) en lenguaje llano; detalles largos en `ayuda` (botón `?`).
- Animaciones suaves; respeta `movimientoReducido()` (el CSS ya anula transiciones). Donde haya pasos: `animadorPasos` (⏯, velocidad, paso siguiente).
- Nada de librerías externas ni CDNs: todo tiene que funcionar sin internet.
- Muestra siempre los errores con `mostrarError` (dice cómo arreglarlo). Pasa `{ senal: ctx.senal }` a tus peticiones.

## 7. Convenciones pedagógicas

Cada estación sigue este patrón:
1. **ANTES → LO DEL MEDIO → DESPUÉS** (`antesMedioDespues`): qué entra, qué pasa paso a paso (animado, cada paso clicable con explicación), qué sale.
2. **Experimentos "Si haces esto → pasa esto"** (`experimento` / `prediccion`): primero el alumno PREDICE, luego ve el resultado real y por qué.
3. **Glosario**: ningún término técnico sin enlace (`[[id]]` en cualquier texto, o `terminoGlosario`). El cajón muestra 4 capas:
   En una frase → Analogía → ¿De dónde sale? → Profundizar (matemática con ejemplo resuelto + código) + "Pruébalo" + relacionados.
4. Español neutro, tuteo, frases cortas. Números reales del sistema (ms, dimensiones, scores), no inventados.
5. Ids del glosario disponibles (82): `json, api-endpoint, contenedor, docker, gpu-vram, imagen-docker, ollama, puerto, volumen,
   tokens-por-segundo, cuantizacion, fecha-de-corte, fine-tuning, gemma3, inteligencia-artificial, llm, modelo, parametros, temperatura,
   token, tokenizador, ventana-de-contexto, alucinacion, prompt, rag, system-prompt, cuadrantes, dimension, distancia-euclidiana,
   espacio-vectorial, norma, normalizar, pca, producto-punto, coseno, vector, angulo, bge-m3, embedding, ann, busqueda-exacta,
   busqueda-semantica, filtro, hnsw, top-k, indice, coleccion, id-estable, metadatos, payload, punto, latencia, recall,
   base-de-datos-vectorial, qdrant, chunk, chunking, encabezado-contextual, solapamiento, aumentar, generacion, recuperacion,
   streaming, bm25, busqueda-hibrida, reranking, rrf, tf-idf, umbral-de-score, fidelidad, hit-rate, llm-como-juez, mrr,
   precision-at-k, cross-encoder, hyde, fuera-de-dominio, reescritura-de-consultas, atencion, varianza-explicada,
   media-ponderada, repeticion-espaciada` (consulta `/api/glosario` para la lista vigente).

## 8. Arranque y pruebas

- `INICIAR.bat` (doble clic) → `iniciar.ps1` [-SinNavegador] [-SoloServicios]: uv, .env, Docker, Ollama + modelos, Qdrant, uv sync, `lab_nebula`, laboratorio.
- `detener.ps1`: cierra el servidor del puerto 8000 y hace `docker compose stop` (no borra datos).
- Desarrollo: `LAB_NO_NAVEGADOR=1 LAB_PUERTO=8011 uv run --no-sync python -m laboratorio.servidor` y `node --check archivo.js`.
- Los archivos estáticos se sirven con `Cache-Control: no-store`: recarga la página y verás tus cambios.
  Los routers nuevos de `api/` necesitan reiniciar el servidor.
- En la consola del navegador tienes `window.lab` (`lab.api`, `lab.componentes`, `lab.navegar`, `lab.estado()`).
