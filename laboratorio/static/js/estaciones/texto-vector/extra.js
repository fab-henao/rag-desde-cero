/**
 * texto-vector/extra.js — experimentos extra de la estación #texto-vector (submódulo; no es una estación).
 *
 *  desplegableOllama(cont, ctx, leerTexto)   panel 01 · "Ver la petición REAL a Ollama" (N0.02, comparaciones 10 y 21)
 *  bloqueCodificacion(cont, ctx)             panel 02 · texto bien vs mal codificado 'Nébula' / 'NÃ©bula' (N4.01, comp. 55 y 11)
 *  tarjetaDegenerados(grid, ctx)             panel 04 · textos degenerados como imán (N4.05)
 *  bloqueDeterminismo(cont, ctx)             panel 04 · 🔎 ¿siempre sale el mismo vector? (comp. 14)
 *  panelAtaque(rejilla, ctx)                 panel 05 · ataque por diccionario: el vector filtra datos (N3.39, comp. 107)
 *  panelPooling(rejilla, ctx)                panel 06 · un texto con dos temas vs el promedio de sus frases (N2.14, comp. 12)
 *
 * Endpoints: /api/texto_vector_extra/* (laboratorio/api/texto_vector_extra.py).
 */
import { get, post } from '../../api.js';
import {
  COLORES, alfa, antesMedioDespues, barras, cargando, chip, chipsTokens, conGlosario, experimento, formatear, h,
  lectura, leyenda, medidor, mostrarError, panel, prediccion, segmentado, vaciar,
} from '../../componentes.js';
import { jsonVista, miniBarcode, registroRest } from '../_rest-vista.js';

const API = '/api/texto_vector_extra';
const f3 = (x) => formatear(x, 3);
const f4 = (x) => formatear(x, 4);
const pct = (x) => `${Math.round(x * 100)} %`;
const tokTxt = (t) => String(t.texto ?? '').replace(/^▁/, '␣');
const nota = (texto) => h('p', { class: 'tv-nota' }, conGlosario(texto));
const etiqueta = (texto, estilo) => h('div', { class: 'etiqueta', style: estilo || null }, texto);

/** Bloque opcional "🔎 Profundizar" (cerrado por defecto). `alAbrir` se ejecuta la primera vez que se abre. */
function profundizar(titulo, alAbrir) {
  const cuerpo = h('div', { class: 'tv-prof-cuerpo' });
  const d = h('details', { class: 'tv-detalles tv-prof' }, h('summary', {}, h('b', {}, '🔎 Profundizar · '), conGlosario(titulo)), cuerpo);
  let hecho = false;
  d.addEventListener('toggle', () => { if (d.open && !hecho) { hecho = true; alAbrir?.(cuerpo); } });
  d.cuerpo = cuerpo;
  return d;
}

/** registroRest pensado para Qdrant, con la etiqueta de la respuesta corregida para otro servicio. */
function registro(reg, op = {}) {
  const el = registroRest(reg, op);
  const lados = el.querySelectorAll('.rv-lado-etq');
  if (lados[1]) { vaciar(lados[1]).append(h('b', {}, 'DESPUÉS · '), `lo que contesta ${op.servicio || 'Ollama'} (respuesta)`); }
  const estado = el.querySelector('.rv-estado');
  if (estado && reg && !reg.estado) { estado.textContent = 'SIN CONEXIÓN'; estado.classList.remove('ok'); estado.classList.add('mal'); }
  return el;
}

function tablaSimple(cabeceras, filas, op = {}) {
  return h('table', { class: `tabla tv-x-tabla ${op.clase || ''}` },
    h('thead', {}, h('tr', {}, cabeceras.map((c) => h('th', { class: c.num ? 'num' : '' }, c.t)))),
    h('tbody', {}, filas.map((f) => h('tr', { class: f.clase || '' }, f.celdas.map((c, i) => h('td', { class: cabeceras[i]?.num ? 'num' : '', style: c?.estilo || null }, c?.nodo ?? c?.t ?? c))))));
}

const ok = (b) => h('span', { style: { color: b ? COLORES.top : COLORES.error, fontWeight: 700 } }, b ? '✔' : '✖');

// =================================================================================================
// 01 · la petición REAL a Ollama
// =================================================================================================
export function desplegableOllama(cont, ctx, leerTexto) {
  const cuerpo = h('div', { class: 'pila' });
  const d = h('details', { class: 'tv-detalles tv-x-ollama' },
    h('summary', {}, conGlosario('🛰 Ver la petición REAL a [[ollama|Ollama]] (`POST /api/embed`): el [[json|JSON]] que viaja y lo que vuelve')), cuerpo);
  cont.append(d);
  let cargado = false;
  d.addEventListener('toggle', () => { if (d.open && !cargado) { cargado = true; pintar(); } });

  async function pintar() {
    const texto = (leerTexto() || 'hola').slice(0, 2000);
    cargando(cuerpo, 'Enviando la petición a Ollama…');
    let r;
    try {
      r = await post(`${API}/ollama`, { texto }, { senal: ctx.senal });
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(cuerpo, e, { reintentar: pintar });
      return;
    }
    vaciar(cuerpo);
    const reg = r.registro_embed;
    cuerpo.append(h('div', { class: 'fila-entre' },
      nota(`Tu texto no "entra" mágicamente en el modelo: el laboratorio (Python) le manda a [[ollama|Ollama]] un mensaje [[http|HTTP]] con un [[json|JSON]] dentro, a la ventanilla ([[puerto]]) **11434** de tu propio PC (\`127.0.0.1\` = [[localhost]]). Ollama contesta con otro JSON que trae el vector. Esto es lo que se envió para "${texto.length > 40 ? `${texto.slice(0, 39)}…` : texto}":`),
      h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: pintar, title: 'Repetir con el texto que hay ahora en la caja' }, '↻ Repetir con el texto actual')));
    const amd = antesMedioDespues(cuerpo, { etiquetas: ['ANTES · lo que envías', 'LO DEL MEDIO · Ollama + bge-m3', 'DESPUÉS · lo que vuelve'] });
    amd.antes.append(h('div', { class: 'tv-x-url' }, h('span', { class: 'rv-metodo rv-post' }, 'POST'), ' ', h('span', { class: 'mono' }, reg.url)),
      jsonVista(reg.cuerpo, { resaltar: ['input'], maxAlto: '220px' }),
      nota('`model` = qué modelo usar · `input` = tu texto (o una lista de textos).'));
    amd.medio.append(h('div', { class: 'pila' },
      chip(`puerto 11434 · ${reg.estado} OK`, 'top'),
      chip(`${r.prompt_eval_count ?? '?'} tokens leídos`),
      chip(`${reg.ms} ms ida y vuelta`, 'vector'),
      r.ms_carga_modelo > 500 ? chip(`incluye ${formatear(r.ms_carga_modelo / 1000, 1)} s cargando el modelo en memoria`) : null),
    nota('Ollama tokeniza, pasa los tokens por [[bge-m3]] y [[normalizar|normaliza]] el resultado.'));
    amd.despues.append(jsonVista(reg.respuesta, { resaltar: ['embeddings'], maxAlto: '220px' }),
      nota(`\`embeddings\` = una lista con un vector por texto (aquí 1 vector de ${r.dimensiones} números; el servidor te muestra solo 4). La respuesta completa pesa ~${formatear(r.bytes_respuesta_aprox / 1024, 1)} KB de texto.`));

    cuerpo.append(etiqueta('LO MISMO, DE TRES FORMAS (todas envían este mismo JSON)', { marginTop: '6px' }));
    const esc = texto.replace(/'/g, "''");
    const escPy = JSON.stringify(texto);
    cuerpo.append(h('div', { class: 'tv-x-codigos' },
      h('div', {}, h('span', { class: 'etiqueta' }, 'PowerShell (a mano)'), h('pre', { class: 'tv-x-pre' },
        `$cuerpo = @{ model = 'bge-m3'; input = '${esc}' } | ConvertTo-Json\n$r = Invoke-RestMethod -Uri http://127.0.0.1:11434/api/embed -Method Post -Body $cuerpo -ContentType 'application/json; charset=utf-8'\n$r.embeddings[0].Count   # → ${r.dimensiones}`)),
      h('div', {}, h('span', { class: 'etiqueta' }, 'Python con requests'), h('pre', { class: 'tv-x-pre' },
        `import requests\nr = requests.post("http://127.0.0.1:11434/api/embed",\n                  json={"model": "bge-m3", "input": ${escPy}})\nvector = r.json()["embeddings"][0]   # ${r.dimensiones} números`)),
      h('div', {}, h('span', { class: 'etiqueta' }, 'La librería del curso'), h('pre', { class: 'tv-x-pre' },
        `from comun import embed\nvector = embed(${escPy})[0]   # arma el JSON por ti`))));
    if (r.max_dif_con_comun != null) {
      cuerpo.append(h('div', { class: 'caja-info' }, conGlosario(`✔ Comprobado ahora: el vector de \`comun.embed\` y el de la petición HTTP a mano tienen una diferencia máxima de **${r.max_dif_con_comun}**: son el mismo. La librería solo arma el JSON por ti.`)));
    }

    // 🔎 /api/embed vs /api/embeddings
    cuerpo.append(profundizar('`/api/embed` vs `/api/embeddings` (el endpoint antiguo): ¿dan lo mismo?', (c) => {
      c.append(nota('Ollama tiene dos puertas para pedir embeddings. Mismo texto, mismo modelo:'));
      c.append(tablaSimple([{ t: 'endpoint' }, { t: 'el texto va en' }, { t: 'norma del vector', num: true }, { t: 'coseno entre ambos', num: true }], [
        { celdas: ['/api/embed (el que usa el curso)', '`input`', f4(r.norma_embed), { t: formatear(r.coseno_embed_legado, 6), estilo: { color: COLORES.top } }] },
        { celdas: ['/api/embeddings (legado)', '`prompt`', f4(r.norma_legado), formatear(r.coseno_embed_legado, 6)] },
      ].map((f) => ({ celdas: f.celdas.map((x) => (typeof x === 'string' ? { nodo: conGlosario(x) } : x)) }))));
      c.append(nota(`Coseno ${formatear(r.coseno_embed_legado, 6)}: **apuntan exactamente hacia el mismo sitio** (mismo significado). Lo único distinto es el largo: el endpoint legado devuelve la salida cruda (norma ≈ ${formatear(r.norma_legado, 1)}) y el nuevo la entrega ya [[normalizar|normalizada]] (norma 1). Si mezclas los dos y comparas con [[producto-punto|producto punto]] en vez de [[coseno]], los números no cuadran.`));
      c.append(registro(r.registro_legado, { titulo: 'la petición al endpoint legado', compacto: true }));
    }));

    // 🔎 tokens por modelo
    cuerpo.append(profundizar('cada modelo tiene su propio [[tokenizador]]: ¿cuántos [[token|tokens]] cuenta cada uno?', async (c) => {
      cargando(c, 'Preguntando a 4 modelos de embeddings (si alguno no está en memoria, tarda unos segundos en cargarse)…');
      try {
        const t = await post(`${API}/tokens_modelos`, { texto }, { senal: ctx.senal });
        vaciar(c);
        c.append(nota(`Mismo texto ("${t.texto.length > 50 ? `${t.texto.slice(0, 49)}…` : t.texto}", ${t.caracteres} caracteres), cuatro modelos. Cada respuesta de Ollama trae \`prompt_eval_count\`: cuántos tokens leyó el modelo (incluye las marcas de inicio y fin).`));
        const filas = t.filas.filter((x) => !x.error);
        barras(c, filas.map((x) => ({ etiqueta: x.modelo, valor: x.tokens, color: COLORES.vector, detalle: `${x.dimensiones} dimensiones · ${x.caracteres_por_token} caracteres por token · ${x.ms} ms` })),
          { min: 0, formato: (v) => `${v} tokens`, lectura: 'barra más larga = el modelo parte el texto en más trozos (diccionario más chico o peor adaptado al español)' });
        c.append(tablaSimple([{ t: 'modelo' }, { t: 'tokens', num: true }, { t: 'caracteres por token', num: true }, { t: 'dimensiones del vector', num: true }],
          t.filas.map((x) => ({ celdas: x.error ? [x.modelo, { t: 'no disponible', estilo: { color: COLORES.error } }, '—', x.como_arreglar || '—'] : [x.modelo, x.tokens, x.caracteres_por_token, x.dimensiones] }))));
        const mini = t.filas.find((x) => x.modelo === 'all-minilm');
        c.append(nota(`Los tokens de [[bge-m3]] (diccionario SentencePiece de ~250 000 piezas, multilingüe): ${t.tokens_bge_tokenizador.map((x) => `\`${x.replace(/^▁/, '␣')}\``).join(' ')}. nomic-embed-text y all-minilm usan WordPiece (~30 000 piezas, de origen inglés; además pasan todo a minúsculas y quitan tildes) y qwen3-embedding usa el diccionario de su LLM. En frases cortas la diferencia es pequeña; con 1000 caracteres del menú medimos bge-m3 332, nomic 383, qwen3 380. Más tokens = más trabajo y menos texto cabe en la [[ventana-de-contexto|ventana de contexto]].${mini && mini.tokens === 256 ? ' **all-minilm marca exactamente 256: es su tope; el resto del texto se cortó sin avisar.**' : ' (all-minilm solo admite 256 tokens: si pegas un texto largo verás exactamente 256, porque corta el resto sin avisar.)'} (Los LLM gemma3 y llama3.1 tienen otros diccionarios; no los cargamos aquí para no ocupar la [[gpu-vram|VRAM]] solo por contar.)`));
      } catch (e) { if (e.name !== 'AbortError') mostrarError(c, e); }
    }));

    // 🔎 puerto equivocado
    cuerpo.append(profundizar('¿y si llamas a la ventanilla equivocada? (otro [[puerto]])', (c) => {
      const res = h('div', { class: 'pila' });
      prediccion(c, {
        pregunta: 'Envías EXACTAMENTE la misma petición, pero al puerto **11435** en vez de 11434. ¿Qué pasa?',
        opciones: ['Funciona igual: el puerto da lo mismo', 'Error "conexión rechazada": en esa ventanilla no atiende nadie', 'Contesta otro modelo distinto'],
        correcta: 1,
        alRevelar: async () => probar(11435),
        explicacion: 'Un [[puerto]] es como el número de ventanilla de un edificio (tu PC). Cada programa atiende en la suya: Ollama en 11434, [[qdrant|Qdrant]] en 6333. Si nadie atiende, Windows responde "conexión rechazada" (error 10061), tras un par de segundos de reintentos; no hay ni siquiera un código HTTP, porque no hubo conversación. Prueba también la de Qdrant: atiende, pero no conoce `/api/embed` y responde 404.',
      });
      const sel = segmentado(null, [
        { valor: 11434, texto: '11434 · Ollama' }, { valor: 11435, texto: '11435 · nadie' }, { valor: 6333, texto: '6333 · Qdrant' },
      ], { valor: 11435, alCambiar: (v) => probar(v) });
      c.append(h('div', { class: 'fila' }, h('span', { class: 'etiqueta' }, 'PRUEBA OTRA VENTANILLA:'), sel.el), res);
      async function probar(puerto) {
        sel.poner(puerto);
        cargando(res, `Llamando a 127.0.0.1:${puerto}…`);
        try {
          const p = await post(`${API}/ollama/puerto`, { puerto }, { senal: ctx.senal });
          vaciar(res).append(
            h('div', { class: p.conecto && p.registro.estado < 400 ? 'caja-info' : 'caja-error' }, conGlosario(p.conecto
              ? `Puerto ${puerto}: atiende **${p.quien}** → estado HTTP ${p.registro.estado}${p.registro.estado >= 400 ? ' (no conoce esa ruta)' : ' (vector recibido)'}.`
              : `Puerto ${puerto}: **${p.quien}** → no hubo conversación: \`${p.error}\``)),
            registro(p.registro, { compacto: true, servicio: p.puerto === 6333 ? 'Qdrant' : (p.conecto ? 'Ollama' : 'nadie') }));
          return p;
        } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return e; }
      }
    }));
  }
}

// =================================================================================================
// 02 · texto bien vs mal codificado (+ 🔎 búsqueda, 🔎 mayúsculas/tildes/Unicode)
// =================================================================================================
export function bloqueCodificacion(cont, ctx) {
  const caja = h('div', { class: 'tv-x-sub' });
  cont.append(caja);
  caja.append(h('div', { class: 'tv-x-sub-cab' }, h('span', { class: 'tv-x-num' }, '02·b'), h('b', {}, 'Otro caso: el mismo texto, bien y mal codificado')),
    h('p', { class: 'tv-nota' }, h('b', {}, 'Qué estás viendo: '), conGlosario('si un archivo guardado en [[utf-8|UTF-8]] se lee con la codificación equivocada (Windows-1252), "Nébula" aparece como "NÃ©bula". Nadie da error… ¿pero el [[vector]] es el mismo?')));
  const g = h('div', { class: 'tv-x-dos' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  caja.append(g);
  vaciar(der).append(h('div', { class: 'tv-candado' }, h('span', { class: 'tv-candado-ico' }, '🔒'), h('div', {}, 'Predice primero. Luego verás los bytes, los tokens y el coseno.')));
  const entrada = h('input', { type: 'text', value: 'Nébula', maxlength: 400, 'aria-label': 'Texto a codificar mal', class: 'mono' });
  const btn = h('button', { class: 'btn btn-chico', type: 'button' }, 'Romper y comparar');
  let revelado = false;
  prediccion(izq, {
    pregunta: '"Nébula" se lee mal y queda "NÃ©bula". ¿Qué pasa al convertirlo en vector con bge-m3?',
    opciones: ['Da error: el modelo no entiende esos símbolos raros', 'No da error, pero el vector cambia bastante (coseno claramente menor que 1)', 'Nada: el vector sale idéntico porque "se ve parecido"'],
    correcta: 1,
    alRevelar: async () => { revelado = true; return comparar(); },
    explicacion: (_e, _a, r) => (r && r.coseno != null
      ? `No hay ningún error: el modelo convierte cualquier cosa en vector. Pero "${r.roto}" se corta en **${r.tokens_roto.length - 2} tokens** en vez de ${r.tokens_bien.length - 2} (mira los chips) y el coseno con el original baja a **${f3(r.coseno)}**: para el modelo es otra palabra. Es un **fallo silencioso**: la ingesta "funciona", pero los vectores y las búsquedas por palabra exacta ([[bm25|BM25]]) quedan dañados. Solución: leer siempre los archivos con \`encoding="utf-8"\`.`
      : 'No pude comprobarlo en vivo.'),
  });
  izq.append(h('div', { class: 'tv-propia' }, h('span', { class: 'etiqueta' }, 'PRUEBA CON OTRO TEXTO (con tildes o ñ)'), h('div', { class: 'fila' }, entrada, btn)));
  btn.onclick = () => { revelado = true; comparar(); };
  entrada.addEventListener('keydown', (e) => { if (e.key === 'Enter') { revelado = true; comparar(); } });

  async function comparar() {
    const texto = entrada.value.trim() || 'Nébula';
    cargando(der, 'Codificando mal y calculando los dos vectores…');
    let r;
    try { r = await post(`${API}/codificacion`, { texto }, { senal: ctx.senal }); } catch (e) {
      if (e.name !== 'AbortError') mostrarError(der, e, { reintentar: comparar });
      return e;
    }
    vaciar(der);
    if (r.iguales) der.append(h('div', { class: 'caja-aviso' }, 'Tu texto no tiene tildes ni ñ: leerlo mal no lo cambia. Prueba con "Nébula", "año" o "¿cuánto?".'));
    const amd = antesMedioDespues(der, { etiquetas: ['ANTES · bien leído', 'LO DEL MEDIO · bytes mal interpretados', 'DESPUÉS · mal leído'] });
    amd.antes.append(h('div', { class: 'tv-x-grande' }, r.bien));
    amd.medio.append(h('div', { class: 'mono tv-x-bytes' }, r.bytes_utf8.join(' ')),
      nota('En [[utf-8|UTF-8]] la "é" ocupa **2 bytes** (`C3 A9`). Si alguien lee esos bytes como Windows-1252, cree que son **dos letras**: `C3` = "Ã" y `A9` = "©".'));
    amd.despues.append(h('div', { class: 'tv-x-grande', style: { color: COLORES.error } }, r.roto));
    const filaTok = (t, toks) => { const f = h('div', { class: 'tv-tok-fila' }, h('span', { class: 'mono tv-tok-etq' }, t)); chipsTokens(f, toks, { escalonado: 0 }); return f; };
    der.append(etiqueta('LOS TOKENS'), filaTok('bien', r.tokens_bien), filaTok('mal', r.tokens_roto));
    if (r.aviso) der.append(h('div', { class: 'caja-aviso' }, '⚠ ', r.aviso));
    const fila = h('div', { class: 'tv-x-dos' });
    const m = h('div');
    medidor(m, r.coseno, { etiqueta: 'coseno bien vs mal' });
    fila.append(m, h('div', { class: 'pila' }, chip(`${r.tokens_bien.length} → ${r.tokens_roto.length} tokens`), chip(`distancia ${f3(r.distancia)}`), chip(r.coseno < 0.999 ? 'el vector CAMBIÓ' : 'casi idéntico', r.coseno < 0.999 ? 'error' : 'top'),
      nota('Para comparar: en el comparador de arriba, "hola" vs "Hola" (solo una mayúscula) da ~0.84. Para bge-m3 un texto mal codificado es "otra palabra" en la misma medida.')));
    der.append(fila);
    return r;
  }

  caja.append(profundizar('¿y en la búsqueda? Un trozo entero del menú, bien vs roto', async (c) => {
    cargando(c, 'Rompiendo el trozo del Café Aurora y buscando…');
    try {
      const r = await post(`${API}/codificacion/busqueda`, {}, { senal: ctx.senal });
      vaciar(c);
      c.append(nota(`Pregunta: **"${r.pregunta}"**. Tomamos el trozo correcto (\`${r.clave}\`), lo "leemos mal" y lo volvemos a convertir en vector.`));
      const amd = antesMedioDespues(c, { etiquetas: ['ANTES · trozo bien', 'LO DEL MEDIO · mismo trozo, mal leído', 'DESPUÉS · la búsqueda'] });
      amd.antes.append(h('div', { class: 'tv-x-trozo' }, r.texto_bien));
      amd.medio.append(h('div', { class: 'tv-x-trozo roto' }, r.texto_roto), chip(`coseno trozo bien vs roto: ${f3(r.coseno_trozo_bien_roto)}`));
      barras(amd.despues, [
        { etiqueta: 'trozo bien', valor: r.score_bien, color: COLORES.top, detalle: `puesto ${r.rango_bien} de 40` },
        { etiqueta: 'trozo roto', valor: r.score_roto, color: COLORES.error, detalle: `puesto ${r.rango_roto} de 40` },
      ], { min: 0, max: 1, lectura: 'coseno con la pregunta · barra más larga = más parecido' });
      amd.despues.append(h('div', { class: 'fila' }, chip(`puesto ${r.rango_bien} → ${r.rango_roto}`, r.rango_roto === r.rango_bien ? 'top' : 'error')));
      c.append(nota(`Resultado medido: en un trozo largo el daño se **diluye** (coseno ${f3(r.coseno_trozo_bien_roto)}, puntaje ${f3(r.score_bien)} → ${f3(r.score_roto)}, puesto ${r.rango_bien} → ${r.rango_roto}): casi todas las palabras siguen sanas. En textos cortos o nombres pesa mucho más ("Café Aurora" vs su versión rota: ${f3(r.coseno_nombre_corto)}; "Nébula": ~0.87). Y la búsqueda por palabras exactas sí se rompe: ¿sigue apareciendo "Café Aurora" literal en el trozo roto? **${r.palabra_clave_sigue ? 'sí' : 'no'}** → [[bm25|BM25]] ya no lo encontraría con esa palabra. Por eso es peligroso: nada avisa.`));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(c, e); }
  }));

  caja.append(profundizar('mayúsculas, tildes y Unicode: "café" / "cafe" / "CAFÉ" en dos modelos', async (c) => {
    cargando(c, 'Calculando con bge-m3 y nomic-embed-text…');
    try {
      const r = await post(`${API}/unicode`, {}, { senal: ctx.senal });
      vaciar(c);
      c.append(nota('Cuatro formas de escribir "café". La última se ve igual, pero por dentro es distinta: [[unicode|Unicode]] permite guardar la "é" como **1 carácter** (forma NFC) o como **"e" + tilde suelta** (forma NFD, 2 caracteres). Para Python son textos distintos.'));
      const [bge, nomic] = r.modelos;
      c.append(tablaSimple([{ t: 'texto' }, { t: 'qué cambia' }, { t: 'caracteres (códigos)' }, { t: 'tokens bge-m3' }, { t: 'coseno en bge-m3', num: true }, { t: 'coseno en nomic', num: true }],
        r.variantes.map((v, i) => ({
          celdas: [{ nodo: h('span', { class: 'mono', style: { fontSize: '16px' } }, v.texto) }, v.nota, { nodo: h('span', { class: 'mono secundario' }, v.codigos.join(' ')) },
            { nodo: h('span', { class: 'mono' }, v.tokens_bge.filter((t) => !t.especial).map(tokTxt).join(' · ')) },
            { nodo: h('span', {}, formatear(bge.cosenos[i], 4), ' ', bge.identico[i] ? chip('idéntico', 'top') : null) },
            { nodo: h('span', {}, formatear(nomic.cosenos[i], 4), ' ', nomic.identico[i] ? chip('idéntico', 'top') : null) }],
        }))));
      c.append(nota(`Lo medido: [[bge-m3]] **distingue** mayúsculas y tildes ("cafe" ${f3(bge.cosenos[1])}, "CAFÉ" ${f3(bge.cosenos[2])}), pero el NFD le da **exactamente el mismo vector** (su [[tokenizador]] normaliza Unicode antes de cortar). nomic-embed-text pasa todo a minúsculas y quita las tildes antes de empezar: para él las cuatro son **idénticas**. Consecuencia: con nomic "Pérez" y "perez" son lo mismo (bueno para errores de tipeo; malo si la tilde cambia el significado, como "papa"/"papá").`));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(c, e); }
  }));
}

// =================================================================================================
// 04 · textos degenerados como imán (tarjeta del panel de experimentos)
// =================================================================================================
export function tarjetaDegenerados(grid, ctx) {
  const caja = h('div', { class: 'tv-exp tv-exp-ancho' });
  grid.append(caja);
  caja.append(h('div', { class: 'tv-x-sub-cab' }, h('b', {}, 'Textos degenerados: ¿imanes en tu colección?')),
    nota('**Qué estás viendo:** "textos" que casi no dicen nada (un espacio, "...", "ok", un emoji, "12345", "Página 3 de 10"). Se cuelan al indexar (páginas en blanco de un PDF, pies de página…). Los medimos dos veces: **como consulta** (¿a cuántos de los 40 trozos de Nébula se parecen?) y **como trozo** metido en la colección (¿cuántas de las 20 preguntas reales lo traen al [[top-k|top-5]]?).'));
  experimento(caja, {
    siHaces: 'Una página en blanco de un PDF se cuela en tu colección como un trozo que solo contiene un espacio **" "**. Luego haces las **20 preguntas de evaluación** del curso.',
    pregunta: '¿En cuántas de las 20 preguntas aparecerá ese trozo vacío entre los 5 primeros resultados?',
    opciones: ['En ninguna: no dice nada, no se parece a nada', 'En unas pocas (1 a 5)', 'En casi todas (más de 15)'],
    correcta: 2,
    explicacion: (_e, _a, r) => {
      if (!r || !r.filas) return `No pude comprobarlo en vivo: ${r?.message || 'error desconocido'}.`;
      const esp = r.filas.find((f) => f.texto === ' ');
      const pag = r.filas.find((f) => f.texto === 'Página 3 de 10');
      return `Resultado real: el trozo " " entra al top-5 en **${esp.como_trozo.top5} de ${r.n_preguntas}** preguntas (y sale 1.º en ${esp.como_trozo.top1}). Es un **imán**: su vector cae cerca del "centro" del espacio, a medio camino de todo, y las preguntas cortas también viven ahí. Curioso: "Página 3 de 10" como consulta no supera 0.45 con ningún trozo (máx. ${f3(pag.como_consulta.max)}) y como trozo no entra en ningún top-5 (${pag.como_trozo.top5}/${r.n_preguntas}): no todos los degenerados son imanes, pero no sabes cuáles hasta medir. Por eso se **filtran antes de indexar** (largo mínimo, quitar pies de página) y se rechazan las consultas vacías.`;
    },
    ejecutar: async (resEl) => {
      cargando(resEl, 'Calculando vectores y ordenando los 40 trozos para cada pregunta…');
      try {
        const r = await post(`${API}/degenerados`, {}, { senal: ctx.senal });
        vaciar(resEl);
        pintarDegenerados(resEl, r);
        return r;
      } catch (e) {
        if (e.name !== 'AbortError') mostrarError(resEl, e);
        return e;
      }
    },
  });
}

function pintarDegenerados(resEl, r) {
  const amd = antesMedioDespues(resEl, { etiquetas: ['ANTES · 40 trozos reales', 'LO DEL MEDIO · se cuela un trozo degenerado', `DESPUÉS · ¿lo traen las ${r.n_preguntas} preguntas?`] });
  amd.antes.append(nota(`La colección de Nébula Café (${r.n_trozos} trozos). Ejemplos de las ${r.n_preguntas} preguntas: ${r.preguntas_ejemplo.map((q) => `"${q}"`).join(', ')}…`));
  amd.medio.append(h('div', { class: 'fila' }, r.filas.map((f) => h('span', { class: 'tv-x-deg' }, f.texto === ' ' ? '␣ (espacio)' : f.texto))),
    nota('Cada uno se añade **solo** (uno cada vez) como trozo nº 41.'));
  barras(amd.despues, r.filas.map((f) => ({
    etiqueta: f.texto === ' ' ? '" " (espacio)' : `"${f.texto}"`, valor: f.como_trozo.top5,
    color: f.como_trozo.top5 >= r.n_preguntas / 2 ? COLORES.error : alfa(COLORES.texto2, 0.8),
    detalle: `entra al top-5 en ${f.como_trozo.top5} de ${r.n_preguntas} preguntas · top-1 en ${f.como_trozo.top1} · puesto medio ${f.como_trozo.rango_medio}`,
  })), { min: 0, max: r.n_preguntas, formato: (v) => `${v}/${r.n_preguntas}`, lectura: 'barra = en cuántas preguntas el trozo basura se mete en el top-5 · rojo = imán' });

  resEl.append(etiqueta('COMO CONSULTA: ¿A CUÁNTOS DE LOS 40 TROZOS SE PARECE?', { marginTop: '8px' }));
  const pr = r.pregunta_real;
  resEl.append(tablaSimple([{ t: 'texto' }, { t: 'tokens', num: true }, { t: 'trozos con coseno > 0.45', num: true }, { t: 'coseno mín → máx', num: true }, { t: 'abanico (máx − mín)', num: true }, { t: 'como trozo: top-5', num: true }], [
    ...r.filas.map((f) => ({ celdas: [f.texto === ' ' ? '" " (espacio)' : `"${f.texto}"`, f.n_tokens, f.como_consulta.mayor_045, `${f3(f.como_consulta.min)} → ${f3(f.como_consulta.max)}`, f3(f.como_consulta.abanico), `${f.como_trozo.top5}/${r.n_preguntas}`] })),
    { clase: 'tv-x-ref', celdas: [`"${pr.texto}" (pregunta real)`, '—', pr.mayor_045, `${f3(pr.min)} → ${f3(pr.max)}`, { t: f3(pr.abanico), estilo: { color: COLORES.consulta } }, '—'] },
  ]));
  resEl.append(lectura('abanico chico = el texto se parece "un poco" a todo por igual: no distingue nada. Una pregunta real tiene un abanico mucho mayor'));

  const vac = r.vacio;
  const prof = profundizar('¿y el texto vacío `""`? ¿Error o vector?', (c) => {
    c.append(nota(`Depende de **cómo** lo mandes. Como cadena (\`"input": ""\`) Ollama devuelve una lista **vacía** (${vac.como_cadena_n_vectores} vectores): tu código fallará más adelante al leer \`embeddings[0]\`. Dentro de una lista (\`"input": [""]\`, que es lo que hace \`comun.embed\`) devuelve un vector de ${vac.como_lista_dimensiones} números… **idéntico al de " "** (coseno ${vac.coseno_vacio_vs_espacio}). O sea: un trozo vacío es el mismo imán que viste arriba. Valida siempre: \`if not texto.strip(): no lo indexes\`.`));
    c.append(registro(vac.registros[0], { compacto: true, titulo: 'input como cadena vacía' }), registro(vac.registros[1], { compacto: true, titulo: 'input como lista con una cadena vacía' }));
  });
  resEl.append(prof);
}

// =================================================================================================
// 04 · 🔎 determinismo
// =================================================================================================
export function bloqueDeterminismo(cont, ctx) {
  cont.append(profundizar('¿el mismo texto da SIEMPRE el mismo vector? (solo, en lote, con un espacio de más)', (c) => {
    const res = h('div', { class: 'pila' });
    prediccion(c, {
      pregunta: 'Pides el vector de "hola" sola, luego dentro de un lote de 4 textos, y luego "hola " (con un espacio al final). ¿Qué pasa?',
      opciones: ['Los tres vectores son idénticos, número por número', 'Cambian un poco cada vez (como la temperatura de un LLM)', 'El del espacio cambia mucho; los otros dos son iguales'],
      correcta: 0,
      alRevelar: async () => {
        cargando(res, 'Pidiendo 5 vectores a Ollama…');
        try {
          const r = await post(`${API}/determinismo`, {}, { senal: ctx.senal });
          vaciar(res).append(tablaSimple([{ t: 'caso' }, { t: 'tokens que leyó Ollama', num: true }, { t: 'diferencia máxima', num: true }, { t: 'coseno con "hola"', num: true }, { t: '¿idéntico?' }],
            r.filas.map((f) => ({ celdas: [f.caso, f.tokens_ollama ?? '—', f.max_dif === 0 ? '0' : formatear(f.max_dif, 5), formatear(f.coseno, 6), { nodo: ok(f.identico) }] }))));
          return r;
        } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return e; }
      },
      explicacion: (_e, _a, r) => (r && r.filas
        ? `Medido: "hola" sola, repetida o dentro de un lote da **exactamente** el mismo vector (diferencia 0): un modelo de embeddings no "tira dados" como un LLM con [[temperatura]]. El espacio final tampoco cambia nada: Ollama lee ${r.filas[3]?.tokens_ollama ?? 4} tokens igual que sin espacio (los espacios de los extremos no llegan al modelo), aunque el tokenizador de Python cuente ${r.tokens_tokenizador_hf['hola ']} en vez de ${r.tokens_tokenizador_hf.hola}. Un punto ("hola.") sí es otro token y otro vector (coseno ${formatear(r.filas[4]?.coseno ?? 0, 3)}). Ojo: si el modelo se recarga de otra forma (otra tarjeta, CPU en vez de GPU, otra configuración), los números pueden variar un poquito: al preparar este panel vimos la dimensión 0 de "hola" pasar de 0.009357 a 0.009396 tras una recarga. Dentro de una misma carga, nada cambia.`
        : 'No pude comprobarlo en vivo.'),
    });
    c.append(res);
  }));
}

// =================================================================================================
// 05 · ataque por diccionario
// =================================================================================================
const VARIANTES_ATAQUE = [
  { valor: 'completo', texto: 'vector completo', tip: 'los 1024 números de bge-m3' },
  { valor: 'truncado', texto: 'solo 128 números', tip: 'el atacante solo consiguió las primeras 128 dimensiones' },
  { valor: 'binario', texto: 'solo signos (+/−)', tip: 'cada número reducido a su signo: 1 bit por dimensión' },
  { valor: 'otro_modelo', texto: 'otro modelo (no lo sabe)', tip: 'el vector salió de nomic-embed-text, pero el atacante compara con bge-m3' },
  { valor: 'otro_modelo_adivinado', texto: 'otro modelo (lo adivina)', tip: 'el atacante ve 768 dimensiones, adivina nomic y rehace su diccionario' },
];
const NOMBRE_VARIANTE = Object.fromEntries(VARIANTES_ATAQUE.map((v) => [v.valor, v.texto]));

export function panelAtaque(rejilla, ctx) {
  const p = panel({
    numero: 5, titulo: 'Ataque por diccionario: un vector no se descifra… pero delata', acento: 'error', clase: 'col-12',
    queVes: 'Un atacante roba **solo el vector** de un texto privado (sin el [[payload]]). No puede "descifrarlo", pero tiene un **diccionario**: 500 frases candidatas (10 nombres × 10 montos × 5 trámites). Compara el vector robado con las 500 usando el [[coseno]] y mira el [[top-k|top-3]]. Predice primero.',
    ayuda: 'Esto es una [[fuga-de-informacion|fuga de información]]: no hace falta invertir el modelo; basta con **probar candidatos** y ver cuál encaja mejor ([[ataque-por-diccionario|ataque por diccionario]]). Las frases del diccionario están redactadas **distinto** que el secreto ("Juan Pérez solicitó un reembolso por $15.000" vs "el cliente Juan Pérez pidió reembolso de $15.000"): el atacante no necesita adivinar la frase exacta, solo los datos. Consecuencia práctica: **los [[embedding|embeddings]] no anonimizan**. Si el texto es confidencial, el vector también lo es.',
  });
  rejilla.append(p);
  const g = h('div', { class: 'tv-x-ataque' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  p.cuerpo.append(g);

  const secreto = h('input', { type: 'text', class: 'campo-consulta tv-x-secreto', value: 'el cliente Juan Pérez pidió reembolso de $15.000', maxlength: 300, 'aria-label': 'Texto privado (el secreto)' });
  izq.append(etiqueta('EL TEXTO PRIVADO (el atacante NO lo ve)'), secreto,
    nota('Puedes cambiarlo: usa un nombre y un monto de la lista del diccionario (abajo) y redáctalo como quieras.'));
  const varSel = segmentado(null, VARIANTES_ATAQUE, { valor: 'completo', alCambiar: () => { if (revelado) atacar(); } });
  izq.append(etiqueta('¿QUÉ CONSIGUIÓ ROBAR?', { marginTop: '4px' }), varSel.el);
  const btn = h('button', { class: 'btn btn-consulta', type: 'button', disabled: true }, '▶ Atacar');
  izq.append(h('div', { class: 'fila' }, btn, h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'se activa tras tu predicción')));
  const dicc = h('details', { class: 'tv-detalles' }, h('summary', {}, 'Ver el diccionario del atacante (500 frases)'));
  izq.append(dicc);
  get(`${API}/ataque/candidatos`, { senal: ctx.senal, silencioso: true }).then((c) => {
    dicc.append(h('div', { class: 'pila', style: { fontSize: '13px' } },
      h('div', {}, h('b', {}, 'Plantilla: '), h('span', { class: 'mono' }, c.plantilla)),
      h('div', {}, h('b', {}, `${c.nombres.length} nombres: `), c.nombres.join(', ')),
      h('div', {}, h('b', {}, `${c.montos.length} montos: `), c.montos.join(', ')),
      h('div', {}, h('b', {}, `${c.acciones.length} trámites: `), c.acciones.join(', ')),
      h('div', {}, h('b', {}, `= ${c.n} frases. Ejemplos: `), c.ejemplos.map((x) => `"${x}"`).join(' · ')),
      nota('Un atacante real las generaría con un [[llm|LLM]] o a partir de listas públicas (nombres frecuentes, montos típicos).')));
  }).catch(() => {});

  const predCont = h('div');
  const resultado = h('div', { class: 'pila' });
  der.append(predCont, resultado);
  vaciar(resultado).append(h('div', { class: 'tv-candado' }, h('span', { class: 'tv-candado-ico' }, '🔒'), h('div', {}, 'Primero predice. Luego verás el vector robado, la comparación con las 500 frases y lo que el atacante deduce.')));
  let revelado = false;

  prediccion(predCont, {
    pregunta: 'El atacante tiene SOLO el vector (1024 números) de "el cliente Juan Pérez pidió reembolso de $15.000". ¿Qué puede averiguar?',
    opciones: ['Nada: un vector no se puede descifrar', 'Solo el tema (que es un reembolso), no los datos concretos', 'El nombre y el monto: el top-3 del diccionario los delata'],
    correcta: 2,
    alRevelar: async () => { revelado = true; btn.disabled = false; return atacar(); },
    explicacion: (_e, _a, r) => (r && r.top
      ? `Resultado real: la frase más parecida es **"${r.top[0].texto}"** (coseno ${f3(r.top[0].score)}). El atacante deduce **${r.deduccion.nombre}** y **${r.deduccion.monto}** sin haber visto el texto. Es verdad que no existe un "descifrado" exacto (no hay operación inversa), pero el vector conserva suficiente significado como para **reconocer** los datos entre candidatos. Cambia arriba lo que consiguió robar (128 números, solo signos, otro modelo) y mira cuándo deja de funcionar.`
      : `No pude comprobarlo en vivo: ${r?.message || 'error desconocido'}.`),
  });

  btn.onclick = () => atacar();
  secreto.addEventListener('keydown', (e) => { if (e.key === 'Enter' && revelado) atacar(); });

  async function atacar() {
    const variante = varSel.valor();
    p.ponerEstado('vivo');
    cargando(resultado, 'Comparando el vector robado con las 500 frases… (la primera vez calcula los 500 vectores del diccionario: ~10-20 s)');
    btn.disabled = true;
    let r;
    try {
      r = await post(`${API}/ataque`, { secreto: secreto.value.trim() || 'el cliente Juan Pérez pidió reembolso de $15.000', variante, dims: 128, k: 8 }, { senal: ctx.senal });
    } catch (e) {
      if (e.name !== 'AbortError') { mostrarError(resultado, e, { reintentar: atacar }); p.ponerEstado('ERROR', 'error'); }
      return e;
    } finally { btn.disabled = !revelado; }
    p.ponerEstado(null);
    vaciar(resultado);
    const amd = antesMedioDespues(resultado, { etiquetas: ['ANTES · lo robado', 'LO DEL MEDIO · probar 500 candidatos', 'DESPUÉS · lo que deduce'] });
    amd.antes.append(h('div', { class: 'mono secundario', style: { fontSize: '12px' } }, `${r.dims_secreto} números · modelo real: ${r.modelo_secreto}`),
      miniBarcode(r.vector_secreto_vista, { ancho: 220, alto: 40, tip: 'las primeras 128 dimensiones del vector robado' }),
      nota(r.variante === 'binario' ? 'Solo signos: +1 o −1 en cada dimensión.' : 'Ni una letra: solo números.'));
    amd.medio.append(nota(`Convierte sus **${r.n_candidatos} frases** con ${r.modelo_candidatos} y calcula el [[coseno]] de cada una con el vector robado.`),
      h('div', { class: 'pila' }, chip(`coseno mínimo ${f3(r.score_min)}`), chip(`medio ${f3(r.score_medio)}`), chip(`máximo ${f3(r.score_max)}`, 'vector')),
      r.nota ? nota(r.nota) : '',
      Object.keys(r.candidatos_recien_calculados).length ? nota(`(Diccionario calculado ahora: ${Object.entries(r.candidatos_recien_calculados).map(([m, ms]) => `${m} ${formatear(ms / 1000, 1)} s`).join(', ')}. Queda guardado en memoria.)`) : '');
    const v = r.verdad;
    amd.despues.append(
      h('div', { class: `tv-x-fuga ${r.acierta_nombre && r.acierta_monto ? 'si' : 'no'}` },
        h('div', { class: 'etiqueta' }, r.acierta_nombre && r.acierta_monto ? '🔓 FUGA: el atacante averiguó' : 'el atacante cree que es'),
        h('div', { class: 'tv-x-fuga-datos' }, h('span', {}, r.deduccion.nombre, ' ', v.nombre ? ok(r.acierta_nombre) : null), h('span', {}, r.deduccion.monto, ' ', v.monto ? ok(r.acierta_monto) : null)),
        h('div', { class: 'secundario', style: { fontSize: '12px' } }, `trámite: ${r.deduccion.accion}`)),
      !v.nombre || !v.monto ? h('div', { class: 'caja-aviso' }, 'Tu texto no tiene un nombre o un monto de la lista: el atacante solo puede acertar lo que está en su diccionario.') : '');

    resultado.append(etiqueta(`LAS ${r.top.length} FRASES DEL DICCIONARIO MÁS PARECIDAS AL VECTOR ROBADO`, { marginTop: '6px' }));
    const lo = Math.max(0, Math.min(...r.top.map((x) => x.score)) - 0.05);
    barras(resultado, r.top.map((x) => {
      const ambos = x.nombre === v.nombre && x.monto === v.monto;
      return { etiqueta: `${x.rango}. ${x.texto}`, valor: x.score, color: ambos ? COLORES.top : (x.nombre === v.nombre || x.monto === v.monto ? alfa(COLORES.top, 0.5) : alfa(COLORES.texto2, 0.6)), detalle: `nombre ${x.nombre === v.nombre ? '✔' : '✖'} · monto ${x.monto === v.monto ? '✔' : '✖'}` };
    }), { min: lo, max: Math.max(...r.top.map((x) => x.score)) + 0.01, formato: f3, lectura: `coseno con el vector robado (el eje empieza en ${f3(lo)} para que se vean las diferencias) · verde = nombre y monto correctos` });
    leyenda(resultado, [{ color: COLORES.top, etiqueta: 'nombre y monto correctos' }, { color: alfa(COLORES.top, 0.5), etiqueta: 'solo uno de los dos' }, { color: alfa(COLORES.texto2, 0.6), etiqueta: 'ninguno' }]);
    resultado.append(nota(textoVariante(r)));
    return r;
  }

  // acierto en muchos secretos (comparación 107)
  const acCont = h('div', { class: 'pila' });
  const btnAc = h('button', { class: 'btn btn-chico', type: 'button' }, 'Medir el acierto en 40 secretos distintos');
  p.cuerpo.append(h('div', { class: 'tv-x-sub' },
    h('div', { class: 'tv-x-sub-cab' }, h('span', { class: 'tv-x-num' }, '05·b'), h('b', {}, '¿Fue suerte? El ataque contra 40 secretos, en las 5 variantes')),
    nota('**Qué estás viendo:** 40 textos privados al azar (otros nombres, montos y trámites, con otra redacción). Para cada variante contamos en cuántos el atacante acierta el nombre y el monto con la frase nº 1. La fila "azar" es lo que sacaría adivinando a ciegas.'),
    h('div', { class: 'fila' }, btnAc), acCont));
  btnAc.onclick = async () => {
    btnAc.disabled = true;
    cargando(acCont, 'Calculando 40 secretos × 2 modelos (si el diccionario aún no está en memoria, tarda más)…');
    try {
      const r = await post(`${API}/ataque/acierto`, { n: 40, dims: 128 }, { senal: ctx.senal });
      vaciar(acCont);
      const fila = (f) => ({
        clase: f.ambos_top1 > 0.5 ? 'tv-x-mal' : 'tv-x-bien',
        celdas: [NOMBRE_VARIANTE[f.variante], `${f.dims_secreto} (${f.modelo_secreto})`, f.modelo_candidatos, pct(f.nombre_top1), pct(f.monto_top1), { t: pct(f.ambos_top1), estilo: { color: f.ambos_top1 > 0.5 ? COLORES.error : COLORES.top, fontWeight: 700 } }],
      });
      acCont.append(tablaSimple([{ t: 'lo robado' }, { t: 'números (modelo real)' }, { t: 'diccionario hecho con' }, { t: 'nombre ✔', num: true }, { t: 'monto ✔', num: true }, { t: 'los dos ✔', num: true }], [
        ...r.filas.map(fila),
        { clase: 'tv-x-ref', celdas: ['azar (adivinar a ciegas)', '—', '—', pct(r.azar.nombre_top1), pct(r.azar.monto_top1), `${formatear(r.azar.ambos_top1 * 100, 0)} %`] },
      ]));
      acCont.append(lectura('rojo = el atacante acierta casi siempre · verde = no le sirve (cerca del azar)'));
      const otro = r.filas.find((f) => f.variante === 'otro_modelo');
      acCont.append(nota(`Medido en ${r.n} secretos: recortar a 128 números o quedarse con los signos **no protege nada**; el significado está repartido por todas las [[dimension|dimensiones]] y 128 (o 1024 bits) bastan para distinguir 500 candidatos. Solo falla cuando el vector es de **otro modelo** y el atacante no lo sabe (${pct(otro.ambos_top1)} de aciertos de ambos datos, como el azar): cada modelo tiene su propio "mapa" y las coordenadas de uno no significan nada en el otro. Pero en cuanto adivina el modelo (las ${otro.dims_secreto} dimensiones lo delatan) vuelve a acertar. **Cambiar de modelo no es seguridad.**`));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(acCont, e); } finally { btnAc.disabled = false; }
  };

  p.cuerpo.append(profundizar('¿se puede reconstruir el texto entero? vec2text, y cómo protegerse', (c) => {
    c.append(h('div', { class: 'pila tv-x-prof-txt' },
      nota('**1 · Más allá del diccionario.** Un diccionario solo revela lo que ya está en la lista. Pero hay métodos que **reconstruyen** el texto: [[vec2text]] (Morris y colegas, 2023) entrena un modelo que propone un texto, mide qué tan cerca cae su vector del robado y lo corrige una y otra vez. Con frases cortas recuperó la mayoría del texto original casi palabra por palabra (con el modelo GTR; con otros modelos funciona peor o mejor, pero el riesgo existe).'),
      nota('**2 · Por qué el "descifrado" no existe pero la fuga sí.** Muchos textos distintos caen casi en el mismo punto, así que no hay una única vuelta atrás (eso es lo que mostraba el panel 03). Pero "no hay una única respuesta" no significa "no hay información": el vector dice **de qué trata** y **qué datos concretos encajan**.'),
      nota('**3 · Qué hacer en un sistema real.** Trata los vectores con la misma seguridad que el texto: control de acceso a [[qdrant|Qdrant]] (API key, no exponer el [[puerto]]), cifrado en disco, y si hay datos personales ([[pii|PII]]), **redáctalos antes de convertirlos en vector** ("el cliente [NOMBRE] pidió reembolso de [MONTO]"). Recortar, cuantizar a signos o cambiar de modelo **no** son medidas de privacidad: lo acabas de medir.'),
      nota('**4 · El experimento en código** (lo que hace el servidor): `C = embed(candidatos)` → `s = embed([secreto])[0]` → `top = argsort(-(C @ s))[:3]`. Para "truncado": `C[:, :128]` y `s[:128]` renormalizados; para "binario": `sign(C)` y `sign(s)`.')));
  }));
}

function textoVariante(r) {
  const nombre = r.acierta_nombre ? 'acierta el nombre' : 'falla el nombre';
  const monto = r.acierta_monto ? 'acierta el monto' : 'falla el monto';
  switch (r.variante) {
    case 'completo': return `Con el vector completo ${nombre} y ${monto}. Fíjate en que las frases nº 2 y nº 3 suelen tener el mismo nombre: el nombre "pesa" más que el monto, pero incluso $15.000 vs $1.500 se distingue.`;
    case 'truncado': return `Con solo 128 de los 1024 números ${nombre} y ${monto}. Recortar no borra el significado: está repartido por todas las [[dimension|dimensiones]].`;
    case 'binario': return `Solo con los signos (+/−) ${nombre} y ${monto}. Es como la [[cuantizacion|cuantización]] binaria: se pierde precisión, pero no la identidad del texto.`;
    case 'otro_modelo': return `El vector salió de nomic-embed-text y el atacante lo compara con su diccionario de bge-m3: ${nombre}, ${monto}. Los cosenos son casi 0 (máx. ${f3(r.score_max)}): sin el mismo modelo, los números no significan nada. Si acierta algo aquí es casualidad (mira la tabla de 40 secretos).`;
    default: return `El atacante ve 768 números, adivina nomic-embed-text y rehace su diccionario con ese modelo: ${nombre} y ${monto}. Cambiar de modelo no protege.`;
  }
}

// =================================================================================================
// 06 · pooling: texto entero vs promedio de sus frases
// =================================================================================================
export function panelPooling(rejilla, ctx) {
  const p = panel({
    numero: 6, titulo: 'Un texto con dos temas vs el promedio de sus frases', acento: 'consulta', clase: 'col-12',
    queVes: 'Un [[chunk|trozo]] que habla de **dos cosas**: "Se admiten perros. El wifi es gratis." Lo enfrentamos a dos preguntas. **ANTES:** cada frase con su propio vector. **DESPUÉS:** el texto entero en UN vector (y, para comparar, el promedio de los vectores de las frases). Predice primero.',
    ayuda: 'El modelo da un vector por [[token]]; el paso que los junta en uno se llama [[pooling]]. [[bge-m3]] se queda con el vector del token especial `<s>` (pooling "CLS"); otros modelos, como nomic-embed-text, **promedian** todos los tokens (mean pooling). En ninguno de los dos casos el vector del texto es el promedio de los vectores de sus frases, porque en cada capa los tokens se mezclan entre sí ([[atencion|atención]]).',
  });
  rejilla.append(p);
  const campos = {
    f1: h('input', { type: 'text', value: 'Se admiten perros.', maxlength: 200, 'aria-label': 'Frase 1' }),
    f2: h('input', { type: 'text', value: 'El wifi es gratis.', maxlength: 200, 'aria-label': 'Frase 2' }),
    q1: h('input', { type: 'text', class: 'campo-consulta', value: '¿Puedo ir con mi perro?', maxlength: 200, 'aria-label': 'Pregunta 1' }),
    q2: h('input', { type: 'text', class: 'campo-consulta', value: '¿Hay wifi?', maxlength: 200, 'aria-label': 'Pregunta 2' }),
  };
  const btn = h('button', { class: 'btn btn-consulta', type: 'button', disabled: true }, '▶ Comparar');
  const modeloSel = segmentado(null, [{ valor: 'bge-m3', texto: 'bge-m3 (CLS)' }, { valor: 'nomic-embed-text', texto: 'nomic (promedio de tokens)' }], { valor: 'bge-m3', alCambiar: () => { if (revelado) correr(); } });
  const g = h('div', { class: 'tv-x-ataque' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  p.cuerpo.append(g);
  izq.append(h('div', { class: 'tv-x-campos' },
    h('label', {}, h('span', { class: 'etiqueta' }, 'FRASE 1 (tema A)'), campos.f1), h('label', {}, h('span', { class: 'etiqueta' }, 'FRASE 2 (tema B)'), campos.f2),
    h('label', {}, h('span', { class: 'etiqueta' }, 'PREGUNTA 1'), campos.q1), h('label', {}, h('span', { class: 'etiqueta' }, 'PREGUNTA 2'), campos.q2)),
  h('div', { class: 'fila' }, btn),
  h('div', { class: 'fila', 'data-tip': 'Opcional: cómo junta los tokens cada modelo (ver 🔎 Profundizar abajo)' }, h('span', { class: 'etiqueta' }, 'MODELO (opcional):'), modeloSel.el));
  const predCont = h('div');
  izq.append(predCont);
  const res = h('div', { class: 'pila' });
  der.append(res);
  vaciar(res).append(h('div', { class: 'tv-candado' }, h('span', { class: 'tv-candado-ico' }, '🔒'), h('div', {}, 'Predice primero. Luego verás los cosenos de cada versión ante las dos preguntas.')));
  let revelado = false;
  prediccion(predCont, {
    pregunta: 'Ante "¿Puedo ir con mi perro?", ¿qué vector se parece MÁS: el de la frase sola "Se admiten perros." o el del texto entero (perros + wifi)?',
    opciones: ['El texto entero: tiene más información', 'La frase sola: el otro tema "diluye" el vector', 'Empatan: la frase está dentro del texto'],
    correcta: 1,
    alRevelar: async () => { revelado = true; btn.disabled = false; return correr(); },
    explicacion: (_e, _a, r) => {
      if (!r || !r.preguntas) return `No pude comprobarlo en vivo: ${r?.message || 'error desconocido'}.`;
      const [a, b] = r.preguntas;
      return `Resultado real (${r.modelo}): ante "${a.pregunta}" la frase sola saca **${f3(a.coseno_frases[a.mejor_frase])}** y el texto entero **${f3(a.coseno_entero)}**${b ? `; ante "${b.pregunta}", ${f3(b.coseno_frases[b.mejor_frase])} vs ${f3(b.coseno_entero)}` : ''}. Un vector es UN punto: si el texto habla de dos cosas, ese punto queda **entre** las dos y se parece "un poco" a cada pregunta, pero menos que la frase que habla solo de eso. Por eso conviene que cada [[chunk|trozo]] trate **un solo tema** (nivel 4).`;
    },
  });
  btn.onclick = () => correr();

  async function correr() {
    const frases = [campos.f1.value, campos.f2.value].map((x) => x.trim());
    const preguntas = [campos.q1.value, campos.q2.value].map((x) => x.trim()).filter(Boolean);
    p.ponerEstado('vivo');
    cargando(res, `Calculando ${2 + 1 + preguntas.length} vectores con ${modeloSel.valor()}…`);
    btn.disabled = true;
    let r;
    try {
      r = await post(`${API}/pooling`, { frases, preguntas, modelo: modeloSel.valor() }, { senal: ctx.senal });
    } catch (e) {
      if (e.name !== 'AbortError') { mostrarError(res, e, { reintentar: correr }); p.ponerEstado('ERROR', 'error'); }
      return e;
    } finally { btn.disabled = !revelado; }
    p.ponerEstado(null);
    vaciar(res);
    const amd = antesMedioDespues(res, { etiquetas: ['ANTES · cada frase, su vector', 'LO DEL MEDIO · juntar', 'DESPUÉS · un vector para todo'] });
    r.frases.forEach((f, i) => amd.antes.append(h('div', { class: 'tv-x-vecfila' }, h('span', { class: 'mono' }, `"${f}"`), miniBarcode(r.vista.frases[i], { ancho: 150, alto: 22 }))));
    amd.antes.append(chip(`coseno entre las dos frases: ${f3(r.coseno_entre_frases)}`));
    amd.medio.append(h('div', { class: 'pila', style: { fontSize: '13px' } },
      h('div', {}, h('b', { style: { color: COLORES.vector } }, 'texto entero: '), conGlosario(`el modelo lee "${r.entero}" de una vez y hace su [[pooling]] (${r.modelo === 'bge-m3' ? 'se queda con `<s>`' : 'promedia los tokens'}).`)),
      h('div', {}, h('b', { style: { color: COLORES.texto2 } }, 'promedio: '), conGlosario(`sumar los vectores de las frases, dividir entre 2 y volver a [[normalizar]] (la norma del promedio era ${f3(r.norma_promedio_antes_de_renormalizar)}, menos que 1).`))));
    amd.despues.append(h('div', { class: 'tv-x-vecfila' }, h('span', { class: 'mono', style: { color: COLORES.vector } }, 'entero'), miniBarcode(r.vista.entero, { ancho: 150, alto: 22 })),
      h('div', { class: 'tv-x-vecfila' }, h('span', { class: 'mono secundario' }, 'promedio'), miniBarcode(r.vista.promedio, { ancho: 150, alto: 22, color: COLORES.texto2 })),
      chip(`coseno entero vs promedio: ${f3(r.coseno_entero_promedio)} → no son lo mismo`, r.coseno_entero_promedio > 0.999 ? 'top' : ''));

    const todos = r.preguntas.flatMap((q) => [...q.coseno_frases, q.coseno_entero, q.coseno_promedio]);
    const ejeMin = Math.max(0, Math.min(0.3, Math.floor((Math.min(...todos) - 0.05) * 10) / 10));
    const ejeMax = Math.min(1, Math.max(0.9, Math.ceil((Math.max(...todos) + 0.02) * 10) / 10));
    r.preguntas.forEach((q) => {
      res.append(etiqueta(`ANTE LA PREGUNTA "${q.pregunta}"`, { marginTop: '8px' }));
      barras(res, [
        ...r.frases.map((f, i) => ({ etiqueta: `ANTES · "${f}"`, valor: q.coseno_frases[i], color: i === q.mejor_frase ? COLORES.top : alfa(COLORES.texto2, 0.7), detalle: i === q.mejor_frase ? 'la frase que habla de ese tema' : 'la frase del otro tema' })),
        { etiqueta: 'DESPUÉS · texto entero', valor: q.coseno_entero, color: COLORES.vector, detalle: 'un solo vector para los dos temas' },
        { etiqueta: 'promedio de las frases', valor: q.coseno_promedio, color: alfa(COLORES.vector, 0.45), detalle: 'media de los dos vectores, renormalizada' },
      ], { min: ejeMin, max: ejeMax, formato: f3, lectura: `coseno con la pregunta (eje de ${formatear(ejeMin, 2)} a ${formatear(ejeMax, 2)}) · verde = la frase del tema correcto · cian = texto entero` });
    });
    leyenda(res, [{ color: COLORES.top, etiqueta: 'frase sola del tema preguntado' }, { color: COLORES.vector, etiqueta: 'texto entero (2 temas)' }, { color: alfa(COLORES.vector, 0.45), etiqueta: 'promedio de las frases' }, { color: COLORES.consulta, etiqueta: 'las preguntas (cajas ámbar)' }]);
    return r;
  }

  p.cuerpo.append(profundizar('el promedio en un dibujo 2D, y CLS vs promedio de tokens', (c) => {
    c.append(h('div', { class: 'tv-x-dos' }, dibujoPromedio(),
      h('div', { class: 'pila' },
        nota('**Dibujo ilustrativo en 2D (números inventados, no son de bge-m3).** La flecha verde es "perros" (ángulo 15°), la gris "wifi" (75°). Su promedio (cian) queda a 45°, justo en medio. La pregunta sobre perros (ámbar, 10°) está a 5° de "perros" (coseno 0.996) pero a 35° del promedio (coseno 0.819): **promediar aleja el vector de cada tema**.'),
        nota('**CLS vs promedio de tokens.** Cambia arriba el modelo a nomic-embed-text (que promedia todos sus tokens en vez de quedarse con `<s>`): verás que su texto entero tampoco coincide con el promedio de las frases. Promediar tokens dentro del modelo ≠ promediar frases fuera de él, porque cada token ya "miró" a los demás con [[atencion|atención]].'),
        nota('**En código:** `prom = (v1 + v2) / 2` → `prom = prom / np.linalg.norm(prom)` → `coseno = prom @ q`. Sin renormalizar, la norma del promedio es < 1 y el [[producto-punto|producto punto]] ya no sería el coseno.'))));
  }));
}

function dibujoPromedio() {
  const W = 260, H = 200, ox = 30, oy = 175, R = 150;
  const flecha = (grados, color, texto, ancho = 2.4, largo = 1, dy = -4) => {
    const a = (grados * Math.PI) / 180;
    const x = ox + R * largo * Math.cos(a), y = oy - R * largo * Math.sin(a);
    return [h('svg:line', { x1: ox, y1: oy, x2: x, y2: y, stroke: color, 'stroke-width': ancho, 'marker-end': 'url(#tvx-punta)', style: { color } }),
      h('svg:text', { x: Math.min(x + 4, W - 52), y: y + dy, fill: color, 'font-size': 11, 'font-family': 'Cascadia Mono, Consolas, monospace' }, texto)];
  };
  return h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'tv-x-svg', role: 'img', 'aria-label': 'Dibujo 2D: el promedio de dos flechas queda en medio y lejos de cada una' },
    h('svg:defs', {}, h('svg:marker', { id: 'tvx-punta', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, h('svg:path', { d: 'M0,0 L10,5 L0,10 z', fill: 'currentColor' }))),
    h('svg:line', { x1: ox, y1: oy, x2: W - 10, y2: oy, stroke: '#2a3650' }), h('svg:line', { x1: ox, y1: oy, x2: ox, y2: 10, stroke: '#2a3650' }),
    ...flecha(15, COLORES.top, 'perros', 2.4, 1, -6), ...flecha(75, COLORES.texto2, 'wifi'), ...flecha(45, COLORES.vector, 'promedio', 3, 0.92),
    ...flecha(10, COLORES.consulta, '¿perro?', 1.6, 0.72, 14));
}
