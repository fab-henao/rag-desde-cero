/**
 * Estación #trocear — CORTAR DOCUMENTOS EN TROZOS.
 *
 * 01 Controles (documento, tamaño, solapamiento, estrategia) + cifras en vivo
 * 02 El documento con cada trozo pintado (solapes rayados, ✂ cortes) y animación ANTES → MEDIO → DESPUÉS
 * 03 Longitud de cada trozo (columnas)      04 El trozo elegido tal como se guarda + avisos
 *    (estrategia SEMÁNTICO: curva del coseno entre frases + deslizador de percentil, trocear/semantico.js)
 * 03 Longitud de cada trozo en caracteres o en TOKENS (+ 🔎 tokens según cada modelo)
 * 05 Experimento: trozos pequeños vs grandes (colecciones temporales lab_trocear_*)
 *    + A/B con las 19 preguntas de evaluacion.json: hit@3, MRR y qué preguntas cambiaron de lado
 * 06 Encabezado contextual: el mismo trozo con y sin "Título — Sección"
 *    + tercera opción: contexto generado por gemma3:4b (trocear/contexto.js)
 * 07 Dilución: un vector para un texto cada vez más largo (trocear/experimentos.js)
 * 08 Tablas: la misma tabla en 4 formatos (trocear/experimentos.js)
 * 09 Mapa de calor tamaño × solapamiento (trocear/evaluacion.js)
 * 10 Torneo de estrategias (trocear/evaluacion.js)
 * 11 De pequeño a grande: frases con parent_id → sección padre (trocear/granularidad.js)
 *
 * Endpoints: POST /api/trocear, GET /api/documentos (núcleo), /api/trocear_rag/* (api/trocear_rag.py)
 * y /api/trocear_extra/* (api/trocear_extra.py).
 */
import { get, post } from '../api.js';
import {
  COLORES, alfa, animadorPasos, barras, cargando, chip, colorFuente, conGlosario, deslizador, esperar, h, lectura,
  leyenda, medidor, mostrarError, movimientoReducido, panel, prediccion, segmentado, vaciar,
} from '../componentes.js';
import { prediccionViva, profundizar } from './trocear/util.js';
import { datosSemanticos, pintarCurva } from './trocear/semantico.js';
import { bloqueContextoLLM } from './trocear/contexto.js';
import { panelDilucion, panelTablas } from './trocear/experimentos.js';
import { bloqueAB, panelEstrategias, panelMapaCalor } from './trocear/evaluacion.js';
import { panelPequenoGrande } from './trocear/granularidad.js';

// Colores de trozo (se repiten cada 5): tonos apagados, lejos de los semánticos (ámbar = consulta, verde = top-k, rojo = error).
const COLORES_TROZO = ['#7aa2f7', '#cbb79a', '#8fb8b0', '#d6a2ad', '#a9b4d0'];
const colorTrozo = (i) => COLORES_TROZO[((i % COLORES_TROZO.length) + COLORES_TROZO.length) % COLORES_TROZO.length];

const ESTRATEGIAS = {
  fijo: {
    nombre: 'FIJO',
    tip: 'Ventanas ciegas de N caracteres',
    explica: '**Fijo**: corta cada N caracteres exactos, como una guillotina. Es el más simple, pero no mira el texto: parte palabras y frases por la mitad.',
  },
  parrafos: {
    nombre: 'PÁRRAFOS',
    tip: 'Junta párrafos hasta llenar el tamaño',
    explica: '**Párrafos**: junta párrafos completos mientras quepan en el tamaño. Si un párrafo solo es demasiado largo, lo corta por un espacio (nunca a mitad de palabra). Es la función `trocear()` de `comun/`.',
  },
  markdown: {
    nombre: 'MARKDOWN',
    tip: 'Respeta las secciones (#, ##) y añade encabezado',
    explica: '**Markdown**: primero separa por secciones (`#`, `##`); dentro de cada una aplica "párrafos". Además pone delante de cada trozo el [[encabezado-contextual|encabezado contextual]] "Título — Sección". Es lo que usa `lab_nebula`.',
  },
  semantico: {
    nombre: 'SEMÁNTICO',
    tip: 'Corta donde cambia el tema (coseno entre frases)',
    explica: '**Semántico** ([[chunking-semantico|troceado semántico]]): parte el texto en frases, convierte cada frase en [[embedding]] y mide el [[coseno]] entre cada frase y la siguiente. Donde el coseno **cae** (cambio de tema) corta. ¿Cuánto tiene que caer? Lo decides con el [[percentil]] (panel 2). Aquí **no** se usan el tamaño ni el solapamiento: los trozos salen del tamaño que pida el tema.',
  },
};

let quitarCss = null;
let anim = null;

function cargarCss() {
  const href = new URL('../../css/estaciones/trocear.css', import.meta.url).href;
  let l = document.querySelector('link[data-estacion-css="trocear"]');
  if (!l) {
    l = h('link', { rel: 'stylesheet', href, 'data-estacion-css': 'trocear' });
    document.head.append(l);
  }
  return () => l.remove();
}

// ------------------------------------------------------------------ análisis de cortes
/** ¿Cómo termina el trozo? 'palabra' (parte una palabra), 'frase' (corta una frase), 'limpio' o null (sin posición). */
function tipoCorte(original, tr) {
  if (!tr.exacto && tr.fin < 0) return null;
  if (tr.fin < 0 || tr.fin >= original.length) return 'limpio';
  const a = original[tr.fin - 1] || '';
  const b = original[tr.fin] || '';
  if (/[\p{L}\p{N}]/u.test(a) && /[\p{L}\p{N}]/u.test(b)) return 'palabra';
  if (/^[ \t]*(\n|$)/.test(original.slice(tr.fin, tr.fin + 40))) return 'limpio';
  const ultimo = original.slice(Math.max(0, tr.inicio), tr.fin).trimEnd().slice(-1);
  if ('.!?:;)»"*|'.includes(ultimo)) return 'limpio';
  return 'frase';
}

function analizarCortes(datos) {
  return datos.trozos.map((tr) => tipoCorte(datos.texto_original, tr));
}

// ------------------------------------------------------------------ pintar el documento
/**
 * @param {HTMLElement} cont
 * @param {object} datos  respuesta de /api/trocear
 * @param {{visibles?:Set<number>|null, solape?:boolean, cortes?:boolean, parrafos?:boolean, titulos?:boolean, nuevos?:Set<number>}} op
 */
function pintarDocumento(cont, datos, cortes, op, alElegir) {
  vaciar(cont);
  const original = datos.texto_original;
  const n = original.length;
  const trozos = datos.trozos.filter((t) => t.inicio >= 0 && (!op.visibles || op.visibles.has(t.indice)));
  const puntos = new Set([0, n]);
  for (const t of trozos) { puntos.add(Math.max(0, t.inicio)); puntos.add(Math.min(n, t.fin)); }
  const titulos = [];
  if (op.titulos) {
    for (const m of original.matchAll(/^#{1,6}\s+.*$/gm)) { titulos.push([m.index, m.index + m[0].length]); puntos.add(m.index); puntos.add(m.index + m[0].length); }
  }
  const parrafos = new Set();
  if (op.parrafos) {
    for (const m of original.matchAll(/\n[ \t]*\n/g)) { parrafos.add(m.index + m[0].length); puntos.add(m.index + m[0].length); }
  }
  const orden = [...puntos].sort((a, b) => a - b);
  const empiezan = new Map();
  const terminan = new Map();
  for (const t of trozos) {
    if (!empiezan.has(t.inicio)) empiezan.set(t.inicio, []);
    empiezan.get(t.inicio).push(t);
    if (op.cortes) {
      if (!terminan.has(t.fin)) terminan.set(t.fin, []);
      terminan.get(t.fin).push(t);
    }
  }
  const frag = document.createDocumentFragment();
  for (let k = 0; k < orden.length - 1; k++) {
    const a = orden[k];
    const b = orden[k + 1];
    for (const t of terminan.get(a) || []) {
      const c = cortes[t.indice];
      if (c === 'palabra' || c === 'frase') {
        frag.append(h('span', {
          class: 'tr-corte', 'data-trozo': t.indice,
          'data-tip': c === 'palabra' ? `✂ El trozo #${t.indice} termina partiendo una PALABRA por la mitad.` : `✂ El trozo #${t.indice} termina a MITAD DE FRASE: la idea queda partida en dos trozos.`,
        }, '✂'));
      }
    }
    if (parrafos.has(a)) frag.append(h('span', { class: 'tr-parrafo', 'data-tip': 'Aquí empieza un párrafo nuevo (había una línea en blanco).' }, '¶'));
    for (const t of empiezan.get(a) || []) {
      frag.append(h('span', {
        class: 'tr-marca', style: { background: colorTrozo(t.indice) }, 'data-trozo': t.indice,
        'data-tip': `Aquí empieza el trozo #${t.indice} (${t.longitud} caracteres)`,
      }, `#${t.indice}`));
    }
    if (b <= a) continue;
    const texto = original.slice(a, b);
    const cubren = trozos.filter((t) => t.inicio <= a && t.fin >= b);
    const esTitulo = titulos.some(([x, y]) => a >= x && b <= y);
    const seg = h('span', { class: 'tr-seg' }, texto);
    if (cubren.length === 0) {
      if (esTitulo) {
        seg.classList.add('titulo');
        seg.dataset.tip = 'Título de sección (Markdown). La estrategia markdown corta por aquí.';
      } else if (!op.visibles || op.visibles.size === datos.trozos.length) {
        seg.classList.add('fuera');
        seg.dataset.tip = datos.estrategia === 'markdown'
          ? 'Este texto no está en el cuerpo de ningún trozo: en markdown los títulos viajan dentro del encabezado.'
          : 'Este texto no quedó en ningún trozo.';
      }
    } else if (cubren.length === 1) {
      const c = colorTrozo(cubren[0].indice);
      seg.style.background = alfa(c, 0.16);
      seg.style.boxShadow = `inset 0 -2px 0 ${alfa(c, 0.85)}`;
      seg.dataset.trozos = String(cubren[0].indice);
      seg.dataset.tip = `Trozo #${cubren[0].indice} · ${cubren[0].longitud} caracteres · clic para verlo entero`;
      if (esTitulo) seg.classList.add('titulo');
    } else {
      const cs = cubren.map((t) => colorTrozo(t.indice));
      const capas = cs.map((c, j) => `${alfa(c, 0.42)} ${j * 5}px ${(j + 1) * 5}px`).join(', ');
      seg.style.backgroundImage = `repeating-linear-gradient(135deg, ${capas})`;
      seg.style.boxShadow = `inset 0 -2px 0 ${alfa(cs[cs.length - 1], 0.9)}`;
      seg.dataset.trozos = cubren.map((t) => t.indice).join(',');
      seg.dataset.tip = `▨ SOLAPAMIENTO: este texto está en ${cubren.length} trozos (${cubren.map((t) => '#' + t.indice).join(' y ')}). Se guarda repetido para no perder el contexto del borde.`;
    }
    if (op.nuevos && cubren.some((t) => op.nuevos.has(t.indice)) && !movimientoReducido()) seg.classList.add('tr-aparece');
    frag.append(seg);
  }
  for (const t of terminan.get(n) || []) {
    if (cortes[t.indice] === 'palabra' || cortes[t.indice] === 'frase') frag.append(h('span', { class: 'tr-corte' }, '✂'));
  }
  cont.append(frag);

  // resaltar un trozo entero al pasar el ratón; clic = verlo en detalle
  cont.onmouseover = (e) => {
    const el = e.target.closest('[data-trozos],[data-trozo]');
    cont.querySelectorAll('.tr-seg.foco').forEach((s) => s.classList.remove('foco'));
    if (!el) return;
    const i = Number((el.dataset.trozos || el.dataset.trozo).split(',').pop());
    cont.style.setProperty('--c-sel', colorTrozo(i));
    cont.querySelectorAll('.tr-seg[data-trozos]').forEach((s) => { if (s.dataset.trozos.split(',').map(Number).includes(i)) s.classList.add('foco'); });
  };
  cont.onmouseleave = () => cont.querySelectorAll('.tr-seg.foco').forEach((s) => s.classList.remove('foco'));
  cont.onclick = (e) => {
    const el = e.target.closest('[data-trozos],[data-trozo]');
    if (el) alElegir(Number((el.dataset.trozos || el.dataset.trozo).split(',').pop()));
  };
}

// ------------------------------------------------------------------ gráfico de columnas (longitud por trozo)
function pintarColumnas(cont, datos, cortes, seleccion, alElegir, medida = {}) {
  vaciar(cont);
  const trozos = datos.trozos;
  const enTokens = medida.modo === 'tokens' && Array.isArray(medida.tokens) && medida.tokens.length === trozos.length;
  const val = (t, i) => (enTokens ? medida.tokens[i] : t.longitud);
  const unidad = enTokens ? 'tokens' : 'caracteres';
  // línea de referencia: el tamaño elegido (en tokens, su equivalente aproximado con la proporción medida)
  const ref = datos.tamano ? (enTokens ? (medida.carPorToken ? datos.tamano / medida.carPorToken : null) : datos.tamano) : null;
  const W = 760;
  const H = 230;
  const m = { izq: 48, der: 12, arr: 14, aba: 38 };
  const ancho = W - m.izq - m.der;
  const alto = H - m.arr - m.aba;
  const maxL = Math.max(ref || 0, ...trozos.map(val), 10);
  const pasoEje = maxL > 400 ? 100 : maxL > 100 ? 50 : 10;
  const tope = Math.ceil((maxL * 1.08) / pasoEje) * pasoEje;
  const y = (v) => m.arr + alto - (v / tope) * alto;
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Longitud de cada trozo en ${unidad}` });
  for (const v of [0, tope / 2, tope]) {
    svg.append(h('svg:line', { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(h('svg:text', { x: m.izq - 6, y: y(v) + 3, 'text-anchor': 'end', 'font-size': 10 }, String(Math.round(v))));
  }
  svg.append(h('svg:text', { x: 12, y: m.arr + alto / 2, 'font-size': 10, transform: `rotate(-90 12 ${m.arr + alto / 2})`, 'text-anchor': 'middle' }, unidad));
  svg.append(h('svg:text', { x: m.izq + ancho / 2, y: H - 4, 'font-size': 10, 'text-anchor': 'middle' }, 'número de trozo →'));
  const n = trozos.length || 1;
  const paso = ancho / n;
  const w = Math.max(1, paso - Math.min(4, paso * 0.25));
  const cadaEtq = Math.ceil(n / 24);
  trozos.forEach((t, i) => {
    const x = m.izq + i * paso + (paso - w) / 2;
    const c = cortes[i];
    const tk = Array.isArray(medida.tokens) && medida.tokens.length === trozos.length ? medida.tokens[i] : null;
    const g = h('svg:g', {
      class: 'col', 'data-tip': `Trozo #${i}: ${t.longitud} caracteres${tk != null ? ` · ${tk} tokens (${(t.longitud / Math.max(1, tk)).toFixed(1)} car./token)` : ''}${t.solapa_con_anterior ? ` · repite ${t.solapa_con_anterior} del anterior` : ''}${c === 'palabra' ? '\n✂ parte una palabra' : c === 'frase' ? '\n✂ corta una frase' : ''}`,
    });
    g.addEventListener('click', () => alElegir(i));
    const color = colorTrozo(i);
    const v = val(t, i);
    g.append(h('svg:rect', { x, y: y(v), width: w, height: Math.max(1, y(0) - y(v)), fill: alfa(color, i === seleccion ? 1 : 0.75), stroke: i === seleccion ? '#fff' : 'none', 'stroke-width': 1.5, rx: Math.min(2, w / 3) }));
    if (c === 'palabra' || c === 'frase') g.append(h('svg:rect', { x, y: y(v) - 4, width: w, height: 3, fill: COLORES.error }));
    if (i % cadaEtq === 0) g.append(h('svg:text', { x: x + w / 2, y: y(0) + 13, 'text-anchor': 'middle', 'font-size': 9.5 }, String(i)));
    svg.append(g);
  });
  if (ref) {
    const txt = enTokens ? `tamaño elegido ≈ ${Math.round(ref)} tokens (${datos.tamano} car. ÷ ${medida.carPorToken.toFixed(1)})` : `tamaño elegido: ${datos.tamano}`;
    svg.append(h('svg:line', { x1: m.izq, x2: W - m.der, y1: y(ref), y2: y(ref), stroke: COLORES.texto, 'stroke-width': 1.2, 'stroke-dasharray': '5 4', opacity: 0.8 }));
    svg.append(h('svg:text', { x: W - m.der - 4, y: y(ref) - 5, 'text-anchor': 'end', 'font-size': 10, fill: COLORES.texto }, txt));
  }
  cont.append(h('div', { class: 'tr-columnas' }, svg));
}

// ------------------------------------------------------------------ estación
export default {
  id: 'trocear',
  titulo: 'Cortar documentos',
  icono: '✂',

  async montar(contenedor, ctx) {
    quitarCss = cargarCss();
    ctx.alSalir(() => { quitarCss?.(); quitarCss = null; });

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '✂'), 'Cortar documentos en trozos'),
        h('p', { class: 'subtitulo' }, conGlosario('Antes de guardar un documento en la base vectorial hay que cortarlo en [[chunk|trozos]] (esto se llama [[chunking]]). Cada trozo se convierte en un [[embedding]] y se busca por separado. Mueve los deslizadores y mira cómo cambia el corte.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Nivel 4 · Primer RAG')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    // ---------------------------------------------------------- estado
    const est = {
      docs: [], fuente: null, pegado: false, textoPegado: '',
      tamano: 600, solapamiento: 100, estrategia: 'parrafos',
      datos: null, cortes: [], seleccion: 0, control: null,
      // SEMÁNTICO: respuesta de /semantico (frases + cosenos) y el percentil elegido
      percentil: 25, sem: null, semClave: null,
      // panel 3: medir en caracteres o en tokens
      medida: 'caracteres', tokens: null, carPorToken: null, avisoTokens: null,
    };

    // ---------------------------------------------------------- 01 controles
    const p1 = panel({
      numero: 1, titulo: 'Documento y tijeras', clase: 'col-4',
      queVes: 'Eliges qué cortar y cómo. Los números de abajo cambian en vivo.',
      ayuda: '**Tamaño** = cuántos caracteres (letras, espacios y signos) caben como máximo en un trozo. **Solapamiento** = cuántos caracteres del final de un trozo se repiten al inicio del siguiente, para que una idea que cae justo en el borde no se pierda. Ver [[solapamiento]].',
    });
    rejilla.append(p1);
    const ctrl = h('div', { class: 'tr-controles' });
    p1.cuerpo.append(ctrl);

    const selDoc = h('select', { 'aria-label': 'Documento a cortar' });
    const areaPegar = h('textarea', { class: 'oculto', placeholder: 'Pega aquí tu propio texto (hasta 20 000 caracteres)…', maxlength: 20000 });
    ctrl.append(h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Documento de Nébula Café'), selDoc), areaPegar);

    const dTam = deslizador(ctrl, {
      etiqueta: 'Tamaño del trozo', min: 100, max: 1500, paso: 10, valor: est.tamano, formato: (v) => `${v} caracteres`,
      alCambiar: (v) => { est.tamano = v; if (est.solapamiento >= v) { est.solapamiento = Math.max(0, v - 10); dSol.poner(est.solapamiento); } programar(); },
    });
    const dSol = deslizador(ctrl, {
      etiqueta: 'Solapamiento', min: 0, max: 300, paso: 10, valor: est.solapamiento, formato: (v) => `${v} caracteres`,
      alCambiar: (v) => { if (v >= est.tamano) { v = Math.max(0, est.tamano - 10); dSol.poner(v); } est.solapamiento = v; programar(); },
    });
    const filaEstr = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Estrategia de corte'));
    ctrl.append(filaEstr);
    segmentado(filaEstr, Object.entries(ESTRATEGIAS).map(([valor, e]) => ({ valor, texto: e.nombre, tip: e.tip })), {
      valor: est.estrategia, etiqueta: 'Estrategia',
      alCambiar: (v) => { est.estrategia = v; pintarExplicacion(); programar(0); },
    });
    const explica = h('div', { class: 'tr-estrategia-explica' });
    ctrl.append(explica);
    const pintarExplicacion = () => {
      vaciar(explica).append(conGlosario(ESTRATEGIAS[est.estrategia].explica));
      const sem = est.estrategia === 'semantico';
      dTam.el.classList.toggle('tr-inactivo', sem);
      dSol.el.classList.toggle('tr-inactivo', sem);
      dTam.el.dataset.tip = sem ? 'En SEMÁNTICO no se usa: el tamaño de cada trozo lo decide el cambio de tema.' : '';
      dSol.el.dataset.tip = sem ? 'En SEMÁNTICO no se usa: los trozos no se solapan.' : '';
      zonaSem?.classList.toggle('oculto', !sem);
    };
    let zonaSem = null; // se crea en el panel 2
    pintarExplicacion();
    const cifras = h('div', { class: 'tr-cifras' });
    ctrl.append(cifras);

    function cifra(valor, etq, { clase = '', tip, sub } = {}) {
      return h('div', { class: `tr-cifra ${clase}`, 'data-tip': tip || null }, h('div', { class: 'valor' }, String(valor), sub ? h('small', {}, sub) : null), h('div', { class: 'etq' }, etq));
    }
    function pintarCifras() {
      const d = est.datos;
      const s = d.estadisticas;
      const nPalabra = est.cortes.filter((c) => c === 'palabra').length;
      const nFrase = est.cortes.filter((c) => c === 'frase').length;
      const extra = s.caracteres_originales ? Math.round((s.caracteres_solapados / s.caracteres_originales) * 100) : 0;
      vaciar(cifras).append(
        cifra(s.n_trozos, 'trozos = vectores que guardarías en Qdrant', { clase: 'grande', tip: 'Cada trozo se convierte en 1 vector de 1024 números y ocupa 1 punto en la colección.' }),
        cifra(Math.round(s.longitud_media), 'longitud media', { sub: 'car.', tip: `mín ${s.longitud_min} · máx ${s.longitud_max} caracteres` }),
        cifra(`${extra}%`, 'texto repetido', { tip: `${s.caracteres_solapados} caracteres se guardan dos veces por el solapamiento` }),
        cifra(nPalabra, 'palabras partidas', { clase: nPalabra ? 'alerta' : 'bien', tip: 'Trozos que terminan cortando una palabra por la mitad (✂ rojo).' }),
        cifra(nFrase, 'frases cortadas', { clase: nFrase ? 'alerta' : 'bien', tip: 'Trozos que terminan a mitad de frase: la idea queda repartida en dos trozos.' }),
      );
    }

    // ---------------------------------------------------------- 02 documento pintado
    const p2 = panel({
      numero: 2, titulo: 'Tu documento cortado en trozos', clase: 'col-8', acento: 'consulta',
      queVes: 'El documento original con cada trozo pintado de un color. **Rayado** = texto que está en dos trozos (solapamiento). **✂ rojo** = el corte partió una palabra o una frase. Pasa el ratón para ver cada trozo entero; haz clic para abrirlo.',
      ayuda: 'Pulsa ⏯ para ver el corte **paso a paso**: 1 · ANTES (el texto tal cual) → 2 · LO DEL MEDIO (cómo trabaja la estrategia) → 3 · DESPUÉS (todos los trozos). Puedes hacer clic en cualquier paso.',
    });
    rejilla.append(p2);
    const fases = h('div', { class: 'tr-fases' });
    const zonaAnim = h('div');
    const docEl = h('div', { class: 'tr-doc', tabindex: 0, 'aria-label': 'Documento con los trozos resaltados' });
    // --- SEMÁNTICO: curva del coseno entre frases vecinas + deslizador de percentil (solo con esa estrategia)
    zonaSem = h('div', { class: 'tr-sem oculto' });
    const curvaEl = h('div');
    const infoSem = h('div', { class: 'tr-sem-info' });
    const ctrlSem = h('div', { class: 'tr-sem-ctrl' });
    zonaSem.append(
      h('div', { class: 'etiqueta' }, 'Troceado semántico · coseno entre cada frase y la siguiente'),
      h('p', { class: 'secundario', style: { fontSize: '12.5px', margin: '2px 0 6px' } }, conGlosario('Cada punto compara una frase con la siguiente ([[coseno]] de sus [[embedding|embeddings]]). **Arriba** = siguen con el mismo tema; **abajo** = cambio de tema. La línea punteada es el **umbral**: todo punto por debajo es un corte ✂. Mueve el [[percentil]] y mira cómo se mueven los cortes sobre el documento de abajo.')),
      curvaEl, ctrlSem, infoSem);
    const dPct = deslizador(ctrlSem, {
      etiqueta: 'Percentil del umbral (cuántos de los saltos más bajos se cortan)', min: 5, max: 95, paso: 5, valor: est.percentil,
      formato: (v) => `p${v} → corta el ${v} % de las fronteras más bajas`,
      alCambiar: (v) => { est.percentil = v; aplicarSemantico(); },
    });
    const predSem = h('div', { style: { marginTop: '10px' } });
    zonaSem.append(predSem);
    prediccion(predSem, {
      titulo: '¿Qué crees que pasará? · percentil',
      pregunta: 'Si subes el percentil de **25** a **50**, ¿qué pasa con el número de trozos?',
      opciones: ['Hay MÁS trozos (y más cortos)', 'Hay MENOS trozos (y más largos)', 'No cambia'],
      correcta: 0,
      alRevelar: async () => {
        if (!est.sem) return null;
        const a = datosSemanticos(est.sem, 25).trozos.length;
        const b = datosSemanticos(est.sem, 50).trozos.length;
        est.percentil = 50;
        dPct.poner(50);
        aplicarSemantico();
        return { a, b };
      },
      explicacion: (_i, _ok, r) => (r ? `Con p25 salían **${r.a}** trozos; con p50 salen **${r.b}** (míralos arriba). Subir el percentil sube el **umbral**: más fronteras quedan por debajo de la línea y cada una es un corte. En el extremo (p95) casi cada frase sería un trozo; con p5 solo se corta en los cambios de tema más bruscos.` : 'Elige la estrategia SEMÁNTICO primero.'),
    });
    p2.cuerpo.append(h('div', { class: 'pila' }, zonaSem, fases, zonaAnim, docEl));
    const leyendaDoc = h('div', { style: { marginTop: '8px' } });
    p2.cuerpo.append(leyendaDoc);
    leyenda(leyendaDoc, [
      ...COLORES_TROZO.map((c, i) => ({ color: c, etiqueta: i === 0 ? 'trozo #0, #5, #10…' : `#${i}, #${i + 5}…` })),
      { color: 'repeating-linear-gradient(135deg,#7aa2f7 0 4px,#cbb79a 4px 8px)', etiqueta: 'solapamiento (en 2 trozos)' },
      { color: COLORES.error, etiqueta: '✂ corte feo' },
    ]);
    function pintarFases(i) {
      const nombres = ['ANTES', 'LO DEL MEDIO', 'DESPUÉS'];
      vaciar(fases).append(...nombres.flatMap((t, j) => [j ? h('span', { class: 'flecha' }, '→') : null, h('span', { class: `tr-fase ${i === j ? 'activa' : ''}` }, `${j + 1} · ${t}`)]).filter(Boolean));
    }
    pintarFases(2);

    function pintarTodo(op = {}) {
      if (!est.datos) return;
      pintarDocumento(docEl, est.datos, est.cortes, { solape: true, cortes: true, titulos: est.estrategia === 'markdown', ...op }, elegir);
    }

    // pasos de la animación (dependen de la estrategia)
    function pasosAnimacion() {
      const todos = () => new Set(est.datos.trozos.map((t) => t.indice));
      const revelar = async ({ velocidad, senal }, extra = {}) => {
        const n = est.datos.trozos.length;
        const saltos = Math.min(n, 18);
        if (movimientoReducido()) { pintarTodo({ visibles: todos(), ...extra }); return; }
        for (let s = 1; s <= saltos; s++) {
          const hasta = Math.round((s / saltos) * n);
          const previo = Math.round(((s - 1) / saltos) * n);
          const vis = new Set(est.datos.trozos.slice(0, hasta).map((t) => t.indice));
          const nuevos = new Set(est.datos.trozos.slice(previo, hasta).map((t) => t.indice));
          pintarTodo({ visibles: vis, nuevos, cortes: false, ...extra });
          await esperar(160 / velocidad, senal);
        }
        pintarTodo({ visibles: todos(), ...extra });
      };
      const antes = {
        titulo: 'Texto original',
        explicacion: 'Así entra el documento: un texto largo, sin cortar. Si lo guardáramos entero, un solo [[vector]] tendría que resumir TODO el documento y la búsqueda sería poco precisa.',
        ejecutar: () => { pintarFases(0); pintarTodo({ visibles: new Set(), cortes: false, titulos: false }); },
      };
      const despues = (txt) => ({
        titulo: 'Resultado y revisión',
        explicacion: txt,
        ejecutar: () => { pintarFases(2); pintarTodo({ visibles: todos() }); },
      });
      const N = est.tamano;
      const S = est.solapamiento;
      if (est.estrategia === 'fijo') {
        return [antes,
          { titulo: 'Primera ventana', explicacion: `Toma los primeros **${N} caracteres**, sin mirar dónde terminan las palabras.`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0]), cortes: true }); elegir(0, false); } },
          { titulo: 'Avanza y solapa', explicacion: `La ventana avanza ${N} − ${S} = **${N - S} caracteres**. Los ${S} caracteres del borde quedan en los dos trozos (zona rayada): eso es el [[solapamiento]].`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0, 1]), cortes: true }); elegir(Math.min(1, est.datos.trozos.length - 1), false); } },
          { titulo: 'Repite hasta el final', explicacion: 'Repite lo mismo hasta llegar al final del texto. Mira cómo aparecen los trozos uno tras otro.', duracion: 1000, ejecutar: async (c) => { pintarFases(1); await revelar(c); } },
          despues('Fíjate en los **✂ rojos**: la guillotina partió palabras y frases. Un trozo que empieza con "...ción del grupo 2" pierde parte del significado, y su [[embedding]] sale peor.'),
        ];
      }
      if (est.estrategia === 'parrafos') {
        return [antes,
          { titulo: 'Separar en párrafos', explicacion: 'Busca las líneas en blanco (**¶**): cada una separa un párrafo. El párrafo es una buena unidad porque suele contener una sola idea.', ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set(), parrafos: true, cortes: false, titulos: false }); } },
          { titulo: 'Juntar hasta llenar', explicacion: `Junta párrafos enteros mientras quepan en **${N} caracteres**. Si un párrafo solo ya es más largo, lo corta por un espacio (nunca a mitad de palabra).`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0]), parrafos: true }); elegir(0, false); } },
          { titulo: 'Arrastrar el solapamiento', explicacion: `El trozo siguiente empieza repitiendo los últimos ~${S} caracteres del anterior (rayado), cortados por un espacio para no partir palabras.`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0, 1]), parrafos: true }); elegir(Math.min(1, est.datos.trozos.length - 1), false); } },
          { titulo: 'Todos los trozos', explicacion: 'Repite hasta terminar el documento.', duracion: 1000, ejecutar: async (c) => { pintarFases(1); await revelar(c, { parrafos: true }); } },
          despues('Casi no hay ✂ rojos: respetar párrafos da trozos con ideas completas. Si alguno aparece, es un párrafo más largo que el tamaño.'),
        ];
      }
      if (est.estrategia === 'semantico') {
        const r = est.sem;
        const nF = r ? r.frases.length : 0;
        const umbral = est.datos.umbral ?? 0;
        return [antes,
          { titulo: 'Partir en frases', explicacion: `Divide el texto en **${nF} frases** (cada línea, ítem de lista o fila de tabla es al menos una; dentro de una línea se corta tras . ! ?). Pasa el ratón por la curva de arriba para ver cada par.`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set(), cortes: false, titulos: false }); } },
          { titulo: 'Embeber cada frase', explicacion: `Convierte cada frase en un [[embedding]] con [[bge-m3]]: **${nF} vectores** (${r ? r.ms_embed : '?'} ms). Esto es lo que encarece el troceado semántico: hay que embeber el documento DOS veces (frases y luego trozos).`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set(), cortes: false, titulos: false }); } },
          { titulo: 'Coseno entre vecinas', explicacion: `Compara cada frase con la siguiente ([[coseno]]). Son los ${Math.max(0, nF - 1)} puntos de la curva: bajan donde cambia el tema.`, ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0]), cortes: false }); elegir(0, false); } },
          { titulo: 'Cortar bajo el umbral', explicacion: `El umbral es el [[percentil]] ${est.percentil} de esos cosenos = **${umbral.toFixed(3)}**. Cada frontera con coseno ≤ umbral es un corte: salen **${est.datos.trozos.length} trozos** de tamaños distintos.`, duracion: 1000, ejecutar: async (c) => { pintarFases(1); await revelar(c); } },
          despues('Mira las columnas del panel 3: los trozos ya **no** tienen un tamaño parecido. Unos son de una frase y otros de un párrafo entero, según dónde cambió el tema. Ningún ✂ rojo: siempre se corta entre frases.'),
        ];
      }
      const deLaPrimera = () => new Set(est.datos.trozos.filter((t) => t.seccion === est.datos.trozos[0]?.seccion).map((t) => t.indice));
      return [antes,
        { titulo: 'Encontrar los títulos', explicacion: 'Busca las líneas que empiezan con `#` o `##` (resaltadas): son los títulos de sección del Markdown.', ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set(), titulos: true, cortes: false }); } },
        { titulo: 'Cortar por secciones', explicacion: 'Cada sección se trocea por separado (con la estrategia "párrafos"). Así un trozo nunca mezcla dos secciones distintas.', ejecutar: () => { pintarFases(1); pintarTodo({ visibles: deLaPrimera(), titulos: true }); elegir(0, false); } },
        { titulo: 'Poner el encabezado', explicacion: 'A cada trozo se le pone delante "Título del documento — Sección" (mira el panel 04). Ese [[encabezado-contextual|encabezado]] no está en el texto original: se AÑADE para que el [[embedding]] sepa de qué trata el trozo.', ejecutar: () => { pintarFases(1); pintarTodo({ visibles: new Set([0]), titulos: true }); elegir(0, true); } },
        { titulo: 'Todos los trozos', explicacion: 'Lo mismo con todas las secciones.', duracion: 1000, ejecutar: async (c) => { pintarFases(1); await revelar(c, { titulos: true }); } },
        despues('Los títulos quedan en gris: no están en el cuerpo de ningún trozo porque viajan dentro del encabezado. Por eso la cobertura no llega al 100 %.'),
      ];
    }
    function crearAnimador() {
      anim?.destruir();
      vaciar(zonaAnim);
      anim = animadorPasos(zonaAnim, {
        pasos: pasosAnimacion().map((p) => ({ duracion: 1900, ...p })),
        alReiniciar: () => { pintarFases(2); pintarTodo(); },
      });
    }

    // ---------------------------------------------------------- 03 columnas
    const p3 = panel({
      numero: 3, titulo: 'Longitud de cada trozo', clase: 'col-7',
      queVes: 'Una columna por trozo; la altura es cuántos **caracteres** (o cuántos [[token|tokens]]) tiene. La línea punteada es el tamaño que elegiste. Una tapita **roja** = ese trozo termina con un corte feo.',
      ayuda: 'En "párrafos" y "markdown" los trozos casi nunca llegan al máximo: se corta donde termina un párrafo. En markdown el trozo puede pasar un poco la línea porque se le suma el encabezado.\n\n**¿Caracteres o tokens?** Nosotros cortamos contando caracteres, pero el modelo cuenta [[token|tokens]] (trocitos de palabra que salen del [[tokenizador]] de [[bge-m3]]). En español, cada token son unos 3-4 caracteres. Lo que de verdad tiene límite (la [[ventana-de-contexto]] del modelo, lo que cobra una API) se mide en tokens.',
    });
    rejilla.append(p3);
    const filaMedida = h('div', { class: 'fila-entre', style: { marginBottom: '6px', flexWrap: 'wrap', gap: '8px' } });
    const resumenTok = h('div', { class: 'tr-resumen-tok' });
    const colEl = h('div');
    p3.cuerpo.append(filaMedida, colEl, lectura('columnas parejas = trozos de tamaño parecido · haz clic en una columna para ver ese trozo'));
    const medidaSeg = h('div');
    filaMedida.append(medidaSeg, resumenTok);
    segmentado(medidaSeg, [
      { valor: 'caracteres', texto: 'CARACTERES', tip: 'Altura = letras, espacios y signos' },
      { valor: 'tokens', texto: 'TOKENS', tip: 'Altura = tokens de bge-m3 (lo que cuenta el modelo)' },
    ], { valor: est.medida, etiqueta: 'Medir en', alCambiar: (v) => { est.medida = v; pintarColumnasActual(); } });
    const profTok = profundizar('el MISMO trozo cuenta distinto en cada modelo', (cuerpo) => pintarTokensModelos(cuerpo));
    p3.cuerpo.append(profTok);

    function pintarColumnasActual() {
      pintarColumnas(colEl, est.datos, est.cortes, est.seleccion, elegir, { modo: est.medida, tokens: est.tokens, carPorToken: est.carPorToken });
    }
    function pintarResumenTokens() {
      vaciar(resumenTok);
      if (!est.tokens) { resumenTok.append(h('span', { class: 'secundario' }, 'contando tokens…')); return; }
      const n = est.tokens.length || 1;
      const media = est.tokens.reduce((a, b) => a + b, 0) / n;
      const mediaC = est.datos.trozos.reduce((a, t) => a + t.longitud, 0) / n;
      resumenTok.append(
        chip(`media ${Math.round(mediaC)} car.`, ''),
        chip(`media ${Math.round(media)} tokens`, 'vector'),
        h('span', { class: 'chip', 'data-tip': 'Caracteres ÷ tokens de todos los trozos. Mide cuántos caracteres "caben" en un token con el tokenizador de bge-m3.' }, `${est.carPorToken.toFixed(2)} car./token`),
        ...(est.avisoTokens ? [h('span', { class: 'chip chip-error', 'data-tip': est.avisoTokens }, '⚠ tokens aproximados')] : []));
    }
    async function contarTokens() {
      const d = est.datos;
      est.tokens = null;
      pintarResumenTokens();
      try {
        const r = await post('/api/trocear_extra/tokens', { textos: d.trozos.map((t) => t.texto).slice(0, 600) }, { senal: ctx.senal, silencioso: true });
        if (est.datos !== d || r.tokens.length !== d.trozos.length) return;
        est.tokens = r.tokens;
        est.carPorToken = r.caracteres_por_token || 1;
        est.avisoTokens = r.aviso;
        pintarResumenTokens();
        pintarColumnasActual();
        pintarDetalle();
      } catch (e) {
        if (e.name === 'AbortError') return;
        vaciar(resumenTok).append(chip('no pude contar tokens', 'error'));
      }
    }
    async function pintarTokensModelos(cuerpo) {
      vaciar(cuerpo);
      const tr = est.datos?.trozos[est.seleccion];
      if (!tr) return;
      cuerpo.append(h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario(`Le pido a [[ollama|Ollama]] que embeba el trozo **#${est.seleccion}** (${tr.longitud} caracteres) con cada modelo y leo cuántos tokens procesó (\`prompt_eval_count\`, incluye los tokens especiales de inicio y fin). Cada modelo trae su propio [[tokenizador]]: los que se entrenaron sobre todo con inglés parten más las palabras en español.`)));
      const zona = h('div');
      cuerpo.append(zona, h('button', { class: 'btn btn-chico btn-fantasma', style: { marginTop: '8px' }, onclick: () => pintarTokensModelos(cuerpo) }, '↻ Medir el trozo elegido ahora'));
      cargando(zona, 'Midiendo con 4 modelos…');
      try {
        const r = await post('/api/trocear_extra/tokens_modelos', { texto: tr.texto }, { senal: ctx.senal });
        vaciar(zona);
        barras(zona, r.modelos.map((m) => ({
          etiqueta: `${m.modelo} (${m.dimensiones} dims)`, valor: m.tokens ?? 0, color: m.ok ? COLORES.vector : COLORES.error,
          detalle: m.ok ? `${m.caracteres_por_token} car./token` : `falta: ${m.como_arreglar}`,
        })), { formato: (v) => `${Math.round(v)} tokens`, lectura: 'barra más larga = el modelo partió el MISMO texto en más tokens (gasta más de su ventana)' });
      } catch (e) {
        if (e.name !== 'AbortError') mostrarError(zona, e, { reintentar: () => pintarTokensModelos(cuerpo) });
      }
    }

    // ---------------------------------------------------------- 04 trozo elegido
    const p4 = panel({
      numero: 4, titulo: 'El trozo que se guarda', clase: 'col-5', acento: 'top',
      queVes: 'El texto EXACTO de un trozo: esto es lo que se convierte en [[vector]] y se guarda como un [[punto]] en [[qdrant|Qdrant]]. Lo rayado se repite en el trozo vecino.',
    });
    rejilla.append(p4);
    const detalleEl = h('div', { class: 'pila' });
    const avisosEl = h('div', { class: 'pila', style: { marginTop: '12px' } });
    p4.cuerpo.append(detalleEl, avisosEl);

    function elegir(i, desplazar = true) {
      if (!est.datos || !est.datos.trozos.length) return;
      est.seleccion = Math.max(0, Math.min(i, est.datos.trozos.length - 1));
      pintarDetalle();
      pintarColumnasActual();
      if (desplazar && window.innerWidth < 1100) p4.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'nearest' });
    }

    function pintarDetalle() {
      const d = est.datos;
      const i = est.seleccion;
      const tr = d.trozos[i];
      vaciar(detalleEl);
      if (!tr) { detalleEl.append(h('p', { class: 'secundario' }, 'No hay trozos.')); return; }
      const color = colorTrozo(i);
      const cuerpo = tr.cuerpo ?? tr.texto;
      const sig = d.trozos[i + 1];
      const solIni = Math.min(tr.solapa_con_anterior || 0, cuerpo.length);
      const solFin = sig ? Math.min(sig.solapa_con_anterior || 0, cuerpo.length - solIni) : 0;
      const ant = d.trozos[i - 1];
      const caja = h('div', { class: 'tr-detalle-texto', style: { borderLeft: `3px solid ${color}` } });
      if (tr.encabezado) caja.append(h('span', { class: 'tr-encabezado', 'data-tip': 'Se añade delante del trozo. No está en el texto original.' }, tr.encabezado));
      const rayas = (c1, c2) => ({ backgroundImage: `repeating-linear-gradient(135deg, ${alfa(c1, 0.42)} 0 5px, ${alfa(c2, 0.42)} 5px 10px)` });
      if (solIni && ant) caja.append(h('span', { style: rayas(colorTrozo(i - 1), color), 'data-tip': `Repetido del trozo #${i - 1} (solapamiento)` }, cuerpo.slice(0, solIni)));
      caja.append(cuerpo.slice(solIni, cuerpo.length - solFin));
      if (solFin) caja.append(h('span', { style: rayas(color, colorTrozo(i + 1)), 'data-tip': `Se repite al inicio del trozo #${i + 1}` }, cuerpo.slice(cuerpo.length - solFin)));
      const c = est.cortes[i];
      detalleEl.append(
        h('div', { class: 'fila-entre' },
          h('div', { class: 'fila', style: { gap: '6px' } },
            h('span', { class: 'tr-marca', style: { background: color, fontSize: '12px' } }, `#${i}`),
            chip(`${tr.longitud} caracteres`, ''),
            est.tokens && est.tokens[i] != null ? h('span', { class: 'chip chip-vector', 'data-tip': `${tr.longitud} caracteres ÷ ${est.tokens[i]} tokens = ${(tr.longitud / Math.max(1, est.tokens[i])).toFixed(1)} caracteres por token (tokenizador de bge-m3)` }, `${est.tokens[i]} tokens`) : null,
            tr.seccion ? chip(tr.seccion, '') : null),
          h('div', { class: 'fila', style: { gap: '4px' } },
            h('button', { class: 'btn btn-chico btn-icono', 'aria-label': 'Trozo anterior', disabled: i === 0, onclick: () => elegir(i - 1, false) }, '◀'),
            h('span', { class: 'mono secundario', style: { fontSize: '12px' } }, `${i + 1} / ${d.trozos.length}`),
            h('button', { class: 'btn btn-chico btn-icono', 'aria-label': 'Trozo siguiente', disabled: i >= d.trozos.length - 1, onclick: () => elegir(i + 1, false) }, '▶'))),
        caja,
        h('div', { class: 'fila', style: { gap: '6px' } },
          c === 'palabra' ? chip('✂ termina partiendo una palabra', 'error') : c === 'frase' ? chip('✂ termina a mitad de frase', 'error') : chip('✔ termina limpio', 'top'),
          solIni ? chip(`repite ${solIni} car. del #${i - 1}`, '') : null,
          !tr.exacto ? h('span', { class: 'secundario', style: { fontSize: '12px' }, 'data-tip': 'El trozo no aparece literal en el original (p. ej. por el solapamiento que se pega con un salto de línea). Lo pinto en su posición aproximada.' }, '≈ posición aproximada') : null),
        h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario(`En Qdrant esto será **1 punto**: este texto (en el [[payload]]) + su [[vector]] de 1024 números calculado con [[bge-m3]].`)));
    }

    function pintarAvisos() {
      vaciar(avisosEl);
      const malos = est.cortes.map((c, i) => [c, i]).filter(([c]) => c === 'palabra' || c === 'frase');
      if (!malos.length) {
        avisosEl.append(h('div', { class: 'caja-info' }, '✔ Ningún trozo termina partiendo una palabra o una frase.'));
        return;
      }
      avisosEl.append(h('div', { class: 'caja-aviso' },
        h('div', { style: { marginBottom: '6px' } }, h('strong', { style: { color: COLORES.error } }, `✂ ${malos.length} de ${est.cortes.length} trozos`), ' terminan con un corte feo. Haz clic para verlos:'),
        h('div', { class: 'tr-avisos' }, malos.slice(0, 40).map(([c, i]) => h('button', {
          class: 'chip chip-error', onclick: () => elegir(i), 'data-tip': c === 'palabra' ? 'parte una palabra' : 'corta una frase',
        }, `#${i} ${c === 'palabra' ? 'palabra' : 'frase'}`)), malos.length > 40 ? h('span', { class: 'secundario' }, `y ${malos.length - 40} más…`) : null)));
    }

    // ---------------------------------------------------------- pedir el troceo
    let temporizador = null;
    function programar(ms = 140) {
      clearTimeout(temporizador);
      temporizador = setTimeout(trocearAhora, ms);
    }
    ctx.alSalir(() => clearTimeout(temporizador));

    async function trocearAhora() {
      est.control?.abort();
      const control = new AbortController();
      est.control = control;
      if (ctx.senal.aborted) return;
      ctx.senal.addEventListener('abort', () => control.abort(), { once: true });
      const cuerpo = { tamano: est.tamano, solapamiento: est.solapamiento, estrategia: est.estrategia };
      if (est.pegado) {
        if (!est.textoPegado.trim()) {
          vaciar(docEl).append(h('p', { class: 'secundario' }, 'Pega un texto en el cuadro de la izquierda para cortarlo.'));
          return;
        }
        cuerpo.texto = est.textoPegado;
      } else cuerpo.fuente = est.fuente;
      p2.ponerEstado('vivo');
      try {
        if (est.estrategia === 'semantico') {
          const clave = est.pegado ? `pegado:${est.textoPegado.length}:${est.textoPegado.slice(0, 200)}` : est.fuente;
          if (!est.sem || est.semClave !== clave) {
            const cuerpoSem = est.pegado ? { texto: est.textoPegado } : { fuente: est.fuente };
            if (!est.sem) cargando(curvaEl, 'Embebiendo cada frase con bge-m3…');
            const r = await post('/api/trocear_extra/semantico', cuerpoSem, { senal: control.signal });
            if (control.signal.aborted) return;
            est.sem = r;
            est.semClave = clave;
          }
          aplicarDatos(datosSemanticos(est.sem, est.percentil), `${est.sem.n_frases} FRASES EMBEBIDAS${est.sem.desde_cache ? ' (CACHÉ)' : ` · ${est.sem.ms_embed} ms`}`);
          return;
        }
        const d = await post('/api/trocear', cuerpo, { senal: control.signal });
        if (control.signal.aborted) return;
        aplicarDatos(d, `${d.estadisticas.n_trozos} TROZOS · ${d.estadisticas.ms} ms`);
      } catch (e) {
        if (e.name === 'AbortError') return;
        p2.ponerEstado('ERROR', 'error');
        mostrarError(docEl, e, { reintentar: () => programar(0) });
      }
    }

    function aplicarDatos(d, estado) {
      est.datos = d;
      est.cortes = analizarCortes(d);
      if (est.seleccion >= d.trozos.length) est.seleccion = 0;
      crearAnimador();
      pintarFases(2);
      pintarTodo();
      pintarCifras();
      est.tokens = null;
      pintarColumnasActual();
      pintarDetalle();
      pintarAvisos();
      if (d.estrategia === 'semantico') pintarZonaSem();
      p2.ponerEstado(estado || `${d.estadisticas.n_trozos} TROZOS`, 'ok');
      clearTimeout(temporizadorTok);
      temporizadorTok = setTimeout(contarTokens, 250);
    }
    let temporizadorTok = null;
    ctx.alSalir(() => clearTimeout(temporizadorTok));

    /** Percentil movido: recorta en el navegador (sin volver a embeber). */
    function aplicarSemantico() {
      if (!est.sem || est.estrategia !== 'semantico') return;
      aplicarDatos(datosSemanticos(est.sem, est.percentil), `${est.sem.n_frases} FRASES · p${est.percentil} · ${est.datos?.trozos.length ?? ''} TROZOS`);
    }
    function pintarZonaSem() {
      const d = est.datos;
      pintarCurva(curvaEl, est.sem, d, { colorTrozo, alElegir: (i) => elegir(i) });
      const L = d.trozos.map((t) => t.longitud);
      vaciar(infoSem).append(
        chip(`${est.sem.n_frases} frases → ${d.trozos.length} trozos`, 'vector'),
        chip(`umbral ${d.umbral.toFixed(3)}`, ''),
        chip(`trozo más corto ${Math.min(...L)} car. · más largo ${Math.max(...L)} car.`, ''),
        h('span', { class: 'chip', 'data-tip': 'Tiempo de embeber las frases (una vez por documento). Mover el percentil no vuelve a llamar al modelo. Si el servidor ya las tenía calculadas en esta sesión, salen de la caché y el tiempo no es el real.' }, est.sem.desde_cache ? 'embeber frases: de la caché (ya calculadas)' : `embeber frases: ${est.sem.ms_embed} ms`));
    }

    // ---------------------------------------------------------- documentos
    cargando(docEl, 'Cargando documentos…');
    try {
      const r = await get('/api/documentos', { senal: ctx.senal });
      est.docs = r.documentos;
    } catch (e) {
      if (e.name === 'AbortError') return;
      mostrarError(docEl, e, { reintentar: () => ctx.navegar('trocear') });
      return;
    }
    est.fuente = est.docs.find((d) => d.fuente === ctx.params.doc)?.fuente || est.docs.find((d) => d.fuente === 'maquina_vesta_3000.md')?.fuente || est.docs[0]?.fuente;
    for (const d of est.docs) selDoc.append(h('option', { value: d.fuente, selected: d.fuente === est.fuente }, `${d.titulo} (${d.fuente} · ${d.caracteres} car.)`));
    selDoc.append(h('option', { value: '__pegar__' }, '✎ Pegar mi propio texto…'));
    selDoc.addEventListener('change', () => {
      est.pegado = selDoc.value === '__pegar__';
      areaPegar.classList.toggle('oculto', !est.pegado);
      if (!est.pegado) est.fuente = selDoc.value;
      else areaPegar.focus();
      est.seleccion = 0;
      programar(0);
    });
    areaPegar.addEventListener('input', () => { est.textoPegado = areaPegar.value; programar(450); });

    await trocearAhora();

    // ---------------------------------------------------------- preguntas (para los experimentos)
    let preguntas = [];
    try {
      preguntas = (await get('/api/trocear_rag/preguntas', { senal: ctx.senal, silencioso: true })).preguntas;
    } catch (e) {
      if (e.name === 'AbortError') return;
      preguntas = [{ id: 'x', pregunta: 'La máquina muestra el código E-47, ¿qué significa?', fuente: 'maquina_vesta_3000.md', debe_contener: 'caudalímetro' }];
    }
    const selectorPregunta = (valorInicial) => {
      const sel = h('select', { 'aria-label': 'Pregunta de prueba' },
        preguntas.map((p) => h('option', { value: p.id, selected: p.id === valorInicial }, `${p.pregunta}  ·  ${p.fuente}`)));
      return sel;
    };
    const preguntaPorId = (id) => preguntas.find((p) => p.id === id) || preguntas[0];

    // ---------------------------------------------------------- 05 experimento pequeños vs grandes
    const p5 = panel({
      numero: 5, titulo: 'Experimento: ¿trozos pequeños o grandes?', acento: 'consulta',
      queVes: 'La MISMA pregunta buscada en los 6 documentos cortados de dos maneras. Para cada tamaño creo una [[coleccion|colección]] temporal en Qdrant, la lleno, busco el [[top-k]] y la borro.',
      ayuda: 'Es el gran equilibrio del [[chunking]]: **trozos pequeños** = cada vector habla de una sola cosa (más precisión), pero puede faltar contexto alrededor. **Trozos grandes** = mucho contexto, pero el vector mezcla varios temas y el [[llm|LLM]] tiene que leer más. Aquí uso la estrategia "párrafos" sin encabezado para que lo único que cambie sea el tamaño. Las colecciones se llaman `lab_trocear_…` y se borran al terminar.',
    });
    rejilla.append(p5);
    const selP5 = selectorPregunta('e05');
    const ctrl5 = h('div', { class: 'tr-fila-ctrl' }, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta (de datos/evaluacion.json)'), selP5));
    p5.cuerpo.append(ctrl5);
    const cfg = { peq: 150, gran: 1500 };
    const SOL5 = 50;
    deslizador(ctrl5, { etiqueta: 'Trozos pequeños', min: 100, max: 400, paso: 10, valor: cfg.peq, formato: (v) => `${v} car.`, alCambiar: (v) => { cfg.peq = v; } });
    deslizador(ctrl5, { etiqueta: 'Trozos grandes', min: 800, max: 1500, paso: 50, valor: cfg.gran, formato: (v) => `${v} car.`, alCambiar: (v) => { cfg.gran = v; } });
    p5.cuerpo.append(h('div', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '6px' } }, conGlosario(`Solo cambia **el tamaño**: estrategia "párrafos" sin encabezado y **${SOL5} caracteres** de [[solapamiento]] en los dos lados. Así, si algo cambia, sabes que fue el tamaño ([[experimento-ab|experimento A/B]]).`)));
    const pred5 = h('div', { style: { marginTop: '14px' } });
    const res5 = h('div', { class: 'pila', style: { marginTop: '14px' } });
    const ab5 = h('div', { style: { marginTop: '18px' } });
    p5.cuerpo.append(pred5, res5, ab5);

    function marcarFragmento(texto, frag) {
      const caja = h('div', { class: 'tr-ganador-texto' });
      if (!frag) { caja.append(texto); return caja; }
      const norm = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
      const i = norm(texto).indexOf(norm(frag));
      if (i < 0) { caja.append(texto); return caja; }
      caja.append(texto.slice(0, i), h('mark', {}, texto.slice(i, i + frag.length)), texto.slice(i + frag.length));
      return caja;
    }

    function columnaResultado(r, etiqueta, ganador, frag) {
      const t1 = r.top[0];
      const maxS = Math.max(...r.top.map((t) => t.score), 0.0001);
      return h('div', { class: `tr-exp-col ${ganador ? 'ganador' : ''}` },
        h('div', { class: 'fila-entre' }, h('h3', {}, `${etiqueta} · ${r.tamano} car.`), ganador ? chip('★ más score', 'top') : null),
        h('div', { class: 'fila', style: { gap: '6px' } },
          chip(`${r.n_trozos} trozos`, 'vector'),
          chip(`media ${Math.round(r.longitud_media)} car.`, ''),
          h('span', { class: 'chip', 'data-tip': `Colección temporal: ${r.coleccion}\ntrocear ${r.tiempos.ms_trocear} ms · embeddings ${r.tiempos.ms_embed} ms · indexar ${r.tiempos.ms_indexar} ms · buscar ${r.tiempos.ms_buscar} ms · borrar ${r.tiempos.ms_borrar} ms` },
            r.coleccion_borrada ? '✔ colección creada y borrada' : '✖ no se pudo borrar')),
        h('div', { class: 'etiqueta' }, `Top-${r.top.length} recuperado (score = coseno)`),
        h('div', { class: 'tr-top' }, r.top.map((t) => h('div', { 'data-tip': t.texto.slice(0, 400) },
          h('div', { class: 'tr-top-fila' },
            h('span', { class: 'rango' }, `${t.rango}.`),
            h('span', { class: 'info' }, h('span', { class: 'tr-dot', style: { background: colorFuente(t.fuente_indice) } }), `${t.fuente} › ${t.seccion || '—'} · ${t.longitud} car.`,
              t.contiene === true ? h('span', { style: { color: COLORES.top, marginLeft: '6px' } }, '✔ respuesta') : null),
            h('span', { class: 'sc' }, t.score.toFixed(3))),
          h('div', { class: 'tr-mini-pista' }, h('div', { style: { width: `${(t.score / maxS) * 100}%`, background: t.rango === 1 ? COLORES.top : alfa(COLORES.top, 0.5) } }))))),
        h('div', { class: 'etiqueta' }, 'El trozo nº 1 (lo que más pesa para el LLM)'),
        marcarFragmento(t1.texto, frag),
        h('div', { class: 'fila', style: { gap: '6px' } },
          t1.contiene === true ? chip('✔ contiene el dato que responde', 'top') : t1.contiene === false ? chip('✖ no contiene el dato', 'error') : null,
          r.rango_trozo_con_respuesta ? chip(`el trozo con la respuesta quedó en el puesto ${r.rango_trozo_con_respuesta}`, r.rango_trozo_con_respuesta <= r.top.length ? 'top' : 'consulta') : null));
    }

    prediccionViva(pred5, {
      pregunta: 'Busco la misma pregunta con trozos **pequeños** y con trozos **grandes**. ¿Con cuáles crees que el mejor resultado tendrá **más score** (más parecido a la pregunta)?',
      opciones: ['Con los trozos pequeños', 'Con los trozos grandes', 'Casi igual (diferencia menor que 0.02)'],
      textoEspera: 'Troceando, calculando embeddings, creando colecciones temporales en Qdrant…',
      alReiniciar: () => vaciar(res5),
      resolver: async () => {
        p5.ponerEstado('vivo');
        const q = preguntaPorId(selP5.value);
        try {
          const r = await post('/api/trocear_rag/comparar_tamanos', {
            pregunta: q.pregunta, k: 3, debe_contener: q.debe_contener,
            // UNA sola variable cambia: el tamaño. El solapamiento es el mismo (50) en los dos lados.
            configs: [{ tamano: cfg.peq, solapamiento: SOL5 }, { tamano: cfg.gran, solapamiento: SOL5 }],
          }, { senal: ctx.senal });
          const [a, b] = r.resultados;
          const sa = a.top[0]?.score ?? 0;
          const sb = b.top[0]?.score ?? 0;
          const dif = sa - sb;
          const correcta = Math.abs(dif) < 0.02 ? 2 : dif > 0 ? 0 : 1;
          vaciar(res5).append(
            h('div', { class: 'tr-exp-cols' }, columnaResultado(a, 'Pequeños', dif > 0, q.debe_contener), columnaResultado(b, 'Grandes', dif < 0, q.debe_contener)));
          const balanza = h('div', { class: 'tr-balanza' });
          const izq = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Precisión · score del mejor trozo'));
          const der = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Contexto · caracteres que leería el LLM (top-3)'));
          barras(izq, [{ etiqueta: `pequeños (${a.tamano})`, valor: sa, color: COLORES.top }, { etiqueta: `grandes (${b.tamano})`, valor: sb, color: COLORES.top }], { max: 1, lectura: 'barra más larga = el trozo se parece más a la pregunta' });
          barras(der, [{ etiqueta: `pequeños (${a.tamano})`, valor: a.caracteres_contexto, color: COLORES.llm }, { etiqueta: `grandes (${b.tamano})`, valor: b.caracteres_contexto, color: COLORES.llm }], { formato: (v) => `${Math.round(v)}`, lectura: 'más caracteres = más contexto, pero también más texto que no tiene que ver' });
          balanza.append(izq, der);
          res5.append(h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '8px' } }, 'La balanza: contexto vs precisión'), balanza));
          p5.ponerEstado(`${a.n_trozos + b.n_trozos} TROZOS INDEXADOS Y BORRADOS`, 'ok');
          const ganador = dif > 0 ? 'pequeños' : 'grandes';
          const ctxTxt = `Con trozos grandes el LLM recibiría **${b.caracteres_contexto}** caracteres; con pequeños, **${a.caracteres_contexto}**.`;
          let expl;
          if (correcta === 2) expl = `Los dos mejores trozos se parecen casi igual a la pregunta (${sa.toFixed(3)} vs ${sb.toFixed(3)}). Cuando el dato está bien localizado, el tamaño cambia poco el [[coseno|score]]; lo que sí cambia es cuánto texto recibe el LLM. ${ctxTxt}`;
          else if (dif > 0) expl = `Ganaron los **pequeños** (${sa.toFixed(3)} vs ${sb.toFixed(3)}). Un trozo pequeño habla casi solo del tema de la pregunta, así que su [[vector]] se parece más. Un trozo grande mezcla varios temas y su vector queda "promediado". Pero ojo: un trozo muy pequeño puede perder el contexto (¿de qué producto era ese precio?). ${ctxTxt}`;
          else expl = `Ganaron los **grandes** (${sb.toFixed(3)} vs ${sa.toFixed(3)}). Pasa cuando la respuesta necesita contexto: el trozo pequeño quedó cortado (sin el nombre, sin el título) y su vector "no sabe" de qué habla. El grande trae todo junto, aunque con más texto de relleno. ${ctxTxt}`;
          const frase = h('div', {}, conGlosario(expl), h('p', { style: { marginTop: '6px' } }, conGlosario(`Por eso en la práctica se usa algo intermedio (en \`lab_nebula\`: 600 caracteres con 100 de [[solapamiento]]) y se añade el [[encabezado-contextual|encabezado contextual]]. Prueba otras preguntas: a veces ganan los ${ganador === 'pequeños' ? 'grandes' : 'pequeños'}.`)));
          return { correcta, explicacion: frase };
        } catch (e) {
          p5.ponerEstado('ERROR', 'error');
          throw e;
        }
      },
    });

    // A/B con TODAS las preguntas de evaluacion.json (mismo par de tamaños, mismo solapamiento)
    bloqueAB(ab5, ctx, { cfg, solapamiento: SOL5 });

    // ---------------------------------------------------------- 06 encabezado contextual
    const p6 = panel({
      numero: 6, titulo: 'Encabezado contextual: con y sin «Título — Sección»', acento: 'top',
      queVes: 'El MISMO trozo convertido en vector dos veces: solo el cuerpo, y con "Título — Sección" delante. El velocímetro muestra su parecido ([[coseno]]) con la pregunta. Más abajo, una **tercera opción**: que [[gemma3|gemma3:4b]] escriba el contexto de cada trozo.',
      ayuda: 'Un trozo como "- Leche de avena: $400 adicionales." no dice que es de la carta de Nébula Café. Al anteponer "Carta de Nébula Café — Leches vegetales y extras", su [[embedding]] incluye ese contexto. Ayuda sobre todo a trozos cortos que no nombran su tema; si el cuerpo ya lo dice claro, el encabezado puede no cambiar nada o incluso bajar un poco el score.',
    });
    rejilla.append(p6);
    const selP6 = selectorPregunta('e15');
    const tam6 = { v: 200 };
    const ctrl6 = h('div', { class: 'tr-fila-ctrl' }, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta (el documento es el de su respuesta)'), selP6));
    p6.cuerpo.append(ctrl6);
    deslizador(ctrl6, { etiqueta: 'Tamaño de trozo', min: 100, max: 800, paso: 50, valor: tam6.v, formato: (v) => `${v} car.`, alCambiar: (v) => { tam6.v = v; } });
    ctrl6.append(h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario('Estrategia: markdown (la única que pone [[encabezado-contextual|encabezado]]).')));
    const pred6 = h('div', { style: { marginTop: '14px' } });
    const res6 = h('div', { class: 'pila', style: { marginTop: '14px' } });
    p6.cuerpo.append(pred6, res6);

    prediccionViva(pred6, {
      pregunta: 'Tomo el trozo que contiene la respuesta y le pongo delante su «Título — Sección». ¿Qué pasará con su score para la pregunta?',
      opciones: ['Sube', 'Baja', 'Casi igual (cambia menos de 0.01)'],
      textoEspera: 'Calculando los dos vectores de cada trozo…',
      alReiniciar: () => vaciar(res6),
      resolver: async () => {
        p6.ponerEstado('vivo');
        const q = preguntaPorId(selP6.value);
        try {
          const r = await post('/api/trocear_rag/encabezado', {
            pregunta: q.pregunta, fuente: q.fuente, tamano: tam6.v, solapamiento: Math.min(50, tam6.v - 50), debe_contener: q.debe_contener,
          }, { senal: ctx.senal });
          const objetivo = r.indice_respuesta ?? r.mejor_con;
          const t = r.trozos[objetivo];
          const delta = t.delta;
          const correcta = Math.abs(delta) < 0.01 ? 2 : delta > 0 ? 0 : 1;
          const colSin = h('div', { class: 'tr-enc-col' }, h('div', { class: 'etiqueta' }, 'SIN encabezado (solo el cuerpo)'));
          medidor(colSin, t.score_sin, { min: 0, max: 1, etiqueta: 'coseno con la pregunta', zonas: [{ desde: 0, hasta: 0.4, color: COLORES.error, nombre: 'poco parecido' }, { desde: 0.4, hasta: 0.6, color: COLORES.consulta, nombre: 'algo parecido' }, { desde: 0.6, hasta: 1, color: COLORES.top, nombre: 'muy parecido' }] });
          colSin.append(h('div', { class: 'tr-detalle-texto' }, t.cuerpo));
          const colCon = h('div', { class: 'tr-enc-col' }, h('div', { class: 'fila-entre' }, h('span', { class: 'etiqueta' }, 'CON encabezado'), chip(`${delta > 0 ? '+' : ''}${delta.toFixed(3)}`, delta > 0.0099 ? 'top' : delta < -0.0099 ? 'error' : '')));
          medidor(colCon, t.score_con, { min: 0, max: 1, etiqueta: 'coseno con la pregunta', zonas: [{ desde: 0, hasta: 0.4, color: COLORES.error, nombre: 'poco parecido' }, { desde: 0.4, hasta: 0.6, color: COLORES.consulta, nombre: 'algo parecido' }, { desde: 0.6, hasta: 1, color: COLORES.top, nombre: 'muy parecido' }] });
          colCon.append(h('div', { class: 'tr-detalle-texto' }, h('span', { class: 'tr-encabezado' }, t.encabezado), t.cuerpo));
          vaciar(res6).append(h('div', { class: 'tr-enc-cols' }, colSin, colCon));
          // todos los trozos del documento
          const maxS = Math.max(...r.trozos.flatMap((x) => [x.score_sin, x.score_con]), 0.0001);
          const pares = h('div', { class: 'tr-pares' }, r.trozos.map((x) => h('div', { class: 'tr-par', 'data-tip': `${x.encabezado}\n${x.cuerpo.slice(0, 220)}…\n\nsin: ${x.score_sin.toFixed(3)} · con: ${x.score_con.toFixed(3)}` },
            h('span', { class: `nombre ${x.indice === objetivo ? 'objetivo' : ''}` }, `${x.indice === objetivo ? '★ ' : ''}#${x.indice} ${x.seccion}`),
            h('div', { class: 'pistas' },
              h('div', { class: 'pista' }, h('div', { style: { width: `${(x.score_sin / maxS) * 100}%`, background: COLORES.texto3 } })),
              h('div', { class: 'pista' }, h('div', { style: { width: `${(x.score_con / maxS) * 100}%`, background: COLORES.vector } }))),
            h('span', { class: 'delta', style: { color: x.delta > 0.0099 ? COLORES.top : x.delta < -0.0099 ? COLORES.error : COLORES.texto2 } }, `${x.delta > 0 ? '+' : ''}${x.delta.toFixed(3)}`))));
          const cajaPares = h('div', { class: 'caja-info' }, h('div', { class: 'fila-entre', style: { marginBottom: '8px' } },
            h('span', { class: 'etiqueta' }, `Todos los trozos de ${r.fuente} (${r.n})`),
            h('span', { class: 'secundario', style: { fontSize: '12.5px' } }, `suben ${r.suben} de ${r.n} · cambio medio ${r.media_delta > 0 ? '+' : ''}${r.media_delta.toFixed(3)}`)), pares);
          leyenda(cajaPares, [{ color: COLORES.texto3, etiqueta: 'sin encabezado' }, { color: COLORES.vector, etiqueta: 'con encabezado' }, { color: COLORES.top, etiqueta: '★ trozo con la respuesta' }]).style.marginTop = '8px';
          cajaPares.append(lectura('barra de abajo más larga que la de arriba = el encabezado ayudó a ese trozo'));
          res6.append(cajaPares);
          p6.ponerEstado(`${r.n} TROZOS · ${Math.round(r.ms)} ms`, 'ok');
          let expl;
          if (correcta === 0) expl = `Subió de ${t.score_sin.toFixed(3)} a ${t.score_con.toFixed(3)}. El encabezado le dice al modelo **de qué documento y sección** es el trozo, y la pregunta habla de eso: los dos vectores apuntan más en la misma dirección.`;
          else if (correcta === 1) expl = `Bajó de ${t.score_sin.toFixed(3)} a ${t.score_con.toFixed(3)}. Pasa cuando el cuerpo ya era muy explícito: el encabezado añade palabras que la pregunta no usa y "diluye" un poco el vector. Aun así, mira la lista: en otros trozos puede ayudar.`;
          else expl = `Casi no cambió (${t.score_sin.toFixed(3)} → ${t.score_con.toFixed(3)}). El cuerpo ya nombraba su tema, así que el encabezado no aportó información nueva.`;
          return { correcta, explicacion: h('div', {}, conGlosario(expl), h('p', { style: { marginTop: '6px' } }, conGlosario('Prueba otras preguntas y tamaños: el efecto cambia. El [[encabezado-contextual|encabezado]] ayuda sobre todo cuando el cuerpo del trozo **no nombra su tema** (p. ej. una lista de números sin título); cuando ya lo nombra, puede no aportar nada. Por eso se mide con un conjunto de preguntas y no con una sola.'))) };
        } catch (e) {
          p6.ponerEstado('ERROR', 'error');
          throw e;
        }
      },
    });

    // 06 · tercera opción: contexto escrito por gemma3:4b (recuperación contextual)
    const llm6 = h('div', { style: { marginTop: '20px' } });
    p6.cuerpo.append(llm6);
    bloqueContextoLLM(llm6, ctx, { panel: p6, preguntas });

    // ---------------------------------------------------------- 07 … 11 experimentos extra
    panelDilucion(rejilla, ctx, { numero: 7 });
    panelTablas(rejilla, ctx, { numero: 8 });
    panelMapaCalor(rejilla, ctx, { numero: 9 });
    panelEstrategias(rejilla, ctx, { numero: 10 });
    panelPequenoGrande(rejilla, ctx, { numero: 11, preguntas });
  },

  desmontar() {
    anim?.destruir();
    anim = null;
    quitarCss?.();
    quitarCss = null;
  },
};

