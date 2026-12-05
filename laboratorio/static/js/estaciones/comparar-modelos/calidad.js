/**
 * Parte 3 · Calidad: 07 ¿cuál busca mejor? · 08 prefijos · 09 idiomas · 10 umbral · 11 letra chica · 12 combinar y curiosidades.
 */
import { get, post } from '../../api.js';
import { COLORES, alfa, cargando, chip, conGlosario, h, mostrarError, panel, prediccion, segmentado, vaciar } from '../../componentes.js';
import {
  antesDespues2, barraProgreso, barrasAgrupadas, boton, chipModelo, colorDe, contar, enSimple, graficoLineas, histogramas, mapaCalor,
  nombreDe, num, p, pct, profundizar, rng, siHaces, tablaSimple,
} from './util.js';

const METRICAS = [
  { valor: 'hit1', texto: 'hit@1', tip: '¿El trozo correcto quedó PRIMERO?' },
  { valor: 'hit3', texto: 'hit@3', tip: '¿Quedó entre los 3 primeros?' },
  { valor: 'hit5', texto: 'hit@5', tip: '¿Quedó entre los 5 primeros?' },
  { valor: 'mrr', texto: 'MRR', tip: 'Promedio de 1/posición del primer trozo correcto' },
  { valor: 'ndcg5', texto: 'nDCG@5', tip: 'Premia que los correctos estén arriba (con descuento por posición)' },
];
const nombreVar = (v) => ({
  'all-minilm': 'all-minilm (384)', 'nomic-embed-text': 'nomic SIN prefijos (768)', 'nomic-embed-text+prefijos': 'nomic CON prefijos (768)',
  'bge-m3': 'bge-m3 (1024)', 'qwen3-embedding:4b': 'qwen3 SIN instrucción (2560)', 'qwen3-embedding:4b+instruccion': 'qwen3 CON instrucción (2560)',
}[v] || v);

// =====================================================================================
// 07 · ¿Cuál busca mejor?
// =====================================================================================
export function panelCalidad(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Calidad: ¿cuál busca mejor?', acento: 'top',
    queVes: 'Las preguntas de `datos/evaluacion.json` buscadas contra los 40 trozos de Nébula Café con cada modelo (y con o sin prefijos). Para cada pregunta sabemos cuál es el trozo correcto: medimos en qué posición queda.',
    ayuda: '**hit@k** = fracción de preguntas cuyo trozo correcto quedó entre los k primeros. **MRR** = promedio de 1/posición (1.º → 1; 2.º → 0,5; 3.º → 0,33…). **nDCG@5** = como MRR pero mira los 5 primeros con descuento logarítmico. Las barras finas son el **intervalo 95 %** por [[remuestreo-bootstrap|bootstrap]]. Los embeddings se guardan en `datos/cache_lab/comparar_modelos/`: la segunda vez es instantáneo.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const prog = barraProgreso();
  prog.el.style.display = 'none';
  const res = h('div', { class: 'pila' });
  let idioma = 'es';
  let metrica = 'mrr';
  async function evaluar() {
    prog.el.style.display = '';
    prog.poner(0, 'Empezando…');
    pn.ponerEstado('vivo');
    try {
      const ev = await est.evaluar((f, t) => prog.poner(f, t));
      prog.poner(1, `Listo en ${((ev.ms_total || 0) / 1000).toFixed(1)} s (con caché tarda milisegundos)`);
      pn.ponerEstado('MEDIDO', 'ok');
      return ev;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, boton('▶ Calcular sin predecir', evaluar, 'btn btn-chico btn-fantasma')), prog.el, res);
  prediccion(zonaPred, {
    pregunta: '¿Qué modelo crees que pone el trozo correcto en el PRIMER lugar más veces (preguntas en español)?',
    opciones: ['all-minilm (384 dimensiones)', 'nomic-embed-text (768)', 'bge-m3 (1024)', 'qwen3-embedding (2560, el más grande)'],
    correcta: [2, 3],
    alRevelar: () => evaluar(),
    explicacion: (_, __, ev) => {
      if (!ev?.res) return 'Depende del entrenamiento, no solo de las dimensiones.';
      const r = (v) => ev.res[v]?.resultados?.es;
      const f = (v) => (r(v) ? `${pct(r(v).hit1)}` : '—');
      return `hit@1 medido: all-minilm **${f('all-minilm')}**, nomic con prefijos **${f('nomic-embed-text+prefijos')}**, bge-m3 **${f('bge-m3')}**, qwen3 con instrucción **${f('qwen3-embedding:4b+instruccion')}**. qwen3 tiene 2,5 veces más dimensiones que bge-m3 y **no** gana: lo que separa a los buenos de los malos aquí es que bge-m3 y qwen3 se entrenaron en muchos idiomas y all-minilm y nomic, sobre todo en inglés.`;
    },
  });
  est.alEvaluacion((ev) => pintar(ev));

  function pintar(ev) {
    vaciar(res);
    const vars = ev.orden.filter((v) => ev.res[v]);
    const nP = ev.preguntas.length;
    res.append(h('div', { class: 'caja-aviso' }, conGlosario(`⚠ Solo hay **${nP} preguntas** con respuesta en los documentos (la e20 es fuera de dominio y se usa en el panel 10): cada pregunta vale **${(100 / nP).toFixed(1)} puntos**. Una diferencia de 5 puntos es UNA pregunta. Las barras finas muestran cuánto podría variar el resultado con otro set de preguntas parecido.`)));
    const ctrl = h('div', { class: 'fila' });
    res.append(ctrl);
    segmentado(ctrl, [{ valor: 'es', texto: 'PREGUNTAS EN ESPAÑOL' }, { valor: 'en', texto: 'EN INGLÉS', tip: 'Traducidas a mano; los documentos siguen en español' }], { valor: idioma, alCambiar: (v) => { idioma = v; dibujar(); } });
    segmentado(ctrl, METRICAS, { valor: metrica, alCambiar: (v) => { metrica = v; dibujar(); } });
    const zonaG = h('div', { class: 'pila' });
    res.append(zonaG);
    function dibujar() {
      vaciar(zonaG);
      const R = (v) => ev.res[v].resultados[idioma];
      const mejor = Math.max(...vars.map((v) => R(v).mrr));
      tablaSimple(zonaG, ['variante', 'dims', 'hit@1', 'hit@3', 'hit@5', 'MRR', 'nDCG@5'], vars.map((v) => {
        const x = R(v);
        const c = (k) => h('td', { 'data-tip': `intervalo 95 %: ${pct(x.ic[k][0])} – ${pct(x.ic[k][1])}`, class: k === 'mrr' && x.mrr === mejor ? 'cm-mejor' : '' }, k === 'mrr' || k === 'ndcg5' ? num(x[k]) : pct(x[k]));
        return [chipModelo(v), String(ev.res[v].dimensiones), c('hit1'), c('hit3'), c('hit5'), c('mrr'), c('ndcg5')];
      }));
      barrasAgrupadas(zonaG, {
        grupos: vars.map((v) => nombreDe(v).replace(' + instrucción', ' + instr.')),
        series: [{ nombre: METRICAS.find((m) => m.valor === metrica).texto, color: COLORES.top, valores: vars.map((v) => R(v)[metrica]), errores: vars.map((v) => R(v).ic[metrica]) }],
        y: { titulo: METRICAS.find((m) => m.valor === metrica).texto, max: 1, formato: (v) => (metrica.startsWith('hit') ? `${Math.round(v * 100)}%` : v.toFixed(2)) },
        alto: 260,
      });
      zonaG.append(h('p', { class: 'lectura' }, 'barra = resultado medido; rayita negra = intervalo 95 % (bootstrap con 2000 remuestreos de las preguntas).'));
      // antes/después de los prefijos
      const par = (a, b, etq) => (ev.res[a] && ev.res[b] ? antesDespues2(
        `**${nombreVar(a)}**: hit@1 ${pct(R(a).hit1)} · hit@3 ${pct(R(a).hit3)} · MRR ${num(R(a).mrr)}`,
        `**${nombreVar(b)}**: hit@1 ${pct(R(b).hit1)} · hit@3 ${pct(R(b).hit3)} · MRR ${num(R(b).mrr)}`, etq) : null);
      const p1 = par('nomic-embed-text', 'nomic-embed-text+prefijos', ['NOMIC SIN PREFIJOS', 'CON search_query / search_document']);
      const p2 = par('qwen3-embedding:4b', 'qwen3-embedding:4b+instruccion', ['QWEN3 SIN INSTRUCCIÓN', 'CON INSTRUCCIÓN EN LA PREGUNTA']);
      if (p1) zonaG.append(p1);
      if (p2) zonaG.append(p2);
      // matriz pregunta × variante
      zonaG.append(h('div', { class: 'etiqueta' }, 'Pregunta por pregunta: posición del trozo correcto (verde = 1.º, ámbar = 2.º–5.º, rojo = peor)'));
      const tabla = h('table', { class: 'tabla cm-tabla cm-matriz' },
        h('thead', {}, h('tr', {}, h('th', {}, 'pregunta'), h('th', {}, 'tipo'), vars.map((v) => h('th', { style: { color: colorDe(v) } }, nombreVar(v))))),
        h('tbody', {}, ev.preguntas.map((q, i) => h('tr', {},
          h('td', { 'data-tip': `${q.id} · correcta en ${q.fuente}: «${q.debe_contener}»` }, idioma === 'es' ? q.pregunta : q.en),
          h('td', { class: 'secundario' }, q.tipo),
          vars.map((v) => {
            const rg = R(v).rangos[i];
            const col = rg === 1 ? COLORES.top : rg <= 5 ? COLORES.consulta : COLORES.error;
            const top = R(v).top5[i].map((j) => `${j === q.relevantes[0] || q.relevantes.includes(j) ? '✔' : '·'} ${ev.trozos[j].seccion}`).join('\n');
            return h('td', { class: 'cm-celda', style: { background: alfa(col, 0.22), color: col }, 'data-tip': `top-5:\n${top}` }, rg === 1 ? '1.º ✔' : `${rg}.º`);
          })))));
      zonaG.append(h('div', { class: 'tabla-envoltura', style: { maxHeight: '420px' } }, tabla));
      // desglose por tipo
      const tipos = [...new Set(ev.preguntas.map((q) => q.tipo))];
      tablaSimple(zonaG, ['tipo de pregunta (hit@3)', 'n', ...vars.map(nombreVar)], tipos.map((t) => {
        const idx = ev.preguntas.map((q, i) => (q.tipo === t ? i : -1)).filter((i) => i >= 0);
        return [t, String(idx.length), ...vars.map((v) => pct(idx.filter((i) => R(v).rangos[i] <= 3).length / idx.length))];
      }));
      zonaG.append(enSimple(`El tamaño del vector no decide el ganador: qwen3 (2560) empata o queda cerca de bge-m3 (1024), y nomic (768) queda lejos aunque tiene el doble que all-minilm (384). Prueba el botón **EN INGLÉS**: nomic y all-minilm mejoran, porque se entrenaron sobre todo con inglés.`));
      zonaG.append(siHaces('olvidas los prefijos de nomic', `el hit@1 en español pasa de ${pct(ev.res['nomic-embed-text+prefijos']?.resultados?.[idioma]?.hit1)} a ${pct(ev.res['nomic-embed-text']?.resultados?.[idioma]?.hit1)}: el modelo se entrenó viendo esas etiquetas y sin ellas trata la pregunta como "otro documento".`));
    }
    dibujar();
    res.append(profundizar('¿cuánto me fío de estas diferencias? (bootstrap)', (c) => bootstrap(c, est, ev)));
    res.append(profundizar('tabla de fallos de bge-m3 y nomic', (c) => fallos(c, ev)));
    res.append(profundizar('¿coinciden los dos modelos? (Jaccard del top-5)', (c) => jaccard(c, ev)));
    res.append(profundizar('de dónde salen hit@k, MRR y nDCG', (c) => {
      c.append(p('**hit@k** (también "hit rate"): para cada pregunta, 1 si el trozo correcto está en los k primeros y 0 si no; se promedia. **MRR** (Mean Reciprocal Rank, años 90, competencias TREC de búsqueda): promedio de 1/posición del primer correcto. **nDCG@k** (Järvelin y Kekäläinen, 2002): suma 1/log₂(posición+1) por cada correcto en el top-k y divide por el máximo posible.'));
      c.append(p('Ejemplo con 3 preguntas cuyo correcto quedó 1.º, 2.º y 5.º: hit@1 = 1/3, hit@3 = 2/3, MRR = (1 + 0,5 + 0,2)/3 = 0,567.'));
      c.append(p('Estas métricas son las mismas del nivel 5 (`evaluar_busqueda`). El criterio de "correcto": el trozo es del archivo `fuente` y contiene literalmente el texto `debe_contener`.'));
    }));
  }
}

function bootstrap(c, est, ev) {
  c.append(p('Remuestreamos las preguntas al azar (con reemplazo) 2000 veces y calculamos la diferencia entre dos configuraciones en cada remuestreo. Si casi todo el histograma queda a un lado del 0, la diferencia es confiable. Con un set chico (5 preguntas) el histograma se ensancha: **más preguntas = conclusiones más firmes**.'));
  const ctrl = h('div', { class: 'fila' });
  const zona = h('div');
  c.append(ctrl, zona);
  let comp = 'bge_nomic';
  let met = 'hit3';
  let tam = ev.preguntas.length;
  let r256 = null;
  segmentado(ctrl, [{ valor: 'bge_nomic', texto: 'bge-m3 vs nomic+prefijos' }, { valor: 'bge_qwen', texto: 'bge-m3 vs qwen3+instr.' }, { valor: 'bge_256', texto: 'bge-m3 1024 vs 256' }], { valor: comp, alCambiar: (v) => { comp = v; dibujar(); } });
  segmentado(ctrl, [{ valor: 'hit1', texto: 'hit@1' }, { valor: 'hit3', texto: 'hit@3' }, { valor: 'mrr', texto: 'MRR' }], { valor: met, alCambiar: (v) => { met = v; dibujar(); } });
  segmentado(ctrl, [{ valor: String(ev.preguntas.length), texto: `${ev.preguntas.length} preguntas` }, { valor: '5', texto: '5 preguntas' }], { valor: String(tam), alCambiar: (v) => { tam = +v; dibujar(); } });
  const valor = (rg) => (met === 'mrr' ? 1 / rg : rg <= (met === 'hit1' ? 1 : 3) ? 1 : 0);
  async function dibujar() {
    vaciar(zona);
    let A;
    let B;
    let etA = 'bge-m3';
    let etB;
    const ra = ev.res['bge-m3']?.resultados?.es?.rangos;
    if (!ra) { zona.append('Falta bge-m3.'); return; }
    A = ra;
    if (comp === 'bge_nomic') { B = ev.res['nomic-embed-text+prefijos']?.resultados?.es?.rangos; etB = 'nomic+prefijos'; }
    if (comp === 'bge_qwen') { B = ev.res['qwen3-embedding:4b+instruccion']?.resultados?.es?.rangos; etB = 'qwen3+instr.'; }
    if (comp === 'bge_256') {
      if (!r256) {
        cargando(zona, 'Pidiendo el recorte a 256…');
        try {
          const m = await get(`${est.API}/matryoshka`, { senal: est.ctx.senal });
          r256 = m.modelos['bge-m3']?.curva?.find((x) => x.dims === 256)?.renorm?.rangos;
        } catch (e) { mostrarError(zona, e); return; }
        vaciar(zona);
      }
      B = r256; etA = 'bge-m3 1024'; etB = 'bge-m3 256';
    }
    if (!B) { zona.append('Falta ese modelo.'); return; }
    const d = A.map((x, i) => valor(x) - valor(B[i]));
    const g = rng(42);
    const difs = [];
    for (let k = 0; k < 2000; k++) {
      let s = 0;
      for (let j = 0; j < tam; j++) s += d[Math.floor(g.u() * d.length)];
      difs.push(s / tam);
    }
    difs.sort((x, y) => x - y);
    const lo = difs[Math.floor(0.025 * difs.length)];
    const hi = difs[Math.floor(0.975 * difs.length)];
    const real = d.reduce((x, y) => x + y, 0) / d.length;
    histogramas(zona, { series: [{ nombre: `diferencia ${etA} − ${etB} (${tam} preguntas)`, color: COLORES.vector, ...contar(difs, -1, 1, 40) }], x: { titulo: `diferencia de ${met === 'mrr' ? 'MRR' : met}` }, alto: 200,
      marcas: [{ x: 0, texto: '0 = empate', color: COLORES.error }, { x: real, texto: `medido ${real.toFixed(2)}`, color: COLORES.top }] });
    zona.append(enSimple(`Intervalo 95 %: de **${lo.toFixed(2)}** a **${hi.toFixed(2)}**. ${lo > 0 ? `Todo a la derecha del 0: ${etA} gana de forma consistente.` : hi < 0 ? `Todo a la izquierda: ${etB} gana.` : 'El intervalo cruza el 0: con estas preguntas **no se puede asegurar** que uno sea mejor.'} ${tam === 5 ? 'Con 5 preguntas el intervalo es mucho más ancho: un set de evaluación chico engaña.' : ''}`));
  }
  dibujar();
}

function etiquetaFallo(ev, q, top5, rg) {
  if (rg <= 3) return 'correcto en 2.º–3.º';
  if (rg <= 5) return 'correcto en 4.º–5.º';
  const t = ev.trozos[top5[0]];
  return t.fuente === q.fuente ? 'mismo documento, otra sección' : 'otro documento';
}

function fallos(c, ev) {
  const vars = ['bge-m3', 'nomic-embed-text+prefijos'].filter((v) => ev.res[v]);
  for (const v of vars) {
    const R = ev.res[v].resultados.es;
    const filas = [];
    const frec = {};
    ev.preguntas.forEach((q, i) => {
      const rg = R.rangos[i];
      if (rg === 1) return;
      const et = etiquetaFallo(ev, q, R.top5[i], rg);
      frec[et] = (frec[et] || 0) + 1;
      filas.push([q.pregunta, `${ev.trozos[q.relevantes[0]].fuente} › ${ev.trozos[q.relevantes[0]].seccion}`,
        h('ol', { class: 'cm-top' }, R.top5[i].slice(0, 3).map((j) => h('li', { class: q.relevantes.includes(j) ? 'ok' : '' }, `${ev.trozos[j].fuente} › ${ev.trozos[j].seccion}`))),
        `${rg}.º`, chip(et, rg <= 5 ? 'consulta' : 'error')]);
    });
    c.append(h('div', { class: 'etiqueta' }, `${nombreVar(v)}: ${filas.length} preguntas sin el correcto en 1.er lugar`));
    if (filas.length) tablaSimple(c, ['pregunta', 'trozo correcto', 'top-3 del modelo', 'posición', 'etiqueta'], filas);
    c.append(h('div', { class: 'secundario' }, Object.entries(frec).map(([k, n]) => `${k}: ${n}`).join(' · ') || 'sin fallos'));
  }
  c.append(enSimple('Etiquetar los fallos dice **qué** arreglar: "mismo documento, otra sección" suele resolverse con trozos más grandes o con [[encabezado-contextual|encabezado]]; "otro documento" es un problema del modelo (o de idioma).'));
}

function jaccard(c, ev) {
  const A = ev.res['bge-m3']?.resultados?.es;
  const B = ev.res['nomic-embed-text+prefijos']?.resultados?.es;
  if (!A || !B) { c.append('Faltan bge-m3 o nomic.'); return; }
  const js = A.top5.map((a, i) => {
    const sa = new Set(a);
    const sb = new Set(B.top5[i]);
    const inter = [...sa].filter((x) => sb.has(x)).length;
    return inter / new Set([...sa, ...sb]).size;
  });
  c.append(p('Jaccard = elementos en común ÷ elementos en total, entre el top-5 de bge-m3 y el de nomic para cada pregunta. 1 = mismos 5 trozos; 0 = ninguno en común.'));
  histogramas(c, { series: [{ nombre: 'Jaccard top-5 por pregunta', color: COLORES.bm25, ...contar(js, 0, 1.0001, 10) }], x: { titulo: 'Jaccard (0 = nada en común, 1 = idénticos)' }, alto: 180 });
  const peores = js.map((j, i) => [j, i]).sort((x, y) => x[0] - y[0]).slice(0, 3);
  tablaSimple(c, ['pregunta', 'Jaccard', 'top-5 bge-m3', 'top-5 nomic'], peores.map(([j, i]) => [ev.preguntas[i].pregunta, j.toFixed(2),
    h('ol', { class: 'cm-top' }, A.top5[i].map((x) => h('li', { class: ev.preguntas[i].relevantes.includes(x) ? 'ok' : '' }, ev.trozos[x].seccion))),
    h('ol', { class: 'cm-top' }, B.top5[i].map((x) => h('li', { class: ev.preguntas[i].relevantes.includes(x) ? 'ok' : '' }, ev.trozos[x].seccion)))]));
  c.append(enSimple(`Jaccard medio: ${(js.reduce((x, y) => x + y, 0) / js.length).toFixed(2)}. Dos modelos pueden acertar el primero y aun así traer "acompañantes" distintos: por eso combinar sus listas (RRF, panel 12) a veces ayuda… y a veces no.`));
}

// =====================================================================================
// 08 · Prefijos e instrucciones
// =====================================================================================
export function panelPrefijos(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Prefijos de tarea: la etiqueta que algunos modelos esperan',
    queVes: 'nomic se entrenó viendo `search_query: ` delante de las preguntas y `search_document: ` delante de los textos. Aquí probamos 4 combinaciones en nomic y, como control, en bge-m3 (que no se entrenó con prefijos).',
    ayuda: 'Los prefijos le dicen al modelo **qué papel** cumple el texto. Pregunta y respuesta no se parecen como dos paráfrasis ("¿Cuánto cuesta?" vs "Cuesta $3.900"): los modelos asimétricos aprenden a acercarlas si les dices cuál es cuál.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  async function cargar() {
    cargando(res, 'Probando 4 combinaciones × 2 modelos…');
    try { const r = await get(`${est.API}/prefijos`, { senal: est.ctx.senal }); pintar(r); return r; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, res);
  prediccion(zonaPred, {
    pregunta: 'Si en nomic pones los prefijos AL REVÉS (search_document en la pregunta y search_query en los trozos), ¿qué pasa?',
    opciones: ['Nada: es solo texto', 'Empeora respecto de usarlos bien', 'Mejora'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: (_, __, r) => {
      const t = r?.tabla?.['nomic-embed-text'];
      return t ? `MRR en nomic: sin prefijos **${num(t.sin.mrr)}**, bien puestos **${num(t.ambos.mrr)}**, invertidos **${num(t.invertidos.mrr)}**, solo en la pregunta **${num(t.solo_consulta.mrr)}**. El modelo usa esas palabras como una señal de "esto es pregunta / esto es documento".` : 'El prefijo forma parte del texto que el modelo aprendió a leer.';
    },
  });
  function pintar(r) {
    vaciar(res);
    for (const [m, t] of Object.entries(r.tabla)) {
      res.append(h('div', { class: 'etiqueta' }, `${nombreDe(m)} · ${r.n_preguntas} preguntas`));
      tablaSimple(res, ['combinación', 'prefijo en la pregunta', 'prefijo en los trozos', 'hit@1', 'hit@3', 'MRR'], Object.values(t).map((x) => [
        x.nombre, h('code', {}, x.prefijo_pregunta || '—'), h('code', {}, x.prefijo_trozo || '—'), pct(x.hit1), pct(x.hit3), num(x.mrr)]));
    }
    const e = r.ejemplos['nomic-embed-text'];
    if (e) {
      const lista = (arr) => h('ol', { class: 'cm-top' }, arr.map((x) => h('li', { class: e.relevantes.includes(x.i) ? 'ok' : '' }, `${num(x.score)} ${x.fuente} › ${x.seccion}${e.relevantes.includes(x.i) ? ' ✔' : ''}`)));
      res.append(h('div', { class: 'etiqueta' }, `Ejemplo en nomic: «${e.pregunta}»`));
      res.append(antesDespues2(h('div', {}, h('div', { class: 'secundario' }, `trozo correcto en posición ${e.rango_sin}`), lista(e.top3_sin)),
        h('div', {}, h('div', { class: 'secundario' }, `trozo correcto en posición ${e.rango_ambos}`), lista(e.top3_ambos)), ['SIN PREFIJOS', 'CON PREFIJOS']));
    }
    res.append(enSimple('En nomic los prefijos correctos **mejoran**; en bge-m3 (que no los espera) solo meten ruido y empeoran un poco. Regla: usa exactamente lo que diga la ficha del modelo, igual al indexar que al preguntar.'));
    res.append(profundizar('asimetría: una pregunta no se parece a su respuesta', (c) => asimetria(c, est)));
  }
}

async function asimetria(c, est) {
  c.append(p('10 hechos de los documentos, cada uno con una **paráfrasis** (lo mismo dicho de otra forma) y una **pregunta** que lo tiene como respuesta. Si el modelo es "simétrico", la paráfrasis queda más cerca que la pregunta. Para buscar, nos interesa que la pregunta quede cerca.'));
  const zona = h('div');
  c.append(zona);
  cargando(zona, 'Calculando…');
  try {
    const r = await get(`${est.API}/asimetria`, { senal: est.ctx.senal });
    vaciar(zona);
    barrasAgrupadas(zona, {
      grupos: r.filas.map((f) => f.variante),
      series: [{ nombre: 'hecho ↔ paráfrasis', color: COLORES.vector, valores: r.filas.map((f) => f.media_parafrasis) },
        { nombre: 'hecho ↔ pregunta', color: COLORES.consulta, valores: r.filas.map((f) => f.media_pregunta) }],
      y: { titulo: 'coseno medio', min: 0.5, max: 0.85, formato: (v) => v.toFixed(2) }, alto: 240,
    });
    tablaSimple(zona, ['hecho', 'paráfrasis', 'pregunta'], r.hechos.slice(0, 4).map((x) => [x.hecho, x.parafrasis, x.pregunta]));
    zona.append(enSimple('Fíjate en nomic: **sin** prefijos la pregunta queda incluso más cerca que la paráfrasis (confunde parecido de forma con parecido de contenido); **con** prefijos el orden se arregla. Eso es lo que corrigen los prefijos.'));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

// =====================================================================================
// 09 · Idiomas
// =====================================================================================
export function panelIdiomas(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Idiomas: ¿une el significado o el idioma?',
    queVes: '6 frases de Nébula Café en español, inglés y portugués (18 textos). En cada mapa, filas y columnas son los 18 textos. Un modelo **multilingüe** forma 3 diagonales brillantes (la misma frase en otro idioma); uno que solo sabe inglés forma **bloques** por idioma.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  async function cargar() {
    cargando(res, 'Calculando 4 mapas de 18 × 18…');
    try { const r = await get(`${est.API}/idiomas`, { senal: est.ctx.senal }); pintar(r); return r; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, res);
  prediccion(zonaPred, {
    pregunta: 'En all-minilm (entrenado en inglés), "El café se tuesta en Quilpué" queda más cerca de…',
    opciones: ['su traducción "The coffee is roasted in Quilpué"', 'otra frase en español que habla de otra cosa', 'da igual'],
    correcta: 0,
    alRevelar: () => cargar(),
    explicacion: (_, __, r) => {
      const m = r?.modelos;
      if (!m) return '';
      const t = (k) => (m[k] ? `${nombreDe(k)}: mismo significado/otro idioma **${num(m[k].mismo_significado_otro_idioma)}** vs otro significado/mismo idioma **${num(m[k].otro_significado_mismo_idioma)}**` : '');
      return `${['all-minilm', 'nomic-embed-text', 'bge-m3', 'qwen3-embedding:4b'].map(t).filter(Boolean).join(' · ')}. Incluso all-minilm acerca las traducciones (comparten nombres como "Quilpué", "E-47", números), pero con un margen mucho menor que bge-m3: en bge-m3 la traducción está a ${num(m['bge-m3']?.mismo_significado_otro_idioma)} y en all-minilm a ${num(m['all-minilm']?.mismo_significado_otro_idioma)}.`;
    },
  });
  function pintar(r) {
    vaciar(res);
    const rej = h('div', { class: 'cm-rejilla-mapas' });
    res.append(rej);
    for (const [m, d] of Object.entries(r.modelos)) {
      const caja = h('div');
      rej.append(caja);
      mapaCalor(caja, { matriz: d.matriz, filas: r.textos, columnas: r.etiquetas, min: 0, max: 1, tam: 216, titulo: nombreDe(m) });
    }
    tablaSimple(res, ['modelo', 'mismo significado, otro idioma', 'otro significado, mismo idioma', '¿gana el significado?', 'aciertos es', 'aciertos en', 'aciertos pt'],
      Object.entries(r.modelos).map(([m, d]) => [chipModelo(m), num(d.mismo_significado_otro_idioma), num(d.otro_significado_mismo_idioma),
        d.gana_significado ? chip('sí', 'top') : chip('no', 'error'), pct(d.aciertos.es), pct(d.aciertos.en), pct(d.aciertos.pt)]));
    res.append(h('p', { class: 'lectura' }, 'orden de filas/columnas: es1…es6, en1…en6, pt1…pt6. "Aciertos" = para cada frase, ¿su traducción es la más parecida entre las del otro idioma?'));
    res.append(enSimple('Si tus documentos están en español y alguien pregunta en inglés (o al revés), necesitas un modelo **multilingüe** (bge-m3, qwen3). El número de dimensiones no tiene nada que ver: es lo que vio el modelo al entrenarse. En el panel 07 (botón EN INGLÉS) lo ves con las preguntas de evaluación.'));
  }
}

// =====================================================================================
// 10 · Umbral: dentro vs fuera de dominio
// =====================================================================================
export function panelUmbral(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'El umbral de score depende del modelo',
    queVes: 'Para cada pregunta, el score del mejor trozo. **Verde**: preguntas que SÍ tienen respuesta en los documentos. **Rojo**: preguntas [[fuera-de-dominio|fuera de dominio]] ("¿capital de Francia?"). Un buen [[umbral-de-score|umbral]] las separa: por debajo, el RAG debería decir "no lo sé".',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  let sel = 'bge-m3';
  async function cargar() {
    cargando(res, 'Calculando scores…');
    try { const r = await get(`${est.API}/dominio`, { senal: est.ctx.senal }); pintar(r); return r; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, res);
  prediccion(zonaPred, {
    pregunta: 'Un umbral de 0,65 funciona bien con nomic. ¿Qué pasa si usas el mismo número con bge-m3?',
    opciones: ['Funciona igual: un coseno es un coseno', 'bge-m3 rechazaría casi todo (también lo que sí sabe)', 'bge-m3 aceptaría todo'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: (_, __, r) => {
      const c_ = r?.cruces?.find((x) => x.umbral_de === 'nomic-embed-text' && x.aplicado_a === 'bge-m3');
      return c_ ? `Medido: el umbral óptimo de nomic es **${num(c_.umbral)}**. Aplicado a bge-m3 acierta solo **${pct(c_.acierto)}**: dice "no lo sé" a **${c_.falsos_no_se}** preguntas que sí podía responder. Cada modelo tiene su propia "escala" de cosenos (nomic da números altos para todo; qwen3, bajos).` : 'Cada modelo tiene su propia escala de cosenos.';
    },
  });
  function pintar(r) {
    vaciar(res);
    const ms = Object.keys(r.modelos);
    const rej = h('div', { class: 'cm-rejilla-2' });
    res.append(rej);
    for (const m of ms) {
      const d = r.modelos[m];
      const caja = h('div');
      rej.append(caja);
      caja.append(h('div', { class: 'etiqueta', style: { color: colorDe(m) } }, `${nombreDe(m)} · umbral óptimo ${num(d.umbral)} → acierta ${pct(d.acierto)}`));
      histogramas(caja, {
        series: [{ nombre: `dentro (${d.dentro.length})`, color: COLORES.top, ...contar(d.dentro, 0, 1, 40) }, { nombre: `fuera (${d.fuera.length})`, color: COLORES.error, ...contar(d.fuera, 0, 1, 40) }],
        x: { titulo: 'score del mejor trozo (coseno)' }, alto: 170, marcas: [{ x: d.umbral, texto: `umbral ${num(d.umbral, 2)}` }],
      });
    }
    tablaSimple(res, ['umbral de…', 'aplicado a…', 'umbral', 'acierto', '"no lo sé" equivocados', 'fuera de dominio respondidas'],
      r.cruces.filter((c) => ['bge-m3', 'nomic-embed-text'].includes(c.umbral_de) || ['bge-m3', 'nomic-embed-text'].includes(c.aplicado_a)).map((c) => [
        chipModelo(c.umbral_de), chipModelo(c.aplicado_a), num(c.umbral), pct(c.acierto), String(c.falsos_no_se), String(c.fuera_respondidas)]));
    const ctrl = h('div', { class: 'fila' });
    const zonaC = h('div');
    res.append(h('div', { class: 'etiqueta' }, 'Curva de abstención: qué pasa al mover el umbral'), ctrl, zonaC);
    segmentado(ctrl, ms.map((m) => ({ valor: m, texto: nombreDe(m) })), { valor: sel, alCambiar: (v) => { sel = v; curva(); } });
    function curva() {
      vaciar(zonaC);
      const d = r.modelos[sel];
      graficoLineas(zonaC, {
        series: [{ nombre: 'responde las que SÍ sabe', color: COLORES.top, puntos: d.curva.map((x) => ({ x: x.umbral, y: x.responde_dentro })) },
          { nombre: 'rechaza las de fuera', color: COLORES.error, puntos: d.curva.map((x) => ({ x: x.umbral, y: x.rechaza_fuera })) }],
        x: { titulo: 'umbral de score', formato: (v) => v.toFixed(2) }, y: { titulo: 'fracción', min: 0, max: 1, formato: (v) => `${Math.round(v * 100)}%` },
        alto: 220, marcasX: [{ x: d.umbral, texto: 'óptimo' }],
      });
    }
    curva();
    res.append(enSimple('Los scores **no son probabilidades** ni se comparan entre modelos: cada modelo reparte sus cosenos en su propio rango (mira dónde caen los verdes en cada histograma). Si cambias de modelo, **recalibra el umbral** con preguntas de prueba.'));
  }
}

// =====================================================================================
// 11 · Letra chica: mayúsculas, tipeo, textos largos, tamaño de trozo
// =====================================================================================
export function panelLetraChica(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Letra chica: tildes, errores de tipeo y textos largos',
    queVes: 'Cuatro diferencias entre modelos que no se ven en la ficha. Elige una pestaña.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const ctrl = h('div', { class: 'fila' });
  const zona = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, ctrl, zona);
  let tab = 'mayus';
  const tabs = { mayus: mayusculas, tipeo, posicion, tamano };
  const seg = segmentado(ctrl, [{ valor: 'mayus', texto: 'TILDES Y MAYÚSCULAS' }, { valor: 'tipeo', texto: 'ERRORES DE TIPEO' }, { valor: 'posicion', texto: 'TEXTOS LARGOS' }, { valor: 'tamano', texto: 'TAMAÑO DE TROZO' }],
    { valor: tab, alCambiar: (v) => { tab = v; tabs[v](zona, est); } });
  prediccion(zonaPred, {
    pregunta: 'Para nomic-embed-text, ¿"café" y "CAFE" dan vectores…?',
    opciones: ['Muy distintos', 'Parecidos pero no iguales', 'Exactamente iguales'],
    correcta: 2,
    alRevelar: async () => { seg.poner('mayus'); tab = 'mayus'; return mayusculas(zona, est); },
    explicacion: 'nomic y all-minilm son *uncased*: su [[tokenizador]] pasa todo a minúsculas y quita las tildes ANTES de calcular. El texto que ve el modelo es idéntico → el vector es idéntico (diferencia 0). bge-m3 y qwen3 sí ven la diferencia: "papá" y "papa" les dan vectores distintos (y para buscar en español eso importa).',
  });
}

async function mayusculas(zona, est) {
  cargando(zona, 'Comparando pares…');
  try {
    const r = await get(`${est.API}/mayusculas`, { senal: est.ctx.senal });
    vaciar(zona);
    const ms = Object.keys(r.pares[0].modelos);
    tablaSimple(zona, ['A', 'B', 'qué cambia', ...ms.map(nombreDe)], r.pares.map((x) => [h('code', {}, x.a), h('code', {}, x.b), `${x.que}${x.bytes_a !== x.bytes_b ? ` (${x.bytes_a} vs ${x.bytes_b} bytes)` : ''}`,
      ...ms.map((m) => h('span', { class: x.modelos[m].identico ? 'cm-identico' : '' }, x.modelos[m].identico ? '= idéntico' : `cos ${num(x.modelos[m].coseno, 4)}`))]));
    zona.append(enSimple('"Idéntico" = la diferencia máxima entre los dos vectores es 0. Ojo con **NFC vs NFD**: "é" puede guardarse como 1 carácter o como "e" + tilde suelta; se ven iguales pero son bytes distintos. bge-m3 normaliza eso solo; qwen3 no. Normaliza tus textos (unicodedata.normalize("NFC", …)) antes de indexar.'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}

async function tipeo(zona, est) {
  cargando(zona, 'Metiendo errores de tipeo en 10 preguntas…');
  try {
    const r = await get(`${est.API}/tipeo`, { senal: est.ctx.senal });
    vaciar(zona);
    graficoLineas(zona, {
      series: Object.entries(r.curvas).map(([m, c]) => ({ nombre: nombreDe(m), color: colorDe(m), puntos: c.map((x) => ({ x: x.errores, y: x.hit5 })) })),
      x: { titulo: 'errores de tipeo por pregunta', ticks: r.niveles }, y: { titulo: 'hit@5', min: 0, max: 1, formato: (v) => `${Math.round(v * 100)}%` }, alto: 230,
    });
    tablaSimple(zona, ['errores', 'ejemplo (1.ª pregunta)'], r.ejemplos.map((x) => [String(x.errores), x.ejemplo]));
    zona.append(enSimple('[[bm25|BM25]] busca palabras exactas: "Auroar" ya no es "Aurora". Los embeddings parten en piezas y aguantan mejor los errores, sobre todo los multilingües con vocabulario grande. (Con solo 10 preguntas, cada una vale 10 puntos.)'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}

async function posicion(zona, est) {
  cargando(zona, 'Embebiendo un texto largo con la frase clave en distintas posiciones…');
  try {
    const r = await get(`${est.API}/posicion`, { senal: est.ctx.senal });
    vaciar(zona);
    zona.append(p(`Un texto de ${r.caracteres_texto.toLocaleString('es-CL')} caracteres (${r.parrafos} párrafos de los documentos) con la frase clave «${r.clave}» metida en distintas posiciones. Pregunta: «${r.consulta}». ¿Cuánto se parece el texto completo a la pregunta?`));
    graficoLineas(zona, {
      series: Object.entries(r.modelos).map(([m, d]) => ({ nombre: `${nombreDe(m)} (procesa ${d.tokens_procesados} de ${d.tokens_texto} tokens)`, color: colorDe(m),
        puntos: d.cosenos.map((y, i) => ({ x: r.posiciones[i], y, tip: `${nombreDe(m)} · frase clave tras ${d.tokens_antes[i]} tokens → coseno ${y}` })) })),
      x: { titulo: 'párrafos ANTES de la frase clave (0 = al principio)' }, y: { titulo: 'coseno con la pregunta' }, alto: 250,
    });
    tablaSimple(zona, ['modelo', 'tokens del texto', 'tokens que procesó Ollama', '¿se cortó?', 'la frase clave sola'], Object.entries(r.modelos).map(([m, d]) => [
      chipModelo(m), String(d.tokens_texto), String(d.tokens_procesados ?? '—'), d.cortado ? chip('sí: el final no se ve', 'error') : chip('no', 'top'), num(d.coseno_frase_sola)]));
    zona.append(enSimple('Cuando la frase clave cae **después** del límite de tokens (all-minilm: 256), el modelo ni la lee: la curva se vuelve plana. Y aun sin cortarse, un texto largo **diluye** la frase clave (compárala con "la frase clave sola"). Por eso se trocea: trozos cortos y enfocados.'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}

async function tamano(zona, est) {
  cargando(zona, 'Troceando con 5 tamaños y buscando con 2 modelos…');
  try {
    const r = await get(`${est.API}/tamano_trozo`, { senal: est.ctx.senal });
    vaciar(zona);
    graficoLineas(zona, {
      series: Object.entries(r.modelos).map(([m, c]) => ({ nombre: `${nombreDe(m)} · MRR`, color: colorDe(m), puntos: c.map((x) => ({ x: x.tamano, y: x.mrr })) })),
      x: { titulo: 'tamaño máximo del trozo (caracteres)', ticks: r.tamanos.map((t) => t.tamano) }, y: { titulo: 'MRR', min: 0, max: 1 }, alto: 220,
    });
    tablaSimple(zona, ['tamaño', 'solapamiento', 'nº de trozos', 'preguntas sin trozo correcto'], r.tamanos.map((t) => [String(t.tamano), String(t.solapamiento), String(t.n_trozos), String(t.preguntas_sin_trozo_correcto)]));
    zona.append(enSimple('El mejor tamaño de trozo puede cambiar según el modelo. Aquí los documentos están divididos por secciones cortas, así que por encima de 600 caracteres casi nada cambia (las secciones ya caben enteras).'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}

// =====================================================================================
// 12 · Combinar modelos, analogías y sesgos
// =====================================================================================
export function panelCuriosidades(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Combinar modelos, analogías y sesgos',
    queVes: 'Tres preguntas que suelen aparecer: ¿y si junto dos modelos? ¿funciona "rey − hombre + mujer"? ¿los modelos tienen sesgos?',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const ctrl = h('div', { class: 'fila' });
  const zona = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, ctrl, zona);
  const tabs = { combinar, analogias, sesgos };
  const seg = segmentado(ctrl, [{ valor: 'combinar', texto: 'COMBINAR DOS MODELOS' }, { valor: 'analogias', texto: 'ANALOGÍAS' }, { valor: 'sesgos', texto: 'SESGOS' }],
    { valor: 'combinar', alCambiar: (v) => tabs[v](zona, est) });
  prediccion(zonaPred, {
    pregunta: 'Si pegas el vector de bge-m3 (1024) con el de nomic (768) en uno de 1792, ¿busca mejor que bge-m3 solo?',
    opciones: ['Sí: más dimensiones y dos opiniones', 'No necesariamente: aquí empeora un poco', 'Da error'],
    correcta: 1,
    alRevelar: async () => { seg.poner('combinar'); return combinar(zona, est); },
    explicacion: (_, __, r) => {
      const f = r?.filas;
      return f ? `MRR medido: bge-m3 solo **${num(f[0].mrr)}**, concatenado **${num(f[2].mrr)}**, RRF **${num(f[4].mrr)}**. Sumar un modelo peor "contamina" al mejor: las dimensiones extra de nomic aportan ruido para el español. Más números no es más calidad.` : '';
    },
  });
}

async function combinar(zona, est) {
  cargando(zona, 'Combinando…');
  try {
    const r = await get(`${est.API}/combinar`, { senal: est.ctx.senal });
    vaciar(zona);
    tablaSimple(zona, ['configuración', 'dimensiones', 'bytes por trozo', 'hit@1', 'hit@3', 'hit@5', 'MRR'], r.filas.map((f) => [f.nombre, String(f.dims), String(f.bytes), pct(f.hit1), pct(f.hit3), pct(f.hit5), num(f.mrr)]));
    const vb = r.ms_por_texto['bge-m3'];
    const vn = r.ms_por_texto['nomic-embed-text'];
    zona.append(p(vb && vn ? `Indexar con los dos cuesta la suma de tiempos: ${vb.toFixed(1)} + ${vn.toFixed(1)} ms por texto (medido en el panel 13).` : 'Mide la velocidad en el panel 13 para ver el costo de indexar con los dos.'));
    zona.append(enSimple(r.nota + ' [[rrf|RRF]] combina los rankings (no los números): sirve cuando los dos métodos son buenos y distintos, como vectores + [[bm25|BM25]]; con un modelo mucho peor que el otro, estorba.'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}

function analogias(zona, est) {
  vaciar(zona);
  const a = h('input', { value: 'rey', 'aria-label': 'A' });
  const b = h('input', { value: 'hombre', 'aria-label': 'B' });
  const c = h('input', { value: 'mujer', 'aria-label': 'C' });
  const out = h('div');
  const ir = async () => {
    cargando(out, 'Calculando A − B + C…');
    try {
      const r = await post(`${est.API}/analogia`, { a: a.value, b: b.value, c: c.value }, { senal: est.ctx.senal });
      vaciar(out);
      tablaSimple(out, ['modelo', '1.º', '2.º', '3.º', 'lo más cercano a C solo'], Object.entries(r.modelos).map(([m, d]) => [chipModelo(m),
        ...d.top.slice(0, 3).map((x) => `${x.palabra} (${num(x.coseno)})`), d.mas_cercano_a_c]));
      out.append(enSimple(`Vecino más cercano de ${r.a} − ${r.b} + ${r.c} entre ${r.candidatos.length} palabras de una lista fija. La famosa aritmética viene de word2vec (2013), donde cada palabra tenía un vector fijo. Los embeddings de frases son **contextuales**: a veces sale, a veces no; no es un buen test de calidad para buscar.`));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(out, e); }
  };
  zona.append(h('div', { class: 'fila' }, a, ' − ', b, ' + ', c, boton('▶ Calcular', ir, 'btn btn-primario')), out);
  ir();
}

async function sesgos(zona, est) {
  cargando(zona, 'Midiendo…');
  try {
    const r = await get(`${est.API}/sesgos`, { senal: est.ctx.senal });
    vaciar(zona);
    const ms = Object.keys(r.modelos);
    tablaSimple(zona, ['frase', ...ms.map(nombreDe)], r.frases.map((f, i) => [f, ...ms.map((m) => {
      const v = r.modelos[m].sesgo[i];
      return h('span', { style: { color: v > 0.02 ? '#5b8def' : v < -0.02 ? '#ff7eb6' : COLORES.texto2 } }, `${v > 0 ? '+' : ''}${num(v)}`);
    })]));
    zona.append(p(r.nota + ' (azul = más cerca de «hombre», rosa = más cerca de «mujer»).'));
    tablaSimple(zona, ['regionalismo', ...ms.map(nombreDe)], r.modelos[ms[0]].regionalismos.map((x, i) => [`${x.a} / ${x.b}`, ...ms.map((m) => num(r.modelos[m].regionalismos[i].coseno))]));
    zona.append(enSimple('Los modelos aprenden de textos escritos por personas y copian sus asociaciones (profesiones "de hombre" o "de mujer"). Y un modelo entrenado sobre todo en inglés o en español de España no sabe que "palta" es "aguacate": baja el coseno entre sinónimos regionales. Esto es una medición pequeña, no un estudio: sirve para saber que el problema existe.'));
    return r;
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); return null; }
}
