/**
 * Panel 14 · Los mandos de BM25: k1 y b (N5.21)  ·  Panel 15 · Errores de tipeo: vectorial vs BM25 (N5.22).
 * El 14 recalcula BM25 EN EL NAVEGADOR con las frecuencias que da POST /api/mapa/bm25_stats (y comprueba que su cuenta
 * coincide con rank_bm25). El 15 usa POST /api/mapa/tipeo y GET /api/mapa/tipeo_curva.
 */
import { get, post } from '../../api.js';
import {
  COLORES, antesMedioDespues, conGlosario, deslizador, formatear, h, mostrarError, prediccion, segmentado, tabla, vaciar,
} from '../../componentes.js';
import { cifra, graficoLineas, muestra, nombreFuente, panelProfundizar, pct, recortar } from './util.js';

const DEFECTO = { k1: 1.5, b: 0.75 };
const REJILLA_K1 = [0.5, 1.2, 2];
const REJILLA_B = [0, 0.75, 1];

/** BM25 de rank_bm25.BM25Okapi: Σ_palabras IDF · tf·(k1+1) / (tf + k1·(1 − b + b·largo/largo_medio)). */
export function puntuar(st, q, k1, b) {
  const idf = new Map(q.terminos.map((t, j) => [t.t, [t.idf, j]]));
  return st.largos.map((largo, i) => {
    let s = 0;
    for (const w of q.tokens) {
      const [v, j] = idf.get(w);
      const f = q.tf[i][j];
      if (!f) continue;
      s += v * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * largo) / st.largo_medio)));
    }
    return s;
  });
}
const ordenar = (scores) => scores.map((s, i) => [s, i]).sort((a, c) => c[0] - a[0]).map(([, i]) => i);
function hitK(st, k1, b, k = 3) {
  let hits = 0;
  for (const e of st.evaluacion) {
    const top = ordenar(puntuar(st, e, k1, b)).slice(0, k);
    if (top.some((i) => e.relevantes.includes(i))) hits++;
  }
  return hits / st.evaluacion.length;
}
function largoMedioTop(st, k1, b, k = 5) {
  let s = 0;
  for (const e of st.evaluacion) s += ordenar(puntuar(st, e, k1, b)).slice(0, k).reduce((a, i) => a + st.largos[i], 0) / k;
  return s / st.evaluacion.length;
}

// =============================================================================================
// 14 · k1 y b
// =============================================================================================
export function panelBm25(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 14, titulo: 'Los mandos de BM25: k1 y b', nivel: 'nivel 5', acento: 'bm25', amplia: 'panel 06 (vectorial vs BM25)',
    queVes: 'La fórmula de [[bm25|BM25]] tiene dos perillas. **k1** decide cuánto premia repetir una palabra; **b** decide cuánto castiga que un trozo sea largo. Muévelas y el ranking se recalcula en vivo, aquí mismo, con la cuenta a la vista.',
    ayuda: 'Para cada palabra de la pregunta: `IDF × tf·(k1+1) / (tf + k1·(1 − b + b·largo/largo_medio))`, y se suman. **IDF** = lo rara que es la palabra en los 40 trozos (`log((N − n + 0,5)/(n + 0,5))`; si sale negativo, rank_bm25 lo sustituye por 0,25 × el IDF medio). **tf** = cuántas veces aparece en el trozo. **k1** = saturación: con k1 = 0 da igual si la palabra aparece 1 o 10 veces; con k1 alto, repetir cuenta mucho. **b** = normalización por largo: con b = 0 no importa el largo; con b = 1 un trozo el doble de largo que la media necesita el doble de apariciones. El laboratorio usa los valores por defecto de `rank_bm25.BM25Okapi`: k1 = 1,5 y b = 0,75. También puedes cambiar la tokenización: quitar [[palabras-vacias|palabras vacías]] o conservar las tildes.',
    resumen: 'BM25 no es magia: es una fórmula con dos perillas, **k1** y **b**. Muévelas y mira cómo cambian las posiciones, con la cuenta de cada palabra.',
    montar: (zona, p) => montarBm25(zona, p, M),
  });
}

async function montarBm25(zona, p, M) {
  const S = { pregunta: M.cmp()?.pregunta || 'error E-47 de la máquina', k1: DEFECTO.k1, b: DEFECTO.b, quitarTildes: true, quitarVacias: false, st: null };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  async function cargar() {
    p.ponerEstado('vivo');
    S.st = await post('/api/mapa/bm25_stats', { pregunta: S.pregunta, quitar_tildes: S.quitarTildes, quitar_vacias: S.quitarVacias }, { senal: M.ctx.senal });
    p.ponerEstado(`${Math.round(S.st.ms)} ms`, 'ok');
  }
  prediccion(contPred, {
    titulo: 'Antes de tocar las perillas: ¿qué crees?',
    pregunta: 'Pones **b = 0**: BM25 deja de castigar que un trozo sea largo. En las 19 preguntas de evaluación, ¿qué trozos tienden a subir al top-5?',
    opciones: ['Los trozos largos', 'Los trozos cortos', 'Ninguno: b no cambia nada'],
    correcta: 0,
    alRevelar: async () => {
      await cargar();
      contExp.classList.remove('mx-oculto-hasta-predecir');
      construir();
      return { con: largoMedioTop(S.st, DEFECTO.k1, DEFECTO.b), sin: largoMedioTop(S.st, DEFECTO.k1, 0), medio: S.st.largo_medio };
    },
    explicacion: (_e, _a, r) => {
      if (!r?.con) return `No pude calcularlo: ${r?.message || ''}`;
      return conGlosario(`Medido: el largo medio de los 5 primeros pasa de **${formatear(r.con, 1)}** palabras (b = 0,75) a **${formatear(r.sin, 1)}** (b = 0); la media de los 40 trozos es ${formatear(r.medio, 1)}. ${r.sin > r.con ? 'Suben los largos' : 'Esta vez casi no cambia'}: un trozo largo tiene más palabras, así que más posibilidades de contener las de la pregunta; b existe para compensarlo. Con b = 1 la compensación es total.`);
    },
  });

  let fases; let cifras; let tablaRej; let contSat; let chipVerif;
  function construir() {
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const input = h('input', { type: 'search', class: 'campo-consulta', value: S.pregunta, 'aria-label': 'Pregunta para BM25' });
    const btn = h('button', { class: 'btn btn-consulta btn-chico', type: 'button' }, 'CALCULAR ▶');
    const lanzar = async () => {
      const q = input.value.trim();
      if (!q) return;
      S.pregunta = q;
      try { await cargar(); if (M.vivo()) pintar(); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) mostrarError(fases.despues, e); }
    };
    btn.onclick = lanzar;
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') lanzar(); });
    const btn06 = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↺ PREGUNTA DEL PANEL 06');
    btn06.onclick = () => { const c = M.cmp(); if (c) { input.value = c.pregunta; lanzar(); } else M.ctx.toast('Primero compara una pregunta en el panel 06.', { tipo: 'aviso' }); };
    ctrl.append(h('div', { class: 'modos-libre', style: { flex: 2, minWidth: '260px' } }, input, btn), btn06);
    const ctrl2 = h('div', { class: 'mx-controles' });
    contExp.append(ctrl2);
    const ck1 = h('div', { style: { minWidth: '200px', flex: 1 } });
    const dk1 = deslizador(ck1, { etiqueta: 'k1 · cuánto premia repetir', min: 0, max: 3, paso: 0.1, valor: S.k1, formato: (v) => `k1 = ${formatear(v, 1)}`, alCambiar: (v) => { S.k1 = v; pintar(); } });
    const cb = h('div', { style: { minWidth: '200px', flex: 1 } });
    const db = deslizador(cb, { etiqueta: 'b · cuánto castiga el largo', min: 0, max: 1, paso: 0.05, valor: S.b, formato: (v) => `b = ${formatear(v, 2)}`, alCambiar: (v) => { S.b = v; pintar(); } });
    const btnRes = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '⟲ VALORES POR DEFECTO');
    btnRes.onclick = () => { S.k1 = DEFECTO.k1; S.b = DEFECTO.b; dk1.poner(S.k1); db.poner(S.b); pintar(); };
    const cTok = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'tokenización'));
    const t1 = h('label', { class: 'mx-check' }, h('input', { type: 'checkbox', onchange: (e) => { S.quitarVacias = e.target.checked; lanzar(); } }), conGlosario('quitar [[palabras-vacias|palabras vacías]]'));
    const t2 = h('label', { class: 'mx-check' }, h('input', { type: 'checkbox', onchange: (e) => { S.quitarTildes = !e.target.checked; lanzar(); } }), 'conservar las tildes');
    cTok.append(t1, t2);
    ctrl2.append(ck1, cb, btnRes, cTok);

    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · k1 = 1,5 · b = 0,75 (por defecto)', 'LO DEL MEDIO · la cuenta del #1', 'DESPUÉS · con tus perillas'] });
    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    const izq = h('div', { class: 'pila' });
    const der = h('div', { class: 'pila' });
    grid.append(izq, der);
    cifras = h('div', { class: 'mx-cifras' });
    chipVerif = h('div', { class: 'secundario', style: { fontSize: '12px' } });
    izq.append(cifras, chipVerif);
    contSat = h('div');
    izq.append(h('div', { class: 'etiqueta' }, 'saturación: cuánto aporta una palabra según cuántas veces aparece (trozo de largo medio)'), contSat);
    der.append(h('div', { class: 'etiqueta' }, conGlosario('[[hit-rate|hit@3]] de las 19 preguntas de evaluación para cada combinación')));
    tablaRej = tabla(der, [{ clave: 'k1', titulo: 'k1 \\ b', formato: (v) => h('b', {}, formatear(v, 1)) }, ...REJILLA_B.map((b) => ({ clave: `b${b}`, titulo: `b = ${formatear(b, 2)}`, clase: 'num' }))], []);
    der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'cada celda = % de preguntas con el trozo correcto entre los 3 primeros · en este corpus pequeño (40 trozos cortos) las perillas cambian poco: en corpus grandes y con trozos de largos muy distintos importan más'));
    pintar();
  }

  function pintar() {
    const st = S.st;
    const q = st.pregunta;
    const antes = puntuar(st, q, DEFECTO.k1, DEFECTO.b);
    const ahora = puntuar(st, q, S.k1, S.b);
    const oA = ordenar(antes); const oD = ordenar(ahora);
    const posA = new Map(oA.map((i, r) => [i, r + 1]));
    const pts = M.datos.puntos;
    const lista = (orden, scores, conFlecha) => h('ol', { class: 'mx-lista' }, orden.slice(0, 8).map((i, r) => {
      const pt = pts[i];
      const d = posA.get(i) - (r + 1);
      return h('li', { 'data-tip': `${nombreFuente(pt.fuente)} › ${pt.seccion}\n${st.largos[i]} palabras (media ${formatear(st.largo_medio, 1)})`, onclick: () => M.mostrarDetalle(pt.id, { desplazar: true }) },
        h('span', { class: 'p' }, `#${r + 1}`), muestra(pt.fuente_indice), h('span', { class: 'e' }, recortar(pt.seccion, 26)),
        conFlecha && d ? h('span', { class: `mx-mov ${d > 0 ? 'sube' : 'baja'}` }, d > 0 ? `↑${d}` : `↓${-d}`) : null,
        h('span', { class: 's' }, formatear(scores[i], 2)));
    }));
    vaciar(fases.antes).append(lista(oA, antes, false));
    vaciar(fases.despues).append(lista(oD, ahora, true));
    const i1 = oD[0];
    const filas = q.terminos.map((t, j) => {
      const f = q.tf[i1][j];
      const veces = q.tokens.filter((w) => w === t.t).length;
      const aporte = f ? veces * t.idf * ((f * (S.k1 + 1)) / (f + S.k1 * (1 - S.b + (S.b * st.largos[i1]) / st.largo_medio))) : 0;
      return { t: t.t, idf: t.idf, f, aporte };
    });
    vaciar(fases.medio).append(h('div', { style: { fontSize: '12px', marginBottom: '4px' } }, `«${recortar(pts[i1].seccion, 28)}» · ${st.largos[i1]} palabras (largo/medio = ${formatear(st.largos[i1] / st.largo_medio, 2)})`),
      h('table', { class: 'tabla mx-tabla-mini' }, h('thead', {}, h('tr', {}, h('th', {}, 'palabra'), h('th', { class: 'num' }, 'IDF'), h('th', { class: 'num' }, 'tf'), h('th', { class: 'num' }, 'aporte'))),
        h('tbody', {}, filas.map((f) => h('tr', { class: f.f ? '' : 'secundario' }, h('td', { class: 'mono' }, f.t), h('td', { class: 'num' }, formatear(f.idf, 2)), h('td', { class: 'num' }, f.f), h('td', { class: 'num' }, f.f ? formatear(f.aporte, 3) : '0'))),
          h('tr', {}, h('td', { colspan: 3 }, h('b', {}, 'suma = score')), h('td', { class: 'num' }, h('b', { style: { color: COLORES.bm25 } }, formatear(ahora[i1], 3)))))));
    const cambios = oD.slice(0, 8).filter((i, r) => posA.get(i) !== r + 1).length;
    vaciar(cifras).append(
      cifra('hit@3 (19 preguntas)', `${pct(hitK(st, DEFECTO.k1, DEFECTO.b))} → ${pct(hitK(st, S.k1, S.b))}`, { color: COLORES.bm25, sub: 'por defecto → tus perillas' }),
      cifra('posiciones que cambian (top-8)', String(cambios), { tip: 'Cuántos de los 8 primeros cambian de puesto respecto a los valores por defecto' }),
      cifra('largo medio del top-5', `${formatear(largoMedioTop(st, DEFECTO.k1, DEFECTO.b), 1)} → ${formatear(largoMedioTop(st, S.k1, S.b), 1)}`, { tip: 'En palabras, media de las 19 preguntas' }));
    const dif = Math.max(...antes.map((v, i) => Math.abs(v - st.verificacion.scores[i])));
    chipVerif.textContent = dif < 1e-4 ? `✔ Tu navegador y rank_bm25 (Python) dan los mismos scores con k1 = 1,5 y b = 0,75 (diferencia máxima ${dif.toExponential(1)}).` : `⚠ Diferencia con rank_bm25: ${formatear(dif, 5)}.`;
    vaciar(contSat).append(graficoLineas({
      series: [
        { nombre: `k1 = ${formatear(S.k1, 1)}`, color: COLORES.bm25, puntos: [1, 2, 3, 4, 5, 6, 8, 10].map((f) => [f, (f * (S.k1 + 1)) / (f + S.k1)]) },
        { nombre: 'k1 = 1,5 (defecto)', color: COLORES.texto2, discontinua: true, puntos: [1, 2, 3, 4, 5, 6, 8, 10].map((f) => [f, (f * 2.5) / (f + 1.5)]) },
      ],
      xMin: 1, xMax: 10, yMin: 0, yMax: 4, ticksX: [1, 2, 4, 6, 8, 10], ticksY: [0, 1, 2, 3, 4], fmtY: (v) => formatear(v, 0), etiquetaX: 'veces que aparece la palabra en el trozo (tf)', etiquetaY: 'aporte / IDF', alto: 170,
    }));
    tablaRej.actualizar(REJILLA_K1.map((k1) => ({ k1, ...Object.fromEntries(REJILLA_B.map((b) => [`b${b}`, h('span', { style: { color: Math.abs(k1 - S.k1) < 0.05 && Math.abs(b - S.b) < 0.03 ? COLORES.consulta : '' } }, pct(hitK(st, k1, b)))])) })));
  }

  try { await cargar(); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) mostrarError(contPred, e, { vaciarAntes: false }); }
}

// =============================================================================================
// 15 · ERRORES DE TIPEO
// =============================================================================================
export function panelTipeo(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 15, titulo: 'Errores de tipeo: vectorial vs BM25', nivel: 'nivel 5', acento: 'bm25', amplia: 'panel 06 (vectorial vs BM25)',
    queVes: 'La misma pregunta con 0, 1, 2 o 3 errores por palabra («cafetería» → «cafeteríz»). Mira qué ve BM25 (las palabras mal escritas salen **tachadas**: no existen en ningún trozo) y cómo cambian las posiciones en la búsqueda vectorial y en BM25.',
    ayuda: 'Los errores se meten con una semilla (reproducible): en cada palabra de 4 letras o más se aplican N cambios al azar entre «intercambiar dos letras», «borrar una», «duplicar una» o «tecla vecina» (teclado QWERTY español). Los códigos con números (E-47, NB-2207) no se tocan. [[bm25|BM25]] compara palabras exactas: una palabra mal escrita ya no coincide con nada. El [[tokenizador]] de [[bge-m3]] parte la palabra rara en pedazos que siguen pareciéndose, así que el [[embedding]] cambia solo en parte. La curva usa las 19 preguntas de evaluación con [[bge-m3]], nomic-embed-text y BM25.',
    resumen: 'Escribe mal a propósito: mete **0 a 3 errores por palabra** y compara cuánto sufren la búsqueda vectorial y BM25.',
    montar: (zona, p) => montarTipeo(zona, p, M),
  });
}

async function montarTipeo(zona, p, M) {
  const S = { pregunta: M.cmp()?.pregunta || '¿Cuánto cuesta el Café Aurora?', errores: 1, semilla: 1, r: null, curva: null };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  function cargarCurva() {
    if (!S.curvaP) S.curvaP = get('/api/mapa/tipeo_curva', { senal: M.ctx.senal }).then((c) => { S.curva = c; return c; }, (e) => { S.curvaP = null; throw e; });
    return S.curvaP;
  }
  prediccion(contPred, {
    titulo: 'Antes de escribir mal: ¿qué crees?',
    pregunta: 'Metes **2 errores por palabra** en las 19 preguntas de evaluación. ¿Quién pierde más aciertos (la respuesta deja de estar en el top-5)?',
    opciones: ['La búsqueda vectorial (bge-m3)', 'BM25 (palabras exactas)', 'Las dos por igual'],
    correcta: 1,
    alRevelar: async () => {
      p.ponerEstado('vivo');
      const c = await cargarCurva();
      p.ponerEstado(null);
      contExp.classList.remove('mx-oculto-hasta-predecir');
      construir();
      return c;
    },
    explicacion: (_e, _a, c) => {
      if (!c?.filas) return `No pude calcular la curva: ${c?.message || ''}`;
      const f0 = c.filas[0]; const f2 = c.filas[2];
      const pb = f0.bm25 - f2.bm25; const pv = f0['bge-m3'] - f2['bge-m3'];
      return conGlosario(`Medido (hit@5, 19 preguntas): bge-m3 **${pct(f0['bge-m3'])} → ${pct(f2['bge-m3'])}**; BM25 **${pct(f0.bm25)} → ${pct(f2.bm25)}**; nomic ${pct(f0['nomic-embed-text'])} → ${pct(f2['nomic-embed-text'])}. ${pb > pv ? 'BM25 pierde más' : 'Esta vez la vectorial pierde igual o más'}: con una sola letra cambiada, la palabra ya no existe en ningún trozo y BM25 se queda sin ella. bge-m3 parte la palabra rara en [[token|tokens]] que se parecen a los de la buena y el significado sobrevive en parte. Ojo con nomic: es un modelo pensado sobre todo para inglés, y ya sin errores acierta menos en español.`);
    },
  });

  let fases; let contPos; let contCurva; let cifras;
  function construir() {
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const input = h('input', { type: 'search', class: 'campo-consulta', value: S.pregunta, 'aria-label': 'Pregunta' });
    const btn06 = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↺ PREGUNTA DEL PANEL 06');
    btn06.onclick = () => { const c = M.cmp(); if (c) { input.value = c.pregunta; S.pregunta = c.pregunta; lanzar(); } else M.ctx.toast('Primero compara una pregunta en el panel 06.', { tipo: 'aviso' }); };
    const cE = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'errores por palabra'));
    segmentado(cE, [0, 1, 2, 3].map((n) => ({ valor: String(n), texto: String(n) })), { valor: String(S.errores), alCambiar: (v) => { S.errores = +v; lanzar(); } });
    const btnT = h('button', { class: 'btn btn-consulta btn-chico', type: 'button' }, '⌨ METER ERRORES DE TIPEO');
    btnT.onclick = () => { S.pregunta = input.value.trim() || S.pregunta; lanzar(); };
    const btnS = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'data-tip': 'Otros errores al azar' }, '↻ OTROS ERRORES');
    btnS.onclick = () => { S.semilla = (S.semilla % 99) + 1; lanzar(); };
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') btnT.onclick(); });
    ctrl.append(h('div', { style: { flex: 2, minWidth: '240px' } }, input), btn06, cE, btnT, btnS);

    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · bien escrita', 'LO DEL MEDIO · los errores', 'DESPUÉS · con errores'] });
    cifras = h('div', { class: 'mx-cifras' });
    contPos = h('div');
    contCurva = h('div');
    const grid = h('div', { class: 'mx-grid-2' });
    grid.append(h('div', { class: 'pila' }, cifras, contPos), h('div', { class: 'pila' }, h('div', { class: 'etiqueta' }, conGlosario('[[hit-rate|hit@5]] de las 19 preguntas de evaluación según los errores por palabra')), contCurva));
    contExp.append(grid);
    pintarCurva();
    lanzar();
  }

  function pintarCurva() {
    const c = S.curva;
    vaciar(contCurva).append(graficoLineas({
      series: [
        { nombre: 'bge-m3', color: COLORES.vector, puntos: c.filas.map((f) => [f.errores, f['bge-m3']]) },
        { nombre: 'nomic-embed-text', color: COLORES.vector, discontinua: true, puntos: c.filas.map((f) => [f.errores, f['nomic-embed-text']]) },
        { nombre: 'BM25', color: COLORES.bm25, puntos: c.filas.map((f) => [f.errores, f.bm25]) },
      ],
      xMin: 0, xMax: 3, yMin: 0, yMax: 1, ticksX: [0, 1, 2, 3], ticksY: [0, 0.25, 0.5, 0.75, 1], etiquetaX: 'errores por palabra', etiquetaY: 'hit@5', alto: 210,
    }), h('div', { class: 'leyenda' },
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.vector } }), 'bge-m3 (vectorial)'),
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.vector, opacity: 0.6 } }), 'nomic (vectorial, discontinua)'),
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.bm25 } }), 'BM25')),
    h('p', { class: 'lectura' }, `línea más alta = aguanta mejor los errores · ejemplo con 2 errores: «${c.ejemplos['2']?.[0] || ''}»`));
  }

  let gen = 0;
  async function lanzar() {
    const mio = ++gen;
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/mapa/tipeo', { pregunta: S.pregunta, errores: S.errores, semilla: S.semilla }, { senal: M.ctx.senal });
      if (!M.vivo() || mio !== gen) return;
      S.r = r;
      pintar();
      p.ponerEstado(`${Math.round(r.ms)} ms`, 'ok');
    } catch (e) {
      if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(fases.despues, e); }
    }
  }

  function chipsBm25(lista, cambiadas) {
    return h('div', { class: 'palabras-pregunta' }, lista.map((w) => h('span', {
      class: `palabra-bm25 ${w.en_trozos === 0 ? 'inutil' : ''} ${cambiadas.has(w.palabra) ? 'mx-tipeo' : ''}`,
      'data-tip': w.en_trozos === 0 ? `«${w.palabra}» no aparece en ningún trozo: BM25 no puede usarla` : `«${w.palabra}» aparece en ${w.en_trozos} trozos · IDF ${formatear(w.idf, 2)}`,
    }, w.palabra, h('small', {}, `${w.en_trozos} tr`))));
  }

  function resaltarCambios(orig, nueva) {
    // marca en rojo las letras que no coinciden (comparando desde el principio y desde el final)
    let i = 0;
    while (i < orig.length && i < nueva.length && orig[i] === nueva[i]) i++;
    let j = 0;
    while (j < orig.length - i && j < nueva.length - i && orig[orig.length - 1 - j] === nueva[nueva.length - 1 - j]) j++;
    return h('span', { class: 'mono' }, nueva.slice(0, i), h('span', { class: 'mx-letra-mal' }, nueva.slice(i, nueva.length - j)), nueva.slice(nueva.length - j));
  }

  function pintar() {
    const r = S.r;
    const sinTildes = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
    const cambiadas = new Set(r.palabras.map((w) => sinTildes(w.nueva)));
    vaciar(fases.antes).append(h('div', { class: 'mono', style: { color: COLORES.consulta } }, `«${r.pregunta}»`), h('div', { class: 'etiqueta', style: { margin: '6px 0 2px' } }, 'Lo que ve BM25'), chipsBm25(r.bm25_ve_antes, new Set()));
    vaciar(fases.medio).append(
      r.palabras.length
        ? h('ul', { class: 'mx-mini-lista' }, r.palabras.map((w) => h('li', {}, h('span', { class: 'mono' }, w.original), ' → ', resaltarCambios(w.original, w.nueva), h('small', { class: 'secundario' }, ` (${w.cambios.join(', ')})`))))
        : h('div', { class: 'secundario' }, 'Sin errores (elige 1, 2 o 3).'),
      h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '6px' } }, conGlosario(`[[coseno]] entre el vector de la pregunta buena y el de la mal escrita: **${formatear(r.coseno_entre_preguntas, 3)}** (1 = idénticas)`)));
    vaciar(fases.despues).append(h('div', { class: 'mono', style: { color: COLORES.consulta } }, `«${r.con_errores}»`), h('div', { class: 'etiqueta', style: { margin: '6px 0 2px' } }, 'Lo que ve BM25 (tachadas = no existen en ningún trozo)'), chipsBm25(r.bm25_ve_despues, cambiadas),
      r.bm25_sin_coincidencias_despues ? h('div', { class: 'caja-aviso', style: { marginTop: '6px', fontSize: '12.5px' } }, 'BM25 no encuentra NINGUNA palabra: todos los trozos sacan 0 y su orden es arbitrario.') : null);

    const filaMov = (t, m) => {
      const d = t[m].antes - t[m].despues;
      return h('li', { 'data-tip': `${nombreFuente(t.fuente)} › ${t.seccion}\nantes #${t[m].antes} (${formatear(t[m].score_antes, 3)}) → después #${t[m].despues} (${formatear(t[m].score_despues, 3)})`, onclick: () => M.mostrarDetalle(t.id, { desplazar: true }) },
        h('span', { class: 'p' }, `#${t[m].antes}`), muestra(M.datos.fuentes.indexOf(t.fuente)), h('span', { class: 'e' }, recortar(t.seccion, 22)),
        h('span', { class: `mx-mov ${d > 0 ? 'sube' : d < 0 ? 'baja' : ''}` }, d === 0 ? '=' : `→ #${t[m].despues}`));
    };
    const top = (m) => r.trozos.slice().sort((a, b) => a[m].antes - b[m].antes).slice(0, 6);
    vaciar(contPos).append(h('div', { class: 'mx-dos-col' },
      h('div', {}, h('div', { class: 'cr-cab vectorial' }, 'Vectorial (bge-m3)', h('small', {}, 'puesto antes → después')), h('ol', { class: 'mx-lista' }, top('vectorial').map((t) => filaMov(t, 'vectorial')))),
      h('div', {}, h('div', { class: 'cr-cab bm25' }, 'BM25', h('small', {}, 'puesto antes → después')), h('ol', { class: 'mx-lista' }, top('bm25').map((t) => filaMov(t, 'bm25'))))),
    h('p', { class: 'lectura' }, 'los 6 primeros de la pregunta bien escrita y a qué puesto caen con errores · verde = sube, rojo = baja'));
    const caidos = (m) => top(m).slice(0, 3).filter((t) => t[m].despues > 3).length;
    vaciar(cifras).append(
      cifra('del top-3 vectorial, salen', `${caidos('vectorial')} de 3`, { color: COLORES.vector }),
      cifra('del top-3 BM25, salen', `${caidos('bm25')} de 3`, { color: COLORES.bm25 }),
      cifra('palabras que BM25 ya no reconoce', String(Math.max(0, r.bm25_ve_despues.filter((w) => w.en_trozos === 0).length - r.bm25_ve_antes.filter((w) => w.en_trozos === 0).length)), { color: COLORES.error }));
  }

  try { p.ponerEstado('vivo'); await cargarCurva(); p.ponerEstado(null); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(contPred, e, { vaciarAntes: false }); } }
}
