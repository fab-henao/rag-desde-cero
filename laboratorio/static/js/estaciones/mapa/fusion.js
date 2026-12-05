/**
 * Panel 16 · Fusión ponderada (α) frente a RRF (N5.25).
 * La fusión se calcula EN EL NAVEGADOR con los scores de los 40 trozos de POST /api/mapa/comparar (los mismos del panel 06).
 * La curva con las 19 preguntas de evaluación viene de GET /api/mapa/fusion_curva.
 */
import { get, post } from '../../api.js';
import {
  COLORES, antesMedioDespues, conGlosario, deslizador, formatear, h, mostrarError, prediccion, segmentado, tabla, vaciar,
} from '../../componentes.js';
import { cifra, graficoLineas, muestra, nombreFuente, panelProfundizar, recortar } from './util.js';

const CANDIDATOS = 20;

function normalizar(vals, modo) {
  if (modo === 'minmax') {
    const mn = Math.min(...vals); const mx = Math.max(...vals);
    return { v: vals.map((x) => (mx > mn ? (x - mn) / (mx - mn) : 0)), a: mn, b: mx };
  }
  const media = vals.reduce((s, x) => s + x, 0) / vals.length;
  const sd = Math.sqrt(vals.reduce((s, x) => s + (x - media) ** 2, 0) / vals.length);
  return { v: vals.map((x) => (sd > 0 ? (x - media) / sd : 0)), a: media, b: sd };
}
const ordenar = (scores) => scores.map((s, i) => [s, i]).sort((x, y) => y[0] - x[0]).map(([, i]) => i);

export function panelFusion(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 16, titulo: 'Fusión ponderada (α) frente a RRF', nivel: 'nivel 5', acento: 'top', amplia: 'panel 07 (RRF)',
    queVes: 'La otra forma de hacer búsqueda [[busqueda-hibrida|híbrida]]: en vez de sumar **puestos** (como [[rrf|RRF]]), se suman los **scores**, pero antes hay que ponerlos en la misma escala ([[normalizacion-de-scores|normalizar]]). El deslizador α reparte el peso: α = 1 solo vectorial, α = 0 solo BM25.',
    ayuda: '**Fusión ponderada**: `híbrido = α · vectorial_normalizado + (1 − α) · BM25_normalizado`. No se pueden sumar tal cual: el [[coseno]] va de −1 a 1 (aquí casi siempre entre 0,2 y 0,7) y [[bm25|BM25]] no tiene tope (0 a más de 10). **min-max** lleva cada lista a 0..1: `(x − mín)/(máx − mín)`. **z-score** la centra y la mide en desviaciones: `(x − media)/desviación`. Aquí se normaliza sobre los 40 trozos. **RRF** no necesita normalizar porque solo usa puestos: `Σ 1/(constante + puesto)` con los 20 primeros de cada lista; la constante del curso es 60 (Cormack y otros, 2009) y puedes probar 10 y 200. El mejor α **depende del corpus y del tipo de pregunta**: se elige midiendo con preguntas de evaluación, no a ojo.',
    resumen: 'RRF mezcla puestos; la **fusión ponderada** mezcla scores con un peso α. Mueve α, cambia min-max por z-score y compara con RRF en vivo y con las 19 preguntas de evaluación.',
    montar: (zona, p) => montar(zona, p, M),
  });
}

async function montar(zona, p, M) {
  const S = { alfa: 0.5, modo: 'minmax', constante: 60, cmp: M.cmp(), curva: null };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  p.ponerEstado('vivo');
  try {
    S.curva = await get('/api/mapa/fusion_curva', { senal: M.ctx.senal });
    if (!S.cmp) S.cmp = await post('/api/mapa/comparar', { pregunta: 'error E-47 de la máquina', k: 8 }, { senal: M.ctx.senal });
  } catch (e) {
    if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(contPred, e); }
    return;
  }
  if (!M.vivo()) return;
  p.ponerEstado(null);
  const mm = S.curva.curvas.minmax;
  const mejor = mm.reduce((a, c) => (c.todas.mrr > a.todas.mrr ? c : a), mm[0]);
  const cubo = mejor.alfa <= 0.3 ? 0 : mejor.alfa <= 0.6 ? 1 : 2;
  prediccion(contPred, {
    titulo: 'Antes de mover α: ¿qué crees?',
    pregunta: `Con las ${S.curva.n_preguntas} preguntas de evaluación de Nébula Café y normalización min-max, ¿dónde está el α que mejor ordena (mayor [[mrr|MRR]])?`,
    opciones: ['α bajo (0 a 0,3): casi solo BM25', 'α intermedio (0,4 a 0,6): mitad y mitad', 'α alto (0,7 a 1): casi solo vectorial'],
    correcta: cubo,
    alRevelar: () => { contExp.classList.remove('mx-oculto-hasta-predecir'); construir(); return true; },
    explicacion: () => {
      const rrf = S.curva.rrf['60'].todas;
      return conGlosario(`Medido: el mejor MRR (${formatear(mejor.todas.mrr, 3)}) sale con **α = ${formatear(mejor.alfa, 1)}**; solo BM25 (α = 0) da ${formatear(mm[0].todas.mrr, 3)} y RRF (constante 60) da ${formatear(rrf.mrr, 3)}. En este corpus casi todas las preguntas son paráfrasis (${S.curva.n_parafrasis} de ${S.curva.n_preguntas}) y bge-m3 ya las resuelve muy bien, así que darle peso a BM25 resta. Solo ${S.curva.n_codigo} preguntas llevan un código o número; con ellas BM25 ayuda más. Con otros documentos (manuales llenos de códigos, nombres de productos…) el mejor α sería otro: **se mide, no se adivina**.`);
    },
  });

  let fases; let cifras; let contCurva; let tablaRrf; let etqPregunta;
  function construir() {
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const input = h('input', { type: 'search', class: 'campo-consulta', value: S.cmp.pregunta, 'aria-label': 'Pregunta para fusionar' });
    const btn = h('button', { class: 'btn btn-consulta btn-chico', type: 'button' }, 'COMPARAR ▶');
    const lanzar = async (q) => {
      p.ponerEstado('vivo');
      try { S.cmp = await post('/api/mapa/comparar', { pregunta: q, k: 8 }, { senal: M.ctx.senal }); if (M.vivo()) { pintar(); p.ponerEstado(null); } } catch (e) { if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(fases.despues, e); } }
    };
    btn.onclick = () => { const q = input.value.trim(); if (q) lanzar(q); };
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') btn.onclick(); });
    const btn06 = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↺ PREGUNTA DEL PANEL 06');
    btn06.onclick = () => { const c = M.cmp(); if (c) { S.cmp = c; input.value = c.pregunta; pintar(); } else M.ctx.toast('Primero compara una pregunta en el panel 06.', { tipo: 'aviso' }); };
    ctrl.append(h('div', { class: 'modos-libre', style: { flex: 2, minWidth: '260px' } }, input, btn), btn06);
    const ctrl2 = h('div', { class: 'mx-controles' });
    contExp.append(ctrl2);
    const cA = h('div', { style: { minWidth: '240px', flex: 2 } });
    deslizador(cA, { etiqueta: 'α · peso de la vectorial (1 − α para BM25)', min: 0, max: 1, paso: 0.05, valor: S.alfa, formato: (v) => `α = ${formatear(v, 2)}`, alCambiar: (v) => { S.alfa = v; pintar(); } });
    const cN = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'normalización'));
    segmentado(cN, [{ valor: 'minmax', texto: 'MIN-MAX', tip: '(x − mín) / (máx − mín) → 0..1' }, { valor: 'zscore', texto: 'Z-SCORE', tip: '(x − media) / desviación' }], { valor: S.modo, alCambiar: (v) => { S.modo = v; pintar(); } });
    const cC = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'constante de RRF'));
    segmentado(cC, [10, 60, 200].map((c) => ({ valor: String(c), texto: String(c) })), { valor: String(S.constante), alCambiar: (v) => { S.constante = +v; pintar(); } });
    ctrl2.append(cA, cN, cC);

    etqPregunta = h('div', { class: 'secundario', style: { fontSize: '12.5px' } });
    contExp.append(etqPregunta);
    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · dos escalas que no se pueden sumar', 'LO DEL MEDIO · normalizar y pesar', 'DESPUÉS · ponderada vs RRF'] });
    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    cifras = h('div', { class: 'mx-cifras' });
    contCurva = h('div');
    const der = h('div', { class: 'pila' });
    grid.append(h('div', { class: 'pila' }, cifras, h('div', { class: 'etiqueta' }, conGlosario('[[mrr|MRR]] de las 19 preguntas según α (líneas discontinuas: RRF)')), contCurva), der);
    der.append(h('div', { class: 'etiqueta' }, conGlosario('[[hit-rate|hit@3]] y MRR por tipo de pregunta')));
    tablaRrf = tabla(der, [{ clave: 'm', titulo: 'método' }, { clave: 'h', titulo: 'hit@3', clase: 'num' }, { clave: 'r', titulo: 'MRR', clase: 'num' }, { clave: 'c', titulo: 'con código', clase: 'num' }, { clave: 'pf', titulo: 'paráfrasis', clase: 'num' }], [], { maxAlto: '300px' });
    der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, `MRR = media de 1/(puesto del trozo correcto): 1 = siempre primero · «con código» = preguntas con números (${S.curva.n_codigo}: muy pocas, tómalo con cautela)`));
    pintar();
  }

  function pintar() {
    const t = S.cmp.trozos;
    const v = t.map((x) => x.score_vectorial); const b = t.map((x) => x.score_bm25);
    const nv = normalizar(v, S.modo); const nb = normalizar(b, S.modo);
    const pond = nv.v.map((x, i) => S.alfa * x + (1 - S.alfa) * nb.v[i]);
    const rrf = new Array(t.length).fill(0);
    for (const sc of [v, b]) ordenar(sc).slice(0, CANDIDATOS).forEach((i, r) => { rrf[i] += 1 / (S.constante + r + 1); });
    const oP = ordenar(pond); const oR = ordenar(rrf);
    const posR = new Map(oR.map((i, r) => [i, r + 1]));
    const lista = (orden, scores, fmt, otra) => h('ol', { class: 'mx-lista' }, orden.slice(0, 6).map((i, r) => {
      const x = t[i];
      const d = otra ? otra.get(i) - (r + 1) : 0;
      return h('li', { 'data-tip': `${nombreFuente(x.fuente)} › ${x.seccion}\ncoseno ${formatear(x.score_vectorial, 3)} (#${x.rango_vectorial}) · BM25 ${formatear(x.score_bm25, 2)} (#${x.rango_bm25})`, onclick: () => M.mostrarDetalle(x.id, { desplazar: true }) },
        h('span', { class: 'p' }, `#${r + 1}`), muestra(x.fuente_indice), h('span', { class: 'e' }, recortar(x.seccion, 24)),
        otra && d ? h('span', { class: `mx-mov ${d > 0 ? 'sube' : 'baja'}`, 'data-tip': `en RRF está #${otra.get(i)}` }, `RRF #${otra.get(i)}`) : null,
        h('span', { class: 's' }, fmt(scores[i])));
    }));
    etqPregunta.textContent = `Pregunta: «${S.cmp.pregunta}»`;
    vaciar(fases.antes).append(h('div', { class: 'mx-dos-col' },
      h('div', {}, h('div', { class: 'cr-cab vectorial' }, 'coseno', h('small', {}, `${formatear(Math.min(...v), 2)} … ${formatear(Math.max(...v), 2)}`)), lista(ordenar(v), v, (x) => formatear(x, 3))),
      h('div', {}, h('div', { class: 'cr-cab bm25' }, 'BM25', h('small', {}, `${formatear(Math.min(...b), 1)} … ${formatear(Math.max(...b), 1)}`)), lista(ordenar(b), b, (x) => formatear(x, 2)))));
    const i1 = oP[0];
    const fmla = S.modo === 'minmax'
      ? (x, n) => `(${formatear(x, 3)} − ${formatear(n.a, 3)}) / (${formatear(n.b, 3)} − ${formatear(n.a, 3)})`
      : (x, n) => `(${formatear(x, 3)} − ${formatear(n.a, 3)}) / ${formatear(n.b, 3)}`;
    vaciar(fases.medio).append(h('div', { style: { fontSize: '12.5px' } }, conGlosario(`El #1 ponderado, «${recortar(t[i1].seccion, 26)}»:`)),
      h('div', { class: 'mono', style: { fontSize: '11.5px', lineHeight: 1.7 } },
        h('div', {}, h('span', { style: { color: COLORES.vector } }, 'vectorial: '), `${fmla(v[i1], nv)} = ${formatear(nv.v[i1], 3)}`),
        h('div', {}, h('span', { style: { color: COLORES.bm25 } }, 'BM25: '), `${fmla(b[i1], nb)} = ${formatear(nb.v[i1], 3)}`),
        h('div', {}, `${formatear(S.alfa, 2)} × ${formatear(nv.v[i1], 3)} + ${formatear(1 - S.alfa, 2)} × ${formatear(nb.v[i1], 3)} = `, h('b', { style: { color: COLORES.top } }, formatear(pond[i1], 3)))));
    vaciar(fases.despues).append(h('div', { class: 'mx-dos-col' },
      h('div', {}, h('div', { class: 'cr-cab hibrido' }, `ponderada α = ${formatear(S.alfa, 2)}`, h('small', {}, S.modo === 'minmax' ? 'min-max' : 'z-score')), lista(oP, pond, (x) => formatear(x, 3), posR)),
      h('div', {}, h('div', { class: 'cr-cab hibrido' }, `RRF (constante ${S.constante})`, h('small', {}, 'solo puestos')), lista(oR, rrf, (x) => formatear(x, 4)))));
    const coinciden = oP.slice(0, 5).filter((i) => oR.slice(0, 5).includes(i)).length;
    vaciar(cifras).append(
      cifra('coinciden en el top-5', `${coinciden} de 5`, { tip: 'Cuántos trozos están en el top-5 de las dos fusiones' }),
      cifra('el #1 ponderado en RRF', `#${posR.get(i1)}`, { color: COLORES.top }),
      cifra('α · normalización', `${formatear(S.alfa, 2)} · ${S.modo === 'minmax' ? 'min-max' : 'z-score'}`));
    const curva = S.curva;
    const aIdx = Math.round(S.alfa * 10);
    vaciar(contCurva).append(graficoLineas({
      series: [
        { nombre: 'min-max', color: COLORES.top, puntos: curva.curvas.minmax.map((c) => [c.alfa, c.todas.mrr]) },
        { nombre: 'z-score', color: COLORES.top, discontinua: true, puntos: curva.curvas.zscore.map((c) => [c.alfa, c.todas.mrr]) },
        { nombre: `RRF ${S.constante}`, color: COLORES.texto2, horizontal: curva.rrf[String(S.constante)].todas.mrr },
      ],
      xMin: 0, xMax: 1, yMin: 0.5, yMax: 1, ticksX: [0, 0.2, 0.4, 0.6, 0.8, 1], ticksY: [0.5, 0.75, 1], fmtX: (x) => formatear(x, 1), fmtY: (y) => formatear(y, 2),
      etiquetaX: 'α (0 = solo BM25 · 1 = solo vectorial)', etiquetaY: 'MRR', alto: 200, marcaX: S.alfa,
    }), h('div', { class: 'leyenda' },
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.top } }), 'ponderada min-max (continua) · z-score (discontinua)'),
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.texto2 } }), `RRF constante ${S.constante} (horizontal)`)));
    const f = (x) => (x === null || x === undefined ? '—' : formatear(x, 3));
    const pc = (x) => (x === null || x === undefined ? '—' : `${Math.round(x * 100)} %`);
    const filaA = (modo) => { const c = curva.curvas[modo][Math.min(10, Math.max(0, aIdx))]; return { m: `ponderada ${modo === 'minmax' ? 'min-max' : 'z-score'} α = ${formatear(c.alfa, 1)}`, h: pc(c.todas.hit), r: f(c.todas.mrr), c: f(c.codigo.mrr), pf: f(c.parafrasis.mrr) }; };
    tablaRrf.actualizar([
      filaA('minmax'), filaA('zscore'),
      ...['10', '60', '200'].map((k) => ({ m: `RRF constante ${k}`, h: pc(curva.rrf[k].todas.hit), r: f(curva.rrf[k].todas.mrr), c: f(curva.rrf[k].codigo.mrr), pf: f(curva.rrf[k].parafrasis.mrr) })),
      { m: 'solo vectorial (α = 1)', h: pc(curva.curvas.minmax[10].todas.hit), r: f(curva.curvas.minmax[10].todas.mrr), c: f(curva.curvas.minmax[10].codigo.mrr), pf: f(curva.curvas.minmax[10].parafrasis.mrr) },
      { m: 'solo BM25 (α = 0)', h: pc(curva.curvas.minmax[0].todas.hit), r: f(curva.curvas.minmax[0].todas.mrr), c: f(curva.curvas.minmax[0].codigo.mrr), pf: f(curva.curvas.minmax[0].parafrasis.mrr) },
    ]);
  }
}
