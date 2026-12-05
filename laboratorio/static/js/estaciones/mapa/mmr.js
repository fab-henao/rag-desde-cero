/**
 * Panel 13 · MMR: diversidad para no traer cinco veces lo mismo (N5.34).
 * MMR se calcula aquí, en el navegador, con los vectores reales de los trozos (los mismos 1024 números que guarda Qdrant)
 * y el vector de la pregunta de /api/buscar. La curva con las preguntas de evaluación viene de GET /api/mapa/mmr_curva.
 */
import { get, post } from '../../api.js';
import {
  COLORES, antesMedioDespues, colorFuente, conGlosario, deslizador, dispersion, formatear, h, mostrarError,
  prediccion, tabla, vaciar,
} from '../../componentes.js';
import { cifra, coseno, leyendaMini, muestra, nombreFuente, panelProfundizar, recortar } from './util.js';

const K = 5;
const CANDIDATOS = 20;
const PREGUNTA_DEFECTO = '¿Qué puedo tomar si no quiero cafeína ni lactosa?';

/** MMR paso a paso. cand = [{id, vec, rel}] → {elegidos, pasos}. */
export function mmr(cand, lambda, k = K) {
  const elegidos = [];
  const pasos = [];
  const resto = cand.slice();
  while (resto.length && elegidos.length < k) {
    let mejor = null;
    for (const c of resto) {
      const maxSim = elegidos.length ? Math.max(...elegidos.map((e) => coseno(c.vec, e.vec))) : 0;
      const puntaje = lambda * c.rel - (1 - lambda) * maxSim;
      if (!mejor || puntaje > mejor.puntaje) mejor = { c, maxSim, puntaje };
    }
    elegidos.push(mejor.c);
    pasos.push({ id: mejor.c.id, rel: mejor.c.rel, maxSim: mejor.maxSim, puntaje: mejor.puntaje, parecidoA: elegidos.length > 1 ? elegidos.slice(0, -1).reduce((a, e) => (coseno(mejor.c.vec, e.vec) > coseno(mejor.c.vec, a.vec) ? e : a)).id : null });
    resto.splice(resto.indexOf(mejor.c), 1);
  }
  return { elegidos, pasos };
}

export function panelMmr(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 13, titulo: 'MMR: que los 5 resultados no digan lo mismo', nivel: 'nivel 5', acento: 'top', amplia: 'panel 02 (el top-k)',
    queVes: 'El [[top-k]] normal elige los 5 trozos más parecidos a la pregunta, aunque se parezcan entre sí. [[mmr|MMR]] elige uno a uno equilibrando «parecido a la pregunta» y «distinto de lo ya elegido». Mueve λ y mira en el mapa cómo los elegidos se dispersan en lugar de amontonarse.',
    ayuda: 'Maximal Marginal Relevance (Carbonell y Goldstein, 1998). En cada paso elige el candidato con mayor `λ·coseno(trozo, pregunta) − (1 − λ)·máx coseno(trozo, ya elegidos)`. Con **λ = 1** es el top-k normal; con λ más bajo pesa más no repetir. Los candidatos son los 20 más parecidos (como `with_vectors=True` en Qdrant: hacen falta sus vectores para comparar entre ellos). **group_by** (otra forma de diversificar) se queda con el mejor trozo de cada documento. Todo se calcula aquí con los vectores reales de los 40 trozos.',
    resumen: '¿Y si los 5 resultados dicen casi lo mismo? Con [[mmr|MMR]] eliges un λ y la búsqueda prefiere trozos que aporten algo nuevo. Se ve en el mapa y en las cifras.',
    montar: (zona, p) => montar(zona, p, M),
  });
}

async function montar(zona, p, M) {
  const S = { lambda: 0.7, pregunta: null, qvec: null, rel: null, conDup: false, dup: null, curva: {} };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);

  async function cargarPregunta(pregunta) {
    p.ponerEstado('vivo');
    const r = await post('/api/buscar', { pregunta, k: 10, modo: 'vectorial' }, { senal: M.ctx.senal });
    S.pregunta = pregunta;
    S.qvec = Float32Array.from(r.consulta.vector);
    S.qxy = r.consulta.xy;
    S.rel = new Map(r.puntajes.map((x) => [x.id, x.score]));
    S.dup = null;
    if (S.conDup) await cargarDup();
    p.ponerEstado(null);
  }
  async function cargarDup() {
    const r = await post('/api/mapa/duplicados', { pregunta: S.pregunta, umbral: 0.95, k: 5, incluir_vectores: true }, { senal: M.ctx.senal });
    S.dup = r;
  }
  function candidatos() {
    const c = M.datos.puntos.map((pt) => ({ id: pt.id, vec: pt.vectorF, rel: S.rel.get(pt.id), fuente: pt.fuente, seccion: pt.seccion, x: pt.x, y: pt.y }));
    if (S.conDup && S.dup) {
      S.dup.inyectados.filter((d) => d.tipo === 'copia').forEach((d) => c.push({ id: d.id, vec: Float32Array.from(S.dup.vectores_inyectados[d.id]), rel: S.dup.scores[d.id], fuente: d.fuente, seccion: `${d.seccion} (copia)`, x: d.xy[0], y: d.xy[1], copia: true }));
    }
    return c.sort((a, b) => b.rel - a.rel).slice(0, CANDIDATOS);
  }
  const medir = (sel) => {
    const pares = [];
    for (let i = 0; i < sel.length; i++) for (let j = i + 1; j < sel.length; j++) pares.push([sel[i], sel[j]]);
    return {
      fuentes: new Set(sel.map((s) => s.fuente)).size,
      redundancia: pares.length ? pares.reduce((s, [a, b]) => s + coseno(a.vec, b.vec), 0) / pares.length : 0,
      relevancia: sel.reduce((s, x) => s + x.rel, 0) / (sel.length || 1),
      dispersion: pares.length ? pares.reduce((s, [a, b]) => s + Math.hypot(a.x - b.x, a.y - b.y), 0) / pares.length : 0,
    };
  };

  const bus = M.bus();
  const preguntaInicial = bus?.pregunta || PREGUNTA_DEFECTO;
  prediccion(contPred, {
    titulo: 'Antes de mover λ: ¿qué crees?',
    pregunta: `Pregunta: «${recortar(preguntaInicial, 70)}». Bajas λ de **1** (top-5 normal) a **0,3**. ¿Qué pasa con los 5 elegidos en el mapa?`,
    opciones: ['Se amontonan todavía más cerca de la pregunta', 'Se dispersan: entran trozos de otras zonas y documentos', 'No cambian: MMR solo reordena'],
    correcta: 1,
    alRevelar: async () => {
      await cargarPregunta(preguntaInicial);
      const c = candidatos();
      const antes = medir(mmr(c, 1).elegidos); const despues = medir(mmr(c, 0.3).elegidos);
      contExp.classList.remove('mx-oculto-hasta-predecir');
      construir();
      return { antes, despues };
    },
    explicacion: (_e, _a, r) => {
      if (!r?.antes) return `No pude hacer la búsqueda: ${r?.message || ''}`;
      const sube = r.despues.dispersion > r.antes.dispersion;
      return conGlosario(`Medido con esta pregunta: distancia media entre los elegidos en el mapa **${formatear(r.antes.dispersion, 3)} → ${formatear(r.despues.dispersion, 3)}**; fuentes distintas **${r.antes.fuentes} → ${r.despues.fuentes}**; parecido medio entre ellos (redundancia) ${formatear(r.antes.redundancia, 2)} → ${formatear(r.despues.redundancia, 2)}. ${sube ? 'Se dispersan' : 'Esta vez casi no se dispersan en el mapa (recuerda que el mapa es una sombra), pero la redundancia real baja'}: el castigo «(1 − λ) × parecido con lo ya elegido» hace que el 2.º, 3.º… prefieran trozos que aporten algo nuevo. El precio: la relevancia media baja de ${formatear(r.antes.relevancia, 3)} a ${formatear(r.despues.relevancia, 3)}.`);
    },
  });

  let mapa; let fases; let cifras; let tablaCurva; let notaCurva;
  function construir() {
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const input = h('input', { type: 'search', class: 'campo-consulta', value: S.pregunta, 'aria-label': 'Pregunta para MMR' });
    const btn = h('button', { class: 'btn btn-consulta btn-chico', type: 'button' }, 'BUSCAR ▶');
    const lanzar = async () => {
      const q = input.value.trim();
      if (!q) return;
      btn.disabled = true;
      try { await cargarPregunta(q); if (M.vivo()) pintar(true); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) mostrarError(fases.despues, e); } finally { btn.disabled = false; }
    };
    btn.onclick = lanzar;
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') lanzar(); });
    const btnBus = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'data-tip': 'Usa la pregunta que buscaste en el panel 01' }, '↺ PREGUNTA DEL PANEL 01');
    btnBus.onclick = () => { const b = M.bus(); if (b) { input.value = b.pregunta; lanzar(); } else M.ctx.toast('Primero busca algo en el panel 01.', { tipo: 'aviso' }); };
    const cL = h('div', { style: { minWidth: '240px', flex: 1 } });
    deslizador(cL, { etiqueta: 'λ (1 = solo parecido · 0 = solo variedad)', min: 0, max: 1, paso: 0.05, valor: S.lambda, formato: (v) => `λ = ${formatear(v, 2)}`, alCambiar: (v) => { S.lambda = v; pintar(false); } });
    const btnDup = h('button', { class: 'btn btn-chico', type: 'button', 'aria-pressed': 'false' }, 'CON LAS 5 COPIAS DEL PANEL 12: NO');
    btnDup.onclick = async () => {
      S.conDup = !S.conDup;
      btnDup.textContent = `CON LAS 5 COPIAS DEL PANEL 12: ${S.conDup ? 'SÍ' : 'NO'}`;
      btnDup.classList.toggle('activo', S.conDup); btnDup.setAttribute('aria-pressed', String(S.conDup));
      try { if (S.conDup && !S.dup) await cargarDup(); if (M.vivo()) { pintar(true); cargarCurva(); } } catch (e) { if (e.name !== 'AbortError') mostrarError(fases.despues, e); }
    };
    ctrl.append(h('div', { class: 'modos-libre', style: { flex: 2, minWidth: '260px' } }, input, btn), btnBus, cL, btnDup);

    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · top-5 normal (λ = 1)', 'LO DEL MEDIO · MMR elige uno a uno', 'DESPUÉS · top-5 con MMR'] });
    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    const izq = h('div', { class: 'pila' });
    const der = h('div', { class: 'pila' });
    grid.append(izq, der);
    mapa = dispersion(izq, [], {
      cuadrantes: true, alto: 420, radio: 5.5, ejes: { x: 'Eje 1 · PCA', y: 'Eje 2 · PCA' },
      alPasar: (pt) => pt.datos?.tip || pt.etiqueta,
      alClic: (pt) => { if (M.pts.has(pt.id)) M.mostrarDetalle(pt.id, { desplazar: true }); },
    });
    M.limpiezas.push(() => mapa.destruir());
    izq.append(leyendaMini([[COLORES.consulta, 'tu pregunta', 'estrella'], [COLORES.top, 'anillo + línea verde = elegido con MMR (número = orden)', 'anillo'], [COLORES.texto2, 'línea gris = estaba en el top-5 normal y MMR lo quitó', 'linea']]));
    izq.append(h('p', { class: 'lectura' }, 'elegidos más repartidos por el mapa = respuesta con más variedad · el parecido real se mide en 1024 dimensiones'));
    cifras = h('div', { class: 'mx-cifras' });
    der.append(cifras);
    der.append(h('div', { class: 'etiqueta' }, conGlosario('con las preguntas de evaluación (top-5, 20 candidatos)')));
    tablaCurva = tabla(der, [
      { clave: 'variante', titulo: 'variante' },
      { clave: 'fuentes_distintas', titulo: 'fuentes distintas', clase: 'num', formato: (v) => formatear(v, 2) },
      { clave: 'redundancia', titulo: 'redundancia', clase: 'num', formato: (v) => formatear(v, 3) },
      { clave: 'hit', titulo: 'hit@5', clase: 'num', formato: (v) => `${Math.round(v * 100)} %` },
    ], []);
    notaCurva = h('p', { class: 'lectura', style: { marginTop: 0 } });
    der.append(notaCurva);
    pintar(true);
    cargarCurva();
  }

  async function cargarCurva() {
    const clave = String(S.conDup);
    try {
      if (!S.curva[clave]) S.curva[clave] = await get(`/api/mapa/mmr_curva?duplicados=${S.conDup}`, { senal: M.ctx.senal });
      if (!M.vivo()) return;
      const c = S.curva[clave];
      tablaCurva.actualizar(c.filas);
      const base = c.filas[0]; const peor = c.filas.slice(1).reduce((a, f) => (f.hit < a.hit ? f : a), c.filas[0]);
      notaCurva.textContent = `redundancia = coseno medio entre los 5 elegidos (más bajo = más variados) · ${c.n_preguntas} preguntas${S.conDup ? ' con las copias en el corpus' : ''} · el precio de la variedad: hit@5 ${Math.round(base.hit * 100)} % → ${Math.round(peor.hit * 100)} % en el peor caso`;
    } catch (e) { if (e.name !== 'AbortError' && M.vivo()) mostrarError(notaCurva, e); }
  }

  function pintar(reencuadrar) {
    const c = candidatos();
    const normal = mmr(c, 1);
    const res = mmr(c, S.lambda);
    const idsMmr = res.elegidos.map((e) => e.id);
    const idsNormal = normal.elegidos.map((e) => e.id);
    const puntos = M.datos.puntos.map((pt) => ({ id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 5,
      datos: { tip: `${nombreFuente(pt.fuente)} › ${pt.seccion}\ncoseno con la pregunta: ${formatear(S.rel.get(pt.id), 3)}` } }));
    if (S.conDup && S.dup) S.dup.inyectados.filter((d) => d.tipo === 'copia').forEach((d) => puntos.push({ id: d.id, x: d.xy[0], y: d.xy[1], color: colorFuente(M.datos.fuentes.indexOf(d.fuente)), forma: 'cuadro', radio: 5.5, etiqueta: 'copia', datos: { tip: `Copia inyectada (${d.como})` } }));
    puntos.push({ id: 'consulta', x: S.qxy[0], y: S.qxy[1], color: COLORES.consulta, forma: 'estrella', radio: 10, etiqueta: 'tu pregunta', mostrarEtiqueta: true });
    mapa.ponerPuntos(puntos, { ajustar: reencuadrar || !mapa._ajustado });
    mapa._ajustado = true;
    mapa.resaltar(idsMmr, { color: COLORES.top });
    mapa.limpiarLineas();
    mapa.lineas('consulta', idsMmr, { color: COLORES.top, pulso: true, textos: idsMmr.map((_, i) => `${i + 1}`) });
    const quitados = idsNormal.filter((id) => !idsMmr.includes(id));
    if (quitados.length) mapa.lineas('consulta', quitados, { color: COLORES.texto3, pulso: false, grosor: 1 });

    const lista = (sel) => h('ol', { class: 'mx-lista' }, sel.map((e, i) => h('li', { class: e.copia ? 'mx-inyectado' : '', onclick: M.pts.has(e.id) ? () => M.mostrarDetalle(e.id, { desplazar: true }) : null },
      h('span', { class: 'p' }, `#${i + 1}`), muestra(M.datos.fuentes.indexOf(e.fuente)), h('span', { class: 'e' }, recortar(e.seccion, 30)), h('span', { class: 's' }, formatear(e.rel, 3)))));
    vaciar(fases.antes).append(lista(normal.elegidos));
    vaciar(fases.medio).append(h('div', { style: { fontSize: '12px', marginBottom: '4px' } }, conGlosario(`puntaje = ${formatear(S.lambda, 2)} × parecido a la pregunta − ${formatear(1 - S.lambda, 2)} × máx parecido con lo ya elegido`)),
      h('table', { class: 'tabla mx-tabla-mini' }, h('thead', {}, h('tr', {}, h('th', {}, 'paso'), h('th', {}, 'elige'), h('th', { class: 'num' }, 'parecido'), h('th', { class: 'num' }, 'repite'), h('th', { class: 'num' }, 'puntaje'))),
        h('tbody', {}, res.pasos.map((ps, i) => h('tr', { 'data-tip': ps.parecidoA ? `su trozo ya elegido más parecido: «${(c.find((x) => x.id === ps.parecidoA) || {}).seccion}»` : 'el primero siempre es el más parecido' },
          h('td', {}, i + 1), h('td', {}, recortar(c.find((x) => x.id === ps.id).seccion, 22)), h('td', { class: 'num' }, formatear(ps.rel, 3)),
          h('td', { class: 'num' }, i ? formatear(ps.maxSim, 3) : '—'), h('td', { class: 'num' }, formatear(ps.puntaje, 3)))))));
    vaciar(fases.despues).append(lista(res.elegidos));
    const a = medir(normal.elegidos); const d = medir(res.elegidos);
    vaciar(cifras).append(
      cifra('fuentes distintas', `${a.fuentes} → ${d.fuentes}`, { color: d.fuentes > a.fuentes ? COLORES.top : COLORES.texto, sub: 'λ = 1 → ahora' }),
      cifra('redundancia', `${formatear(a.redundancia, 2)} → ${formatear(d.redundancia, 2)}`, { tip: 'Coseno medio entre los elegidos: más bajo = dicen cosas más distintas' }),
      cifra('relevancia media', `${formatear(a.relevancia, 3)} → ${formatear(d.relevancia, 3)}`, { color: COLORES.consulta, tip: 'Coseno medio de los elegidos con la pregunta: el precio de la variedad' }),
      cifra('dispersión en el mapa', `${formatear(a.dispersion, 2)} → ${formatear(d.dispersion, 2)}`, { tip: 'Distancia media entre los elegidos en el mapa 2D' }));
  }
}
