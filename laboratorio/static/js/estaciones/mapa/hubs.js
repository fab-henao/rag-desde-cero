/**
 * Panel 17 · Trozos populares (hubness) (N5.18).
 * POST /api/mapa/hubs → lanza las preguntas de evaluacion.json + preguntas generadas por gemma3:4b y cuenta cuántas veces
 * sale cada trozo en el top-5, en tres variantes: original, espacio centrado y sin los trozos tipo índice.
 */
import { post } from '../../api.js';
import {
  COLORES, antesMedioDespues, barras, colorFuente, conGlosario, dispersion, formatear, h, mostrarError, prediccion,
  segmentado, tabla, vaciar,
} from '../../componentes.js';
import { cifra, cuerpoTrozo, leyendaMini, nombreFuente, panelProfundizar, recortar } from './util.js';

const NOMBRE = { original: 'original', centrado: 'tras centrar', sin_indice: 'sin trozos tipo índice' };

export function panelHubs(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 17, titulo: 'Trozos populares: los que salen en todas partes', nivel: 'nivel 5', amplia: 'panel 01 (el mapa)',
    queVes: 'Se lanzan muchas preguntas distintas y se cuenta cuántas veces sale cada trozo en el [[top-k|top-5]]. En el mapa, cada punto crece según esas apariciones: los más grandes son los [[hubness|hubs]], trozos que «se cuelan» en resultados de preguntas muy distintas. Después, repite tras centrar el espacio o tras quitar los trozos tipo índice.',
    ayuda: 'En espacios de muchas dimensiones algunos vectores quedan cerca de casi todo (Radovanović y otros, 2010): son los **hubs**, y aparecen en muchos top-k aunque no sean la mejor respuesta. Se detectan **contando apariciones**: si todo fuera justo, cada trozo saldría `k × preguntas / trozos` veces. Mitigaciones que puedes probar: **centrar** (restar a cada vector, trozos y preguntas, el vector medio de los 40 trozos y volver a [[normalizar]]: quita la dirección que todos comparten) y **quitar los trozos tipo índice** (aquí, las secciones «Introducción», que presentan el documento sin responder nada). Las preguntas son las 20 de `datos/evaluacion.json` más 10 por documento escritas por gemma3:4b (la primera vez tarda ~1 minuto; luego quedan guardadas mientras el servidor siga encendido).',
    resumen: 'Lanza decenas de preguntas y cuenta qué trozos salen **siempre**. ¿Hay trozos «populares» que se cuelan en todas partes? ¿Se arregla centrando el espacio?',
    montar: (zona, p) => montar(zona, p, M),
  });
}

function montar(zona, p, M) {
  const S = { r: null, variante: 'original', generadas: true };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  const ctrl0 = h('div', { class: 'mx-controles' });
  const chk = h('input', { type: 'checkbox', checked: true, onchange: (e) => { S.generadas = e.target.checked; } });
  ctrl0.append(h('label', { class: 'mx-check' }, chk, 'añadir 60 preguntas generadas por gemma3:4b (≈1 min la primera vez)'));
  zona.prepend(ctrl0);
  const pedir = async () => {
    p.ponerEstado('vivo');
    const espera = h('div', { class: 'cargando', style: { padding: '6px 0' } }, h('span', { class: 'girador' }), S.generadas ? 'Generando preguntas con gemma3:4b y buscándolas (la primera vez tarda ~1 min)…' : 'Buscando las 20 preguntas…');
    ctrl0.append(espera);
    try {
      const r = await post('/api/mapa/hubs', { generadas: S.generadas, k: 5 }, { senal: M.ctx.senal });
      if (M.vivo()) { S.r = r; p.ponerEstado(`${r.n_preguntas} PREGUNTAS`, 'ok'); }
      return r;
    } finally { espera.remove(); }
  };
  prediccion(contPred, {
    titulo: 'Antes de contar: ¿qué crees?',
    pregunta: 'Lanzas muchas preguntas distintas y cuentas cuántas veces sale cada uno de los 40 trozos en el top-5. ¿Qué encontrarás?',
    opciones: ['Todos salen más o menos las mismas veces', 'Unos pocos salen muchísimo (hubs) y otros casi nunca', 'Solo salen trozos de un documento'],
    correcta: 1,
    alRevelar: async () => { const r = await pedir(); contExp.classList.remove('mx-oculto-hasta-predecir'); construir(); return r; },
    explicacion: (_e, _a, r) => {
      if (!r?.variantes) return `No pude contar: ${r?.message || ''}`;
      const o = r.variantes.original;
      const t = M.pts.get(o.top[0].id);
      return conGlosario(`Medido con ${r.n_preguntas} preguntas (${r.n_evaluacion} de evaluación + ${r.n_generadas} generadas): si fuera justo, cada trozo saldría **${formatear(o.esperado, 1)}** veces. «${recortar(t?.seccion, 30)}» sale **${o.max}** (${formatear(o.max_sobre_esperado, 1)} veces lo esperado) y **${o.nunca}** trozos no salen nunca. ${o.top.some((x) => x.es_indice) ? 'Algunos hubs son trozos tipo índice.' : `Curiosamente, aquí los hubs **no** son los trozos tipo índice (las «Introducción» salen poco): son ${o.top.slice(0, 3).map((x) => `«${M.pts.get(x.id)?.seccion}»`).join(', ')}, trozos que quedan cerca de preguntas de temas muy distintos. Por eso se detectan **contando**, no adivinando.`} ${r.aviso ? `⚠ ${r.aviso}` : ''}`);
    },
  });

  let mapa; let fases; let cifras; let contBarras; let grafB; let tablaV; let contTop;
  function construir() {
    const r = S.r;
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const cV = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'repetir el conteo…'));
    segmentado(cV, [{ valor: 'original', texto: 'ORIGINAL' }, { valor: 'centrado', texto: 'TRAS CENTRAR' }, { valor: 'sin_indice', texto: 'SIN TROZOS ÍNDICE' }], { valor: S.variante, alCambiar: (v) => { S.variante = v; pintar(); } });
    const btnOtra = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↻ VOLVER A LANZAR');
    btnOtra.onclick = async () => { try { await pedir(); if (M.vivo()) pintar(); } catch (e) { if (e.name !== 'AbortError') mostrarError(fases.despues, e); } };
    ctrl.append(cV, btnOtra);
    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · conteo original', 'LO DEL MEDIO · la mitigación', 'DESPUÉS · conteo nuevo'] });
    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    const izq = h('div', { class: 'pila' });
    const der = h('div', { class: 'pila' });
    grid.append(izq, der);
    mapa = dispersion(izq, [], {
      cuadrantes: true, alto: 440, radio: 5, ejes: { x: 'Eje 1 · PCA', y: 'Eje 2 · PCA' },
      alPasar: (pt) => pt.datos?.tip || pt.etiqueta,
      alClic: (pt) => { if (M.pts.has(pt.id)) M.mostrarDetalle(pt.id, { desplazar: true }); },
    });
    M.limpiezas.push(() => mapa.destruir());
    izq.append(leyendaMini([[COLORES.texto2, 'tamaño = veces que sale en el top-5'], [COLORES.consulta, 'anillo ámbar = los 5 más populares (hubs)', 'anillo'], [COLORES.error, '■ = trozo tipo índice («Introducción»)', 'anillo']]));
    izq.append(h('p', { class: 'lectura' }, 'punto más grande = se cuela en más resultados · punto diminuto = casi nunca sale'));
    cifras = h('div', { class: 'mx-cifras' });
    der.append(cifras);
    contBarras = h('div');
    der.append(h('div', { class: 'etiqueta' }, 'los 10 trozos que más salen'), contBarras);
    grafB = barras(contBarras, [], { formato: (v) => `${v}×` });
    contTop = h('div');
    der.append(contTop);
    tablaV = tabla(contExp, [
      { clave: 'n', titulo: 'variante' }, { clave: 'max', titulo: 'máx / esperado', clase: 'num' }, { clave: 'nunca', titulo: 'nunca salen', clase: 'num' },
      { clave: 'asim', titulo: 'asimetría', clase: 'num' }, { clave: 'hit', titulo: 'hit@5', clase: 'num' }, { clave: 'mrr', titulo: 'MRR', clase: 'num' }, { clave: 'margen', titulo: 'margen', clase: 'num' },
    ], []);
    contExp.append(h('p', { class: 'lectura' }, conGlosario('asimetría = cuánto se «estira» la cola de los populares (0 = simétrico; más alto = más hubs) · hit@5 y [[mrr|MRR]] con las 19 preguntas de evaluación · margen = coseno del trozo correcto menos el del mejor incorrecto (más alto = el correcto destaca más)')));
    pintar();
  }

  function pintar() {
    const r = S.r;
    const v = r.variantes[S.variante];
    const o = r.variantes.original;
    const indice = new Set(r.indice);
    const maxC = Math.max(...Object.values(v.conteo), 1);
    const huecos = S.variante === 'sin_indice' ? indice : new Set();
    const topIds = v.top.map((x) => x.id);
    mapa.ponerPuntos(M.datos.puntos.filter((pt) => !huecos.has(pt.id)).map((pt) => {
      const c = v.conteo[pt.id];
      return { id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 2.5 + 11 * Math.sqrt(c / maxC), forma: indice.has(pt.id) ? 'cuadro' : 'circulo', mostrarEtiqueta: topIds.includes(pt.id),
        datos: { tip: `${nombreFuente(pt.fuente)} › ${pt.seccion}\nsale ${c} veces en el top-5 (esperado ${formatear(v.esperado, 1)})${indice.has(pt.id) ? '\n(trozo tipo índice)' : ''}` } };
    }), { ajustar: !mapa._ajustado });
    mapa._ajustado = true;
    mapa.resaltar(topIds, { color: COLORES.consulta });
    grafB.actualizar(Object.entries(v.conteo).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([id, c]) => {
      const pt = M.pts.get(id);
      return { etiqueta: recortar(pt?.seccion, 22), valor: c, color: colorFuente(pt?.fuente_indice ?? 0), detalle: `${nombreFuente(pt?.fuente)} · original: ${o.conteo[id]}×` };
    }));
    vaciar(contTop).append(h('details', { class: 'mx-detalles' }, h('summary', {}, `Leer los 5 más populares (${NOMBRE[S.variante]})`),
      ...v.top.map((x) => h('div', { class: 'mx-hub-texto' }, h('b', {}, `${x.veces}× · ${M.pts.get(x.id)?.seccion}`), h('div', { class: 'secundario' }, recortar(cuerpoTrozo(M.pts.get(x.id)?.texto), 220))))));
    vaciar(cifras).append(
      cifra('esperado por trozo', formatear(v.esperado, 1), { sub: `${r.n_preguntas} preguntas × 5 / ${v.activos} trozos` }),
      cifra('el más popular', `${v.max}×`, { color: COLORES.consulta, sub: `${formatear(v.max_sobre_esperado, 1)} × lo esperado` }),
      cifra('nunca salen', String(v.nunca), { tip: 'Trozos que no aparecen en ningún top-5 (anti-hubs)' }));
    vaciar(fases.antes).append(conGlosario(`Más popular: «${recortar(M.pts.get(o.top[0].id)?.seccion, 26)}» **${o.max}×** (esperado ${formatear(o.esperado, 1)}) · ${o.nunca} nunca salen · asimetría ${formatear(o.asimetria, 2)}.`));
    vaciar(fases.medio).append(conGlosario(S.variante === 'original'
      ? 'Elige **TRAS CENTRAR** o **SIN TROZOS ÍNDICE** arriba para aplicar una mitigación y volver a contar.'
      : S.variante === 'centrado'
        ? 'A cada vector (trozos y preguntas) se le resta el **vector medio** de los 40 trozos y se vuelve a normalizar. Así desaparece la dirección que todos comparten y que hace que algunos queden «cerca de todo».'
        : `Se quitan los ${r.indice.length} trozos tipo índice (secciones «Introducción») antes de buscar.`));
    vaciar(fases.despues).append(conGlosario(S.variante === 'original' ? '—' : `Más popular: «${recortar(M.pts.get(v.top[0].id)?.seccion, 26)}» **${v.max}×** (esperado ${formatear(v.esperado, 1)}) · ${v.nunca} nunca salen · asimetría **${formatear(o.asimetria, 2)} → ${formatear(v.asimetria, 2)}** · margen ${formatear(o.margen, 3)} → ${formatear(v.margen, 3)}.`));
    tablaV.actualizar(['original', 'centrado', 'sin_indice'].map((k) => {
      const x = r.variantes[k];
      return { n: h('span', { style: { color: k === S.variante ? COLORES.consulta : '' } }, `${k === S.variante ? '▶ ' : ''}${NOMBRE[k]}`), max: formatear(x.max_sobre_esperado, 2), nunca: x.nunca, asim: formatear(x.asimetria, 2), hit: `${Math.round(x.hit * 100)} %`, mrr: formatear(x.mrr, 3), margen: formatear(x.margen, 3) };
    }));
  }
}
