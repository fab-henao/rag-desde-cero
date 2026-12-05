/**
 * Troceado SEMÁNTICO (estación #trocear, concepto N4.10).
 *
 * El servidor (/api/trocear_extra/semantico) devuelve las frases del documento con su posición y el coseno
 * entre cada par de frases vecinas. Aquí, en el navegador, se decide el corte AL INSTANTE:
 *   umbral = percentil p de esos cosenos  →  se corta después de la frase i si coseno(i, i+1) ≤ umbral.
 * El resultado tiene la misma forma que /api/trocear, así que los paneles 2, 3 y 4 lo pintan igual.
 */
import { COLORES, alfa, h, vaciar } from '../../componentes.js';

/** Percentil con interpolación lineal (igual que numpy.percentile, que usa el servidor en el torneo). */
export function percentilLineal(valores, p) {
  if (!valores.length) return 1;
  const s = [...valores].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return s[lo] + (s[hi] - s[lo]) * (idx - lo);
}

/** Grupos de frases consecutivas: [[0,1,2],[3,4],...]. */
export function gruposSemanticos(cosVecinas, umbral) {
  const grupos = [];
  let actual = [0];
  cosVecinas.forEach((c, i) => {
    if (c <= umbral) { grupos.push(actual); actual = [i + 1]; } else actual.push(i + 1);
  });
  grupos.push(actual);
  return grupos;
}

/** Convierte la respuesta de /semantico + un percentil en un objeto con la forma de /api/trocear. */
export function datosSemanticos(r, percentil) {
  const t0 = performance.now();
  const umbral = percentilLineal(r.cos_vecinas, percentil);
  const grupos = gruposSemanticos(r.cos_vecinas, umbral);
  const original = r.texto_original;
  const trozos = grupos.map((g, i) => {
    const inicio = r.frases[g[0]].inicio;
    const fin = r.frases[g[g.length - 1]].fin;
    const texto = original.slice(inicio, fin);
    return { indice: i, texto, inicio, fin, longitud: texto.length, exacto: true, solapa_con_anterior: 0, frases: g };
  });
  const L = trozos.map((t) => t.longitud);
  const cubiertos = L.reduce((a, b) => a + b, 0);
  return {
    fuente: r.fuente, estrategia: 'semantico', tamano: null, solapamiento: 0, percentil, umbral,
    texto_original: original, trozos, grupos,
    estadisticas: {
      n_trozos: trozos.length, caracteres_originales: original.length,
      longitud_media: L.length ? cubiertos / L.length : 0, longitud_min: Math.min(...L), longitud_max: Math.max(...L),
      caracteres_solapados: 0, cobertura: original.length ? cubiertos / original.length : 0, palabras_cortadas: 0,
      ms: Math.round((performance.now() - t0) * 10) / 10,
    },
  };
}

/**
 * Curva del coseno entre frases vecinas, con la línea del umbral y los cortes ✂.
 * @param {HTMLElement} cont
 * @param {object} r      respuesta de /semantico
 * @param {object} datos  resultado de datosSemanticos
 * @param {{colorTrozo:(i:number)=>string, alElegir:(i:number)=>void}} op
 */
export function pintarCurva(cont, r, datos, op) {
  vaciar(cont);
  const cv = r.cos_vecinas;
  const W = 760;
  const H = 210;
  const m = { izq: 44, der: 14, arr: 16, aba: 34 };
  const ancho = W - m.izq - m.der;
  const alto = H - m.arr - m.aba;
  const minV = Math.max(-1, Math.floor((Math.min(...cv) - 0.05) * 10) / 10);
  const maxV = Math.min(1, Math.ceil((Math.max(...cv) + 0.05) * 10) / 10);
  const n = r.frases.length;
  const x = (i) => m.izq + (n <= 1 ? 0 : (i / (n - 1)) * ancho);   // i = índice de frase (0..n-1)
  const xb = (i) => (x(i) + x(i + 1)) / 2;                         // frontera entre la frase i y la i+1
  const y = (v) => m.arr + alto - ((v - minV) / ((maxV - minV) || 1)) * alto;
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Coseno entre frases vecinas y cortes del troceado semántico' });

  // bandas de fondo: una por trozo, con su color
  const trozoDeFrase = new Array(n);
  datos.grupos.forEach((g, ti) => {
    g.forEach((fi) => { trozoDeFrase[fi] = ti; });
    const x0 = g[0] === 0 ? m.izq : xb(g[0] - 1);
    const x1 = g[g.length - 1] === n - 1 ? W - m.der : xb(g[g.length - 1]);
    const banda = h('svg:rect', {
      x: x0, y: m.arr, width: Math.max(1, x1 - x0), height: alto, fill: alfa(op.colorTrozo(ti), 0.13), class: 'tr-banda',
      'data-tip': `Trozo #${ti}: frases ${g[0]}–${g[g.length - 1]} (${datos.trozos[ti].longitud} caracteres) · clic para verlo`,
    });
    banda.addEventListener('click', () => op.alElegir(ti));
    svg.append(banda);
  });
  // rejilla
  for (const v of [minV, (minV + maxV) / 2, maxV]) {
    svg.append(h('svg:line', { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(h('svg:text', { x: m.izq - 6, y: y(v) + 3, 'text-anchor': 'end', 'font-size': 10 }, v.toFixed(2)));
  }
  svg.append(h('svg:text', { x: 11, y: m.arr + alto / 2, 'font-size': 10, transform: `rotate(-90 11 ${m.arr + alto / 2})`, 'text-anchor': 'middle' }, 'coseno'));
  svg.append(h('svg:text', { x: m.izq + ancho / 2, y: H - 4, 'font-size': 10, 'text-anchor': 'middle' }, 'frontera entre la frase i y la i+1 (orden del documento) →'));
  // curva
  const pts = cv.map((c, i) => `${xb(i).toFixed(1)},${y(c).toFixed(1)}`).join(' ');
  svg.append(h('svg:polyline', { points: pts, fill: 'none', stroke: COLORES.vector, 'stroke-width': 1.8, 'stroke-linejoin': 'round' }));
  // umbral
  svg.append(h('svg:line', { x1: m.izq, x2: W - m.der, y1: y(datos.umbral), y2: y(datos.umbral), stroke: COLORES.texto, 'stroke-width': 1.3, 'stroke-dasharray': '6 4' }));
  svg.append(h('svg:text', { x: W - m.der - 4, y: y(datos.umbral) - 5, 'text-anchor': 'end', 'font-size': 10.5, fill: COLORES.texto },
    `umbral = percentil ${datos.percentil} → ${datos.umbral.toFixed(3)}`));
  // puntos (los que quedan por debajo del umbral son cortes)
  cv.forEach((c, i) => {
    const corta = c <= datos.umbral;
    const a = r.frases[i].texto;
    const b = r.frases[i + 1].texto;
    const corto = (s) => (s.length > 70 ? `${s.slice(0, 70)}…` : s);
    const g = h('svg:g', {
      class: 'tr-punto-sem',
      'data-tip': `Frases ${i} ↔ ${i + 1}: coseno ${c.toFixed(3)}${corta ? '  ✂ AQUÍ SE CORTA (≤ umbral)' : '  (se quedan juntas)'}\n«${corto(a)}»\n«${corto(b)}»`,
    });
    g.append(h('svg:circle', { cx: xb(i), cy: y(c), r: corta ? 4.5 : 3, fill: corta ? COLORES.fondo : COLORES.vector, stroke: corta ? COLORES.texto : 'none', 'stroke-width': 1.6 }));
    if (corta) {
      g.append(h('svg:line', { x1: xb(i), x2: xb(i), y1: m.arr, y2: m.arr + alto, stroke: alfa(COLORES.texto, 0.35), 'stroke-width': 1, 'stroke-dasharray': '2 3' }));
      g.append(h('svg:text', { x: xb(i), y: m.arr + 9, 'text-anchor': 'middle', 'font-size': 11, fill: COLORES.texto }, '✂'));
    }
    g.addEventListener('click', () => op.alElegir(trozoDeFrase[i + (corta ? 1 : 0)]));
    svg.append(g);
  });
  cont.append(h('div', { class: 'tr-curva' }, svg));
}
