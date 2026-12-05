/**
 * Utilidades compartidas por la estación #trocear y sus submódulos (trocear/*.js).
 * No dependen del estado de la estación.
 */
import { COLORES, conGlosario, h, mostrarError, vaciar } from '../../componentes.js';

/**
 * Igual que prediccion() pero la respuesta correcta se decide con el resultado REAL del experimento:
 * `resolver(i)` ejecuta el experimento y devuelve { correcta, explicacion }.
 */
export function prediccionViva(contenedor, op) {
  const el = h('div', { class: 'prediccion' });
  contenedor.append(el);
  function montar() {
    vaciar(el);
    el.append(h('div', { class: 'prediccion-cab' }, op.titulo || '¿Qué crees que pasará?'));
    el.append(h('div', { class: 'prediccion-pregunta' }, conGlosario(op.pregunta)));
    const botones = op.opciones.map((texto, i) => h('button', { class: 'prediccion-opcion', type: 'button', onclick: () => revelar(i) },
      h('span', { class: 'letra' }, String.fromCharCode(65 + i)), h('span', {}, conGlosario(texto)), h('span', { class: 'marca-res' })));
    el.append(h('div', { class: 'prediccion-opciones' }, botones));
    async function revelar(i) {
      botones.forEach((b) => { b.disabled = true; });
      botones[i].classList.add('elegida');
      const espera = h('div', { class: 'cargando', style: { padding: '8px 0 0' } }, h('span', { class: 'girador' }), op.textoEspera || 'Comprobando en vivo…');
      el.append(espera);
      let r;
      try {
        r = await op.resolver(i, (txt) => { espera.lastChild.textContent = txt; });
      } catch (e) {
        espera.remove();
        if (e?.name === 'AbortError') return;
        mostrarError(el, e, { vaciarAntes: false, reintentar: montar });
        return;
      }
      espera.remove();
      if (!r) return;
      const correctas = Array.isArray(r.correcta) ? r.correcta : [r.correcta];
      const acierto = correctas.includes(i);
      botones.forEach((b, j) => {
        if (correctas.includes(j)) { b.classList.add('correcta'); b.querySelector('.marca-res').textContent = '✔'; } else if (j === i) { b.classList.add('incorrecta'); b.querySelector('.marca-res').textContent = '✖'; }
      });
      const expl = typeof r.explicacion === 'string' ? conGlosario(r.explicacion) : r.explicacion;
      el.append(h('div', { class: `prediccion-explicacion ${acierto ? '' : 'fallo'}` },
        h('div', { class: 'veredicto', style: { color: acierto ? COLORES.top : COLORES.consulta } },
          acierto ? '✔ ¡Acertaste! Por qué pasa:' : '✖ No era esa. Por qué pasa:'),
        expl,
        h('div', { style: { marginTop: '8px' } }, h('button', { class: 'btn btn-chico btn-fantasma', onclick: () => { op.alReiniciar?.(); montar(); } }, '↻ Volver a intentarlo'))));
    }
  }
  montar();
  return { el, reiniciar: montar };
}

/** Bloque plegable «🔎 Profundizar · …» (opcional). `alAbrir(cuerpo)` se llama la primera vez que se abre. */
export function profundizar(titulo, alAbrir) {
  const cuerpo = h('div', { class: 'cuerpo' });
  const el = h('details', { class: 'tr-profundizar' }, h('summary', {}, `🔎 Profundizar · ${titulo}`), cuerpo);
  let abierto = false;
  el.addEventListener('toggle', () => {
    if (el.open && !abierto) { abierto = true; alAbrir?.(cuerpo); }
  });
  el.cuerpo = cuerpo;
  return el;
}

/** Fases 1 · ANTES → 2 · LO DEL MEDIO → 3 · DESPUÉS en vertical (para contenidos anchos). Devuelve los 3 cuerpos. */
export function tresFases(contenedor, titulos) {
  const etq = ['ANTES', 'LO DEL MEDIO', 'DESPUÉS'];
  const cuerpos = titulos.map((t, i) => {
    const cuerpo = h('div', { class: 'tr-fase-cuerpo' });
    contenedor.append(h('div', { class: 'tr-fase-v' }, h('div', { class: 'tr-fase-etq' }, h('b', {}, `${i + 1} · ${etq[i]}`), ' · ', conGlosario(t)), cuerpo));
    return cuerpo;
  });
  return { antes: cuerpos[0], medio: cuerpos[1], despues: cuerpos[2] };
}

/** Cifra grande con etiqueta (reutiliza el estilo .tr-cifra). */
export function cifra(valor, etq, { clase = '', tip, sub } = {}) {
  return h('div', { class: `tr-cifra ${clase}`, 'data-tip': tip || null }, h('div', { class: 'valor' }, String(valor), sub ? h('small', {}, sub) : null), h('div', { class: 'etq' }, etq));
}

export const pct = (x) => `${Math.round(x * 100)} %`;
export const f3 = (x) => (x == null ? '—' : Number(x).toFixed(3));
export const conSigno = (x, d = 3) => `${x > 0 ? '+' : ''}${Number(x).toFixed(d)}`;

/** Color de una celda de 0 a 1 (oscuro → verde = mejor), para mapas de calor de métricas. */
export function colorMetrica(v, { min = 0, max = 1 } = {}) {
  const t = Math.max(0, Math.min(1, (v - min) / ((max - min) || 1)));
  const a = [17, 24, 39];
  const b = [61, 220, 132];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
}
/** Color de una celda de cantidad (oscuro → cian), para «cuántos trozos» o «cuántos tokens». */
export function colorCantidad(v, min, max) {
  const t = Math.max(0, Math.min(1, (v - min) / ((max - min) || 1)));
  const a = [17, 24, 39];
  const b = [34, 211, 238];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
}

/** Texto con un fragmento resaltado (insensible a mayúsculas y tildes). */
export function resaltarFragmento(texto, frag, clase = 'tr-ganador-texto') {
  const caja = h('div', { class: clase });
  if (!frag) { caja.append(texto); return caja; }
  const norm = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
  const i = norm(texto).indexOf(norm(frag));
  if (i < 0) { caja.append(texto); return caja; }
  caja.append(texto.slice(0, i), h('mark', {}, texto.slice(i, i + frag.length)), texto.slice(i + frag.length));
  return caja;
}

/** Selector de pregunta de datos/evaluacion.json. */
export function selectorPregunta(preguntas, valorInicial, etiqueta = 'Pregunta de prueba') {
  return h('select', { 'aria-label': etiqueta },
    preguntas.map((p) => h('option', { value: p.id, selected: p.id === valorInicial }, `${p.pregunta}  ·  ${p.fuente}`)));
}

/**
 * Gráfico de líneas sencillo en SVG (una línea por serie, eje X categórico).
 * @param {HTMLElement} cont
 * @param {{xs:(string|number)[], series:{nombre:string, color:string, valores:(number|null)[], notas?:(string|null)[], grosor?:number}[],
 *          ejeX:string, ejeY:string, min?:number, max?:number, formatoY?:(v:number)=>string, alto?:number}} op
 */
export function graficoLineas(cont, op) {
  const W = 760;
  const H = op.alto || 260;
  const m = { izq: 50, der: 16, arr: 16, aba: 40 };
  const ancho = W - m.izq - m.der;
  const alto = H - m.arr - m.aba;
  const todos = op.series.flatMap((s) => s.valores).filter((v) => v != null);
  const minV = op.min ?? Math.floor((Math.min(...todos) - 0.03) * 20) / 20;
  const maxV = op.max ?? Math.ceil((Math.max(...todos) + 0.03) * 20) / 20;
  const fy = op.formatoY || ((v) => v.toFixed(2));
  const n = op.xs.length;
  const x = (i) => m.izq + (n <= 1 ? ancho / 2 : (i / (n - 1)) * ancho);
  const y = (v) => m.arr + alto - ((v - minV) / ((maxV - minV) || 1)) * alto;
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${op.ejeY} según ${op.ejeX}` });
  const pasos = 4;
  for (let k = 0; k <= pasos; k++) {
    const v = minV + ((maxV - minV) * k) / pasos;
    svg.append(h('svg:line', { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(h('svg:text', { x: m.izq - 6, y: y(v) + 3, 'text-anchor': 'end', 'font-size': 10, class: 'tr-eje' }, fy(v)));
  }
  op.xs.forEach((xv, i) => svg.append(h('svg:text', { x: x(i), y: m.arr + alto + 14, 'text-anchor': 'middle', 'font-size': 10.5, class: 'tr-eje' }, String(xv))));
  svg.append(h('svg:text', { x: 13, y: m.arr + alto / 2, 'font-size': 10, transform: `rotate(-90 13 ${m.arr + alto / 2})`, 'text-anchor': 'middle', class: 'tr-eje' }, op.ejeY));
  svg.append(h('svg:text', { x: m.izq + ancho / 2, y: H - 6, 'font-size': 10, 'text-anchor': 'middle', class: 'tr-eje' }, op.ejeX));
  for (const s of op.series) {
    const pts = s.valores.map((v, i) => (v == null ? null : `${x(i).toFixed(1)},${y(v).toFixed(1)}`)).filter(Boolean).join(' ');
    svg.append(h('svg:polyline', { points: pts, fill: 'none', stroke: s.color, 'stroke-width': s.grosor || 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    s.valores.forEach((v, i) => {
      if (v == null) return;
      const nota = s.notas?.[i];
      const g = h('svg:g', { 'data-tip': `${s.nombre} · ${op.ejeX}: ${op.xs[i]}\n${op.ejeY}: ${fy(v)}${nota ? `\n${nota}` : ''}` });
      g.append(h('svg:circle', { cx: x(i), cy: y(v), r: nota ? 5 : 3.6, fill: nota ? COLORES.fondo : s.color, stroke: s.color, 'stroke-width': nota ? 2 : 0 }));
      svg.append(g);
    });
  }
  cont.append(h('div', { class: 'tr-lineas' }, svg));
}
