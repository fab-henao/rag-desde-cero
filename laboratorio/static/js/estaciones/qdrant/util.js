/**
 * qdrant/util.js — piezas comunes de los experimentos extra de la estación #qdrant (submódulo; no es una estación).
 *
 *   API                         '/api/qdrant_extra' (laboratorio/api/qdrant_extra.py)
 *   bloque(cont, op)            sub-experimento dentro de un panel: código "03·B" + título + "Qué estás viendo"
 *   profundizar(cont, titulo, alAbrir)   bloque opcional "🔎 Profundizar" (cerrado; se monta al abrirlo)
 *   tablaTop(filas, op)         tabla de resultados (puesto, fuente, sección, texto, score) con marcas por fila
 *   lineas(cont, op)            gráfico de líneas SVG (eje X logarítmico opcional), con leyenda y lectura
 *   verRegistros(regs, titulo)  desplegable con las peticiones REST reales
 *   codigo(texto)               bloque <pre> de código
 */
import {
  COLORES, alfa, colorFuente, conGlosario, formatear, h, lectura, leyenda,
} from '../../componentes.js';
import { listaRegistros } from '../_rest-vista.js';

export const API = '/api/qdrant_extra';
export const FUENTES_LAB = ['historia.md', 'maquina_vesta_3000.md', 'menu.md', 'politicas_empleados.md', 'preguntas_frecuentes.md', 'sostenibilidad.md'];
export const f3 = (x) => formatear(x, 3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)} %`;
export const miles = (n) => Number(n).toLocaleString('es');

export function colorDe(fuente) {
  return FUENTES_LAB.includes(fuente) ? colorFuente(fuente, FUENTES_LAB) : COLORES.texto3;
}

/** Sub-experimento numerado dentro de un panel existente. */
export function bloque(cont, { codigo, titulo, queVes, acento }) {
  const cuerpo = h('div', { class: 'qx-bloque-cuerpo' });
  const el = h('div', { class: `qx-bloque ${acento ? `qx-acento-${acento}` : ''}` },
    h('div', { class: 'qx-bloque-cab' }, h('span', { class: 'qx-cod' }, codigo), h('h3', {}, titulo)),
    queVes ? h('div', { class: 'qx-quees' }, h('b', {}, 'Qué estás viendo: '), conGlosario(queVes)) : null,
    cuerpo);
  cont.append(el);
  return { el, cuerpo };
}

/** Bloque opcional "🔎 Profundizar" (cerrado). `alAbrir(cuerpo)` se ejecuta la primera vez que se abre. */
export function profundizar(cont, titulo, alAbrir) {
  const cuerpo = h('div', { class: 'qx-prof-cuerpo' });
  const d = h('details', { class: 'qx-prof' }, h('summary', {}, h('b', {}, '🔎 Profundizar · '), conGlosario(titulo)), cuerpo);
  let hecho = false;
  d.addEventListener('toggle', () => { if (d.open && !hecho) { hecho = true; alAbrir?.(cuerpo); } });
  cont.append(d);
  return d;
}

/**
 * Tabla de resultados.
 * @param {{score:number, fuente:string, seccion:string, texto:string}[]} filas
 * @param {{marcar?:(fila)=>'top'|'error'|'consulta'|null, extra?:{titulo:string, valor:(fila)=>any}[], scoreTitulo?:string, decimales?:number, vacio?:string}} [op]
 */
export function tablaTop(filas, op = {}) {
  if (!filas?.length) return h('div', { class: 'vacio qx-vacio' }, op.vacio || '0 resultados');
  const dec = op.decimales ?? 3;
  return h('div', { class: 'tabla-envoltura' }, h('table', { class: 'tabla qx-top' },
    h('thead', {}, h('tr', {}, h('th', { class: 'num' }, '#'), h('th', {}, 'fuente · sección'),
      ...(op.extra || []).map((e) => h('th', {}, e.titulo)), h('th', { class: 'num' }, op.scoreTitulo || 'score'))),
    h('tbody', {}, filas.map((f, i) => {
      const marca = op.marcar?.(f);
      return h('tr', { class: marca ? `qx-marca-${marca}` : '', 'data-tip': f.texto || null },
        h('td', { class: 'num secundario' }, String(i + 1)),
        h('td', {}, h('span', { class: 'qd-fuente' }, h('span', { class: 'qd-punto', style: { background: colorDe(f.fuente) } }), f.fuente),
          h('div', { class: 'secundario qx-seccion' }, f.seccion || '')),
        ...(op.extra || []).map((e) => { const v = e.valor(f); return h('td', {}, v instanceof Node ? v : String(v ?? '')); }),
        h('td', { class: 'num mono' }, formatear(f.score, dec)));
    }))));
}

/** Desplegable con las peticiones REST reales a Qdrant. */
export function verRegistros(regs, titulo = 'Ver las peticiones reales a Qdrant') {
  const lista = (regs || []).filter(Boolean);
  if (!lista.length) return h('span');
  return h('details', { class: 'qd-detalles qx-regs' }, h('summary', {}, `${titulo} (${lista.length})`),
    h('div', { style: { padding: '0 10px 10px' } }, listaRegistros(lista, { abrir: () => false })));
}

export function codigo(texto) { return h('pre', { class: 'qx-codigo' }, texto); }

export function nota(texto, clase = 'caja-info') { return h('div', { class: `${clase} qx-nota` }, conGlosario(texto)); }

/**
 * Gráfico de líneas SVG.
 * @param {HTMLElement} cont
 * @param {{series:{nombre:string, color:string, puntos:{x:number, y:number}[], discontinua?:boolean}[],
 *          ejeX:string, ejeY:string, logX?:boolean, minY?:number, maxY?:number, formatoX?:(v)=>string, formatoY?:(v)=>string,
 *          alto?:number, lectura?:string, marcasX?:number[]}} op
 */
export function lineas(cont, op) {
  const W = 520;
  const H = op.alto || 230;
  const m = { i: 52, d: 14, a: 14, b: 40 };
  const todos = op.series.flatMap((s) => s.puntos);
  const xs = op.marcasX || [...new Set(todos.map((p) => p.x))].sort((a, b) => a - b);
  const fx = op.logX ? (v) => Math.log10(v) : (v) => v;
  const x0 = fx(Math.min(...xs));
  const x1 = fx(Math.max(...xs));
  const minY = op.minY ?? Math.min(0, ...todos.map((p) => p.y));
  const maxY = op.maxY ?? Math.max(...todos.map((p) => p.y), 1e-9) * 1.12;
  const px = (v) => m.i + ((fx(v) - x0) / ((x1 - x0) || 1)) * (W - m.i - m.d);
  const py = (v) => H - m.b - ((v - minY) / ((maxY - minY) || 1)) * (H - m.a - m.b);
  const fX = op.formatoX || ((v) => String(v));
  const fY = op.formatoY || ((v) => formatear(v, 2));
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'qx-lineas', role: 'img', 'aria-label': `${op.ejeY} según ${op.ejeX}` });
  for (let i = 0; i <= 4; i++) {
    const v = minY + ((maxY - minY) * i) / 4;
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: py(v), y2: py(v), stroke: COLORES.borde, 'stroke-width': 1 }),
      h('svg:text', { x: m.i - 6, y: py(v) + 4, 'text-anchor': 'end', class: 'qx-eje' }, fY(v)));
  }
  xs.forEach((v) => svg.append(h('svg:text', { x: px(v), y: H - m.b + 16, 'text-anchor': 'middle', class: 'qx-eje' }, fX(v))));
  svg.append(h('svg:text', { x: (W + m.i) / 2, y: H - 6, 'text-anchor': 'middle', class: 'qx-eje-tit' }, op.ejeX),
    h('svg:text', { x: 12, y: (H - m.b) / 2, 'text-anchor': 'middle', class: 'qx-eje-tit', transform: `rotate(-90 12 ${(H - m.b) / 2})` }, op.ejeY));
  for (const s of op.series) {
    const pts = [...s.puntos].sort((a, b) => a.x - b.x);
    if (pts.length > 1) {
      svg.append(h('svg:polyline', {
        points: pts.map((p) => `${px(p.x)},${py(p.y)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2.2,
        'stroke-dasharray': s.discontinua ? '5 4' : null,
      }));
    }
    pts.forEach((p) => svg.append(h('svg:circle', { cx: px(p.x), cy: py(p.y), r: 4, fill: s.color, 'data-tip': `${s.nombre} · ${fX(p.x)} → ${fY(p.y)}` })));
  }
  const caja = h('div', { class: 'qx-grafico' }, svg);
  cont.append(caja);
  leyenda(caja, op.series.map((s) => ({ color: s.color, etiqueta: s.nombre, forma: 'linea' })));
  if (op.lectura) caja.append(lectura(op.lectura));
  return caja;
}

/** Chip pequeño de color libre. */
export function etiquetaColor(texto, color) {
  return h('span', { class: 'qx-etq', style: { color, borderColor: alfa(color, 0.55), background: alfa(color, 0.1) } }, texto);
}

/** Envuelve una acción asíncrona: estado del panel + error con "cómo arreglarlo". */
export async function conEstado(p, destino, fn, { mostrarError, cargando, texto = 'Midiendo en vivo…' }) {
  p.ponerEstado('vivo');
  if (cargando && destino) cargando(destino, texto);
  try {
    const r = await fn();
    p.ponerEstado(null);
    return r;
  } catch (e) {
    if (e.name === 'AbortError') return null;
    p.ponerEstado('ERROR', 'error');
    if (destino) mostrarError(destino, e);
    return null;
  }
}
