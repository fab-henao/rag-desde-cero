/**
 * Utilidades de la estación #comparar-modelos: colores por modelo, formatos, bloque «🔎 Profundizar»
 * y gráficos SVG/canvas pequeños y sin librerías (líneas, barras agrupadas, histogramas, dispersión,
 * mapas de calor y códigos de barras con la MISMA escala para vectores de distinto largo).
 */
import { COLORES, alfa, conGlosario, h, vaciar } from '../../componentes.js';

// ------------------------------------------------------------------ modelos
export const COLOR_MODELO = {
  'all-minilm': '#b5e04a',
  'nomic-embed-text': '#ff8a4c',
  'nomic-embed-text+prefijos': '#ffc08f',
  'bge-m3': '#5b8def',
  'qwen3-embedding:4b': '#ff7eb6',
  'qwen3-embedding:4b+instruccion': '#ffb3d4',
  'gemma3:4b': '#e05cc8',
  'llama3.1:8b': '#f2a7ff',
  BM25: COLORES.bm25,
};
export const NOMBRE_MODELO = {
  'all-minilm': 'all-minilm',
  'nomic-embed-text': 'nomic',
  'nomic-embed-text+prefijos': 'nomic + prefijos',
  'bge-m3': 'bge-m3',
  'qwen3-embedding:4b': 'qwen3-emb',
  'qwen3-embedding:4b+instruccion': 'qwen3-emb + instrucción',
  'gemma3:4b': 'gemma3 4B',
  'llama3.1:8b': 'llama3.1 8B',
};
export const DIMS = { 'all-minilm': 384, 'nomic-embed-text': 768, 'bge-m3': 1024, 'qwen3-embedding:4b': 2560 };
export const EMBEDDERS = ['all-minilm', 'nomic-embed-text', 'bge-m3', 'qwen3-embedding:4b'];
export const colorDe = (m) => COLOR_MODELO[m] || COLORES.texto2;
export const nombreDe = (m) => NOMBRE_MODELO[m] || m;

/** Chip de color con el nombre del modelo. */
export function chipModelo(m, extra = '') {
  return h('span', { class: 'cm-chip-modelo', style: { borderColor: alfa(colorDe(m), 0.6), color: colorDe(m) } },
    h('span', { class: 'cm-punto', style: { background: colorDe(m) } }), nombreDe(m), extra ? ` ${extra}` : '');
}

// ------------------------------------------------------------------ formatos
export function fmtBytes(b) {
  if (b === null || b === undefined || Number.isNaN(b)) return '—';
  const u = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'];
  let i = 0;
  let x = b;
  while (x >= 1000 && i < u.length - 1) { x /= 1000; i++; }
  return `${x >= 100 || i === 0 ? Math.round(x) : x >= 10 ? x.toFixed(1) : x.toFixed(2)} ${u[i]}`;
}
export const fmtMs = (ms) => (ms === null || ms === undefined ? '—' : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms >= 10 ? Math.round(ms) : (+ms).toFixed(1)} ms`);
export const pct = (x, d = 0) => (x === null || x === undefined ? '—' : `${(x * 100).toFixed(d)} %`);
export const num = (x, d = 3) => (x === null || x === undefined || Number.isNaN(+x) ? '—' : (+x).toFixed(d));
export const miles = (n) => (n === null || n === undefined ? '—' : Math.round(n).toLocaleString('es-CL'));
export function fmtSeg(s) {
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  if (s < 3600) return `${(s / 60).toFixed(1)} min`;
  if (s < 86400) return `${(s / 3600).toFixed(1)} h`;
  return `${(s / 86400).toFixed(1)} días`;
}

// ------------------------------------------------------------------ bloques de texto
/** Bloque plegable «🔎 Profundizar · …». `alAbrir(cuerpo)` se llama la primera vez que se abre. */
export function profundizar(titulo, alAbrir) {
  const cuerpo = h('div', { class: 'cuerpo' });
  const el = h('details', { class: 'cm-profundizar' }, h('summary', {}, `🔎 Profundizar · ${titulo}`), cuerpo);
  let abierto = false;
  el.addEventListener('toggle', () => {
    if (el.open && !abierto) {
      abierto = true;
      try { alAbrir?.(cuerpo); } catch (e) { console.error(e); cuerpo.append(String(e)); }
    }
  });
  el.cuerpo = cuerpo;
  return el;
}
/** Párrafo con glosario. */
export const p = (texto, clase = '') => h('p', { class: `cm-p ${clase}` }, conGlosario(texto));
/** Caja «En simple: …» (la explicación llana tras el resultado). */
export const enSimple = (texto) => h('div', { class: 'cm-simple' }, h('b', {}, 'En simple: '), conGlosario(texto));
/** Caja ANTES → DESPUÉS en dos columnas (texto o nodos). */
export function antesDespues2(antes, despues, etiquetas = ['ANTES', 'DESPUÉS']) {
  return h('div', { class: 'cm-ad' },
    h('div', { class: 'cm-ad-lado' }, h('span', { class: 'cm-ad-etq' }, etiquetas[0]), typeof antes === 'string' ? h('div', {}, conGlosario(antes)) : antes),
    h('div', { class: 'cm-ad-flecha', 'aria-hidden': 'true' }, '→'),
    h('div', { class: 'cm-ad-lado despues' }, h('span', { class: 'cm-ad-etq' }, etiquetas[1]), typeof despues === 'string' ? h('div', {}, conGlosario(despues)) : despues));
}
/** Línea «Si haces esto → pasa esto». */
export function siHaces(si, pasa) {
  return h('div', { class: 'cm-si' }, h('span', { class: 'cm-si-a' }, 'SI HACES ESTO'), h('span', {}, conGlosario(si)),
    h('span', { class: 'cm-si-a' }, '→ PASA ESTO'), h('span', {}, conGlosario(pasa)));
}
/** Botón estándar. */
export const boton = (texto, onclick, clase = 'btn') => h('button', { class: clase, type: 'button', onclick }, texto);
/** Barra de progreso determinada. */
export function barraProgreso() {
  const relleno = h('div', { class: 'progreso-relleno', style: { width: '0%' } });
  const el = h('div', { class: 'progreso' }, relleno);
  const txt = h('div', { class: 'etiqueta cm-prog-txt' }, '');
  const cont = h('div', { class: 'pila', style: { gap: '4px' } }, el, txt);
  return {
    el: cont,
    poner(frac, texto) { el.classList.remove('indeterminado'); relleno.style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`; if (texto !== undefined) txt.textContent = texto; },
    indeterminado(texto) { el.classList.add('indeterminado'); relleno.style.width = ''; if (texto !== undefined) txt.textContent = texto; },
    texto(t) { txt.textContent = t; },
  };
}

// ------------------------------------------------------------------ escalas
function escala(d0, d1, r0, r1, log = false) {
  if (log) {
    const a = Math.log10(d0);
    const b = Math.log10(d1);
    return (v) => r0 + ((Math.log10(Math.max(v, 1e-12)) - a) / (b - a || 1)) * (r1 - r0);
  }
  return (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}
function ticksLineales(min, max, n = 5) {
  const paso = (max - min) / n;
  const pot = 10 ** Math.floor(Math.log10(Math.abs(paso) || 1));
  const base = [1, 2, 2.5, 5, 10].find((b) => b * pot >= paso) * pot;
  const out = [];
  for (let v = Math.ceil(min / base) * base; v <= max + 1e-9; v += base) out.push(+v.toFixed(10));
  return out;
}
function ticksLog(min, max) {
  const out = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
    const v = 10 ** e;
    if (v >= min * 0.999 && v <= max * 1.001) out.push(v);
  }
  return out;
}

function lienzoSvg(alto, ancho = 680) {
  return h('svg:svg', { viewBox: `0 0 ${ancho} ${alto}`, class: 'cm-svg', role: 'img', preserveAspectRatio: 'xMidYMid meet' });
}
const T = (x, y, texto, attrs = {}) => h('svg:text', { x, y, 'font-size': 11, fill: COLORES.texto2, ...attrs }, texto);

/**
 * Gráfico de líneas con varias series.
 * @param {HTMLElement} contenedor
 * @param {{series:{nombre:string,color:string,puntos:{x:number,y:number,tip?:string}[],discontinua?:boolean,ancho?:number}[],
 *          x:{titulo:string,log?:boolean,min?:number,max?:number,ticks?:number[],formato?:(v:number)=>string,invertido?:boolean},
 *          y:{titulo:string,min?:number,max?:number,formato?:(v:number)=>string},
 *          alto?:number, marcasX?:{x:number,texto:string,color?:string}[], marcasY?:{y:number,texto:string,color?:string}[]}} op
 */
export function graficoLineas(contenedor, op) {
  const W = 680;
  const H = op.alto || 280;
  const m = { i: 58, d: 16, a: 14, b: 44 };
  const todos = op.series.flatMap((s) => s.puntos);
  const xs = todos.map((p_) => p_.x);
  const ys = todos.map((p_) => p_.y).filter((v) => v !== null && v !== undefined);
  const x0 = op.x.min ?? Math.min(...xs);
  const x1 = op.x.max ?? Math.max(...xs);
  const y0 = op.y.min ?? Math.min(0, ...ys);
  const y1 = op.y.max ?? Math.max(...ys) * 1.05;
  const sx = op.x.invertido ? escala(x0, x1, W - m.d, m.i, op.x.log) : escala(x0, x1, m.i, W - m.d, op.x.log);
  const sy = escala(y0, y1, H - m.b, m.a);
  const fx = op.x.formato || ((v) => String(v));
  const fy = op.y.formato || ((v) => String(+v.toFixed(3)));
  const svg = lienzoSvg(H, W);
  for (const t of ticksLineales(y0, y1)) {
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: sy(t), y2: sy(t), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(T(m.i - 6, sy(t) + 4, fy(t), { 'text-anchor': 'end' }));
  }
  const tx = op.x.ticks || (op.x.log ? ticksLog(x0, x1) : ticksLineales(x0, x1, 6));
  for (const t of tx) {
    svg.append(h('svg:line', { x1: sx(t), x2: sx(t), y1: H - m.b, y2: H - m.b + 4, stroke: COLORES.texto3 }));
    svg.append(T(sx(t), H - m.b + 16, fx(t), { 'text-anchor': 'middle' }));
  }
  svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: H - m.b, y2: H - m.b, stroke: COLORES.borde2 }));
  svg.append(T((m.i + W - m.d) / 2, H - 8, op.x.titulo, { 'text-anchor': 'middle', fill: COLORES.texto }));
  svg.append(T(14, (m.a + H - m.b) / 2, op.y.titulo, { 'text-anchor': 'middle', fill: COLORES.texto, transform: `rotate(-90 14 ${(m.a + H - m.b) / 2})` }));
  for (const mk of op.marcasY || []) {
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: sy(mk.y), y2: sy(mk.y), stroke: mk.color || COLORES.error, 'stroke-dasharray': '5 4' }));
    svg.append(T(W - m.d - 4, sy(mk.y) - 5, mk.texto, { 'text-anchor': 'end', fill: mk.color || COLORES.error }));
  }
  for (const mk of op.marcasX || []) {
    svg.append(h('svg:line', { x1: sx(mk.x), x2: sx(mk.x), y1: m.a, y2: H - m.b, stroke: mk.color || COLORES.consulta, 'stroke-dasharray': '4 4' }));
    svg.append(T(sx(mk.x) + 4, m.a + 12, mk.texto, { fill: mk.color || COLORES.consulta }));
  }
  for (const s of op.series) {
    const pts = s.puntos.filter((p_) => p_.y !== null && p_.y !== undefined);
    if (!pts.length) continue;
    svg.append(h('svg:polyline', {
      points: pts.map((p_) => `${sx(p_.x)},${sy(p_.y)}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': s.ancho || 2.2,
      'stroke-dasharray': s.discontinua ? '6 4' : null, 'stroke-linejoin': 'round',
    }));
    for (const p_ of pts) {
      svg.append(h('svg:circle', { cx: sx(p_.x), cy: sy(p_.y), r: 3.6, fill: s.color, stroke: '#0a0e17', 'stroke-width': 1,
        'data-tip': p_.tip || `${s.nombre} · ${fx(p_.x)} → ${fy(p_.y)}` }));
    }
  }
  const caja = h('div', { class: 'cm-grafico' }, svg,
    h('div', { class: 'leyenda' }, op.series.map((s) => h('span', { class: 'leyenda-item' },
      h('span', { class: `leyenda-muestra linea`, style: { background: s.color, opacity: s.discontinua ? 0.6 : 1 } }), s.nombre))));
  contenedor.append(caja);
  return caja;
}

/**
 * Barras verticales agrupadas (con barras de error opcionales, p. ej. el intervalo bootstrap).
 * @param {HTMLElement} contenedor
 * @param {{grupos:string[], series:{nombre:string,color:string,valores:(number|null)[],errores?:([number,number]|null)[]}[],
 *          y:{titulo:string,max?:number,min?:number,formato?:(v:number)=>string,log?:boolean}, alto?:number, lineaY?:{y:number,texto:string,color?:string}}} op
 */
export function barrasAgrupadas(contenedor, op) {
  const W = 680;
  const H = op.alto || 280;
  const m = { i: 78, d: 12, a: 16, b: 52 };
  const vals = op.series.flatMap((s) => [...s.valores, ...(s.errores || []).flat()]).filter((v) => v !== null && v !== undefined);
  const log = !!op.y.log;
  const y0 = op.y.min ?? (log ? Math.min(...vals.filter((v) => v > 0)) / 2 : 0);
  const y1 = op.y.max ?? Math.max(...vals, op.lineaY?.y ?? -Infinity) * 1.08;
  const sy = escala(y0, y1, H - m.b, m.a, log);
  const fy = op.y.formato || ((v) => String(+v.toFixed(2)));
  const svg = lienzoSvg(H, W);
  const ticks = log ? ticksLog(y0, y1) : ticksLineales(y0, y1);
  for (const t of ticks) {
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: sy(t), y2: sy(t), stroke: COLORES.borde }));
    svg.append(T(m.i - 6, sy(t) + 4, fy(t), { 'text-anchor': 'end' }));
  }
  const ancho = (W - m.i - m.d) / op.grupos.length;
  const bw = Math.min(46, (ancho * 0.8) / op.series.length);
  op.grupos.forEach((g, gi) => {
    const cx = m.i + ancho * gi + ancho / 2;
    const etq = String(g);
    const maxCar = Math.max(4, Math.floor(ancho / 6.8));
    const corto = etq.length > maxCar ? etq.slice(0, maxCar - 1) + '…' : etq;
    svg.append(h('svg:text', { x: cx, y: H - m.b + 16, 'font-size': 11, fill: COLORES.texto, 'text-anchor': 'middle' }, h('svg:title', {}, etq), corto));
    op.series.forEach((s, si) => {
      const v = s.valores[gi];
      if (v === null || v === undefined) return;
      const x = cx - (bw * op.series.length) / 2 + si * bw;
      const y = sy(Math.max(v, log ? y0 : -Infinity));
      const base = sy(log ? y0 : Math.max(0, y0));
      svg.append(h('svg:rect', { x: x + 1, y: Math.min(y, base), width: bw - 2, height: Math.max(1, Math.abs(base - y)), fill: s.color, rx: 2,
        'data-tip': `${s.nombre} · ${etq}: ${fy(v)}${s.errores?.[gi] ? ` (intervalo 95 %: ${fy(s.errores[gi][0])} – ${fy(s.errores[gi][1])})` : ''}` }));
      const e = s.errores?.[gi];
      if (e) {
        const xc = x + bw / 2;
        svg.append(h('svg:line', { x1: xc, x2: xc, y1: sy(e[0]), y2: sy(e[1]), stroke: COLORES.texto, 'stroke-width': 1.4 }));
        svg.append(h('svg:line', { x1: xc - 4, x2: xc + 4, y1: sy(e[0]), y2: sy(e[0]), stroke: COLORES.texto }));
        svg.append(h('svg:line', { x1: xc - 4, x2: xc + 4, y1: sy(e[1]), y2: sy(e[1]), stroke: COLORES.texto }));
      }
      if (op.series.length <= 4 && bw >= 22) svg.append(T(x + bw / 2, y - 4, fy(v), { 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto }));
    });
  });
  if (op.lineaY) {
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: sy(op.lineaY.y), y2: sy(op.lineaY.y), stroke: op.lineaY.color || COLORES.error, 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.append(T(W - m.d - 4, sy(op.lineaY.y) - 6, op.lineaY.texto, { 'text-anchor': 'end', fill: op.lineaY.color || COLORES.error, 'font-weight': 600 }));
  }
  svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: H - m.b, y2: H - m.b, stroke: COLORES.borde2 }));
  svg.append(T(14, (m.a + H - m.b) / 2, op.y.titulo, { 'text-anchor': 'middle', fill: COLORES.texto, transform: `rotate(-90 14 ${(m.a + H - m.b) / 2})` }));
  const caja = h('div', { class: 'cm-grafico' }, svg,
    op.series.length > 1 ? h('div', { class: 'leyenda' }, op.series.map((s) => h('span', { class: 'leyenda-item' },
      h('span', { class: 'leyenda-muestra', style: { background: s.color } }), s.nombre))) : null);
  contenedor.append(caja);
  return caja;
}

/**
 * Histogramas superpuestos (como líneas escalonadas con relleno suave), normalizados a densidad.
 * @param {HTMLElement} contenedor
 * @param {{series:{nombre:string,color:string,cuentas:number[],desde:number,hasta:number}[], x:{titulo:string}, alto?:number, marcas?:{x:number,texto:string,color?:string}[]}} op
 */
export function histogramas(contenedor, op) {
  const W = 680;
  const H = op.alto || 240;
  const m = { i: 46, d: 12, a: 12, b: 40 };
  const x0 = Math.min(...op.series.map((s) => s.desde));
  const x1 = Math.max(...op.series.map((s) => s.hasta));
  const dens = op.series.map((s) => {
    const total = s.cuentas.reduce((a, b) => a + b, 0) || 1;
    const ancho = (s.hasta - s.desde) / s.cuentas.length;
    return s.cuentas.map((c) => c / total / ancho);
  });
  const y1 = Math.max(...dens.flat()) * 1.08 || 1;
  const sx = escala(x0, x1, m.i, W - m.d);
  const sy = escala(0, y1, H - m.b, m.a);
  const svg = lienzoSvg(H, W);
  for (const t of ticksLineales(x0, x1, 8)) {
    svg.append(h('svg:line', { x1: sx(t), x2: sx(t), y1: m.a, y2: H - m.b, stroke: COLORES.borde }));
    svg.append(T(sx(t), H - m.b + 15, String(+t.toFixed(2)), { 'text-anchor': 'middle' }));
  }
  op.series.forEach((s, i) => {
    const ancho = (s.hasta - s.desde) / s.cuentas.length;
    let d = `M${sx(s.desde)},${sy(0)}`;
    dens[i].forEach((v, j) => {
      d += ` L${sx(s.desde + j * ancho)},${sy(v)} L${sx(s.desde + (j + 1) * ancho)},${sy(v)}`;
    });
    d += ` L${sx(s.hasta)},${sy(0)} Z`;
    svg.append(h('svg:path', { d, fill: alfa(s.color, 0.16), stroke: s.color, 'stroke-width': 1.8, 'data-tip': s.nombre }));
  });
  for (const mk of op.marcas || []) {
    svg.append(h('svg:line', { x1: sx(mk.x), x2: sx(mk.x), y1: m.a, y2: H - m.b, stroke: mk.color || COLORES.consulta, 'stroke-width': 2, 'stroke-dasharray': '5 4' }));
    svg.append(T(sx(mk.x) + 4, m.a + 12, mk.texto, { fill: mk.color || COLORES.consulta }));
  }
  svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: H - m.b, y2: H - m.b, stroke: COLORES.borde2 }));
  svg.append(T((m.i + W - m.d) / 2, H - 6, op.x.titulo, { 'text-anchor': 'middle', fill: COLORES.texto }));
  const caja = h('div', { class: 'cm-grafico' }, svg,
    h('div', { class: 'leyenda' }, op.series.map((s) => h('span', { class: 'leyenda-item' },
      h('span', { class: 'leyenda-muestra', style: { background: s.color } }), s.nombre))));
  contenedor.append(caja);
  return caja;
}

/** Agrupa valores crudos en cuentas para `histogramas`. */
export function contar(valores, desde, hasta, bins = 30) {
  const c = new Array(bins).fill(0);
  for (const v of valores) {
    const i = Math.floor(((v - desde) / (hasta - desde)) * bins);
    if (i >= 0 && i < bins) c[i]++; else if (v === hasta) c[bins - 1]++;
  }
  return { cuentas: c, desde, hasta };
}

/**
 * Dispersión simple con etiquetas (frontera calidad/costo, coseno real vs aproximado…).
 * @param {HTMLElement} contenedor
 * @param {{puntos:{x:number,y:number,color:string,etiqueta?:string,radio?:number,tip?:string}[], x:{titulo:string,log?:boolean,formato?:(v:number)=>string,min?:number,max?:number},
 *          y:{titulo:string,min?:number,max?:number,formato?:(v:number)=>string}, diagonal?:boolean, alto?:number, frontera?:boolean}} op
 */
export function dispersionSimple(contenedor, op) {
  const W = 680;
  const H = op.alto || 300;
  const m = { i: 58, d: 20, a: 14, b: 44 };
  const xs = op.puntos.map((p_) => p_.x);
  const ys = op.puntos.map((p_) => p_.y);
  const x0 = op.x.min ?? (op.x.log ? Math.min(...xs) / 1.6 : Math.min(...xs));
  const x1 = op.x.max ?? (op.x.log ? Math.max(...xs) * 1.6 : Math.max(...xs));
  const y0 = op.y.min ?? Math.min(...ys);
  const y1 = op.y.max ?? Math.max(...ys);
  const sx = escala(x0, x1, m.i, W - m.d, op.x.log);
  const sy = escala(y0, y1, H - m.b, m.a);
  const fx = op.x.formato || ((v) => String(+v.toFixed(3)));
  const fy = op.y.formato || ((v) => String(+v.toFixed(3)));
  const svg = lienzoSvg(H, W);
  for (const t of ticksLineales(y0, y1)) {
    svg.append(h('svg:line', { x1: m.i, x2: W - m.d, y1: sy(t), y2: sy(t), stroke: COLORES.borde }));
    svg.append(T(m.i - 6, sy(t) + 4, fy(t), { 'text-anchor': 'end' }));
  }
  for (const t of op.x.log ? ticksLog(x0, x1) : ticksLineales(x0, x1, 6)) {
    svg.append(h('svg:line', { x1: sx(t), x2: sx(t), y1: m.a, y2: H - m.b, stroke: COLORES.borde }));
    svg.append(T(sx(t), H - m.b + 16, fx(t), { 'text-anchor': 'middle' }));
  }
  if (op.diagonal) {
    const a = Math.max(x0, y0);
    const b = Math.min(x1, y1);
    svg.append(h('svg:line', { x1: sx(a), y1: sy(a), x2: sx(b), y2: sy(b), stroke: COLORES.texto3, 'stroke-dasharray': '5 4' }));
  }
  if (op.frontera) {
    // frontera de Pareto: mejor calidad (y alto) con menor costo (x bajo)
    const orden = [...op.puntos].sort((a, b) => a.x - b.x);
    const front = [];
    let mejor = -Infinity;
    for (const p_ of orden) if (p_.y > mejor + 1e-9) { front.push(p_); mejor = p_.y; }
    svg.append(h('svg:polyline', { points: front.map((p_) => `${sx(p_.x)},${sy(p_.y)}`).join(' '), fill: 'none', stroke: COLORES.top, 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
  }
  for (const p_ of op.puntos) {
    svg.append(h('svg:circle', { cx: sx(p_.x), cy: sy(p_.y), r: p_.radio || 5, fill: alfa(p_.color, p_.radio && p_.radio < 3 ? 0.55 : 0.9), stroke: p_.radio && p_.radio < 3 ? 'none' : '#0a0e17',
      'data-tip': p_.tip || `${p_.etiqueta || ''} · x=${fx(p_.x)} · y=${fy(p_.y)}` }));
    if (p_.etiqueta) svg.append(T(sx(p_.x) + 8, sy(p_.y) - 7, p_.etiqueta, { fill: p_.color, 'font-size': 11 }));
  }
  svg.append(T((m.i + W - m.d) / 2, H - 8, op.x.titulo, { 'text-anchor': 'middle', fill: COLORES.texto }));
  svg.append(T(14, (m.a + H - m.b) / 2, op.y.titulo, { 'text-anchor': 'middle', fill: COLORES.texto, transform: `rotate(-90 14 ${(m.a + H - m.b) / 2})` }));
  const caja = h('div', { class: 'cm-grafico' }, svg);
  contenedor.append(caja);
  return caja;
}

/** Color de mapa de calor: oscuro → verde (secuencial) o naranja ← oscuro → cian (divergente). */
export function colorCalor(v, min, max, divergente = false) {
  if (divergente) {
    const lim = Math.max(Math.abs(min), Math.abs(max)) || 1;
    const t = Math.max(-1, Math.min(1, v / lim));
    const base = [11, 17, 29];
    const pos = [34, 211, 238];
    const neg = [255, 138, 76];
    const c = t >= 0 ? pos : neg;
    const k = Math.abs(t) ** 0.8;
    return `rgb(${Math.round(base[0] + (c[0] - base[0]) * k)},${Math.round(base[1] + (c[1] - base[1]) * k)},${Math.round(base[2] + (c[2] - base[2]) * k)})`;
  }
  const t = Math.max(0, Math.min(1, (v - min) / (max - min || 1)));
  const a = [11, 17, 29];
  const b = [61, 220, 132];
  const k = t ** 1.2;
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * k)},${Math.round(a[1] + (b[1] - a[1]) * k)},${Math.round(a[2] + (b[2] - a[2]) * k)})`;
}

/**
 * Mapa de calor de una matriz (canvas) con tooltip por celda.
 * @param {HTMLElement} contenedor
 * @param {{matriz:number[][], filas?:string[], columnas?:string[], min?:number, max?:number, divergente?:boolean, tam?:number, titulo?:string, marcarDiagonal?:boolean}} op
 */
export function mapaCalor(contenedor, op) {
  const M = op.matriz;
  const nf = M.length;
  const nc = M[0]?.length || 0;
  const vals = M.flat();
  const min = op.min ?? Math.min(...vals);
  const max = op.max ?? Math.max(...vals);
  const tamMax = op.tam || 320;
  const celda = Math.max(1, Math.floor(Math.min(tamMax / nc, tamMax / nf, 22)));
  const canvas = h('canvas', { width: nc * celda, height: nf * celda, class: 'cm-calor' });
  canvas.style.width = `${nc * celda}px`;
  canvas.style.height = `${nf * celda}px`;
  const ctx = canvas.getContext('2d');
  for (let i = 0; i < nf; i++) {
    for (let j = 0; j < nc; j++) {
      ctx.fillStyle = colorCalor(M[i][j], min, max, op.divergente);
      ctx.fillRect(j * celda, i * celda, celda, celda);
    }
  }
  if (op.marcarDiagonal && celda >= 4) {
    ctx.strokeStyle = 'rgba(245,180,60,0.85)';
    ctx.lineWidth = 1;
    for (let i = 0; i < Math.min(nf, nc); i++) ctx.strokeRect(i * celda + 0.5, i * celda + 0.5, celda - 1, celda - 1);
  }
  canvas.addEventListener('mousemove', (e) => {
    const r = canvas.getBoundingClientRect();
    const j = Math.floor(((e.clientX - r.left) / r.width) * nc);
    const i = Math.floor(((e.clientY - r.top) / r.height) * nf);
    if (i < 0 || j < 0 || i >= nf || j >= nc) return;
    canvas.dataset.tip = `${op.filas?.[i] ?? `fila ${i}`}  ×  ${op.columnas?.[j] ?? `col ${j}`}  →  ${(+M[i][j]).toFixed(3)}`;
  });
  const caja = h('div', { class: 'cm-calor-caja' }, op.titulo ? h('div', { class: 'etiqueta' }, op.titulo) : null, canvas,
    h('div', { class: 'cm-calor-escala' }, h('span', {}, (+min).toFixed(2)),
      h('span', { class: 'cm-calor-grad', style: { background: `linear-gradient(90deg, ${colorCalor(min, min, max, op.divergente)}, ${colorCalor((min + max) / 2, min, max, op.divergente)}, ${colorCalor(max, min, max, op.divergente)})` } }),
      h('span', {}, (+max).toFixed(2))));
  contenedor.append(caja);
  return caja;
}

/**
 * Códigos de barras de varios vectores con LA MISMA ESCALA: cada dimensión ocupa el mismo ancho en todos,
 * así un vector de 384 se ve más corto que uno de 2560. La altura usa la misma escala vertical para todos.
 * @param {HTMLElement} contenedor
 * @param {{nombre:string,color:string,vector:number[]}[]} filas
 * @param {{altoFila?:number, escala?:number}} [op]
 */
export function barcodesAlineados(contenedor, filas, op = {}) {
  const altoFila = op.altoFila || 54;
  const caja = h('div', { class: 'cm-barcodes' });
  contenedor.append(caja);
  const maxLen = Math.max(...filas.map((f) => f.vector.length));
  const escalaV = op.escala || Math.max(...filas.flatMap((f) => f.vector.map((v) => Math.abs(v)))) || 1;
  const lienzos = filas.map((f) => {
    const canvas = h('canvas', { class: 'cm-barcode' });
    const fila = h('div', { class: 'cm-barcode-fila' },
      h('div', { class: 'cm-barcode-etq', style: { color: f.color } }, h('b', {}, f.nombre), h('span', {}, `${f.vector.length} números`)),
      h('div', { class: 'cm-barcode-pista' }, canvas));
    caja.append(fila);
    return { canvas, f };
  });
  function dibujar() {
    const pista = caja.querySelector('.cm-barcode-pista');
    const ancho = Math.max(200, pista?.clientWidth || 600);
    const dpr = window.devicePixelRatio || 1;
    const pxDim = ancho / maxLen;
    for (const { canvas, f } of lienzos) {
      const w = Math.max(2, Math.round(f.vector.length * pxDim));
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(altoFila * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${altoFila}px`;
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#0b111d';
      ctx.fillRect(0, 0, w, altoFila);
      const medio = altoFila / 2;
      for (let i = 0; i < f.vector.length; i++) {
        const v = f.vector[i];
        const alto = (Math.abs(v) / escalaV) * (medio - 2);
        ctx.fillStyle = v >= 0 ? COLORES.positivo : COLORES.negativo;
        ctx.fillRect(i * pxDim, v >= 0 ? medio - alto : medio, Math.max(pxDim, 0.6), Math.max(alto, 0.5));
      }
      ctx.fillStyle = 'rgba(255,255,255,0.15)';
      ctx.fillRect(0, medio, w, 1);
      canvas.onmousemove = (e) => {
        const r = canvas.getBoundingClientRect();
        const i = Math.floor(((e.clientX - r.left) / r.width) * f.vector.length);
        if (i >= 0 && i < f.vector.length) canvas.dataset.tip = `${f.nombre} · dimensión ${i} · valor ${f.vector[i].toFixed(4)}`;
      };
    }
  }
  dibujar();
  const ro = new ResizeObserver(() => dibujar());
  ro.observe(caja);
  return { el: caja, destruir: () => ro.disconnect(), escala: escalaV };
}

/** Tabla HTML sencilla a partir de filas de nodos/strings. */
export function tablaSimple(contenedor, cabecera, filas, clase = '') {
  const el = h('div', { class: `tabla-envoltura ${clase}` },
    h('table', { class: 'tabla cm-tabla' },
      h('thead', {}, h('tr', {}, cabecera.map((c) => h('th', {}, c)))),
      h('tbody', {}, filas.map((f) => h('tr', {}, f.map((c) => (c instanceof Node && c.tagName === 'TD' ? c : h('td', {}, c ?? ''))))))));
  contenedor?.append(el);
  return el;
}

/** Celda coloreada según un valor 0..1 (para matrices verde/rojo y tablas). */
export function celdaValor(v, texto, { min = 0, max = 1, invertir = false } = {}) {
  const t = Math.max(0, Math.min(1, (v - min) / (max - min || 1)));
  const k = invertir ? 1 - t : t;
  return h('td', { class: 'cm-celda', style: { background: alfa(k >= 0.5 ? COLORES.top : COLORES.error, 0.12 + Math.abs(k - 0.5) * 0.5) } }, texto);
}

/** Generador pseudoaleatorio reproducible (mulberry32) y normal estándar (Box–Muller). */
export function rng(semilla = 1) {
  let a = semilla >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
  return { u, normal };
}

export { vaciar };
