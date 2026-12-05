/**
 * Utilidades compartidas por los experimentos "🔎 Profundizar" de la estación #mapa (paneles 09–17).
 * Cada experimento recibe un objeto `M` con el estado de la estación (lo crea mapa.js):
 *   M.ctx, M.datos (puntos con vectorF, fuentes…), M.pts (Map id → trozo), M.ejes, M.bus() (última búsqueda del
 *   panel 01), M.cmp() (última comparación del panel 06), M.vivo() (false si ya saliste de la estación),
 *   M.limpiezas (array de funciones), M.mostrarDetalle(id), M.paneles (Map numero → panel).
 */
import { COLORES, colorFuente, conGlosario, formatear, h, panel, vaciar } from '../../componentes.js';

export const NOMBRES = {
  'historia.md': ['Historia', 'historia'],
  'maquina_vesta_3000.md': ['Máquina Vesta 3000', 'máquina'],
  'menu.md': ['Menú', 'menú'],
  'politicas_empleados.md': ['Políticas de empleados', 'políticas'],
  'preguntas_frecuentes.md': ['Preguntas frecuentes', 'preguntas frec.'],
  'sostenibilidad.md': ['Sostenibilidad', 'sostenibilidad'],
};
export const nombreFuente = (f) => NOMBRES[f]?.[0] || String(f || '').replace(/\.md$/, '').replace(/_/g, ' ');
export const cortoFuente = (f) => NOMBRES[f]?.[1] || nombreFuente(f);
export const pct = (v, d = 0) => `${(v * 100).toFixed(d).replace(/\.0+$/, '')} %`;
export const recortar = (s, n) => { const t = String(s ?? '').replace(/\s+/g, ' ').trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };
export const cuerpoTrozo = (texto) => String(texto || '').split('\n').slice(1).join('\n').trim() || String(texto || '');

export function coseno(a, b) {
  let p = 0; let na = 0; let nb = 0;
  for (let i = 0; i < a.length; i++) { p += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return p / (Math.sqrt(na * nb) || 1);
}

/** Generador pseudoaleatorio reproducible (el mismo que usa el panel 05). */
export function azarSemilla(semilla) {
  let s = (semilla >>> 0) || 1;
  const azar = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
  const gauss = () => { const u = Math.max(1e-9, azar()); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * azar()); };
  return { azar, gauss };
}

/** Caja con título (mismo estilo que las cajas del panel 01). */
export function caja(titulo, valor) {
  const valorEl = h('span', { class: 'valor' }, valor || '');
  const cuerpo = h('div');
  const el = h('div', { class: 'mapa-caja' }, h('div', { class: 'mapa-caja-titulo' }, h('span', {}, conGlosario(titulo)), valorEl), cuerpo);
  el.cuerpo = cuerpo;
  el.valor = valorEl;
  return el;
}

/** Cifra grande con etiqueta (para métricas: «fuentes distintas 3», «acuerdo 54 %»…). */
export function cifra(etiqueta, valor, { color, tip, sub } = {}) {
  return h('div', { class: 'mx-cifra', 'data-tip': tip || null },
    h('span', { class: 'mx-cifra-etq' }, conGlosario(etiqueta)),
    h('b', { style: color ? { color } : null }, valor),
    sub ? h('small', {}, sub) : null);
}

/** Muestra de color de un documento. */
export const muestra = (i) => h('span', { class: 'mx-muestra', style: { background: colorFuente(i) } });

/** Lista compacta de trozos: [{id, score, etiqueta?, marca?, clase?}] → filas «#1 ■ sección 0.62». */
export function listaTrozos(M, items, { formato = (v) => formatear(v, 3), marca, alClic } = {}) {
  return h('ol', { class: 'mx-lista' }, items.map((it, i) => {
    const pt = M.pts.get(it.id);
    const fi = pt ? pt.fuente_indice : (it.fuente_indice ?? M.datos.fuentes.indexOf(it.fuente));
    const etiqueta = it.etiqueta || pt?.seccion || it.seccion || it.id;
    return h('li', {
      class: it.clase || '', 'data-tip': it.tip || `${nombreFuente(pt?.fuente || it.fuente)} › ${etiqueta}`,
      onclick: alClic ? () => alClic(it) : (pt ? () => M.mostrarDetalle(it.id, { desplazar: true }) : null),
    },
    h('span', { class: 'p' }, `#${i + 1}`), muestra(fi), h('span', { class: 'e' }, recortar(etiqueta, 34)),
    marca ? marca(it) : null,
    it.score !== undefined ? h('span', { class: 's' }, formato(it.score)) : null);
  }));
}

/**
 * Panel numerado de "🔎 Profundizar" que se monta al abrirlo (así no pesa ni consulta al servidor si no lo usas).
 * @param {HTMLElement} rejilla
 * @param {object} M
 * @param {{numero:number, titulo:string, queVes:string, ayuda?:string, acento?:string, clase?:string,
 *          amplia?:string, nivel?:string, resumen:string, montar:(cuerpo:HTMLElement, p:HTMLElement)=>void|Promise<void>}} op
 */
export function panelProfundizar(rejilla, M, op) {
  const p = panel({ numero: op.numero, titulo: op.titulo, queVes: op.queVes, ayuda: op.ayuda, acento: op.acento, clase: op.clase || '' });
  p.id = `mapa-panel-${op.numero}`;
  p.classList.add('mx-panel');
  rejilla.append(p);
  M.paneles.set(op.numero, p);
  const etiqueta = h('div', { class: 'mx-etiqueta' },
    h('span', { class: 'mx-lupa' }, '🔎 PROFUNDIZAR'),
    op.nivel ? h('span', {}, op.nivel) : null,
    op.amplia ? h('span', {}, `amplía el ${op.amplia}`) : null);
  p.cuerpo.append(etiqueta);
  const zona = h('div', { class: 'mx-zona' });
  const btn = h('button', { class: 'btn btn-primario', type: 'button' }, '▶ ABRIR EXPERIMENTO');
  const intro = h('div', { class: 'mx-cerrado' }, h('p', {}, conGlosario(op.resumen)), btn);
  zona.append(intro);
  p.cuerpo.append(zona);
  let abierto = false;
  p.abrir = async () => {
    if (abierto) return;
    abierto = true;
    vaciar(zona);
    try { await op.montar(zona, p); } catch (e) { if (e.name !== 'AbortError') console.error(e); }
  };
  btn.onclick = () => p.abrir();
  return p;
}

/** Botón «🔎 Profundizar → panel N» para poner dentro de los paneles principales. */
export function enlaceProfundizar(M, numero, texto) {
  return h('button', {
    class: 'btn btn-chico btn-fantasma mx-enlace', type: 'button', 'data-tip': 'Experimento opcional: abre el panel y baja hasta él',
    onclick: () => {
      const p = M.paneles.get(numero);
      if (!p) return;
      p.abrir?.();
      p.scrollIntoView({ behavior: 'smooth', block: 'start' });
    },
  }, `🔎 ${texto} → panel ${String(numero).padStart(2, '0')}`);
}

/** Línea de leyenda semántica reutilizable. */
export function leyendaMini(items) {
  return h('div', { class: 'leyenda' }, items.map(([color, texto, forma = 'circulo']) => h('span', { class: 'leyenda-item' },
    forma === 'estrella' ? h('span', { style: { color, fontSize: '14px' } }, '★')
      : forma === 'diamante' ? h('span', { style: { color, fontSize: '13px' } }, '◆')
        : h('span', { class: `leyenda-muestra ${forma}`, style: forma === 'anillo' ? { background: 'transparent', border: `2px solid ${color}` } : { background: color } }),
    conGlosario(texto))));
}

/** Pequeño gráfico de líneas en SVG: series [{nombre, color, puntos:[[x,y]], discontinua}] con x e y ya en sus unidades. */
export function graficoLineas({ series, xMin = 0, xMax = 1, yMin = 0, yMax = 1, ancho = 460, alto = 200, etiquetaX = '', etiquetaY = '', ticksX = [], ticksY = [], fmtX = (v) => String(v), fmtY = (v) => pct(v), marcaX = null }) {
  const pl = 40; const pr = 12; const pt = 12; const pb = 34;
  const X = (v) => pl + ((v - xMin) / ((xMax - xMin) || 1)) * (ancho - pl - pr);
  const Y = (v) => pt + (1 - (v - yMin) / ((yMax - yMin) || 1)) * (alto - pt - pb);
  const svg = h('svg:svg', { viewBox: `0 0 ${ancho} ${alto}`, class: 'mx-svg', role: 'img', 'aria-label': `${etiquetaY} según ${etiquetaX}` });
  for (const t of ticksY) {
    svg.append(h('svg:line', { x1: pl, x2: ancho - pr, y1: Y(t), y2: Y(t), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(h('svg:text', { x: pl - 5, y: Y(t) + 3, 'text-anchor': 'end', 'font-size': 9.5, fill: COLORES.texto3 }, fmtY(t)));
  }
  for (const t of ticksX) svg.append(h('svg:text', { x: X(t), y: alto - pb + 14, 'text-anchor': 'middle', 'font-size': 9.5, fill: COLORES.texto3 }, fmtX(t)));
  if (marcaX !== null) svg.append(h('svg:line', { x1: X(marcaX), x2: X(marcaX), y1: pt, y2: alto - pb, stroke: COLORES.texto2, 'stroke-dasharray': '3 3' }));
  for (const s of series) {
    if (s.horizontal !== undefined) {
      svg.append(h('svg:line', { x1: pl, x2: ancho - pr, y1: Y(s.horizontal), y2: Y(s.horizontal), stroke: s.color, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' },
        h('svg:title', {}, `${s.nombre}: ${fmtY(s.horizontal)}`)));
      continue;
    }
    const d = s.puntos.map(([x, y], i) => `${i ? 'L' : 'M'} ${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join(' ');
    svg.append(h('svg:path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.discontinua ? '5 4' : null }));
    for (const [x, y] of s.puntos) {
      svg.append(h('svg:circle', { cx: X(x), cy: Y(y), r: 3.2, fill: s.color }, h('svg:title', {}, `${s.nombre} · ${fmtX(x)}: ${fmtY(y)}`)));
    }
  }
  svg.append(h('svg:text', { x: (pl + ancho - pr) / 2, y: alto - 4, 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto2 }, etiquetaX));
  svg.append(h('svg:text', { x: 10, y: (pt + alto - pb) / 2, 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto2, transform: `rotate(-90 10 ${(pt + alto - pb) / 2})` }, etiquetaY));
  return svg;
}
