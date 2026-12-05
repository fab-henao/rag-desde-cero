/**
 * Gráficos propios de la estación #progreso (SVG y DOM, sin librerías).
 *   barraNota(resumen, pesos, umbral)          barra segmentada quiz 15 % · ejercicios 35 % · caso 20 % · examen 30 %
 *   termometro(puntaje, umbral, op)            barra 0–100 % con la línea del 90 % marcada
 *   lineasHistorial(cont, historial, op)       líneas de quizzes y exámenes con la línea del 90 %
 *   barrasDiagnostico(cont, niveles, a, b)     diagnóstico antes vs después, barras agrupadas por nivel
 *   radarTemas(cont, temas)                    radar de aciertos por tema (o barras si hay menos de 3 temas)
 */
import { COLORES, alfa, h, leyenda, lectura } from '../../componentes.js';

export const pct = (v, d = 0) => `${(Number(v || 0) * 100).toFixed(d)} %`;
const NS = (tag, attrs, ...hijos) => h(`svg:${tag}`, attrs, ...hijos);

/** Color de un porcentaje: verde si llega al umbral, ámbar a medias, rojo si está bajo. */
export function colorNivel(v, umbral = 0.9) {
  if (v >= umbral) return COLORES.top;
  if (v >= 0.5) return COLORES.consulta;
  return COLORES.error;
}

export const COMPONENTES = [
  { clave: 'quiz', nombre: 'Quiz', corto: 'Q' },
  { clave: 'ejercicios', nombre: 'Ejercicios', corto: 'E' },
  { clave: 'caso', nombre: 'Caso', corto: 'C' },
  { clave: 'examen', nombre: 'Examen', corto: 'X' },
];

/**
 * Barra de nota segmentada: cada tramo mide lo que pesa (15/35/20/30) y se rellena con lo que llevas.
 * @param {object} r   resumen de curso.niveles.resumen()
 * @param {object} pesos {quiz, ejercicios, caso, examen}
 * @param {number} umbral 0.9
 * @param {{tieneCaso?:boolean, etiquetas?:boolean}} [op]
 */
export function barraNota(r, pesos, umbral, op = {}) {
  const { tieneCaso = true, etiquetas = true } = op;
  const tramos = COMPONENTES.map((c) => {
    let valor = r[c.clave] ?? 0;
    if (c.clave === 'caso' && !tieneCaso) valor = 1;
    const peso = pesos[c.clave];
    const tip = `${c.nombre}: ${pct(valor)} de lo posible × peso ${pct(peso)} = aporta ${pct(valor * peso, 1)} a tu nota`
      + (c.clave === 'examen' ? `\nLa raya verde marca el ${pct(umbral)} que necesitas para aprobar.` : '')
      + (c.clave === 'caso' && !tieneCaso ? '\n(Este nivel no tiene caso: cuenta como completo.)' : '');
    return h('div', { class: `pg-tramo pg-tramo-${c.clave}`, style: { flexGrow: String(peso) }, 'data-tip': tip },
      h('div', { class: 'pg-tramo-pista' },
        h('div', { class: 'pg-tramo-relleno', style: { width: `${Math.max(0, Math.min(1, valor)) * 100}%`, background: valor >= 1 ? COLORES.top : alfa(COLORES.top, 0.75) } }),
        c.clave === 'examen' ? h('div', { class: 'pg-tramo-umbral', style: { left: `${umbral * 100}%` } }) : null),
      etiquetas ? h('div', { class: 'pg-tramo-etq' }, h('span', {}, c.nombre), h('span', { class: 'mono' }, `${Math.round(peso * 100)} %`)) : null);
  });
  return h('div', { class: 'pg-barra-nota', role: 'img', 'aria-label': `Nota ${pct(r.nota)}` }, tramos);
}

/** Cabecera con los nombres de los 4 tramos (mismos anchos que barraNota). */
export function etiquetasNota(pesos) {
  return h('div', { class: 'pg-barra-nota pg-barra-etqs' }, COMPONENTES.map((c) => h('div', {
    class: 'pg-tramo', style: { flexGrow: String(pesos[c.clave]) }, 'data-tip': `${c.nombre}: pesa ${Math.round(pesos[c.clave] * 100)} % de la nota`,
  }, h('div', { class: 'pg-tramo-etq' }, h('span', {}, c.nombre), h('span', { class: 'mono' }, `${Math.round(pesos[c.clave] * 100)}%`)))));
}

/**
 * Termómetro 0–100 % con la línea del umbral.
 * @param {number} puntaje 0..1
 * @param {number} umbral 0..1
 * @param {{alto?:number, texto?:boolean}} [op]
 */
export function termometro(puntaje, umbral, op = {}) {
  const relleno = h('div', { class: 'pg-termo-relleno', style: { width: '0%', background: colorNivel(puntaje, umbral) } });
  const el = h('div', { class: 'pg-termo', style: { height: `${op.alto || 16}px` }, 'data-tip': `Tu resultado: ${pct(puntaje)} · necesitas ${pct(umbral)} para aprobar` },
    relleno,
    h('div', { class: 'pg-termo-umbral', style: { left: `${umbral * 100}%` } },
      op.texto !== false ? h('span', {}, `${Math.round(umbral * 100)} % para aprobar`) : null));
  requestAnimationFrame(() => requestAnimationFrame(() => { relleno.style.width = `${Math.max(0.5, puntaje * 100)}%`; }));
  return el;
}

/**
 * Gráfico de líneas: quizzes y exámenes en orden cronológico, con la línea del 90 %.
 * @param {HTMLElement} cont
 * @param {{tipo:'quiz'|'examen', nivel:number, fecha:string, puntaje:number, aprobado?:boolean}[]} historial
 * @param {{umbral:number, titulos?:Object<number,string>}} op
 */
export function lineasHistorial(cont, historial, op) {
  const W = 760; const H = 270; const m = { izq: 46, der: 18, arr: 14, aba: 40 };
  const ancho = W - m.izq - m.der; const alto = H - m.arr - m.aba;
  const n = historial.length;
  const x = (i) => m.izq + (n <= 1 ? ancho / 2 : (i / (n - 1)) * ancho);
  const y = (v) => m.arr + (1 - v) * alto;
  const svg = NS('svg', { viewBox: `0 0 ${W} ${H}`, class: 'pg-svg', role: 'img', 'aria-label': 'Historial de notas de quizzes y exámenes' });

  // rejilla y eje Y
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(NS('line', { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(NS('text', { x: m.izq - 8, y: y(v) + 4, 'text-anchor': 'end', class: 'pg-svg-eje' }, `${v * 100}%`));
  }
  svg.append(NS('text', { x: 12, y: m.arr + alto / 2, class: 'pg-svg-eje', transform: `rotate(-90 12 ${m.arr + alto / 2})`, 'text-anchor': 'middle' }, 'nota (%)'));
  svg.append(NS('text', { x: m.izq + ancho / 2, y: H - 6, class: 'pg-svg-eje', 'text-anchor': 'middle' }, 'intentos en orden de fecha →'));
  // umbral
  svg.append(NS('line', { x1: m.izq, x2: W - m.der, y1: y(op.umbral), y2: y(op.umbral), stroke: COLORES.top, 'stroke-width': 1.5, 'stroke-dasharray': '6 5' }));
  svg.append(NS('text', { x: W - m.der - 4, y: y(op.umbral) - 6, 'text-anchor': 'end', class: 'pg-svg-eje', fill: COLORES.top }, `${Math.round(op.umbral * 100)} % = examen aprobado`));

  if (!n) {
    svg.append(NS('text', { x: m.izq + ancho / 2, y: m.arr + alto / 2 + 30, 'text-anchor': 'middle', class: 'pg-svg-vacio' },
      'Aún no hay intentos: haz un quiz o un examen y aparecerán aquí.'));
  }

  const series = [
    { tipo: 'quiz', color: COLORES.vector, nombre: 'Quiz', guion: '5 4' },
    { tipo: 'examen', color: COLORES.consulta, nombre: 'Examen', guion: '' },
  ];
  // etiquetas del eje X (fecha corta) sin amontonar
  const paso = Math.max(1, Math.ceil(n / 8));
  historial.forEach((it, i) => {
    if (i % paso === 0 || i === n - 1) {
      svg.append(NS('text', { x: x(i), y: H - m.aba + 16, 'text-anchor': 'middle', class: 'pg-svg-eje' }, (it.fecha || '').slice(5, 10).replace('-', '/')));
    }
  });
  for (const s of series) {
    const pts = historial.map((it, i) => ({ ...it, i })).filter((it) => it.tipo === s.tipo);
    if (pts.length > 1) {
      const d = pts.map((p, j) => `${j ? 'L' : 'M'}${x(p.i).toFixed(1)},${y(p.puntaje).toFixed(1)}`).join(' ');
      svg.append(NS('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.guion || null, class: s.guion ? '' : 'pg-traza' }));
    }
    for (const p of pts) {
      const nombreNivel = op.titulos?.[p.nivel] ? ` · ${op.titulos[p.nivel]}` : '';
      const tip = `${s.nombre} · nivel ${p.nivel}${nombreNivel}\n${(p.fecha || '').replace('T', ' ')}\nNota: ${pct(p.puntaje)}`
        + (s.tipo === 'examen' ? (p.aprobado ? '  ✔ aprobado' : '  ✖ no aprobado (falta llegar al 90 %)') : '')
        + (p.minutos ? `\nTiempo: ${p.minutos} min` : '');
      const relleno = s.tipo === 'examen' ? (p.aprobado ? COLORES.top : COLORES.error) : COLORES.panel;
      const g = NS('g', { class: 'pg-punto', 'data-tip': tip });
      g.append(NS('circle', { cx: x(p.i), cy: y(p.puntaje), r: 12, fill: 'transparent' }));
      g.append(NS('circle', { cx: x(p.i), cy: y(p.puntaje), r: s.tipo === 'examen' ? 5.5 : 4.5, fill: relleno, stroke: s.color, 'stroke-width': 2 }));
      g.append(NS('text', { x: x(p.i), y: y(p.puntaje) - 10, 'text-anchor': 'middle', class: 'pg-svg-n' }, `N${p.nivel}`));
      svg.append(g);
    }
  }
  const caja = h('div', { class: 'pg-grafico' }, svg);
  cont.append(caja);
  leyenda(cont, [
    { color: COLORES.vector, etiqueta: 'quiz (práctica)', forma: 'linea' },
    { color: COLORES.consulta, etiqueta: 'examen', forma: 'linea' },
    { color: COLORES.top, etiqueta: 'examen aprobado / línea del 90 %', forma: 'circulo' },
    { color: COLORES.error, etiqueta: 'examen no aprobado', forma: 'circulo' },
  ]);
  cont.append(lectura('cada punto es un intento; N2 = nivel 2. Un examen por encima de la línea verde desbloquea el nivel siguiente.'));
  return caja;
}

/**
 * Barras agrupadas: diagnóstico inicial vs último, por nivel.
 * @param {HTMLElement} cont
 * @param {{nivel:number, titulo:string}[]} niveles
 * @param {{por_nivel:Object<string,number>, puntaje:number, fecha:string}|null} inicial
 * @param {{por_nivel:Object<string,number>, puntaje:number, fecha:string}|null} ultimo
 */
export function barrasDiagnostico(cont, niveles, inicial, ultimo) {
  const W = 420; const H = 250; const m = { izq: 40, der: 8, arr: 16, aba: 34 };
  const ancho = W - m.izq - m.der; const alto = H - m.arr - m.aba;
  const svg = NS('svg', { viewBox: `0 0 ${W} ${H}`, class: 'pg-svg', role: 'img', 'aria-label': 'Diagnóstico inicial frente al último, por nivel' });
  const y = (v) => m.arr + (1 - v) * alto;
  for (const v of [0, 0.5, 1]) {
    svg.append(NS('line', { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), stroke: COLORES.borde }));
    svg.append(NS('text', { x: m.izq - 6, y: y(v) + 4, 'text-anchor': 'end', class: 'pg-svg-eje' }, `${v * 100}%`));
  }
  const grupo = ancho / Math.max(1, niveles.length);
  const bw = Math.min(16, grupo / 3);
  niveles.forEach((nv, i) => {
    const cx = m.izq + grupo * i + grupo / 2;
    const a = inicial?.por_nivel?.[String(nv.nivel)];
    const b = ultimo?.por_nivel?.[String(nv.nivel)];
    const barra = (v, dx, color, quien) => {
      if (v === undefined || v === null) return;
      const alt = Math.max(1.5, v * alto);
      svg.append(NS('rect', {
        x: cx + dx, y: m.arr + alto - alt, width: bw, height: alt, rx: 2, fill: color, class: 'pg-crece',
        'data-tip': `Nivel ${nv.nivel} · ${nv.titulo}\n${quien}: ${pct(v)} de aciertos`,
      }));
    };
    barra(a, ultimo ? -bw - 1 : -bw / 2, COLORES.texto3, 'Diagnóstico inicial');
    barra(b, 1, COLORES.vector, 'Último diagnóstico');
    if (a !== undefined && b !== undefined && ultimo) {
      const dif = Math.round((b - a) * 100);
      svg.append(NS('text', { x: cx, y: y(Math.max(a, b)) - 5, 'text-anchor': 'middle', class: 'pg-svg-n', fill: dif > 0 ? COLORES.top : dif < 0 ? COLORES.error : COLORES.texto2 },
        `${dif > 0 ? '+' : ''}${dif}`));
    }
    svg.append(NS('text', { x: cx, y: H - m.aba + 15, 'text-anchor': 'middle', class: 'pg-svg-eje' }, `N${nv.nivel}`));
  });
  svg.append(NS('text', { x: m.izq + ancho / 2, y: H - 4, 'text-anchor': 'middle', class: 'pg-svg-eje' }, 'nivel del curso'));
  cont.append(h('div', { class: 'pg-grafico' }, svg));
  const items = [{ color: COLORES.texto3, etiqueta: `inicial${inicial ? ` (${pct(inicial.puntaje)})` : ''}` }];
  if (ultimo) items.push({ color: COLORES.vector, etiqueta: `último (${pct(ultimo.puntaje)})` });
  leyenda(cont, items);
  cont.append(lectura(ultimo
    ? 'barra azul más alta que la gris = aprendiste ese nivel. El número de arriba es la mejora en puntos.'
    : 'esta es tu foto de partida. Repite el diagnóstico al final y aparecerá la barra azul para comparar.'));
}

/**
 * Radar de aciertos por tema (porcentaje de aciertos). Con menos de 3 temas usa barras.
 * @param {HTMLElement} cont
 * @param {{tema:string, aciertos:number, total:number}[]} temas
 * @param {{umbral:number}} op
 */
export function radarTemas(cont, temas, op) {
  if (temas.length < 3) {
    const lista = h('div', { class: 'pg-temas-barras' });
    for (const t of temas) {
      const v = t.total ? t.aciertos / t.total : 0;
      lista.append(h('div', { class: 'pg-tema-fila', 'data-tip': `${t.aciertos} de ${t.total} aciertos` },
        h('span', { class: 'pg-tema-nombre' }, legible(t.tema)),
        h('div', { class: 'barra-pista' }, h('div', { class: 'barra-relleno', style: { width: `${v * 100}%`, background: colorNivel(v, op.umbral) } })),
        h('span', { class: 'mono' }, pct(v))));
    }
    cont.append(lista, lectura('barra más larga = dominas más ese tema. Verde = 90 % o más.'));
    return;
  }
  const W = 440; const H = 330; const cx = W / 2; const cy = H / 2 + 4; const R = 112;
  const n = temas.length;
  const ang = (i) => -Math.PI / 2 + (i / n) * Math.PI * 2;
  const punto = (i, v) => [cx + Math.cos(ang(i)) * R * v, cy + Math.sin(ang(i)) * R * v];
  const svg = NS('svg', { viewBox: `0 0 ${W} ${H}`, class: 'pg-svg pg-radar', role: 'img', 'aria-label': 'Radar de aciertos por tema' });
  for (const v of [0.25, 0.5, 0.75, 1]) {
    const d = temas.map((_, i) => punto(i, v)).map(([a, b], j) => `${j ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join(' ') + 'Z';
    svg.append(NS('path', { d, fill: 'none', stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(NS('text', { x: cx + 3, y: cy - R * v + 11, class: 'pg-svg-eje' }, `${v * 100}%`));
  }
  const du = temas.map((_, i) => punto(i, op.umbral)).map(([a, b], j) => `${j ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join(' ') + 'Z';
  svg.append(NS('path', { d: du, fill: 'none', stroke: COLORES.top, 'stroke-width': 1.2, 'stroke-dasharray': '5 4', opacity: 0.8 }));
  temas.forEach((t, i) => {
    const [ex, ey] = punto(i, 1);
    svg.append(NS('line', { x1: cx, y1: cy, x2: ex, y2: ey, stroke: COLORES.borde }));
    const [lx, ly] = punto(i, 1.17);
    const ancla = Math.abs(lx - cx) < 12 ? 'middle' : lx > cx ? 'start' : 'end';
    svg.append(NS('text', { x: lx, y: ly + 4, 'text-anchor': ancla, class: 'pg-svg-tema' }, legible(t.tema)));
  });
  const valores = temas.map((t) => (t.total ? t.aciertos / t.total : 0));
  const d = valores.map((v, i) => punto(i, Math.max(0.02, v))).map(([a, b], j) => `${j ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join(' ') + 'Z';
  svg.append(NS('path', { d, fill: alfa(COLORES.vector, 0.18), stroke: COLORES.vector, 'stroke-width': 2, class: 'pg-radar-area' }));
  valores.forEach((v, i) => {
    const [a, b] = punto(i, Math.max(0.02, v));
    const g = NS('g', { 'data-tip': `${legible(temas[i].tema)}: ${temas[i].aciertos} de ${temas[i].total} aciertos (${pct(v)})` });
    g.append(NS('circle', { cx: a, cy: b, r: 10, fill: 'transparent' }));
    g.append(NS('circle', { cx: a, cy: b, r: 4, fill: colorNivel(v, op.umbral), stroke: COLORES.fondo, 'stroke-width': 1.5 }));
    svg.append(g);
  });
  cont.append(h('div', { class: 'pg-grafico pg-grafico-radar' }, svg));
  leyenda(cont, [
    { color: COLORES.vector, etiqueta: 'tus aciertos por tema' },
    { color: COLORES.top, etiqueta: 'línea del 90 %', forma: 'linea' },
  ]);
  cont.append(lectura('cuanto más se acerca la mancha al borde en una dirección, mejor dominas ese tema. Las puntas hacia dentro son lo que conviene repasar.'));
}

/** "matriz_similitud" → "matriz similitud" */
export function legible(tema) {
  return String(tema || 'general').replace(/_/g, ' ');
}
