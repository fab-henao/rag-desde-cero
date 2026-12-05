/**
 * Estación #similitud — ¿QUÉ TAN PARECIDOS SON?
 *
 *  Parte 1 · En 2D con tus manos: dos flechas que se arrastran; producto punto término a término,
 *            normas con el triángulo de Pitágoras, ángulo θ, coseno en un medidor y distancia euclidiana.
 *  Parte 2 · De 2 a 1024 dimensiones: los vectores reales de bge-m3, la multiplicación posición a posición,
 *            la suma acumulándose por las 1024 posiciones y la división por los largos.
 *            Panel 1 incluye la casilla «⌐ Manhattan» (camino por cuadras, L1) y el panel 2 una tabla de
 *            cuatro medidas (coseno / punto / L2 / L1) con y sin normalizar.
 *  Parte 3 · Experimentos con predicción (incluye polisemia y orden invertido), panel 05 polisemia
 *            (similitud/limites.js), panel 06 lo que un vector no distingue, y matriz de similitud
 *            (con 🔎 anisotropía).
 *  Parte 4 · De comparar a buscar: panel 08 «matriz @ consulta → argsort → top-k» animado + métricas con y
 *            sin normalizar + 🔎 bucle vs numpy (similitud/busqueda.js); panel 09 caché semántica con umbral
 *            (similitud/cache.js).
 *  Final   · ¿De dónde sale el coseno? (historia + la demostración en 3 líneas con tus flechas).
 *
 * Endpoints propios (laboratorio/api/similitud.py):
 *   POST /api/similitud/comparar · POST /api/similitud/pares · POST /api/similitud/matriz
 *   POST /api/similitud/cruce · /pares_modelos · /busqueda · /bucle_vs_matriz · /anisotropia
 * Parámetros opcionales del hash: #similitud?a=frase&b=otra  → precarga la parte 2.
 */
import { post } from '../api.js';
import {
  COLORES, alfa, animadorPasos, barras, cargando, conGlosario, crearLienzo, experimento, h, leyenda, lectura,
  medidor, mostrarError, mostrarTooltip, movimientoReducido, ocultarTooltip, panel, prediccion, suavizado,
  tabla, terminoGlosario, toast, vaciar,
} from '../componentes.js';
import { animar, conSigno, fijo, irAPanel, limpio, profundizar, sp } from './similitud/util.js';
import { panelLimites, panelPolisemia } from './similitud/limites.js';
import { panelBusqueda } from './similitud/busqueda.js';
import { panelCache } from './similitud/cache.js';

const CA = COLORES.vector;    // vector A (en RAG: un trozo del documento)
const CB = COLORES.consulta;  // vector B (en RAG: tu pregunta)

let limpiezas = [];

// Zonas propias para el medidor: en el componente base el valor 0 cae en la zona «opuestos»
// (los límites son inclusivos y gana la primera), así que separamos el 0 a mano.
const ZONAS_2D = [
  { desde: -1, hasta: -0.02, color: COLORES.error, nombre: 'opuestos' },
  { desde: -0.02, hasta: 0.02, color: COLORES.texto2, nombre: 'perpendiculares' },
  { desde: 0.02, hasta: 0.5, color: COLORES.consulta, nombre: 'poco relacionados' },
  { desde: 0.5, hasta: 1, color: COLORES.top, nombre: 'muy parecidos' },
];
const ZONAS_TEXTO = [
  { desde: -1, hasta: -0.001, color: COLORES.error, nombre: 'opuestos' },
  { desde: -0.001, hasta: 0.5, color: COLORES.consulta, nombre: 'poco relacionados' },
  { desde: 0.5, hasta: 1, color: COLORES.top, nombre: 'muy parecidos' },
];

// =====================================================================================
// utilidades (las compartidas con los submódulos viven en similitud/util.js)
// =====================================================================================
/** Entre paréntesis si es negativo: −1 → "(−1)". */
const par = (x, d = 2) => (x < 0 ? `(${limpio(x, d)})` : limpio(x, d));
/** Cuadrado escrito: 3 → "3²", −1 → "(−1)²". */
const cuadrado = (x) => (x < 0 || !Number.isInteger(+(+x).toFixed(2)) ? `(${limpio(x, 2)})²` : `${limpio(x, 2)}²`);
const igual = () => sp('igual', '=');

function metricas2d(a, b) {
  const punto = a[0] * b[0] + a[1] * b[1];
  const na = Math.hypot(a[0], a[1]);
  const nb = Math.hypot(b[0], b[1]);
  const valido = na > 1e-9 && nb > 1e-9;
  const cos = valido ? Math.max(-1, Math.min(1, punto / (na * nb))) : NaN;
  const ang = valido ? (Math.acos(cos) * 180) / Math.PI : NaN;
  const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
  const l1 = Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
  return { punto, na, nb, cos, ang, d, l1, valido };
}

function zonaDe(c, zonas = ZONAS_TEXTO) {
  return zonas.find((z) => c >= z.desde && c <= z.hasta) || zonas[zonas.length - 1];
}

function separador(n, titulo, texto) {
  const el = h('div', { class: 'sim-parte' }, h('span', { class: 'n' }, `PARTE ${n}`), h('h2', {}, titulo), h('p', {}, conGlosario(texto)));
  return el;
}

/** Bloque "frase A / frase B" con sus colores. */
function parFrases(a, b) {
  return h('div', { class: 'sim-par' },
    h('div', { class: 'frase a' }, h('b', { class: 'va mono' }, 'A '), a),
    h('div', { class: 'frase b' }, h('b', { class: 'vb mono' }, 'B '), b));
}

// =====================================================================================
// PARTE 1 · EN 2D CON TUS MANOS
// =====================================================================================
const INICIO_2D = { a: [3, 1], b: [1, 3] };

const CASOS = [
  {
    id: 'misma', nombre: '1 · Misma dirección', a: [3, 2], b: [3, 2],
    pregunta: 'Si pones B **exactamente encima** de A, ¿cuánto valdrá el coseno?',
    opciones: ['0', '1', '−1', 'Depende de lo largas que sean'], correcta: 1,
    explicar: (m) => `B quedó justo encima de A: θ = 0° y cos(0°) = **1**. Mira la cuenta: A·B = ${limpio(m.punto)} y |A|·|B| = ${limpio(m.na * m.nb)}. Son el mismo número, así que la división da 1. **1 = apuntan exactamente igual.**`,
  },
  {
    id: 'perpendicular', nombre: '2 · Perpendiculares', a: [3, 1], b: [-1, 3],
    pregunta: 'Si B forma un **ángulo recto (90°)** con A, ¿cuánto valdrá el coseno?',
    opciones: ['1', '0.5', '0', '−1'], correcta: 2,
    explicar: () => 'Con un ángulo recto, A·B = (3)·(−1) + (1)·(3) = −3 + 3 = **0**: lo que suma una pareja de números lo resta la otra. Y 0 dividido entre cualquier cosa es 0. **0 = no tienen nada en común**: B no proyecta ninguna «sombra» sobre A (activa «sombra» para verlo).',
  },
  {
    id: 'opuestos', nombre: '3 · Opuestos', a: [3, 1], b: [-3, -1],
    pregunta: 'Si B apunta **justo al revés** que A, ¿cuánto valdrá el coseno?',
    opciones: ['0', '1', '−1', '−2'], correcta: 2,
    explicar: () => 'B apunta al revés: θ = 180° y cos = **−1**, el mínimo posible. Cada multiplicación sale negativa porque los signos son contrarios: (3)·(−3) + (1)·(−1) = −10. En [[embedding|embeddings]] de texto reales casi nunca verás −1: hasta las frases «opuestas» comparten tema (lo verás en la parte 3).',
  },
  {
    id: 'largo', nombre: '4 · Mismo rumbo, otro largo', a: [2, 1], b: [4, 2],
    pregunta: 'Si B apunta **igual** que A pero **mide el doble**, ¿cuánto valdrá el coseno?',
    opciones: ['2 (el doble)', '1 (igual que si midieran lo mismo)', '0.5 (la mitad)'], correcta: 1,
    explicar: (m) => `B mide el doble (|B| = ${limpio(m.nb)} y |A| = ${limpio(m.na)}) y el producto punto también creció (A·B = ${limpio(m.punto)})… pero al dividir por |A|·|B| el largo se cancela: cos = **1**. **El coseno ignora el largo**: solo mira hacia dónde apuntan. En texto, un párrafo largo y una frase corta sobre lo mismo salen igual de parecidos. La [[distancia-euclidiana|distancia euclidiana]], en cambio, da d = ${limpio(m.d)}: para ella «no son iguales» (la activé en el plano: línea gris).`,
  },
  {
    id: 'manhattan', nombre: '5 · Por cuadras', a: [3, 1], b: [1, 3],
    pregunta: 'Si vas de la punta de A a la punta de B **por cuadras** (solo en horizontal y en vertical, como en una ciudad), ¿el camino es más corto, igual o más largo que la línea recta?',
    opciones: ['Más corto que la recta', 'Igual que la recta', 'Más largo que la recta'], correcta: 2,
    explicar: (m) => `Por cuadras: |3 − 1| + |1 − 3| = 2 + 2 = **${limpio(m.l1)}**: es la [[distancia-manhattan|distancia Manhattan]] (L1). En línea recta: √(2² + 2²) = **${limpio(m.d)}**: la [[distancia-euclidiana|euclidiana]] (L2). La recta es siempre el camino más corto, así que **L1 ≥ L2**; solo empatan cuando las puntas están en la misma fila o en la misma columna. Ojo: las dos son **distancias**, así que **menor = más parecido**, al revés que el [[coseno]]. Mira la tabla de la cuenta (panel 02): ahí ves las cuatro medidas lado a lado.`,
  },
];

function parte1(rejilla, ctx, bus) {
  // ---------------------------------------------------------------- panel 01 · plano
  const p1 = panel({
    numero: 1, titulo: 'Dos flechas en un plano', clase: 'col-7',
    queVes: 'Dos [[vector|vectores]] dibujados como flechas. **Arrastra la punta** de A (cian) o de B (ámbar) y mira cómo cambian el [[angulo|ángulo θ]] entre ellas y la cuenta de la derecha. Las puntas saltan de 0.5 en 0.5 para que las cuentas sean fáciles.',
    ayuda: 'En [[rag|RAG]], A sería un trozo de documento y B tu pregunta. Aquí cada flecha tiene solo 2 números (x, y) para poder dibujarla; los vectores de [[bge-m3]] tienen 1024 ([[dimension|dimensiones]]), y eso lo ves en la parte 2. **Teclado:** pulsa Tab hasta una punta y muévela con las flechas.',
  });
  // ---------------------------------------------------------------- panel 02 · cuenta
  const p2 = panel({
    numero: 2, titulo: 'La cuenta, en vivo', clase: 'col-5', acento: 'top',
    queVes: 'La fórmula del [[coseno]] armada en 3 pasos con los números de tus flechas. Se recalcula mientras arrastras.',
    ayuda: '**cos(θ) = (A·B) ÷ (|A|·|B|)**. Arriba va el [[producto-punto|producto punto]] (multiplicar y sumar); abajo, los largos o [[norma|normas]] (Pitágoras). Al dividir, el largo se cancela y queda solo la dirección.',
  });
  rejilla.append(p1, p2);

  const W = 520;
  const M = 34;
  const U = (W - 2 * M) / 10;
  const C = W / 2;
  const aSvg = (x, y) => [C + x * U, C - y * U];

  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${W}`, class: 'sim-plano', role: 'group', 'aria-label': 'Plano cartesiano con dos vectores A y B que puedes arrastrar' });
  svg.append(h('svg:defs', {}, [['sim-fa', CA], ['sim-fb', CB]].map(([id, c]) =>
    h('svg:marker', { id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 4.2, markerHeight: 4.2, orient: 'auto-start-reverse' },
      h('svg:path', { d: 'M0,0 L10,5 L0,10 z', fill: c })))));
  const fondo = h('svg:g');
  for (let k = -5; k <= 5; k++) {
    const [x] = aSvg(k, 0);
    const [, y] = aSvg(0, k);
    fondo.append(h('svg:line', { x1: x, y1: M, x2: x, y2: W - M, class: k === 0 ? 'eje' : 'rejilla-l' }));
    fondo.append(h('svg:line', { x1: M, y1: y, x2: W - M, y2: y, class: k === 0 ? 'eje' : 'rejilla-l' }));
    if (k !== 0) {
      fondo.append(h('svg:text', { x, y: C + 14, 'text-anchor': 'middle', class: 'num-eje' }, limpio(k)));
      fondo.append(h('svg:text', { x: C - 6, y: y + 3.5, 'text-anchor': 'end', class: 'num-eje' }, limpio(k)));
    }
  }
  fondo.append(h('svg:text', { x: W - M, y: W - M + 22, 'text-anchor': 'end', class: 'tit-eje' }, 'x · dimensión 1 →'));
  fondo.append(h('svg:text', { x: C + 8, y: M - 12, class: 'tit-eje' }, '↑ y · dimensión 2'));
  const capa = h('svg:g');
  const capaFlechas = h('svg:g');
  const capaAsas = h('svg:g');
  svg.append(fondo, capa, capaFlechas, capaAsas);

  // herramientas
  const casilla = (texto, marcado, tip) => {
    const input = h('input', { type: 'checkbox' });
    input.checked = marcado;
    input.addEventListener('change', () => dibujar());
    return { input, el: h('label', { 'data-tip': tip }, input, texto) };
  };
  const chk = {
    triA: casilla('△ Pitágoras de A', true, 'Dibuja el triángulo rectángulo con el que se calcula el largo |A|'),
    triB: casilla('△ Pitágoras de B', false, 'Dibuja el triángulo rectángulo con el que se calcula el largo |B|'),
    dist: casilla('↔ distancia', false, 'Línea entre las dos puntas: la distancia euclidiana'),
    proy: casilla('▭ sombra de B sobre A', false, 'La proyección: lo que «mide» el producto punto, a escala de A'),
    manh: casilla('⌐ Manhattan', false, 'Camino por cuadras de punta a punta (solo horizontal y vertical): la distancia L1, junto a la recta L2'),
  };
  let mostrarCirculo = false;
  const btnNorm = h('button', { class: 'btn btn-chico', 'data-tip': 'Encoge o estira las dos flechas hasta largo 1 sin girarlas' }, '⊙ Normalizar (largo 1)');
  const btnInicio = h('button', { class: 'btn btn-chico btn-fantasma' }, '⟲ Volver al inicio');
  const nota = h('div', { class: 'caja-info oculto', 'aria-live': 'polite' });
  const botonesCaso = CASOS.map((c) => h('button', { class: 'btn btn-chico', type: 'button', 'aria-pressed': 'false', onclick: () => elegirCaso(c) }, c.nombre));
  const zonaCaso = h('div');

  p1.cuerpo.append(h('div', { class: 'sim-plano-envoltura' },
    svg,
    h('div', { class: 'sim-herramientas' }, chk.triA.el, chk.triB.el, chk.dist.el, chk.proy.el, chk.manh.el),
    h('div', { class: 'sim-herramientas' }, btnNorm, btnInicio),
    nota,
    leyenda(null, [
      { color: CA, etiqueta: 'vector A (en RAG: un trozo)' },
      { color: CB, etiqueta: 'vector B (en RAG: tu pregunta)' },
      { color: COLORES.texto, etiqueta: 'ángulo θ entre ellos', forma: 'linea' },
      { color: COLORES.top, etiqueta: 'sombra (proyección)', forma: 'linea' },
      { color: COLORES.texto2, etiqueta: 'distancia en línea recta (L2)', forma: 'linea' },
      { color: COLORES.texto, etiqueta: 'camino por cuadras (Manhattan, L1)', forma: 'linea' },
    ]),
    lectura('flechas que apuntan hacia el mismo lado = ángulo pequeño = coseno cerca de 1'),
    h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, 'Casos para predecir: elige uno'),
    h('div', { class: 'sim-casos' }, botonesCaso),
    zonaCaso));

  // asas arrastrables
  let arrastre = null;
  let ctrl = new AbortController();
  ctx.alSalir(() => ctrl.abort());

  function crearAsa(cual, color) {
    const anillo = h('svg:circle', { r: 8, fill: alfa(color, 0.25), stroke: color, 'stroke-width': 2, class: 'anillo' });
    const g = h('svg:g', {
      class: 'asa', tabindex: 0, role: 'slider',
      'aria-label': `Punta del vector ${cual.toUpperCase()}: arrástrala o usa las flechas del teclado`,
    }, h('svg:circle', { r: 20, fill: 'transparent' }), anillo);
    g.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      ctrl.abort();
      arrastre = cual;
      svg.setPointerCapture(e.pointerId);
      svg.classList.add('arrastrando');
      g.focus({ preventScroll: true });
    });
    g.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, 0.5], ArrowDown: [0, -0.5] }[e.key];
      if (!d) return;
      e.preventDefault();
      ctrl.abort();
      const v = bus.e2d[cual];
      mover(cual, [v[0] + d[0], v[1] + d[1]]);
    });
    capaAsas.append(g);
    return g;
  }
  const asas = { a: crearAsa('a', CA), b: crearAsa('b', CB) };

  function mover(cual, [x, y]) {
    const sx = Math.max(-5, Math.min(5, Math.round(x * 2) / 2));
    const sy = Math.max(-5, Math.min(5, Math.round(y * 2) / 2));
    if (sx === 0 && sy === 0) return;   // un vector de largo 0 no tiene dirección
    const v = bus.e2d[cual];
    if (v[0] === sx && v[1] === sy) return;
    bus.e2d[cual] = [sx, sy];
    dibujar();
  }
  svg.addEventListener('pointermove', (e) => {
    if (!arrastre) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    mover(arrastre, [(p.x - C) / U, (C - p.y) / U]);
  });
  const soltar = () => { arrastre = null; svg.classList.remove('arrastrando'); };
  svg.addEventListener('pointerup', soltar);
  svg.addEventListener('pointercancel', soltar);
  svg.addEventListener('lostpointercapture', soltar);

  /** Lleva las flechas a (da, db) girando y estirando (coordenadas polares). */
  async function animarA(da, db, ms = 850) {
    ctrl.abort();
    ctrl = new AbortController();
    const pol = (v) => [Math.hypot(v[0], v[1]), Math.atan2(v[1], v[0])];
    const tramo = (v0, v1) => {
      const [r0, t0] = pol(v0);
      const [r1, t1] = pol(v1);
      let dt = t1 - t0;
      while (dt > Math.PI) dt -= 2 * Math.PI;
      while (dt < -Math.PI) dt += 2 * Math.PI;
      return (k) => [(r0 + (r1 - r0) * k) * Math.cos(t0 + dt * k), (r0 + (r1 - r0) * k) * Math.sin(t0 + dt * k)];
    };
    const fa = tramo(bus.e2d.a, da);
    const fb = tramo(bus.e2d.b, db);
    try {
      await animar(ms, ctrl.signal, (k) => {
        bus.e2d.a = k >= 1 ? [...da] : fa(k);
        bus.e2d.b = k >= 1 ? [...db] : fb(k);
        dibujar();
      }, suavizado.entradaSalida);
      return true;
    } catch (e) {
      if (e?.name !== 'AbortError') throw e;
      return false;
    }
  }

  // ------------------------------------------------------------ dibujo del plano
  const texto = (x, y, contenido, attrs = {}) => h('svg:text', { x: Math.max(8, Math.min(W - 8, x)), y: Math.max(14, Math.min(W - 6, y)), ...attrs }, contenido);

  function triangulo(v, color, sub, letra, norma) {
    const [x0, y0] = aSvg(0, 0);
    const [x1, y1] = aSvg(v[0], 0);
    const [x2, y2] = aSvg(v[0], v[1]);
    capa.append(h('svg:path', { d: `M${x0},${y0} L${x1},${y1} L${x2},${y2}`, fill: alfa(color, 0.07), stroke: color, 'stroke-width': 1.5, 'stroke-dasharray': '5 4', opacity: 0.9 }));
    if (v[0] !== 0 && v[1] !== 0) {
      const dx = v[0] > 0 ? -9 : 9;
      const dy = v[1] > 0 ? -9 : 9;
      capa.append(h('svg:path', { d: `M${x1 + dx},${y1} L${x1 + dx},${y1 + dy} L${x1},${y1 + dy}`, fill: 'none', stroke: color, 'stroke-width': 1 }));
    }
    if (Math.abs(v[0]) > 0.01) capa.append(texto((x0 + x1) / 2, y1 + (v[1] >= 0 ? 30 : -20), `${sub[0]} = ${limpio(v[0], 2)}`, { 'text-anchor': 'middle', class: 'etq-chica', fill: color }));
    if (Math.abs(v[1]) > 0.01) capa.append(texto(x1 + (v[0] >= 0 ? 7 : -7), (y1 + y2) / 2 + 4, `${sub[1]} = ${limpio(v[1], 2)}`, { 'text-anchor': v[0] >= 0 ? 'start' : 'end', class: 'etq-chica', fill: color }));
    // etiqueta del largo junto a la hipotenusa, del lado del triángulo (el otro lado lo ocupa el ángulo θ)
    const L = Math.hypot(v[0], v[1]) || 1;
    const lado = v[0] * v[1] >= 0 ? -1 : 1;
    const nx = (-v[1] / L) * lado;
    const ny = (v[0] / L) * lado;
    capa.append(texto(x0 + (x2 - x0) * 0.68 + nx * 16, y0 + (y2 - y0) * 0.68 - ny * 16 + 4, `|${letra}| = ${limpio(norma)}`, { 'text-anchor': 'middle', class: 'etq-chica', fill: color }));
  }

  function arco(a, b, m) {
    const angA = Math.atan2(a[1], a[0]);
    let dif = Math.atan2(b[1], b[0]) - angA;
    while (dif > Math.PI) dif -= 2 * Math.PI;
    while (dif <= -Math.PI) dif += 2 * Math.PI;
    const r = 34;
    const p = (ang, rr) => [C + rr * Math.cos(ang), C - rr * Math.sin(ang)];
    if (Math.abs(dif) > 0.01) {
      const [x1, y1] = p(angA, r);
      const [x2, y2] = p(angA + dif, r);
      capa.append(h('svg:path', { d: `M${C},${C} L${x1},${y1} A${r},${r} 0 0 ${dif > 0 ? 0 : 1} ${x2},${y2} Z`, fill: alfa(COLORES.texto, 0.08), stroke: COLORES.texto, 'stroke-width': 1.5 }));
    }
    const [tx, ty] = p(angA + dif / 2, r + 22);
    capa.append(texto(tx, ty + 4, `θ = ${m.ang.toFixed(1)}°`, { 'text-anchor': 'middle', class: 'etq-chica', fill: COLORES.texto }));
  }

  function flecha(v, color, marcador, letra) {
    const [x, y] = aSvg(v[0], v[1]);
    capaFlechas.append(h('svg:line', { x1: C, y1: C, x2: x, y2: y, stroke: color, 'stroke-width': 3, 'stroke-linecap': 'round', 'marker-end': `url(#${marcador})` }));
    const L = Math.hypot(x - C, y - C) || 1;
    const ux = (x - C) / L;
    const uy = (y - C) / L;
    let ancla = ux > 0.35 ? 'start' : ux < -0.35 ? 'end' : 'middle';
    let lx = x + ux * 16;
    let ly = y + uy * 18 + (uy > 0.35 ? 10 : 4);
    // cerca del borde: la etiqueta se mete hacia dentro para no salirse del plano
    if (ancla === 'start' && lx > W - 100) { ancla = 'end'; lx = x - 14; ly = y + (uy > 0 ? 24 : -14); }
    if (ancla === 'end' && lx < 100) { ancla = 'start'; lx = x + 14; ly = y + (uy > 0 ? 24 : -14); }
    capaFlechas.append(texto(lx, ly, `${letra} (${limpio(v[0], 2)}, ${limpio(v[1], 2)})`, { 'text-anchor': ancla, class: 'etq-vec', fill: color }));
    asas[letra.toLowerCase()].setAttribute('transform', `translate(${x},${y})`);
    asas[letra.toLowerCase()].setAttribute('aria-valuetext', `${letra} = (${limpio(v[0], 2)}, ${limpio(v[1], 2)})`);
  }

  /** Camino por cuadras (L1) de la punta de A a la de B: primero en horizontal, luego en vertical; y la recta (L2) al lado. */
  function manhattan(a, b, m) {
    const [ax, ay] = aSvg(a[0], a[1]);
    const [bx, by] = aSvg(b[0], b[1]);
    const [cx, cy] = aSvg(b[0], a[1]);   // la esquina donde se dobla
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    if (!chk.dist.input.checked) {
      capa.append(h('svg:line', { x1: ax, y1: ay, x2: bx, y2: by, stroke: COLORES.texto2, 'stroke-width': 1.5, 'stroke-dasharray': '2 5', 'stroke-linecap': 'round' }));
    }
    capa.append(h('svg:path', { d: `M${ax},${ay} L${cx},${cy} L${bx},${by}`, fill: 'none', stroke: COLORES.texto, 'stroke-width': 2.5, 'stroke-dasharray': '7 4', 'stroke-linejoin': 'round' }));
    // una marca por cada «cuadra» recorrida (1 unidad de la cuadrícula)
    for (let k = 1; k < Math.abs(dx); k++) {
      const [x, y] = aSvg(a[0] + Math.sign(dx) * k, a[1]);
      capa.append(h('svg:circle', { cx: x, cy: y, r: 2.6, fill: COLORES.texto }));
    }
    for (let k = 1; k < Math.abs(dy); k++) {
      const [x, y] = aSvg(b[0], a[1] + Math.sign(dy) * k);
      capa.append(h('svg:circle', { cx: x, cy: y, r: 2.6, fill: COLORES.texto }));
    }
    // las medidas de cada tramo van por dentro de la «L» (entre el camino y la recta)
    const sx = Math.sign(dx) || 1;
    if (Math.abs(dx) > 0.01) capa.append(texto((ax + cx) / 2, dy >= 0 ? cy - 7 : cy + 16, `|Δx| = ${limpio(Math.abs(dx), 2)}`, { 'text-anchor': 'middle', class: 'etq-chica', fill: COLORES.texto }));
    if (Math.abs(dy) > 0.01) capa.append(texto(cx - sx * 8, (cy + by) / 2 + 4, `|Δy| = ${limpio(Math.abs(dy), 2)}`, { 'text-anchor': sx > 0 ? 'end' : 'start', class: 'etq-chica', fill: COLORES.texto }));
    // resumen junto a la recta, del lado contrario a la esquina
    const mx = (ax + bx) / 2;
    const my = (ay + by) / 2;
    const L = Math.hypot(mx - cx, my - cy) || 1;
    const ux = (mx - cx) / L;
    const uy = (my - cy) / L;
    capa.append(texto(mx + ux * 20, my + uy * 20 + 4, `L1 = ${limpio(m.l1)} · L2 = ${limpio(m.d)}`, { 'text-anchor': ux > 0.3 ? 'start' : ux < -0.3 ? 'end' : 'middle', class: 'etq-chica', fill: COLORES.texto, 'font-weight': 700 }));
  }

  function dibujar() {
    const { a, b } = bus.e2d;
    const m = metricas2d(a, b);
    vaciar(capa);
    vaciar(capaFlechas);
    if (mostrarCirculo) {
      capa.append(h('svg:circle', { cx: C, cy: C, r: U, fill: 'none', stroke: COLORES.texto2, 'stroke-dasharray': '3 4' }));
      capa.append(texto(C - U * 0.71 - 4, C + U * 0.71 + 14, 'círculo de largo 1', { 'text-anchor': 'end', class: 'etq-chica', fill: COLORES.texto2 }));
    }
    if (chk.proy.input.checked && m.valido) {
      const k = m.punto / (m.na * m.na);
      const [px, py] = aSvg(a[0] * k, a[1] * k);
      const [bx, by] = aSvg(b[0], b[1]);
      capa.append(h('svg:line', { x1: C, y1: C, x2: px, y2: py, stroke: COLORES.top, 'stroke-width': 8, 'stroke-linecap': 'round', opacity: 0.45 }));
      capa.append(h('svg:line', { x1: bx, y1: by, x2: px, y2: py, stroke: COLORES.texto2, 'stroke-dasharray': '4 4' }));
      capa.append(h('svg:circle', { cx: px, cy: py, r: 3.5, fill: COLORES.top }));
      capa.append(texto(px, py + 18, `sombra = |B|·cos θ = ${limpio(m.nb * m.cos, 2)}`, { 'text-anchor': 'middle', class: 'etq-chica', fill: COLORES.top }));
    }
    if (chk.triA.input.checked) triangulo(a, CA, ['a₁', 'a₂'], 'A', m.na);
    if (chk.triB.input.checked) triangulo(b, CB, ['b₁', 'b₂'], 'B', m.nb);
    if (chk.dist.input.checked) {
      const [ax, ay] = aSvg(a[0], a[1]);
      const [bx, by] = aSvg(b[0], b[1]);
      capa.append(h('svg:line', { x1: ax, y1: ay, x2: bx, y2: by, stroke: COLORES.texto2, 'stroke-width': 2, 'stroke-dasharray': '2 5', 'stroke-linecap': 'round' }));
      capa.append(texto((ax + bx) / 2 + 8, (ay + by) / 2 - 8, `d = ${limpio(m.d)}`, { class: 'etq-chica', fill: COLORES.texto }));
    }
    if (chk.manh.input.checked) manhattan(a, b, m);
    if (m.valido) arco(a, b, m);
    flecha(a, CA, 'sim-fa', 'A');
    flecha(b, CB, 'sim-fb', 'B');
    pintarCuenta(m);
    bus.notificar();
  }

  // ------------------------------------------------------------ panel 02 · la cuenta
  const ec1 = h('div', { class: 'ecuacion' });
  const ec2 = h('div', { class: 'ecuacion' });
  const ec3 = h('div', { class: 'ecuacion' });
  const ecD = h('div', { class: 'ecuacion' });
  const ecDn = h('div', { class: 'secundario', style: { fontSize: '12.5px' } });
  const zonaMedidor = h('div');
  const anguloEl = h('div', { class: 'sim-angulo-grande' });
  const avisoCero = h('div', { class: 'sim-aviso-cero oculto' }, 'Un vector de largo 0 no tiene dirección: el coseno no existe. Mueve la punta.');
  const tablaMetricas = h('div', { class: 'tabla-envoltura' });
  const notaMetricas = h('div', { style: { fontSize: '12.5px' } });
  const paso = (n, titulo, ...cuerpo) => h('div', { class: 'sim-paso' }, h('div', { class: 'titulo' }, h('b', {}, n), conGlosario(titulo)), ...cuerpo);
  p2.cuerpo.append(h('div', { class: 'sim-cuenta' },
    paso('①', '[[producto-punto|Producto punto]]: multiplica pareja a pareja y suma', ec1),
    h('div', { class: 'sim-flecha-v' }, '↓'),
    paso('②', 'Largos ([[norma|normas]]) con Pitágoras', ec2),
    h('div', { class: 'sim-flecha-v' }, '↓'),
    h('div', { class: 'sim-paso resultado' }, h('div', { class: 'titulo' }, h('b', {}, '③'), conGlosario('[[coseno|Coseno]] = producto punto ÷ (largo × largo)')), ec3,
      h('div', { class: 'sim-medidor-fila' }, zonaMedidor, anguloEl), avisoCero),
    lectura('1 = misma dirección · 0 = perpendiculares · −1 = opuestos'),
    h('div', { class: 'sim-paso', style: { marginTop: '6px' } },
      h('div', { class: 'titulo' }, h('b', {}, '↔'), conGlosario('Otra forma de medir: [[distancia-euclidiana|distancia euclidiana]]')),
      ecD,
      h('div', { style: { fontSize: '13px' } }, conGlosario('El coseno mira **hacia dónde apuntan**; la distancia mira **dónde terminan las puntas**. Difieren cuando los largos son distintos (prueba el caso 4). Si antes [[normalizar|normalizas]] los vectores (largo 1, como hace bge-m3), las dos ordenan igual:')),
      ecDn),
    h('div', { class: 'sim-paso', style: { marginTop: '6px' } },
      h('div', { class: 'titulo' }, h('b', {}, '▦'), conGlosario('Cuatro medidas, con y sin [[normalizar]]')),
      tablaMetricas,
      lectura('↑ = cuanto más alto, más parecido · ↓ = cuanto más bajo, más parecido (son distancias)'),
      notaMetricas)));
  const med = medidor(zonaMedidor, 0, { etiqueta: 'cos θ', zonas: ZONAS_2D });

  function pintarMetricas(m) {
    const { a, b } = bus.e2d;
    if (!m.valido) { vaciar(tablaMetricas); vaciar(notaMetricas); return; }
    const ua = [a[0] / m.na, a[1] / m.na];
    const ub = [b[0] / m.nb, b[1] / m.nb];
    const n = { cos: m.cos, punto: ua[0] * ub[0] + ua[1] * ub[1], d: Math.hypot(ua[0] - ub[0], ua[1] - ub[1]), l1: Math.abs(ua[0] - ub[0]) + Math.abs(ua[1] - ub[1]) };
    const filas = [
      ['[[coseno|Coseno]]', 'A·B ÷ (|A|·|B|)', m.cos, n.cos, '↑'],
      ['[[producto-punto|Producto punto]]', 'a₁·b₁ + a₂·b₂', m.punto, n.punto, '↑'],
      ['[[distancia-euclidiana|Euclidiana]] L2', '√(Δx² + Δy²)', m.d, n.d, '↓'],
      ['[[distancia-manhattan|Manhattan]] L1', '|Δx| + |Δy|', m.l1, n.l1, '↓'],
    ];
    vaciar(tablaMetricas).append(h('table', { class: 'tabla sim-tabla-metricas' },
      h('thead', {}, h('tr', {}, h('th', {}, 'medida'), h('th', { class: 'num' }, 'tus flechas'), h('th', { class: 'num' }, 'normalizadas (largo 1)'), h('th', {}, ''))),
      h('tbody', {}, filas.map(([nombre, formula, crudo, norm, sentido]) => {
        const igualV = Math.abs(crudo - norm) < 5e-4;
        return h('tr', {},
          h('td', {}, conGlosario(nombre), h('div', { class: 'formula-td' }, formula)),
          h('td', { class: 'num' }, fijo(crudo)),
          h('td', { class: 'num' }, sp(igualV ? 'vr' : 'res', fijo(norm)), h('small', { class: 'secundario' }, igualV ? ' = igual' : ' cambió')),
          h('td', { class: 'sentido', 'data-tip': sentido === '↑' ? 'mayor = más parecido' : 'menor = más parecido' }, sentido));
      }))));
    vaciar(notaMetricas).append(conGlosario(`Al normalizar, el **coseno no se mueve** (${fijo(m.cos)}), el **producto punto pasa a ser igual al coseno** y la L2 queda en √(2 − 2·cos θ) = ${fijo(n.d)}: las tres ordenan igual. La L1 normalizada (${fijo(n.l1)}) **casi** sigue al coseno, pero no siempre: con vectores reales puede cambiar el orden de dos resultados muy parejos (compruébalo en el panel 08).`));
  }

  function pintarCuenta(m) {
    const { a, b } = bus.e2d;
    avisoCero.classList.toggle('oculto', m.valido);
    const t1 = a[0] * b[0];
    const t2 = a[1] * b[1];
    vaciar(ec1).append(
      'A·B ', igual(), sp('va', 'a₁'), '·', sp('vb', 'b₁'), ' + ', sp('va', 'a₂'), '·', sp('vb', 'b₂'), h('br'),
      igual(), sp('va', par(a[0])), '·', sp('vb', par(b[0])), ' + ', sp('va', par(a[1])), '·', sp('vb', par(b[1])), h('br'),
      igual(), sp(t1 >= 0 ? 'vr' : 'vn', par(t1, 3)), ' + ', sp(t2 >= 0 ? 'vr' : 'vn', par(t2, 3)), ' ', igual(), sp('res', limpio(m.punto)));
    const sa = a[0] ** 2 + a[1] ** 2;
    const sb = b[0] ** 2 + b[1] ** 2;
    vaciar(ec2).append(
      sp('va', '|A|'), ' ', igual(), '√(', sp('va', cuadrado(a[0])), ' + ', sp('va', cuadrado(a[1])), ') ', igual(), `√(${limpio(a[0] ** 2)} + ${limpio(a[1] ** 2)}) `, igual(), `√${limpio(sa)} `, igual(), sp('res', limpio(m.na)), h('br'),
      sp('vb', '|B|'), ' ', igual(), '√(', sp('vb', cuadrado(b[0])), ' + ', sp('vb', cuadrado(b[1])), ') ', igual(), `√(${limpio(b[0] ** 2)} + ${limpio(b[1] ** 2)}) `, igual(), `√${limpio(sb)} `, igual(), sp('res', limpio(m.nb)));
    vaciar(ec3).append(
      'cos θ ', igual(), sp('res', limpio(m.punto)), ' ÷ (', sp('va', limpio(m.na)), ' × ', sp('vb', limpio(m.nb)), ') ', igual(),
      `${limpio(m.punto)} ÷ ${limpio(m.na * m.nb)} `, igual(), m.valido ? sp('res vr', fijo(m.cos)) : sp('vn', '—'));
    if (m.valido) {
      med.actualizar(m.cos);
      vaciar(anguloEl).append(`θ = ${m.ang.toFixed(1)}°`, h('small', {}, 'ángulo entre A y B'));
      anguloEl.style.color = zonaDe(m.cos, ZONAS_2D).color;
    }
    const da = a[0] - b[0];
    const db = a[1] - b[1];
    vaciar(ecD).append(
      'd ', igual(), '√((', sp('va', 'a₁'), '−', sp('vb', 'b₁'), ')² + (', sp('va', 'a₂'), '−', sp('vb', 'b₂'), ')²)', h('br'),
      igual(), '√((', sp('va', limpio(a[0], 2)), ' − ', sp('vb', par(b[0])), ')² + (', sp('va', limpio(a[1], 2)), ' − ', sp('vb', par(b[1])), ')²)', h('br'),
      igual(), `√(${cuadrado(da)} + ${cuadrado(db)}) `, igual(), `√${limpio(da * da + db * db)} `, igual(), sp('res', limpio(m.d)));
    vaciar(ecDn).append(m.valido
      ? `con largo 1: d = √(2 − 2·cos θ) = √(2 − 2·${fijo(m.cos)}) = ${fijo(Math.sqrt(Math.max(0, 2 - 2 * m.cos)))} → más coseno = menos distancia`
      : '');
    pintarMetricas(m);
  }

  // ------------------------------------------------------------ casos con predicción
  function elegirCaso(caso) {
    botonesCaso.forEach((b, i) => b.setAttribute('aria-pressed', String(CASOS[i] === caso)));
    vaciar(zonaCaso);
    prediccion(zonaCaso, {
      titulo: `Caso ${caso.nombre} · ¿Qué crees que pasará?`,
      pregunta: caso.pregunta,
      opciones: caso.opciones,
      correcta: caso.correcta,
      alRevelar: async () => {
        if (caso.id === 'largo') chk.dist.input.checked = true;
        if (caso.id === 'perpendicular') chk.proy.input.checked = true;
        if (caso.id === 'manhattan') chk.manh.input.checked = true;
        mostrarCirculo = false;
        nota.classList.add('oculto');
        await animarA(caso.a, caso.b);
        return metricas2d(bus.e2d.a, bus.e2d.b);
      },
      explicacion: () => caso.explicar(metricas2d(caso.a, caso.b)),
    });
  }

  btnNorm.onclick = async () => {
    const { a, b } = bus.e2d;
    const antes = metricas2d(a, b);
    if (!antes.valido) return;
    mostrarCirculo = true;
    const ok = await animarA([a[0] / antes.na, a[1] / antes.na], [b[0] / antes.nb, b[1] / antes.nb], 900);
    if (!ok) return;
    const despues = metricas2d(bus.e2d.a, bus.e2d.b);
    vaciar(nota).append(
      h('div', { class: 'etiqueta' }, 'Antes → después de normalizar'),
      h('div', { class: 'mono', style: { fontSize: '13px' } },
        `cos θ: ${fijo(antes.cos)} → ${fijo(despues.cos)} `, sp('vr', '(¡igual!)'), h('br'),
        `largos: ${limpio(antes.na)} y ${limpio(antes.nb)} → 1 y 1`, h('br'),
        `distancia: ${limpio(antes.d)} → ${limpio(despues.d)} `, sp('vb', '(cambió)')),
      h('div', { style: { marginTop: '4px' } }, conGlosario('[[normalizar|Normalizar]] cambia el largo, no la dirección; por eso el coseno no se mueve. bge-m3 ya entrega sus vectores normalizados.')));
    nota.classList.remove('oculto');
  };
  btnInicio.onclick = async () => {
    mostrarCirculo = false;
    nota.classList.add('oculto');
    botonesCaso.forEach((b) => b.setAttribute('aria-pressed', 'false'));
    vaciar(zonaCaso);
    await animarA(INICIO_2D.a, INICIO_2D.b);
  };

  dibujar();
}

// =====================================================================================
// PARTE 2 · DE 2 A 1024 DIMENSIONES
// =====================================================================================
const SUGERENCIAS = [
  ['Me encanta el café', 'Adoro el café'],
  ['Me gusta el café', 'No me gusta el café'],
  ['El perro ladra', 'The dog barks'],
  ['Me encanta el café', 'El sol sale por el este'],
];

function parte2(rejilla, ctx, bus) {
  const p = panel({
    numero: 3, titulo: 'De 2 a 1024 dimensiones',
    queVes: 'Tus dos frases convertidas en [[vector|vectores]] reales de [[bge-m3]] (1024 números cada uno). En medio, la **misma cuenta** de la parte 1: multiplicar posición a posición, sumarlo todo y dividir por los largos. A la derecha, el resultado.',
    ayuda: 'En 2D había 2 multiplicaciones; aquí hay 1024 y luego 1023 sumas. Nada más cambia. Pasa el ratón por cualquier gráfico para ver los números de una [[dimension|dimensión]] concreta. Cada dimensión es un «rasgo» que el modelo aprendió solo; ninguna tiene un nombre humano como «habla de café».',
  });
  rejilla.append(p);

  // ---- entradas
  const inA = h('input', { type: 'text', class: 'campo-a', maxlength: 300, 'aria-label': 'Frase A' });
  const inB = h('input', { type: 'text', class: 'campo-b', maxlength: 300, 'aria-label': 'Frase B' });
  inA.value = ctx.params?.a || 'Me encanta el café';
  inB.value = ctx.params?.b || 'Adoro el café';
  const btn = h('button', { class: 'btn btn-consulta', type: 'button' }, '▶ Comparar');
  const enter = (e) => { if (e.key === 'Enter') comparar(true); };
  inA.addEventListener('keydown', enter);
  inB.addEventListener('keydown', enter);
  btn.onclick = () => comparar(true);
  const zonaError = h('div');
  p.cuerpo.append(
    h('div', { class: 'sim-entradas' },
      h('label', {}, h('span', { class: 'etiqueta va' }, 'Frase A'), inA),
      h('label', {}, h('span', { class: 'etiqueta vb' }, 'Frase B'), inB),
      btn),
    h('div', { class: 'sim-sugerencias', style: { margin: '8px 0 12px' } }, 'Prueba:',
      SUGERENCIAS.map(([a, b]) => h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => { inA.value = a; inB.value = b; comparar(true); } }, `«${a}» / «${b}»`))),
    zonaError);

  // ---- estado
  const d2 = { va: null, vb: null, prod: null, cum: null, cumPos: null, cumNeg: null, escalaV: 1, escalaP: 1, cumMin: 0, cumMax: 1, revProd: 0, revSum: 0, cursor: null, r: null };
  const N = () => (d2.va ? d2.va.length : 1024);

  // ---- columnas
  const izq = h('div');
  const der = h('div');
  p.cuerpo.append(h('div', { class: 'sim-1024' }, izq, der));
  const fase = (n, titulo) => {
    const el = h('div', { class: 'sim-fase' }, h('span', { class: 'tiempo-etq' }, h('b', {}, `${n} · `), titulo));
    return el;
  };
  const fAntes = fase(1, 'ANTES · tus dos frases como vectores');
  const fMedio = fase(2, 'LO DEL MEDIO · multiplicar y sumar');
  const fDespues = fase(3, 'DESPUÉS · el coseno');
  izq.append(fAntes, fMedio);
  der.append(fDespues);

  const lienzos = [];
  function fila(contenedor, etiqueta, alto, dibujarFn) {
    const zona = h('div');
    contenedor.append(h('div', { class: 'sim-fila' }, h('div', { class: 'sim-fila-etq' }, etiqueta), zona));
    const lz = crearLienzo(zona, { alto, dibujar: dibujarFn });
    lz.canvas.addEventListener('mousemove', (e) => {
      if (!d2.va) return;
      const r = lz.canvas.getBoundingClientRect();
      const i = Math.max(0, Math.min(N() - 1, Math.floor(((e.clientX - r.left) / r.width) * N())));
      d2.cursor = i;
      redibujar();
      mostrarTooltip(e.clientX, e.clientY,
        `dimensión ${i}\nA = ${conSigno(d2.va[i])}\nB = ${conSigno(d2.vb[i])}\nA×B = ${conSigno(d2.prod[i], 6)}\nsuma de 0 a ${i} = ${conSigno(d2.cum[i])}`);
    });
    lz.canvas.addEventListener('mouseleave', () => { d2.cursor = null; redibujar(); ocultarTooltip(); });
    lienzos.push(lz);
    ctx.alSalir(() => lz.destruir());
    return lz;
  }
  const filasAntes = h('div', { class: 'sim-filas' });
  const filasMedio = h('div', { class: 'sim-filas' });

  function fondoLienzo(c, w, alto) {
    c.fillStyle = '#080c15';
    c.fillRect(0, 0, w, alto);
  }
  function lineaCero(c, w, y) {
    c.strokeStyle = COLORES.borde2;
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, Math.round(y) + 0.5); c.lineTo(w, Math.round(y) + 0.5); c.stroke();
  }
  function cursores(c, w, alto, conBarrido) {
    const n = N();
    if (conBarrido && d2.revProd > 0 && d2.revProd < n) {
      const x = (d2.revProd / n) * w;
      c.fillStyle = alfa(COLORES.texto, 0.85);
      c.fillRect(x - 1, 0, 2, alto);
    }
    if (d2.cursor !== null) {
      const x = ((d2.cursor + 0.5) / n) * w;
      c.fillStyle = alfa(COLORES.texto, 0.6);
      c.fillRect(Math.round(x), 0, 1, alto);
    }
  }
  function sinDatos(c, w, alto) {
    c.fillStyle = COLORES.texto3;
    c.font = '11px "Cascadia Mono", Consolas, monospace';
    c.fillText('esperando datos…', 8, alto / 2 + 4);
  }
  function dibujarVector(v, color) {
    return (c, w, alto) => {
      fondoLienzo(c, w, alto);
      const medio = alto / 2;
      lineaCero(c, w, medio);
      if (!v()) { sinDatos(c, w, alto); return; }
      const datos = v();
      const n = datos.length;
      const bw = w / n;
      for (let i = 0; i < n; i++) {
        const y = (datos[i] / d2.escalaV) * (medio - 3);
        c.fillStyle = datos[i] >= 0 ? color : alfa(color, 0.6);
        c.fillRect(i * bw, y >= 0 ? medio - y : medio, Math.max(1, bw), Math.abs(y) || 0.5);
      }
      cursores(c, w, alto, true);
    };
  }
  fila(filasAntes, [h('b', { class: 'va' }, 'A'), 'vector A'], 64, dibujarVector(() => d2.va, CA));
  fila(filasAntes, [h('b', { class: 'vb' }, 'B'), 'vector B'], 64, dibujarVector(() => d2.vb, CB));
  fAntes.append(filasAntes,
    h('div', { class: 'fila-entre' },
      leyenda(null, [{ color: CA, etiqueta: 'A (frase A)' }, { color: CB, etiqueta: 'B (frase B)' }]),
      h('span', { class: 'etiqueta', id: 'sim-ms' }, '')),
    lectura('cada rayita es una dimensión (1024 en total) · arriba = número positivo, abajo = negativo · misma escala en las dos'));

  // fila de productos
  const lzP = fila(filasMedio, [h('b', { class: 'vr' }, 'A×B'), 'pareja a pareja'], 70, (c, w, alto) => {
    fondoLienzo(c, w, alto);
    const medio = alto / 2;
    lineaCero(c, w, medio);
    if (!d2.prod) { sinDatos(c, w, alto); return; }
    const n = d2.prod.length;
    const bw = w / n;
    for (let i = 0; i < Math.min(n, d2.revProd); i++) {
      // escala robusta: unas pocas dimensiones enormes no deben aplastar al resto; las que se salen llevan un tope
      const bruto = (d2.prod[i] / d2.escalaP) * (medio - 3);
      const y = Math.max(-(medio - 3), Math.min(medio - 3, bruto));
      c.fillStyle = d2.prod[i] >= 0 ? COLORES.top : COLORES.error;
      c.fillRect(i * bw, y >= 0 ? medio - y : medio, Math.max(1, bw), Math.abs(y) || 0.5);
      if (bruto !== y) {
        c.fillStyle = COLORES.texto;
        c.fillRect(i * bw - 1, y >= 0 ? 1 : alto - 3, Math.max(3, bw + 2), 2);
      }
    }
    c.fillStyle = COLORES.texto3;
    c.font = '10px "Cascadia Mono", Consolas, monospace';
    c.textAlign = 'right';
    c.fillText(`escala ±${d2.escalaP.toPrecision(2)} · ▔ = se sale de la escala`, w - 4, 11);
    c.textAlign = 'left';
    if (d2.revProd === 0) {
      c.fillStyle = COLORES.texto3;
      c.font = '11px "Cascadia Mono", Consolas, monospace';
      c.fillText('aquí aparecerá cada multiplicación (paso 2)', 8, medio - 6);
    }
    cursores(c, w, alto, true);
  });
  // fila de la suma acumulada
  fila(filasMedio, [h('b', { class: 'vr' }, 'Σ'), 'suma acumulada'], 120, (c, w, alto) => {
    fondoLienzo(c, w, alto);
    if (!d2.cum) { sinDatos(c, w, alto); return; }
    const n = d2.cum.length;
    const arriba = 12;
    const abajo = 16;
    const lo = Math.min(0, d2.cumMin);
    const hi = Math.max(0.05, d2.cumMax) * 1.08;
    const y = (v) => arriba + ((hi - v) / (hi - lo || 1)) * (alto - arriba - abajo);
    const x = (i) => ((i + 0.5) / n) * w;
    c.setLineDash([3, 4]);
    lineaCero(c, w, y(0));
    c.setLineDash([]);
    c.font = '10px "Cascadia Mono", Consolas, monospace';
    c.fillStyle = COLORES.texto3;
    c.fillText('0', 3, y(0) - 3);
    c.fillText('dim 0', 3, alto - 4);
    c.textAlign = 'right';
    c.fillText('dim 1023 →', w - 3, alto - 4);
    c.textAlign = 'left';
    const k = Math.min(n, d2.revSum);
    if (k > 0) {
      c.beginPath();
      c.moveTo(x(0), y(0));
      for (let i = 0; i < k; i++) c.lineTo(x(i), y(d2.cum[i]));
      c.lineTo(x(k - 1), y(0));
      c.closePath();
      c.fillStyle = alfa(COLORES.top, 0.12);
      c.fill();
      c.beginPath();
      for (let i = 0; i < k; i++) (i ? c.lineTo(x(i), y(d2.cum[i])) : c.moveTo(x(i), y(d2.cum[i])));
      c.strokeStyle = COLORES.top;
      c.lineWidth = 2;
      c.stroke();
      const xf = x(k - 1);
      const yf = y(d2.cum[k - 1]);
      c.fillStyle = COLORES.top;
      c.beginPath(); c.arc(xf, yf, 4, 0, Math.PI * 2); c.fill();
      c.font = 'bold 12px "Cascadia Mono", Consolas, monospace';
      const etq = `${k === n ? 'A·B = ' : ''}${conSigno(d2.cum[k - 1])}`;
      c.textAlign = xf > w - 130 ? 'right' : 'left';
      c.fillText(etq, xf + (xf > w - 130 ? -8 : 8), Math.max(12, yf - 6));
      c.textAlign = 'left';
    } else {
      c.fillStyle = COLORES.texto3;
      c.fillText('aquí se irá sumando todo (paso 3)', 8, y(0) - 8);
    }
    if (d2.cursor !== null) {
      c.fillStyle = alfa(COLORES.texto, 0.6);
      c.fillRect(Math.round(x(d2.cursor)), 0, 1, alto);
    }
  });

  function redibujar() { lienzos.forEach((l) => l.redibujar()); }

  // contador
  const sumaEl = h('div', { class: 'suma' }, 'Σ = 0');
  const detalle1 = h('div', { class: 'detalle' }, 'posición 0 / 1024');
  const detalle2 = h('div', { class: 'detalle' }, '');
  const barraRelleno = h('div', { class: 'progreso-relleno' });
  const contador = h('div', { class: 'sim-contador' }, sumaEl, h('div', {}, detalle1, detalle2), h('div', { class: 'progreso' }, barraRelleno));
  function pintarContador() {
    const n = N();
    const k = Math.min(n, d2.revSum);
    const parcial = k && d2.cum ? d2.cum[k - 1] : 0;
    sumaEl.textContent = `Σ = ${conSigno(parcial)}`;
    detalle1.textContent = `posición ${k} / ${n} · ${k} multiplicaciones sumadas`;
    if (d2.cumPos && k) {
      vaciar(detalle2).append(sp('vr', `verdes suman ${conSigno(d2.cumPos[k - 1])}`), ' · ', sp('vn', `rojos restan ${fijo(d2.cumNeg[k - 1], 4)}`));
    } else vaciar(detalle2);
    barraRelleno.style.width = `${(k / n) * 100}%`;
  }

  // animador de pasos
  const zonaAnim = h('div');
  fMedio.append(zonaAnim, filasMedio, contador,
    leyenda(null, [{ color: COLORES.top, etiqueta: 'A×B positivo (suma)' }, { color: COLORES.error, etiqueta: 'A×B negativo (resta)' }, { color: COLORES.texto, etiqueta: 'posición actual', forma: 'linea' }]),
    lectura('barras verdes = los dos números tienen el mismo signo · rojas = signos contrarios · la línea Σ termina en el producto punto'));

  // DESPUÉS
  const zonaMed = h('div');
  const veredicto = h('div', { class: 'mono', style: { textAlign: 'center', fontSize: '13px' } }, 'Pulsa ⏯ para ver la cuenta.');
  const division = h('div', { class: 'sim-division oculto' });
  const verificado = h('div', { class: 'sim-verificado' });
  const misma = h('div', { class: 'sim-misma' });
  fDespues.append(zonaMed, veredicto, division, verificado,
    h('div', { class: 'etiqueta', style: { marginTop: '4px' } }, 'La misma fórmula que en la parte 1'), misma);
  const med = medidor(zonaMed, 0, { etiqueta: 'similitud coseno', zonas: ZONAS_TEXTO });
  /** Mientras la cuenta no termina, la aguja queda apagada y sin número (para no «adelantar» el resultado). */
  function medidorPendiente(si) {
    const [svgM, valorM, , zonaM] = med.el.children;
    svgM.style.opacity = si ? '0.3' : '';
    valorM.style.visibility = si ? 'hidden' : '';
    zonaM.style.visibility = si ? 'hidden' : '';
  }
  medidorPendiente(true);

  const detalles = h('details', { class: 'sim-detalles', style: { marginTop: '12px' } },
    h('summary', {}, '🔎 Profundizar · ¿qué dimensiones aportan más a la suma?'));
  const cuerpoDetalles = h('div', { class: 'cuerpo' }, h('p', { class: 'secundario' }, 'Calcula primero una comparación.'));
  detalles.append(cuerpoDetalles);
  p.cuerpo.append(detalles);

  const n0 = (x) => fijo(x, 4);
  function pintarMisma() {
    const { a, b } = bus.e2d;
    const m = metricas2d(a, b);
    vaciar(misma).append(
      h('div', {}, h('b', {}, 'En 2D (tus flechas):')),
      h('div', { class: 'linea' }, 'A·B = ', sp('va', par(a[0])), '·', sp('vb', par(b[0])), ' + ', sp('va', par(a[1])), '·', sp('vb', par(b[1])), ` = ${limpio(m.punto)}`),
      h('div', {}, h('b', {}, 'En 1024D (tus frases):')),
      d2.va
        ? h('div', { class: 'linea' }, 'A·B = ', sp('va', `(${n0(d2.va[0])})`), '·', sp('vb', `(${n0(d2.vb[0])})`), ' + ', sp('va', `(${n0(d2.va[1])})`), '·', sp('vb', `(${n0(d2.vb[1])})`),
          ' + … + ', sp('va', `(${n0(d2.va[N() - 1])})`), '·', sp('vb', `(${n0(d2.vb[N() - 1])})`), ` = ${fijo(d2.r.producto_punto, 4)}`)
        : h('div', { class: 'linea secundario' }, 'esperando datos…'),
      h('div', { class: 'secundario' }, conGlosario('Mismo [[producto-punto|producto punto]], mismos largos, misma división. Solo hay más parejas: **1024 multiplicaciones y 1023 sumas** en vez de 2 y 1.')));
  }
  bus.oyentes.add(pintarMisma);
  pintarMisma();

  // ---- pasos
  const pasos = [
    {
      titulo: 'Alinear',
      explicacion: 'Las dos frases ya son [[vector|vectores]] de 1024 números. Los ponemos uno encima del otro: la rayita 0 de A con la rayita 0 de B, la 1 con la 1… igual que en 2D emparejabas a₁ con b₁ y a₂ con b₂. **Pasa el ratón** por las barras para ver cada pareja.',
      duracion: 1600,
      ejecutar: () => {
        d2.revProd = 0; d2.revSum = 0;
        division.classList.add('oculto');
        med.actualizar(0);
        medidorPendiente(true);
        veredicto.textContent = 'La cuenta aún no ha terminado…';
        pintarContador(); redibujar();
      },
    },
    {
      titulo: 'Multiplicar',
      explicacion: 'Multiplicamos cada pareja: a₀·b₀, a₁·b₁, … hasta a₁₀₂₃·b₁₀₂₃. Si los dos números tienen el **mismo signo** el resultado es positivo (verde: «en este rasgo coinciden»); si tienen **signos contrarios**, negativo (rojo: «aquí se contradicen»).',
      duracion: 900,
      ejecutar: async ({ velocidad, senal }) => {
        if (!d2.va) return;
        d2.revSum = 0; division.classList.add('oculto');
        pintarContador();
        await animar(2400 / velocidad, senal, (k) => { d2.revProd = Math.round(k * N()); redibujar(); });
      },
    },
    {
      titulo: 'Sumar',
      explicacion: 'Ahora sumamos las 1024 multiplicaciones, una detrás de otra. Mira el contador: los verdes lo empujan hacia arriba y los rojos hacia abajo. Donde termina la línea está el [[producto-punto|producto punto]] **A·B**. Fíjate en que ninguna dimensión decide sola: es la suma de muchas pequeñas coincidencias.',
      duracion: 1000,
      ejecutar: async ({ velocidad, senal }) => {
        if (!d2.va) return;
        d2.revProd = N(); division.classList.add('oculto');
        await animar(4200 / velocidad, senal, (k) => { d2.revSum = Math.round(k * N()); pintarContador(); redibujar(); });
      },
    },
    {
      titulo: 'Dividir por los largos',
      explicacion: 'Como en 2D, dividimos por |A|·|B| para quitar el efecto del largo. Pero [[bge-m3]] ya entrega vectores [[normalizar|normalizados]] (largo 1): dividir por 1 × 1 no cambia nada. Por eso [[qdrant|Qdrant]] puede usar directamente el producto punto y ahorrarse la división.',
      duracion: 1400,
      ejecutar: () => {
        if (!d2.va) return;
        d2.revProd = N(); d2.revSum = N();
        pintarContador(); redibujar();
        division.classList.remove('oculto');
      },
    },
    {
      titulo: 'Resultado',
      explicacion: 'La aguja marca el [[coseno]]. Es **exactamente la misma fórmula** de la parte 1, con 1024 números en lugar de 2. Prueba otras frases arriba o ve a la parte 3 a hacer experimentos.',
      duracion: 800,
      ejecutar: () => {
        if (!d2.va) return;
        d2.revProd = N(); d2.revSum = N();
        pintarContador(); redibujar();
        division.classList.remove('oculto');
        const c = d2.r.coseno;
        medidorPendiente(false);
        med.actualizar(c);
        const z = zonaDe(c);
        vaciar(veredicto).append(`cos θ = ${fijo(c)} · θ ≈ ${d2.r.angulo_grados.toFixed(1)}° → `, h('b', { style: { color: z.color } }, z.nombre));
      },
    },
  ];
  const anim = animadorPasos(zonaAnim, {
    pasos,
    alCambiar: (i) => { if (i < pasos.length - 1) { medidorPendiente(true); veredicto.textContent = 'La cuenta aún no ha terminado…'; } },
    alReiniciar: () => { medidorPendiente(true); veredicto.textContent = 'Pulsa ⏯ para ver la cuenta.'; },
  });
  ctx.alSalir(() => anim.destruir());

  function cargarDatos(r) {
    const va = Float64Array.from(r.vector_a);
    const vb = Float64Array.from(r.vector_b);
    const n = va.length;
    const prod = new Float64Array(n);
    const cum = new Float64Array(n);
    const cumPos = new Float64Array(n);
    const cumNeg = new Float64Array(n);
    let s = 0; let sp2 = 0; let sn = 0; let maxV = 0; let maxP = 0; let mn = 0; let mx = 0;
    for (let i = 0; i < n; i++) {
      prod[i] = va[i] * vb[i];
      s += prod[i];
      if (prod[i] >= 0) sp2 += prod[i]; else sn += prod[i];
      cum[i] = s; cumPos[i] = sp2; cumNeg[i] = sn;
      maxV = Math.max(maxV, Math.abs(va[i]), Math.abs(vb[i]));
      maxP = Math.max(maxP, Math.abs(prod[i]));
      mn = Math.min(mn, s); mx = Math.max(mx, s);
    }
    const abs = Array.from(prod, Math.abs).sort((x, y) => x - y);
    const escalaP = Math.min(maxP, (abs[Math.floor(abs.length * 0.995)] || maxP) * 1.4) || 1;
    Object.assign(d2, { va, vb, prod, cum, cumPos, cumNeg, escalaV: maxV || 1, escalaP, cumMin: mn, cumMax: mx, revProd: 0, revSum: 0, cursor: null, r });
    const msEl = p.cuerpo.querySelector('#sim-ms');
    if (msEl) msEl.textContent = `${r.modelo} · ${r.dimensiones} dimensiones · ${r.ms_embed} ms`;
    vaciar(division).append(
      h('div', { class: 'etiqueta' }, 'Paso 4 · dividir'),
      'cos θ = ', h('span', { class: 'frac' }, h('span', { class: 'vr' }, `A·B = ${fijo(r.producto_punto, 4)}`), h('span', {}, sp('va', `|A| = ${fijo(r.norma_a, 4)}`), ' × ', sp('vb', `|B| = ${fijo(r.norma_b, 4)}`))),
      ` = ${fijo(r.coseno, 4)}`);
    // comprobación: lo que sumamos en el navegador = lo que calculó numpy en el servidor
    const local = cum[n - 1] / (Math.hypot(...va) * Math.hypot(...vb));
    vaciar(verificado).append(Math.abs(local - r.coseno) < 1e-4
      ? `✔ Tu navegador sumó ${fijo(local, 4)}; numpy en el servidor dio ${fijo(r.coseno, 4)}. Coinciden.`
      : `Navegador: ${fijo(local, 4)} · servidor: ${fijo(r.coseno, 4)}`);
    pintarMisma();
    // profundizar
    const total = r.suma_positiva;
    const top8 = r.mas_suman.reduce((acc, x) => acc + x.producto, 0);
    vaciar(cuerpoDetalles).append(
      h('p', {}, conGlosario(`De las ${r.dimensiones} parejas, **${r.dims_positivas}** salieron positivas (verdes) y **${r.dims_negativas}** negativas (rojas). Los verdes suman ${conSigno(r.suma_positiva)} y los rojos restan ${fijo(r.suma_negativa, 4)}: el resultado es ${fijo(r.producto_punto, 4)}.`)),
      h('p', {}, conGlosario(`Las 8 dimensiones que más suman aportan ${conSigno(top8)} de ${conSigno(total)} positivos (${Math.round((top8 / (total || 1)) * 100)} %). El resto sale de **cientos de pequeñas coincidencias**: por eso un [[embedding]] no se puede leer dimensión a dimensión. Haz clic en una fila para señalarla en los gráficos.`)),
      h('div', { class: 'sim-tabla-dims' }, tablaDims('Las que más suman', r.mas_suman), tablaDims('Las que más restan', r.mas_restan)));
    anim.reiniciar();
    pintarContador();
    redibujar();
  }

  function tablaDims(titulo, filas) {
    const caja = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, titulo));
    tabla(caja, [
      { clave: 'dim', titulo: 'dimensión', clase: 'num' },
      { clave: 'a', titulo: 'A', clase: 'num', formato: (v) => sp('va', conSigno(v)) },
      { clave: 'b', titulo: 'B', clase: 'num', formato: (v) => sp('vb', conSigno(v)) },
      { clave: 'producto', titulo: 'A×B', clase: 'num', formato: (v) => sp(v >= 0 ? 'vr' : 'vn', conSigno(v, 5)) },
    ], filas, { alClic: (f) => { d2.cursor = f.dim; redibujar(); lzP.el.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'center' }); } });
    return caja;
  }

  let enCurso = 0;
  async function comparar(autoReproducir) {
    const a = inA.value.trim();
    const b = inB.value.trim();
    if (!a || !b) { toast('Escribe una frase en A y otra en B.', { tipo: 'aviso' }); return; }
    const mio = ++enCurso;
    btn.disabled = true;
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/similitud/comparar', { a, b }, { senal: ctx.senal });
      if (mio !== enCurso) return;
      vaciar(zonaError);
      cargarDatos(r);
      p.ponerEstado(null);
      if (autoReproducir) anim.reproducir(); else anim.irA(0);
    } catch (e) {
      if (e?.name === 'AbortError') return;
      mostrarError(zonaError, e, { reintentar: () => comparar(autoReproducir) });
      p.ponerEstado('ERROR', 'error');
    } finally {
      if (mio === enCurso) btn.disabled = false;
    }
  }

  // primera carga sin animar; se reproduce sola la primera vez que el panel entra en pantalla
  let yaVisto = false;
  const primera = comparar(false);
  if ('IntersectionObserver' in window && !movimientoReducido()) {
    const io = new IntersectionObserver(async (entradas) => {
      if (yaVisto || !entradas.some((e) => e.isIntersecting)) return;
      yaVisto = true;
      io.disconnect();
      await primera;
      if (d2.va && anim.indice() <= 0) anim.reproducir();
    }, { threshold: 0.12 });
    io.observe(fMedio);
    ctx.alSalir(() => io.disconnect());
  }

  return {
    /** Carga una pareja de frases en esta parte, la trae a la vista y reproduce la cuenta. */
    irA(a, b) {
      inA.value = a;
      inB.value = b;
      yaVisto = true;
      p.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });
      comparar(true);
    },
  };
}

// =====================================================================================
// PARTE 3 · EXPERIMENTOS
// =====================================================================================
const RANGOS = ['Poco parecidos (menos de 0.4)', 'A medias (entre 0.4 y 0.7)', 'Muy parecidos (más de 0.7)'];
const EXPERIMENTOS = [
  {
    nombre: 'Sinónimos', a: 'Compré un coche nuevo', b: 'Compré un automóvil nuevo', cortes: [0.4, 0.7],
    siHaces: 'Si comparas dos frases que dicen lo mismo con **palabras distintas** («coche» / «automóvil»)…',
    opciones: ['Poco parecidos (menos de 0.4): las palabras no coinciden', RANGOS[1], 'Muy parecidos (más de 0.7): significan lo mismo'],
    explicar: (c) => `Dio **${fijo(c)}**. Las letras de «coche» y «automóvil» no se parecen en nada, pero el [[embedding]] guarda el **significado**: bge-m3 leyó millones de textos donde las dos palabras aparecen en los mismos contextos, así que les dio vectores casi en la misma dirección. Por eso la [[busqueda-semantica|búsqueda semántica]] encuentra «automóvil» aunque preguntes por «coche» (y [[bm25|BM25]], que cuenta palabras exactas, no).`,
  },
  {
    nombre: 'Negación', a: 'Me gusta el café', b: 'No me gusta el café', cortes: [0.4, 0.7],
    siHaces: 'Si comparas una frase con **su contraria** («me gusta» / «no me gusta»)…',
    opciones: ['Muy distintos (menos de 0.4): dicen lo contrario', RANGOS[1], 'Muy parecidos (más de 0.7)'],
    explicar: (c) => `¡Sorpresa! Dio **${fijo(c)}**. Para el modelo las dos frases hablan del **mismo tema** (el café, el gusto) y comparten casi todas las palabras; el «no» mueve el vector solo un poco. El [[coseno]] mide «de qué habla», no «si está a favor o en contra». En [[rag|RAG]] importa: buscar «¿qué NO está permitido?» también trae lo que sí lo está. Es el [[llm|LLM]] quien después lee y entiende el «no».`,
  },
  {
    nombre: 'Otro idioma', a: 'El perro ladra', b: 'The dog barks', cortes: [0.4, 0.7],
    siHaces: 'Si comparas la misma frase en **español y en inglés**…',
    opciones: ['Casi nada (menos de 0.4): son idiomas distintos', RANGOS[1], 'Muy parecidos (más de 0.7): mismo significado'],
    explicar: (c) => `Dio **${fijo(c)}**. [[bge-m3]] es **multilingüe** (una de las tres «M» de su nombre): se entrenó con más de 100 idiomas y aprendió a poner las frases que significan lo mismo en la misma zona del [[espacio-vectorial|espacio]], estén en el idioma que estén. Por eso podrías preguntar en inglés sobre documentos en español.`,
  },
  {
    nombre: 'Sin relación', a: 'La máquina Vesta 3000 muestra el error E-47', b: 'Mi abuela cultiva tomates en el balcón', cortes: [0.1, 0.5],
    siHaces: 'Si comparas dos frases que **no tienen nada que ver**…',
    opciones: ['Cero o negativo (menos de 0.1)', 'Bajo pero positivo (entre 0.1 y 0.5)', 'Alto (más de 0.5)'],
    explicar: (c) => `Dio **${fijo(c)}**: bajo, pero **no** 0 ni negativo. Con [[embedding|embeddings]] reales casi todo sale positivo, porque todas las frases comparten algo (son español, son frases…). «Sin relación» suele quedar en 0.2–0.4, no en 0. Lo que importa no es el número suelto sino **el orden**: en una búsqueda ganan los más altos ([[top-k]]). Por eso un [[umbral-de-score|umbral]] fijo hay que calibrarlo con tus datos.`,
  },
  {
    nombre: 'Códigos parecidos', a: 'La Vesta 3000 muestra el error E-47', b: 'La Vesta 3000 muestra el error E-74', cortes: [0.4, 0.7],
    siHaces: 'Si comparas dos frases que solo cambian en **el código de error** (E-47 / E-74)…',
    opciones: ['Muy distintos (menos de 0.4): es otro error', RANGOS[1], 'Casi iguales (más de 0.7)'],
    explicar: (c) => `Dio **${fijo(c)}**: ¡casi iguales! Pero E-47 y E-74 son errores distintos, con soluciones distintas. El [[embedding]] resume el **tema** («un error de la máquina») y casi no distingue números ni códigos exactos. Para eso existe [[bm25|BM25]] (busca la palabra exacta «E-47») y la [[busqueda-hibrida|búsqueda híbrida]], que combina las dos (nivel 5).`,
  },
  {
    nombre: 'Frase y pregunta', a: 'La cafetería abre a las 7:00', b: '¿A qué hora abre la cafetería?', cortes: [0.4, 0.7],
    siHaces: 'Si comparas una **afirmación** con la **pregunta** que responde…',
    opciones: ['Poco (menos de 0.4): una pregunta y una respuesta son cosas distintas', RANGOS[1], 'Muy parecidos (más de 0.7): hablan de lo mismo'],
    explicar: (c) => `Dio **${fijo(c)}**. Esta es la base de [[rag|RAG]]: tu **pregunta** y el **trozo** que la responde comparten tema, así que sus vectores apuntan parecido y la búsqueda lo encuentra. Aun así, una pregunta no es idéntica a su respuesta; técnicas como [[hyde|HyDE]] convierten la pregunta en una respuesta inventada para acercarlas más.`,
  },
  {
    nombre: 'Polisemia', a: 'cola', b: 'esperar turno en una fila', irA: 'polisemia',
    extra: [{ a: 'hice cola media hora para pagar', b: 'esperar turno en una fila' }],
    nota: ['A′', 'hice cola media hora para pagar'],
    siHaces: 'Si comparas «esperar turno en una fila» con la palabra **«cola» sola** (A) y con «cola» **dentro de una frase** (A′: «hice cola media hora para pagar»)…',
    pregunta: '¿Qué pasará con el coseno al pasar de A a A′?',
    opciones: ['Baja con la frase: tiene más palabras que «estorban»', 'Casi igual: la palabra «cola» es la misma', 'Sube bastante con la frase: el contexto elige el significado'],
    correctaDe: (c, [c2]) => (c2 - c > 0.08 ? 2 : c2 - c < -0.08 ? 0 : 1),
    pintar: (resultado, c, [c2]) => {
      resultado.append(h('div', { class: 'etiqueta' }, 'A · «cola» sola'));
      reglaCoseno(resultado, c);
      resultado.append(h('div', { class: 'etiqueta' }, 'A′ · «hice cola media hora para pagar»'));
      reglaCoseno(resultado, c2);
    },
    explicar: (c, [c2]) => `«cola» sola dio **${fijo(c)}** y dentro de la frase **${fijo(c2)}** (${conSigno(c2 - c, 3)}). Una palabra con varios significados ([[polisemia]]) queda sola **a medio camino** entre todos: fila, rabo, pegamento… Dentro de una frase, el modelo mira las palabras vecinas ([[atencion|atención]]) y mueve el vector hacia el significado que toca. Por eso una consulta de una sola palabra es ambigua: dale contexto. El experimento completo, con los tres significados, está en el panel 05.`,
  },
  {
    nombre: 'Orden invertido', a: 'El perro mordió al hombre', b: 'El hombre mordió al perro', cortes: [0.6, 0.9], irA: 'limites',
    extra: [{ a: 'El perro mordió al hombre', b: 'Un perro atacó a un señor a mordiscos' }, { a: 'El perro mordió al hombre', b: 'La cafetería abre a las 7:00' }],
    siHaces: 'Si comparas una frase con **la misma frase al revés** (cambia quién muerde a quién)…',
    opciones: ['Bajo (menos de 0.6): significan cosas muy distintas', 'Medio (entre 0.6 y 0.9)', 'Casi idénticas (más de 0.9)'],
    pintar: (resultado, c, [par, otro]) => {
      reglaCoseno(resultado, c);
      barras(resultado, [
        { etiqueta: 'orden invertido', valor: c, color: COLORES.error, detalle: '«El hombre mordió al perro»: significa lo contrario' },
        { etiqueta: 'paráfrasis real', valor: par, color: COLORES.top, detalle: '«Un perro atacó a un señor a mordiscos»: significa lo mismo' },
        { etiqueta: 'otro tema', valor: otro, color: COLORES.texto2, detalle: '«La cafetería abre a las 7:00»' },
      ], { min: 0, max: 1, lectura: 'rojo = significa otra cosa · verde = significa lo mismo · gris = otro tema' });
    },
    explicar: (c, [par]) => `Dio **${fijo(c)}**: ¡casi idénticas! ${c > par ? `Más alto incluso que una paráfrasis de verdad («Un perro atacó a un señor a mordiscos»: ${fijo(par)}).` : `Tan alto como una paráfrasis de verdad (${fijo(par)}).`} El modelo resume toda la frase en **un solo vector** mezclando sus [[token|tokens]] ([[pooling]]): mismas palabras → casi el mismo vector, y **quién hace qué a quién** apenas deja huella. Más casos (precios, fechas, comparativos, negación) en el panel 06.`,
  },
];

const indiceRango = (c, cortes) => { let i = 0; while (i < cortes.length && c >= cortes[i]) i++; return i; };

/** Regla de −1 a 1 con la aguja animada en el valor. */
function reglaCoseno(contenedor, valor) {
  const W = 320;
  const x = (v) => 12 + ((v + 1) / 2) * (W - 24);
  const marca = h('svg:g', { style: { transition: 'transform 900ms cubic-bezier(0.2, 0.7, 0.2, 1)', transform: `translateX(${x(0)}px)` } },
    h('svg:path', { d: 'M-6,4 L6,4 L0,13 z', fill: COLORES.texto }),
    h('svg:line', { x1: 0, y1: 13, x2: 0, y2: 32, stroke: COLORES.texto, 'stroke-width': 2 }));
  const svg = h('svg:svg', { viewBox: `0 0 ${W} 52`, role: 'img', 'aria-label': `Coseno ${fijo(valor)} en una regla de −1 a 1` },
    h('svg:rect', { x: x(-1), y: 18, width: x(0) - x(-1), height: 10, fill: alfa(COLORES.error, 0.45) }),
    h('svg:rect', { x: x(0), y: 18, width: x(0.5) - x(0), height: 10, fill: alfa(COLORES.consulta, 0.45) }),
    h('svg:rect', { x: x(0.5), y: 18, width: x(1) - x(0.5), height: 10, fill: alfa(COLORES.top, 0.45) }),
    ...[-1, -0.5, 0, 0.5, 1].map((v) => h('svg:text', { x: x(v), y: 46, 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto2, 'font-family': 'Cascadia Mono, Consolas, monospace' }, limpio(v))),
    marca);
  const z = zonaDe(valor);
  const el = h('div', { class: 'sim-regla' },
    h('div', { class: 'fila-entre' }, h('span', { class: 'etiqueta' }, 'similitud coseno · medida en vivo'), h('span', { class: 'valor', style: { color: z.color } }, fijo(valor))),
    svg);
  contenedor.append(el);
  requestAnimationFrame(() => requestAnimationFrame(() => { marca.style.transform = `translateX(${x(valor)}px)`; }));
  return el;
}

/** Hechos con su paráfrasis y con la pregunta que responden (comparación «asimetría»). */
const ASIMETRIA = [
  ['La cafetería abre a las 7:00 de lunes a viernes', 'Entre semana abrimos a las siete de la mañana', '¿A qué hora abre la cafetería entre semana?'],
  ['El latte cuesta $3.000', 'Un latte vale tres mil pesos', '¿Cuánto cuesta un latte?'],
  ['Si la Vesta 3000 muestra E-47, rellena el depósito de agua', 'Cuando aparece el código E-47 en la Vesta hay que poner agua', '¿Qué hago si la Vesta 3000 muestra E-47?'],
];
const MODELOS_COMPARAR = [['bge-m3', 1024], ['nomic-embed-text', 768], ['all-minilm', 384]];

function parte3(rejilla, ctx, irAParte2, paneles) {
  const p = panel({
    numero: 4, titulo: 'Si comparas… → pasa…', acento: 'consulta',
    queVes: `${EXPERIMENTOS.length} comparaciones con frases reales. Antes de ver el número, **elige qué crees que pasará**. Luego [[bge-m3]] lo mide en vivo y te explico por qué sale así.`,
    ayuda: 'Los rangos son orientativos: con bge-m3 casi todo queda entre 0.2 y 1. Lo útil es comparar unos resultados con otros. Cada tarjeta tiene un botón para ver la cuenta completa en la parte 2 (y las dos últimas, un experimento más largo en los paneles 05 y 06).',
  });
  rejilla.append(p);
  const zona = h('div');
  p.cuerpo.append(zona);

  /** Todas las parejas que mide una tarjeta: la principal y las de contraste. */
  const paresDe = (ex) => [{ a: ex.a, b: ex.b }, ...(ex.extra || [])];

  async function cargar() {
    cargando(zona, 'Preparando los experimentos con bge-m3…');
    try {
      const todos = EXPERIMENTOS.flatMap(paresDe);
      const r = await post('/api/similitud/pares', { pares: todos }, { senal: ctx.senal });
      vaciar(zona);
      const rejillaExp = h('div', { class: 'sim-experimentos' });
      zona.append(rejillaExp);
      let desde = 0;
      EXPERIMENTOS.forEach((ex, i) => {
        const n = paresDe(ex).length;
        const medidos = r.pares.slice(desde, desde + n).map((x) => x.coseno);
        desde += n;
        const [medido, ...extras] = medidos;
        const tarjeta = h('div', { class: 'sim-exp' },
          h('div', { class: 'sim-exp-cab' }, h('span', { class: 'num' }, `EXP ${String(i + 1).padStart(2, '0')}`), h('span', { class: 'nombre' }, ex.nombre)),
          parFrases(ex.a, ex.b),
          ex.nota ? h('div', { class: 'sim-par' }, h('div', { class: 'frase a' }, h('b', { class: 'va mono' }, `${ex.nota[0]} `), ex.nota[1])) : null);
        rejillaExp.append(tarjeta);
        experimento(tarjeta, {
          siHaces: ex.siHaces,
          pregunta: ex.pregunta || '¿Cuánto crees que dará el coseno?',
          opciones: ex.opciones,
          correcta: ex.correctaDe ? ex.correctaDe(medido, extras) : indiceRango(medido, ex.cortes),
          ejecutar: async (resultado) => {
            let cs = medidos;
            try {
              const rr = await post('/api/similitud/pares', { pares: paresDe(ex) }, { senal: ctx.senal, silencioso: true });
              cs = rr.pares.map((x) => x.coseno);
            } catch (e) { if (e?.name === 'AbortError') throw e; }
            const [c, ...resto] = cs;
            if (ex.pintar) ex.pintar(resultado, c, resto); else reglaCoseno(resultado, c);
            resultado.append(h('div', { class: 'fila', style: { marginTop: '6px' } },
              h('button', { class: 'btn btn-chico', type: 'button', onclick: () => irAParte2(ex.a, ex.b) }, '↑ Ver la cuenta completa (parte 2)'),
              ex.irA ? h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => irAPanel(paneles[ex.irA]) }, `↓ Experimento completo (panel ${ex.irA === 'polisemia' ? '05' : '06'})`) : null));
            return cs;
          },
          explicacion: (eleccion, acierto, cs) => {
            const [c, ...resto] = Array.isArray(cs) ? cs : medidos;
            return ex.explicar(c, resto);
          },
        });
      });
    } catch (e) {
      if (e?.name === 'AbortError') return;
      mostrarError(zona, e, { reintentar: cargar });
    }
  }
  cargar();

  // 🔎 Profundizar · asimetría pregunta / afirmación en tres modelos
  p.cuerpo.append(profundizar('¿pregunta o afirmación? La misma idea en 3 modelos', (cuerpo) => {
    cuerpo.append(
      h('p', {}, conGlosario('En [[rag|RAG]] comparas una **pregunta** con **trozos** que son afirmaciones. ¿Se parece más un hecho a otra forma de decir lo mismo (paráfrasis) o a la pregunta que responde? Depende del modelo: algunos se entrenaron con pares pregunta-respuesta y otros no. Aquí lo medimos con tres modelos instalados en tu Ollama.')),
      h('div', { class: 'sim-par' }, ASIMETRIA.map(([hecho, para, preg]) => h('div', { class: 'frase a' }, h('b', { class: 'va mono' }, 'hecho '), hecho, h('br'), h('span', { class: 'secundario' }, `paráfrasis: ${para}`), h('br'), h('span', { class: 'vb' }, `pregunta: ${preg}`)))));
    const zonaT = h('div');
    const btnM = h('button', { class: 'btn btn-chico btn-primario', type: 'button' }, '▶ Medir con bge-m3, nomic-embed-text y all-minilm');
    cuerpo.append(h('div', { class: 'fila' }, btnM), zonaT);
    btnM.onclick = async () => {
      btnM.disabled = true;
      cargando(zonaT, 'Midiendo con tres modelos (la primera vez Ollama tiene que cargarlos)…');
      try {
        const pares = ASIMETRIA.flatMap(([hecho, para, preg]) => [{ a: hecho, b: para }, { a: hecho, b: preg }]);
        const r = await post('/api/similitud/pares_modelos', { pares, modelos: MODELOS_COMPARAR.map((m) => m[0]) }, { senal: ctx.senal });
        vaciar(zonaT);
        const filas = r.resultados.map((res) => {
          const para = res.cosenos.filter((_, i) => i % 2 === 0);
          const preg = res.cosenos.filter((_, i) => i % 2 === 1);
          const media = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
          return { modelo: `${res.modelo} (${res.dimensiones})`, para: media(para), preg: media(preg), detalle: para.map((x, i) => `${fijo(x, 2)} / ${fijo(preg[i], 2)}`).join(' · ') };
        });
        tabla(zonaT, [
          { clave: 'modelo', titulo: 'modelo (dimensiones)' },
          { clave: 'para', titulo: 'hecho ↔ paráfrasis', clase: 'num', formato: (v) => fijo(v) },
          { clave: 'preg', titulo: 'hecho ↔ pregunta', clase: 'num', formato: (v) => sp('vb', fijo(v)) },
          { clave: 'detalle', titulo: 'cada hecho (paráfrasis / pregunta)', clase: 'mono' },
        ], filas);
        zonaT.append(h('p', {}, conGlosario(filas.map((f) => `**${f.modelo}**: la pregunta queda ${Math.abs(f.preg - f.para) < 0.02 ? 'igual de cerca que' : f.preg > f.para ? `**más cerca** (${conSigno(f.preg - f.para, 3)}) que` : `**más lejos** (${conSigno(f.preg - f.para, 3)}) que`} la paráfrasis.`).join(' '))),
        h('p', { class: 'secundario' }, conGlosario('Ojo con la comparación: los números de modelos distintos **no se comparan entre sí** (cada uno tiene su propia escala: lo ves en el 🔎 de la matriz, panel 07). Compara las dos columnas **dentro de cada fila**. nomic-embed-text está pensado para usarse con prefijos («search_query: » y «search_document: ») y aquí lo usamos sin ellos; all-minilm se entrenó casi solo con inglés.')));
      } catch (e) {
        if (e?.name !== 'AbortError') mostrarError(zonaT, e, { reintentar: () => btnM.click() });
      } finally { btnM.disabled = false; }
    };
  }));
}

// =====================================================================================
// MATRIZ DE SIMILITUD
// =====================================================================================
const FRASES_MATRIZ = [
  'La cafetería abre a las 7:00',
  '¿A qué hora abrís por la mañana?',
  'El espresso doble cuesta 2,50 €',
  '¿Cuánto vale un café doble?',
  'La Vesta 3000 muestra el error E-47',
  'La máquina de café se ha estropeado',
];

function colorMatriz(v) {
  const t = Math.pow(Math.max(0, Math.min(1, v)), 1.3);
  const a = [11, 17, 29];
  const b = [61, 220, 132];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
}

function parteMatriz(rejilla, ctx, irAParte2) {
  const p = panel({
    numero: 7, titulo: 'Matriz de similitud', acento: 'top',
    queVes: 'Seis frases comparadas **todas contra todas**: 36 cosenos en una tabla de colores. Edita las frases y recalcula. Pasa el ratón por una celda para ver qué dos frases compara; haz clic para ver su cuenta en la parte 2.',
    ayuda: 'Es lo mismo que hace una búsqueda, pero al revés: en vez de comparar **una** pregunta con **todos** los trozos, aquí comparas todas las frases entre sí. La diagonal siempre vale 1 (cada frase consigo misma) y la tabla es simétrica: el [[coseno]] de 2 con 4 es igual que el de 4 con 2.',
  });
  rejilla.append(p);
  const entradas = FRASES_MATRIZ.map((t, i) => {
    const input = h('input', { type: 'text', maxlength: 200, 'aria-label': `Frase ${i + 1}` });
    input.value = t;
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') calcular(); });
    return input;
  });
  const filasEntradas = entradas.map((input, i) => h('div', { class: 'sim-frase-fila' }, h('span', { class: 'idx' }, String(i + 1)), input));
  const btn = h('button', { class: 'btn btn-primario', type: 'button', onclick: () => calcular() }, '▶ Calcular matriz');
  const btnRestaurar = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => { entradas.forEach((e, i) => { e.value = FRASES_MATRIZ[i]; }); calcular(); } }, '⟲ Frases de ejemplo');
  const info = h('div', { class: 'mono', style: { fontSize: '12.5px', minHeight: '1.5em' } });
  const resumen = h('div', { class: 'secundario', style: { fontSize: '13px' } });
  const zonaMapa = h('div');
  const stops = [0, 0.25, 0.5, 0.75, 1].map((v) => `${colorMatriz(v)} ${v * 100}%`).join(', ');
  p.cuerpo.append(h('div', { class: 'sim-matriz' },
    h('div', { class: 'pila' },
      h('div', { class: 'etiqueta' }, 'Tus 6 frases (edítalas)'),
      h('div', { class: 'sim-frases' }, filasEntradas),
      h('div', { class: 'fila' }, btn, btnRestaurar),
      resumen),
    h('div', { class: 'pila' },
      zonaMapa,
      h('div', { class: 'escala-divergente', style: { maxWidth: '560px' } }, h('span', {}, '0'), h('div', { class: 'gradiente', style: { background: `linear-gradient(90deg, ${stops})` } }), h('span', {}, '1')),
      info,
      lectura('más verde = más parecidas · la diagonal (1.00) es cada frase consigo misma · las frases del mismo tema forman cuadros más verdes'))));

  // 🔎 Profundizar · anisotropía: por qué casi nada sale negativo
  p.cuerpo.append(profundizar('¿por qué casi nunca sale un coseno negativo? (anisotropía)', (cuerpo) => {
    cuerpo.append(h('p', {}, conGlosario('Fíjate en la matriz: ninguna celda baja de 0. Si los vectores apuntaran **al azar** en 1024 dimensiones, la mitad de los cosenos serían negativos y casi todos estarían cerca de 0. Los [[embedding|embeddings]] reales, en cambio, viven todos en un **cono estrecho** del [[espacio-vectorial|espacio]]: comparten una dirección común («esto es texto»). A eso se le llama [[anisotropia|anisotropía]]. Aquí lo medimos con los 40 trozos de los documentos de Nébula: 780 parejas por modelo.')));
    const zonaH = h('div');
    const btnH = h('button', { class: 'btn btn-chico btn-primario', type: 'button' }, '▶ Medir los 780 cosenos en 3 modelos y al azar');
    cuerpo.append(h('div', { class: 'fila' }, btnH), zonaH);
    btnH.onclick = async () => {
      btnH.disabled = true;
      cargando(zonaH, 'Convirtiendo los 40 trozos con cada modelo (la primera vez tarda)…');
      try {
        const r = await post('/api/similitud/anisotropia', { modelos: MODELOS_COMPARAR.map((m) => m[0]) }, { senal: ctx.senal });
        vaciar(zonaH);
        const series = [...r.resultados, r.azar];
        const W = 560;
        const A = 46;
        const x = (v) => 40 + ((v + 0.3) / 1.3) * (W - 56);
        const svg = h('svg:svg', { viewBox: `0 0 ${W} ${series.length * (A + 20) + 26}`, class: 'sim-histos', role: 'img', 'aria-label': 'Histogramas de cosenos por modelo' });
        series.forEach((s, k) => {
          const y0 = 14 + k * (A + 20);
          const max = Math.max(...s.cuentas, 1);
          const color = k === series.length - 1 ? COLORES.texto2 : COLORES.vector;
          svg.append(h('svg:text', { x: 40, y: y0 - 2, 'font-size': 11, fill: color }, `${s.modelo} · media ${fijo(s.media, 2)} · desv. ${fijo(s.desviacion, 2)} · negativos: ${s.negativos} de ${s.n}`));
          s.cuentas.forEach((c, i) => {
            const alto = (c / max) * A;
            const x1 = x(s.bordes[i]);
            const x2 = x(s.bordes[i + 1]);
            if (c) svg.append(h('svg:rect', { x: x1 + 0.5, y: y0 + 4 + A - alto, width: Math.max(1, x2 - x1 - 1), height: alto, fill: alfa(color, 0.75) }, h('svg:title', {}, `${fijo(s.bordes[i], 2)} a ${fijo(s.bordes[i + 1], 2)}: ${c} parejas`)));
          });
          svg.append(h('svg:line', { x1: x(0), y1: y0 + 2, x2: x(0), y2: y0 + 6 + A, stroke: COLORES.error, 'stroke-dasharray': '3 3' }));
          svg.append(h('svg:line', { x1: 40, y1: y0 + 4 + A, x2: W - 16, y2: y0 + 4 + A, stroke: COLORES.borde2 }));
        });
        const yEje = series.length * (A + 20) + 16;
        [-0.25, 0, 0.25, 0.5, 0.75, 1].forEach((v) => svg.append(h('svg:text', { x: x(v), y: yEje, 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto2 }, limpio(v, 2))));
        const bge = r.resultados.find((s) => s.modelo === 'bge-m3') || r.resultados[0];
        zonaH.append(svg,
          lectura('cada barra cuenta cuántas parejas de trozos dan ese coseno · línea roja = 0 · eje: coseno de −0.3 a 1'),
          h('p', {}, conGlosario(`Con vectores al azar la media es ${fijo(r.azar.media, 2)} y ${r.azar.negativos} de ${r.azar.n} parejas salen negativas. Con [[bge-m3]] la media sube a **${fijo(bge.media, 2)}**, el mínimo es ${fijo(bge.min, 2)} y negativas hay **${bge.negativos}**. Consecuencia práctica: un coseno de 0.4 **no** significa «algo parecido»; en bge-m3 es casi lo que dan dos trozos cualquiera. Por eso un [[umbral-de-score|umbral]] se calibra **por modelo** y con tus datos, y lo que de verdad importa es el **orden** ([[top-k]]).`)));
      } catch (e) {
        if (e?.name !== 'AbortError') mostrarError(zonaH, e, { reintentar: () => btnH.click() });
      } finally { btnH.disabled = false; }
    };
  }));

  function resaltar(i, j) {
    filasEntradas.forEach((f, k) => f.classList.toggle('resaltada', k === i || k === j));
  }

  function pintar(r) {
    const n = r.textos.length;
    const L = 66;
    const mx = 30;
    const my = 26;
    const W = mx + n * L + 2;
    const H = my + n * L + 2;
    const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'sim-heatmap', role: 'grid', 'aria-label': 'Matriz de similitud coseno entre las 6 frases' });
    for (let k = 0; k < n; k++) {
      svg.append(h('svg:text', { x: mx + k * L + L / 2, y: my - 9, 'text-anchor': 'middle', 'font-size': 12, fill: COLORES.vector }, String(k + 1)));
      svg.append(h('svg:text', { x: mx - 10, y: my + k * L + L / 2 + 4, 'text-anchor': 'middle', 'font-size': 12, fill: COLORES.vector }, String(k + 1)));
    }
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = r.matriz[i][j];
        const claro = Math.pow(Math.max(0, v), 1.3) > 0.55;
        const g = h('svg:g', { class: 'celda', tabindex: 0, role: 'gridcell', 'aria-label': `Frase ${i + 1} con frase ${j + 1}: ${fijo(v, 3)}` },
          h('svg:rect', { x: mx + j * L, y: my + i * L, width: L, height: L, rx: 3, fill: colorMatriz(v) }),
          h('svg:text', { x: mx + j * L + L / 2, y: my + i * L + L / 2 + 5, 'text-anchor': 'middle', 'font-size': 14, 'font-weight': i === j ? 400 : 700, fill: claro ? '#04121a' : COLORES.texto }, v.toFixed(2)));
        const enfocar = () => {
          resaltar(i, j);
          vaciar(info).append(sp('va', `${i + 1}`), ' vs ', sp('vb', `${j + 1}`), ` → coseno ${fijo(v, 4)}`, i === j ? ' (consigo misma)' : '');
        };
        g.addEventListener('mouseenter', enfocar);
        g.addEventListener('focus', enfocar);
        g.addEventListener('mouseleave', () => { resaltar(-1, -1); });
        g.addEventListener('blur', () => { resaltar(-1, -1); });
        const ir = () => irAParte2(r.textos[i], r.textos[j]);
        g.addEventListener('click', ir);
        g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); ir(); } });
        svg.append(g);
      }
    }
    vaciar(zonaMapa).append(svg);
    const mas = r.mas_parecida;
    const menos = r.menos_parecida;
    vaciar(resumen).append(
      h('div', {}, 'Más parecidas: ', h('b', { class: 'vr' }, `${mas.i + 1} ↔ ${mas.j + 1} (${fijo(mas.coseno, 2)})`)),
      h('div', {}, 'Menos parecidas: ', h('b', { class: 'vb' }, `${menos.i + 1} ↔ ${menos.j + 1} (${fijo(menos.coseno, 2)})`)),
      h('div', {}, `Fuera de la diagonal todo cae entre ${fijo(r.min_fuera_diagonal, 2)} y ${fijo(r.max_fuera_diagonal, 2)} · ${r.ms_embed} ms para ${n} frases`));
  }

  async function calcular() {
    const textos = entradas.map((e) => e.value.trim());
    if (textos.some((t) => !t)) { toast('Rellena las 6 frases antes de calcular.', { tipo: 'aviso' }); return; }
    btn.disabled = true;
    p.ponerEstado('vivo');
    if (!zonaMapa.firstChild) cargando(zonaMapa, 'Calculando 36 cosenos…');
    try {
      const r = await post('/api/similitud/matriz', { textos }, { senal: ctx.senal });
      pintar(r);
      p.ponerEstado(null);
    } catch (e) {
      if (e?.name === 'AbortError') return;
      mostrarError(zonaMapa, e, { reintentar: calcular });
      p.ponerEstado('ERROR', 'error');
    } finally {
      btn.disabled = false;
    }
  }
  calcular();
}

// =====================================================================================
// ¿DE DÓNDE SALE EL COSENO?
// =====================================================================================
const HITOS = [
  { anio: 's. VI – III a.C.', tit: 'Pitágoras y Euclides', texto: 'El largo de una flecha sale del teorema de Pitágoras (3² + 4² = 5²). Euclides ordena la geometría en sus «Elementos», incluida la [[distancia-euclidiana|distancia]] que lleva su nombre.', formula: '|A| = √(a₁² + a₂²)' },
  { anio: 's. II a.C. – 1620', tit: 'Trigonometría', texto: 'Hiparco hace tablas para la astronomía; en la India, Aryabhata usa el seno (jya) y el coseno (kojya). En 1620 Edmund Gunter acuña «co-sinus»: el seno del [[angulo|ángulo]] complementario.', formula: 'cos θ = contiguo ÷ hipotenusa' },
  { anio: '1844 – 1888', tit: 'Álgebra lineal', texto: 'Grassmann calcula con objetos de muchas dimensiones; Gibbs populariza el [[producto-punto|producto punto]] «A·B»; Peano define el [[espacio-vectorial|espacio vectorial]]. La fórmula vale igual en 2, 3 o 1024 dimensiones.', formula: 'A·B = |A|·|B|·cos θ' },
  { anio: '1960 – 1975', tit: 'Salton y el sistema SMART', texto: 'Gerard Salton (Harvard, luego Cornell) convierte cada documento en un vector, con una dimensión por palabra (ver [[tf-idf]]), y ordena los resultados por coseno: el «modelo de espacio vectorial». Es el abuelo de tu buscador.', formula: 'documento → vector → coseno' },
  { anio: '2013 – hoy', tit: 'Embeddings neuronales', texto: 'word2vec (2013), BERT (2018) y [[bge-m3]] (2024) cambian las palabras contadas por números aprendidos: el [[embedding]]. La regla para comparar sigue siendo la misma de siempre.', formula: 'frase → 1024 números → coseno', hoy: true },
];

function parteHistoria(rejilla, ctx, bus) {
  const p = panel({
    numero: 10, titulo: '¿De dónde sale el coseno?',
    queVes: 'Unos 2 500 años de historia en cinco paradas, la demostración de la fórmula **con tus propias flechas** de la parte 1 y por qué la búsqueda usa justo esta medida.',
    ayuda: 'Para la versión completa (con ejemplo resuelto y código), abre en el glosario [[coseno]], [[producto-punto]] y [[norma]].',
  });
  rejilla.append(p);
  p.cuerpo.append(h('div', { class: 'sim-linea-tiempo' }, HITOS.map((x) => h('div', { class: `sim-hito ${x.hoy ? 'hoy' : ''}` },
    h('span', { class: 'anio' }, x.anio), h('span', { class: 'tit' }, x.tit), h('span', {}, conGlosario(x.texto)), h('span', { class: 'formula-mini' }, x.formula)))));

  const demo = h('ol');
  const porQue = h('ul', { style: { margin: 0, paddingLeft: '20px', display: 'grid', gap: '6px' } },
    ['**Ignora el largo**: un documento largo y una frase corta sobre lo mismo apuntan igual (caso 4 de la parte 1).',
      '**Es barato**: solo multiplicaciones y sumas. [[qdrant|Qdrant]] compara miles de vectores en milisegundos.',
      '**Se lee fácil**: siempre entre −1 y 1, sin unidades.',
      'Con vectores [[normalizar|normalizados]] (como los de bge-m3), coseno, [[producto-punto|producto punto]] y [[distancia-euclidiana|distancia]] ordenan los resultados igual.'].map((t) => h('li', {}, conGlosario(t))));
  p.cuerpo.append(h('div', { class: 'sim-demo', style: { marginTop: '14px' } },
    h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'La fórmula en 3 líneas, con tus flechas de la parte 1'), demo),
    h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, '¿Por qué el coseno y no otra medida?'), porQue,
      h('div', { class: 'etiqueta', style: { margin: '12px 0 6px' } }, 'Profundiza en el glosario'),
      h('div', { class: 'fila', style: { gap: '6px 12px' } },
        ['coseno', 'producto-punto', 'norma', 'angulo', 'distancia-euclidiana', 'espacio-vectorial', 'normalizar', 'tf-idf'].map((id) => terminoGlosario(id, id.replace(/-/g, ' ')))),
      h('div', { class: 'fila', style: { marginTop: '12px' } },
        h('button', { class: 'btn btn-chico', type: 'button', onclick: () => ctx.navegar('mapa') }, '⊹ Pruébalo: el coseno en una búsqueda real (Mapa) →'),
        h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => ctx.navegar('texto-vector') }, '← De dónde salen los vectores')))));

  function pintarDemo() {
    const { a, b } = bus.e2d;
    const m = metricas2d(a, b);
    const d2v = m.d * m.d;
    const na2 = m.na * m.na;
    const nb2 = m.nb * m.nb;
    vaciar(demo).append(
      h('li', {}, conGlosario('**Ley de los cosenos** (trigonometría, un Pitágoras para cualquier triángulo):'),
        h('div', { class: 'formula' }, 'd² = |A|² + |B|² − 2·|A|·|B|·cos θ'),
        h('span', { class: 'secundario mono', style: { fontSize: '12.5px' } }, `con tus flechas: ${limpio(d2v)} = ${limpio(na2)} + ${limpio(nb2)} − 2·${limpio(m.na)}·${limpio(m.nb)}·cos θ`)),
      h('li', {}, conGlosario('**Álgebra**: si desarrollas d² = (a₁−b₁)² + (a₂−b₂)², te queda:'),
        h('div', { class: 'formula' }, 'd² = |A|² + |B|² − 2·(A·B)'),
        h('span', { class: 'secundario mono', style: { fontSize: '12.5px' } }, `con tus flechas: ${limpio(d2v)} = ${limpio(na2 + nb2)} − 2·${limpio(m.punto)}`)),
      h('li', {}, conGlosario('**Igualas** las dos líneas y despejas:'),
        h('div', { class: 'formula' }, 'A·B = |A|·|B|·cos θ  →  cos θ = A·B ÷ (|A|·|B|)'),
        h('span', { class: 'secundario mono', style: { fontSize: '12.5px' } }, m.valido ? `con tus flechas: cos θ = ${limpio(m.punto)} ÷ ${limpio(m.na * m.nb)} = ${fijo(m.cos)} ✔` : '')));
  }
  bus.oyentes.add(pintarDemo);
  pintarDemo();
}

// =====================================================================================
// estación
// =====================================================================================
export default {
  id: 'similitud',
  titulo: '¿Qué tan parecidos son?',
  icono: '∠',

  async montar(contenedor, ctx) {
    // estilos propios de la estación
    const css = h('link', { rel: 'stylesheet', href: new URL('../../css/estaciones/similitud.css', import.meta.url).href, 'data-estacion': 'similitud' });
    document.head.append(css);
    limpiezas.push(() => css.remove());

    const irA = (el) => el.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });
    const s1 = separador(1, 'En 2D con tus manos', 'Dos flechas que puedes mover. Aquí nace la fórmula del [[coseno]] sin más números que los que caben en un dibujo.');
    const s2 = separador(2, 'De 2 a 1024 dimensiones', 'La misma cuenta con los vectores reales de [[bge-m3]]: más números, misma fórmula.');
    const s3 = separador(3, 'Experimentos', 'Predice y comprueba: sinónimos, negaciones, idiomas, códigos, palabras con varios significados, frases al revés… y una matriz de 6 frases.');
    const s4 = separador(4, 'De comparar a buscar', 'Comparar una pregunta con **muchos** textos a la vez es una búsqueda: una multiplicación de matriz, un orden y un [[top-k]]. Y si comparas preguntas entre sí, tienes una caché.');
    const s5 = separador(5, 'De dónde sale', 'De la trigonometría al buscador: la historia y la demostración.');

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '∠'), '¿Qué tan parecidos son?'),
        h('p', { class: 'subtitulo' }, conGlosario('Aquí descubres de dónde sale el [[coseno]], el número que usa la búsqueda para decidir qué trozos se parecen a tu pregunta. Primero con dos flechas en 2D; luego con los 1024 números reales de [[bge-m3]]. Las palabras subrayadas abren el glosario.')),
        h('div', { class: 'sim-indice', style: { marginTop: '8px' } },
          [['1 · En 2D', s1], ['2 · 1024 dimensiones', s2], ['3 · Experimentos', s3], ['4 · De comparar a buscar', s4], ['5 · De dónde sale', s5]].map(([t, el]) =>
            h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => irA(el) }, t)))),
      h('span', { class: 'etiqueta-nivel' }, 'Nivel 2 · Similitud')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    // estado compartido de la parte 1 (lo leen la parte 2 y la demostración final)
    const bus = {
      e2d: { a: [...INICIO_2D.a], b: [...INICIO_2D.b] },
      oyentes: new Set(),
      notificar() { this.oyentes.forEach((f) => { try { f(); } catch (e) { console.error(e); } }); },
    };
    ctx.alSalir(() => bus.oyentes.clear());

    rejilla.append(s1);
    parte1(rejilla, ctx, bus);
    rejilla.append(s2);
    const p2 = parte2(rejilla, ctx, bus);
    rejilla.append(s3);
    const paneles = {};
    parte3(rejilla, ctx, (a, b) => p2.irA(a, b), paneles);
    paneles.polisemia = panelPolisemia(rejilla, ctx, { numero: 5 });
    paneles.limites = panelLimites(rejilla, ctx, { numero: 6, irAParte2: (a, b) => p2.irA(a, b) });
    parteMatriz(rejilla, ctx, (a, b) => p2.irA(a, b));
    rejilla.append(s4);
    panelBusqueda(rejilla, ctx, { numero: 8 });
    panelCache(rejilla, ctx, { numero: 9 });
    rejilla.append(s5);
    parteHistoria(rejilla, ctx, bus);
  },

  desmontar() {
    limpiezas.forEach((f) => { try { f(); } catch { /* nada */ } });
    limpiezas = [];
    ocultarTooltip();
  },
};
