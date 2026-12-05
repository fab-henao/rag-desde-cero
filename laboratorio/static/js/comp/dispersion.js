/**
 * comp/dispersion.js — gráfico de dispersión 2D en Canvas con cuadrantes, zoom, arrastre, hover,
 * puntos que "vuelan", líneas pulsantes y escaneo animado. Úsalo desde js/componentes.js.
 */
import { COLORES, alfa, h, mostrarTooltip, movimientoReducido, ocultarTooltip, suavizado } from './base.js';

/**
 * @typedef {{id:string, x:number, y:number, color?:string, etiqueta?:string, radio?:number,
 *            forma?:'circulo'|'estrella'|'diamante'|'cuadro', mostrarEtiqueta?:boolean, datos?:any}} PuntoDispersion
 */

/**
 * Dispersión 2D interactiva.
 * @param {HTMLElement} contenedor
 * @param {PuntoDispersion[]} puntos
 * @param {{cuadrantes?:boolean, ejes?:{x:string, y:string}, alto?:number, radio?:number,
 *          alPasar?:(p:PuntoDispersion)=>string|Node|void, alClic?:(p:PuntoDispersion)=>void,
 *          mostrarEtiquetas?:boolean, nombresCuadrantes?:string[], pista?:string|false}} [op]
 * @returns {object} API (ver CONTRATO.md):
 *   ponerPuntos(puntos, {ajustar}) · agregarPunto(p, {desde, duracion}) → Promise · moverPunto(id, {x,y}, duracion) → Promise
 *   quitarPunto(id) · obtenerPunto(id) · resaltar(ids, {color}) · lineas(desdeId, haciaIds, {color, pulso, grosor})
 *   limpiarLineas() · escanear(puntajes, {duracion, color}) → Promise · ponerIntensidad(puntajes|null)
 *   ajustar() · redibujar() · destruir()
 * @example
 *   const d = dispersion(p.cuerpo, puntos.map(pt => ({ id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion })));
 *   await d.agregarPunto({ id: 'consulta', x: r.consulta.xy[0], y: r.consulta.xy[1], color: COLORES.consulta, forma: 'estrella', radio: 9 }, { desde: 'arriba' });
 *   await d.escanear(r.puntajes);
 *   d.lineas('consulta', r.top.map(t => t.id), { color: COLORES.top });
 */
export function dispersion(contenedor, puntos = [], op = {}) {
  const o = {
    cuadrantes: true, ejes: { x: 'Eje 1', y: 'Eje 2' }, alto: 460, radio: 5, mostrarEtiquetas: false,
    nombresCuadrantes: ['I', 'II', 'III', 'IV'], pista: 'rueda = zoom · arrastrar = mover · doble clic = encuadrar', ...op,
  };
  const canvas = h('canvas', { role: 'img', 'aria-label': `Gráfico de dispersión: ${o.ejes.x} contra ${o.ejes.y}` });
  const btnMas = h('button', { class: 'btn btn-chico btn-icono', title: 'Acercar', 'aria-label': 'Acercar' }, '+');
  const btnMenos = h('button', { class: 'btn btn-chico btn-icono', title: 'Alejar', 'aria-label': 'Alejar' }, '−');
  const btnAjustar = h('button', { class: 'btn btn-chico btn-icono', title: 'Encuadrar todo', 'aria-label': 'Encuadrar todo' }, '⟲');
  const caja = h('div', { class: 'lienzo lienzo-dispersion' }, canvas,
    h('div', { class: 'lienzo-controles' }, btnMas, btnMenos, btnAjustar),
    o.pista ? h('div', { class: 'lienzo-pista' }, o.pista) : null);
  contenedor.append(caja);
  const ctx = canvas.getContext('2d');
  const reducido = movimientoReducido();

  let ancho = 600;
  const alto = o.alto;
  /** @type {Map<string, any>} */
  const mapa = new Map();
  const vista = { cx: 0, cy: 0, escala: 100 };
  let resaltados = new Map();
  let lineasActivas = [];
  let animaciones = [];
  let brillos = [];
  let intensidad = null;
  let hover = null;
  let raf = 0;

  const normalizar = (p) => ({ radio: o.radio, forma: 'circulo', color: COLORES.vector, ...p, id: String(p.id) });

  // --------------------------------------------------------------- coordenadas
  const aPantalla = (x, y) => [ancho / 2 + (x - vista.cx) * vista.escala, alto / 2 - (y - vista.cy) * vista.escala];
  const aMundo = (sx, sy) => [vista.cx + (sx - ancho / 2) / vista.escala, vista.cy - (sy - alto / 2) / vista.escala];

  function ajustar() {
    const lista = [...mapa.values()];
    if (!lista.length) { vista.cx = 0; vista.cy = 0; vista.escala = 100; return pedir(); }
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const p of lista) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    if (o.cuadrantes) { x0 = Math.min(x0, 0); x1 = Math.max(x1, 0); y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
    const margen = 48;
    const rx = (x1 - x0) || 1;
    const ry = (y1 - y0) || 1;
    vista.escala = Math.min((ancho - 2 * margen) / rx, (alto - 2 * margen) / ry);
    vista.cx = (x0 + x1) / 2;
    vista.cy = (y0 + y1) / 2;
    pedir();
  }

  // --------------------------------------------------------------- dibujo
  function forma(p, sx, sy, r) {
    ctx.beginPath();
    if (p.forma === 'estrella') {
      for (let i = 0; i < 10; i++) {
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        const rr = i % 2 ? r * 0.45 : r * 1.25;
        ctx.lineTo(sx + rr * Math.cos(a), sy + rr * Math.sin(a));
      }
      ctx.closePath();
    } else if (p.forma === 'diamante') {
      ctx.moveTo(sx, sy - r * 1.2); ctx.lineTo(sx + r * 1.2, sy); ctx.lineTo(sx, sy + r * 1.2); ctx.lineTo(sx - r * 1.2, sy); ctx.closePath();
    } else if (p.forma === 'cuadro') {
      ctx.rect(sx - r, sy - r, 2 * r, 2 * r);
    } else {
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
    }
  }

  function pasoTicks() {
    const objetivo = 80 / vista.escala;
    const pot = Math.pow(10, Math.floor(Math.log10(objetivo)));
    for (const m of [1, 2, 5, 10]) if (pot * m >= objetivo) return pot * m;
    return pot * 10;
  }

  function dibujar(t) {
    ctx.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0);
    ctx.clearRect(0, 0, ancho, alto);
    const [ox, oy] = aPantalla(0, 0);
    const mono = '"Cascadia Mono", Consolas, monospace';

    // cuadrícula
    const paso = pasoTicks();
    const [mx0, my1] = aMundo(0, 0);
    const [mx1, my0] = aMundo(ancho, alto);
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(31,42,61,0.55)';
    ctx.fillStyle = COLORES.texto3;
    ctx.font = `10px ${mono}`;
    for (let x = Math.ceil(mx0 / paso) * paso; x <= mx1; x += paso) {
      const [sx] = aPantalla(x, 0);
      ctx.beginPath(); ctx.moveTo(sx + 0.5, 0); ctx.lineTo(sx + 0.5, alto); ctx.stroke();
      if (Math.abs(x) > paso / 2) ctx.fillText(+x.toFixed(4) + '', sx + 3, Math.min(alto - 4, Math.max(12, oy + 12)));
    }
    for (let y = Math.ceil(my0 / paso) * paso; y <= my1; y += paso) {
      const [, sy] = aPantalla(0, y);
      ctx.beginPath(); ctx.moveTo(0, sy + 0.5); ctx.lineTo(ancho, sy + 0.5); ctx.stroke();
      if (Math.abs(y) > paso / 2) ctx.fillText(+y.toFixed(4) + '', Math.min(ancho - 40, Math.max(4, ox + 4)), sy - 3);
    }

    // ejes y cuadrantes
    if (o.cuadrantes) {
      ctx.strokeStyle = COLORES.borde2;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(ancho, oy); ctx.moveTo(ox, 0); ctx.lineTo(ox, alto); ctx.stroke();
      ctx.font = `bold 13px ${mono}`;
      ctx.fillStyle = 'rgba(125,138,163,0.55)';
      const n = o.nombresCuadrantes;
      // cada número romano en la esquina exterior de su cuadrante (sin tapar los botones de zoom)
      const derecha = Math.max(ox + 24, ancho - 16);
      const izquierda = Math.min(ox - 24, 34);
      const arriba = Math.min(oy - 10, 58);
      const abajo = Math.max(oy + 20, alto - 36);
      ctx.textAlign = 'right'; ctx.fillText(n[0], derecha, arriba); ctx.fillText(n[3], derecha, abajo);
      ctx.textAlign = 'left'; ctx.fillText(n[1], izquierda, arriba); ctx.fillText(n[2], izquierda, abajo);
    }
    ctx.font = `11px ${mono}`;
    ctx.fillStyle = COLORES.texto2;
    ctx.textAlign = 'right';
    ctx.fillText(`${o.ejes.x} →`, ancho - 12, alto - 12);
    ctx.save(); ctx.translate(16, alto / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText(`${o.ejes.y} →`, 0, 0); ctx.restore();
    ctx.textAlign = 'left';

    // líneas
    for (const l of lineasActivas) {
      const a = mapa.get(l.desde);
      const b = mapa.get(l.hacia);
      if (!a || !b) continue;
      const [ax, ay] = aPantalla(a.x, a.y);
      const [bx, by] = aPantalla(b.x, b.y);
      const pulso = l.pulso && !reducido ? 0.55 + 0.45 * Math.sin((t - l.t0) / 260) : 1;
      const avance = reducido ? 1 : Math.min(1, (t - l.t0) / 450);
      ctx.strokeStyle = alfa(l.color, 0.85 * pulso);
      ctx.lineWidth = l.grosor;
      ctx.setLineDash(l.pulso && !reducido ? [6, 5] : []);
      ctx.lineDashOffset = l.pulso && !reducido ? -(t / 40) : 0;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax + (bx - ax) * avance, ay + (by - ay) * avance); ctx.stroke();
      ctx.setLineDash([]);
      if (l.texto && avance >= 1) {
        ctx.fillStyle = l.color; ctx.font = `10px ${mono}`;
        ctx.fillText(l.texto, (ax + bx) / 2 + 4, (ay + by) / 2 - 4);
      }
    }

    // puntos (resaltados y formas especiales al final, encima)
    const hayResaltado = resaltados.size > 0;
    const orden = [...mapa.values()].sort((p, q) => (resaltados.has(p.id) - resaltados.has(q.id)) || ((p.forma !== 'circulo') - (q.forma !== 'circulo')));
    for (const p of orden) {
      const [sx, sy] = aPantalla(p.x, p.y);
      if (sx < -20 || sx > ancho + 20 || sy < -20 || sy > alto + 20) continue;
      let a = 1;
      if (hayResaltado && !resaltados.has(p.id) && p.forma === 'circulo') a = 0.28;
      if (intensidad && intensidad.has(p.id)) a *= 0.18 + 0.82 * intensidad.get(p.id);
      const r = p.radio * (hover === p ? 1.4 : 1);
      forma(p, sx, sy, r);
      ctx.fillStyle = alfa(p.color.startsWith('#') ? p.color : COLORES.vector, a);
      ctx.fill();
      if (p.forma !== 'circulo') { ctx.strokeStyle = '#0a0e17'; ctx.lineWidth = 1.5; ctx.stroke(); }
      if (resaltados.has(p.id)) {
        ctx.beginPath(); ctx.arc(sx, sy, r + 5, 0, Math.PI * 2);
        ctx.strokeStyle = resaltados.get(p.id); ctx.lineWidth = 2; ctx.stroke();
      }
      if (hover === p) {
        ctx.beginPath(); ctx.arc(sx, sy, r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = COLORES.texto; ctx.lineWidth = 1.5; ctx.stroke();
      }
      if (o.mostrarEtiquetas || p.mostrarEtiqueta) {
        ctx.font = `11px ${mono}`;
        ctx.fillStyle = alfa('#d7dee9', Math.max(a, 0.5));
        ctx.fillText(String(p.etiqueta ?? p.id).split('\n')[0].slice(0, 32), sx + r + 5, sy + 4);
      }
    }

    // brillos del escaneo
    brillos = brillos.filter((b) => t - b.t0 < 700);
    for (const b of brillos) {
      if (t < b.t0) continue;
      const p = mapa.get(b.id);
      if (!p) continue;
      const [sx, sy] = aPantalla(p.x, p.y);
      const k = (t - b.t0) / 700;
      ctx.beginPath(); ctx.arc(sx, sy, p.radio + 3 + 16 * k * (0.4 + b.valor), 0, Math.PI * 2);
      ctx.strokeStyle = alfa(b.color, (1 - k) * (0.25 + 0.75 * b.valor));
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  function hayMovimiento() {
    return animaciones.length > 0 || brillos.length > 0 || (!reducido && lineasActivas.some((l) => l.pulso || performance.now() - l.t0 < 500));
  }

  function cuadro(t) {
    raf = 0;
    animaciones = animaciones.filter((an) => {
      const k = Math.min(1, (t - an.t0) / an.dur);
      const e = suavizado.entradaSalida(k);
      const p = mapa.get(an.id);
      if (p) { p.x = an.x0 + (an.x1 - an.x0) * e; p.y = an.y0 + (an.y1 - an.y0) * e; }
      if (k >= 1) { an.resolver(); return false; }
      return true;
    });
    dibujar(t);
    if (hayMovimiento()) pedir();
  }
  function pedir() { if (!raf) raf = requestAnimationFrame(cuadro); }

  // --------------------------------------------------------------- tamaño
  function medir() {
    const dpr = window.devicePixelRatio || 1;
    const nuevo = Math.max(200, caja.clientWidth || 600);
    const cambio = nuevo !== ancho;
    ancho = nuevo;
    canvas.width = Math.round(ancho * dpr);
    canvas.height = Math.round(alto * dpr);
    canvas.style.height = `${alto}px`;
    return cambio;
  }
  const ro = new ResizeObserver(() => { const primera = !ro._hecho; ro._hecho = true; medir(); if (primera) ajustar(); pedir(); });
  ro.observe(caja);
  medir();

  // --------------------------------------------------------------- interacción
  function cercano(sx, sy) {
    let mejor = null;
    let dist = Infinity;
    for (const p of mapa.values()) {
      const [px, py] = aPantalla(p.x, p.y);
      const d = Math.hypot(px - sx, py - sy);
      if (d < Math.max(9, p.radio + 5) && d < dist) { mejor = p; dist = d; }
    }
    return mejor;
  }
  let arrastre = null;
  canvas.addEventListener('pointerdown', (e) => {
    arrastre = { x: e.clientX, y: e.clientY, cx: vista.cx, cy: vista.cy, movido: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect();
    if (arrastre) {
      const dx = e.clientX - arrastre.x;
      const dy = e.clientY - arrastre.y;
      if (Math.hypot(dx, dy) > 3) { arrastre.movido = true; canvas.classList.add('arrastrando'); }
      if (arrastre.movido) {
        vista.cx = arrastre.cx - dx / vista.escala;
        vista.cy = arrastre.cy + dy / vista.escala;
        ocultarTooltip();
        pedir();
        return;
      }
    }
    const p = cercano(e.clientX - r.left, e.clientY - r.top);
    if (p !== hover) { hover = p; pedir(); }
    if (p) {
      const contenido = o.alPasar?.(p);
      mostrarTooltip(e.clientX, e.clientY, contenido ?? p.etiqueta ?? p.id);
      canvas.style.cursor = 'pointer';
    } else {
      ocultarTooltip();
      canvas.style.cursor = '';
    }
  });
  canvas.addEventListener('pointerup', (e) => {
    const r = canvas.getBoundingClientRect();
    if (arrastre && !arrastre.movido) {
      const p = cercano(e.clientX - r.left, e.clientY - r.top);
      if (p) o.alClic?.(p);
    }
    arrastre = null;
    canvas.classList.remove('arrastrando');
  });
  canvas.addEventListener('pointerleave', () => { hover = null; ocultarTooltip(); pedir(); });
  function zoom(factor, sx = ancho / 2, sy = alto / 2) {
    const [wx, wy] = aMundo(sx, sy);
    vista.escala = Math.min(1e6, Math.max(1e-3, vista.escala * factor));
    vista.cx = wx - (sx - ancho / 2) / vista.escala;
    vista.cy = wy + (sy - alto / 2) / vista.escala;
    pedir();
  }
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect();
    zoom(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  canvas.addEventListener('dblclick', () => ajustar());
  btnMas.onclick = () => zoom(1.35);
  btnMenos.onclick = () => zoom(1 / 1.35);
  btnAjustar.onclick = () => ajustar();

  // --------------------------------------------------------------- API
  function aMapaPuntajes(puntajes) {
    const m = new Map();
    if (!puntajes) return m;
    if (puntajes instanceof Map) puntajes.forEach((v, k) => m.set(String(k), v));
    else if (Array.isArray(puntajes)) puntajes.forEach((p) => m.set(String(p.id), p.score ?? p.valor ?? 0));
    else Object.entries(puntajes).forEach(([k, v]) => m.set(k, v));
    const vals = [...m.values()];
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const rango = max - min || 1;
    m.forEach((v, k) => m.set(k, (v - min) / rango));
    return m;
  }

  const api = {
    el: caja,
    canvas,
    /** Sustituye todos los puntos. */
    ponerPuntos(nuevos, { ajustar: aj = true } = {}) {
      mapa.clear();
      nuevos.forEach((p) => mapa.set(String(p.id), normalizar(p)));
      if (aj) ajustar(); else pedir();
    },
    /** Añade un punto; con `desde` vuela desde 'arriba' | 'centro' | {x,y} hasta su sitio. */
    agregarPunto(p, { desde = null, duracion = 900 } = {}) {
      const n = normalizar(p);
      const destino = { x: n.x, y: n.y };
      if (desde && !reducido) {
        let inicio;
        if (desde === 'centro') inicio = aMundo(ancho / 2, alto / 2);
        else if (desde === 'arriba') inicio = aMundo(ancho / 2, -10);
        else inicio = [desde.x, desde.y];
        n.x = inicio[0]; n.y = inicio[1];
        mapa.set(n.id, n);
        return new Promise((resolver) => {
          animaciones.push({ id: n.id, x0: n.x, y0: n.y, x1: destino.x, y1: destino.y, t0: performance.now(), dur: duracion, resolver });
          pedir();
        });
      }
      mapa.set(n.id, n);
      pedir();
      return Promise.resolve();
    },
    /** Mueve un punto existente con animación. */
    moverPunto(id, { x, y }, duracion = 700) {
      const p = mapa.get(String(id));
      if (!p) return Promise.resolve();
      if (reducido || duracion <= 0) { p.x = x; p.y = y; pedir(); return Promise.resolve(); }
      return new Promise((resolver) => {
        animaciones.push({ id: p.id, x0: p.x, y0: p.y, x1: x, y1: y, t0: performance.now(), dur: duracion, resolver });
        pedir();
      });
    },
    quitarPunto(id) { mapa.delete(String(id)); lineasActivas = lineasActivas.filter((l) => l.desde !== String(id) && l.hacia !== String(id)); pedir(); },
    obtenerPunto(id) { return mapa.get(String(id)) || null; },
    /** Marca con un anillo los ids dados y atenúa el resto. resaltar([]) limpia. */
    resaltar(ids = [], { color = COLORES.top } = {}) {
      resaltados = new Map(ids.map((id) => [String(id), color]));
      pedir();
    },
    /** Dibuja líneas (pulsantes) desde un punto hacia otros. */
    lineas(desdeId, haciaIds, { color = COLORES.top, pulso = true, grosor = 1.6, textos = [] } = {}) {
      const t0 = performance.now();
      haciaIds.forEach((id, i) => lineasActivas.push({ desde: String(desdeId), hacia: String(id), color, pulso, grosor, t0: t0 + i * 90, texto: textos[i] || '' }));
      pedir();
    },
    limpiarLineas() { lineasActivas = []; pedir(); },
    /**
     * Escaneo animado: recorre los puntos y hace brillar cada uno con intensidad según su puntaje.
     * @param {Map|Object|{id:string, score:number}[]} puntajes  (p. ej. r.puntajes de /api/buscar)
     * @param {{duracion?:number, color?:string, orden?:'mapa'|'puntaje'}} [op2]
     */
    escanear(puntajes, { duracion = 1400, color = COLORES.consulta, orden = 'mapa' } = {}) {
      const m = aMapaPuntajes(puntajes);
      let ids = [...m.keys()].filter((id) => mapa.has(id));
      if (orden === 'mapa') ids.sort((a, b) => mapa.get(a).x - mapa.get(b).x);
      else ids.sort((a, b) => m.get(a) - m.get(b));
      if (reducido) { intensidad = m; pedir(); return Promise.resolve(); }
      const t0 = performance.now();
      ids.forEach((id, i) => brillos.push({ id, valor: m.get(id), color, t0: t0 + (i / Math.max(1, ids.length)) * duracion }));
      pedir();
      return new Promise((resolver) => setTimeout(resolver, duracion + 350));
    },
    /** Opacidad de cada punto según su puntaje normalizado (null = todos opacos). */
    ponerIntensidad(puntajes) { intensidad = puntajes ? aMapaPuntajes(puntajes) : null; pedir(); },
    ajustar,
    redibujar: pedir,
    aPantalla,
    destruir() { ro.disconnect(); cancelAnimationFrame(raf); caja.remove(); },
  };
  api.ponerPuntos(puntos, { ajustar: false });
  ajustar();
  return api;
}
