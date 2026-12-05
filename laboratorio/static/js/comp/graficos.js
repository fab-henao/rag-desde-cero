/**
 * comp/graficos.js — gráficos de vectores y puntajes: barcodeVector, heatmapVector, barras, medidor, chipsTokens.
 * Úsalos desde js/componentes.js.
 */
import { COLORES, alfa, crearLienzo, formatear, h, lectura, mostrarTooltip, movimientoReducido, ocultarTooltip, suavizado, vaciar } from './base.js';

function maxAbs(v) {
  let m = 0;
  for (const x of v) if (Math.abs(x) > m) m = Math.abs(x);
  return m || 1;
}

/** Interpola un vector viejo → nuevo durante `dur` ms llamando a pintar(v). */
function interpolar(viejo, nuevo, dur, pintar) {
  if (!viejo || viejo.length !== nuevo.length || movimientoReducido() || dur <= 0) { pintar(nuevo); return () => {}; }
  const t0 = performance.now();
  let id = 0;
  const actual = new Float32Array(nuevo.length);
  const paso = (t) => {
    const k = suavizado.salida(Math.min(1, (t - t0) / dur));
    for (let i = 0; i < nuevo.length; i++) actual[i] = viejo[i] + (nuevo[i] - viejo[i]) * k;
    pintar(actual);
    if (k < 1) id = requestAnimationFrame(paso);
  };
  id = requestAnimationFrame(paso);
  return () => cancelAnimationFrame(id);
}

// ------------------------------------------------------------------ código de barras
/**
 * Dibuja un vector (p. ej. 1024 valores) como "código de barras": una barra vertical por dimensión,
 * positivos hacia arriba y negativos hacia abajo (cian). Tooltip con índice y valor.
 * @param {HTMLElement} contenedor
 * @param {number[]} vector
 * @param {{alto?:number, resaltar?:number[], escala?:number, color?:string, lectura?:string|false, animar?:boolean}} [op]
 *   escala: valor absoluto máximo del eje (fíjalo para comparar dos vectores con la misma escala)
 * @returns {{el:HTMLElement, actualizar:(v:number[], op?:{resaltar?:number[]})=>void, resaltar:(indices:number[])=>void, destruir:()=>void}}
 * @example
 *   const r = await post('/api/embed', { texto: 'hola' });
 *   const cb = barcodeVector(panel.cuerpo, r.vector, { alto: 120 });
 *   cb.actualizar(otroVector);   // transición suave
 */
export function barcodeVector(contenedor, vector, op = {}) {
  const o = { alto: 120, resaltar: [], color: COLORES.vector, lectura: 'cada rayita es una dimensión · arriba = positivo, abajo = negativo', animar: true, ...op };
  let datos = Float32Array.from(vector || []);
  let mostrado = datos;
  let resaltados = new Set(o.resaltar);
  let cancelar = () => {};
  const envoltura = h('div', { class: 'pila', style: { gap: '4px' } });
  contenedor.append(envoltura);
  const lienzo = crearLienzo(envoltura, {
    alto: o.alto,
    dibujar: (ctx, ancho, alto) => {
      const v = mostrado;
      const n = v.length || 1;
      const medio = alto / 2;
      const escala = o.escala || maxAbs(datos);
      const w = ancho / n;
      ctx.fillStyle = '#080c15';
      ctx.fillRect(0, 0, ancho, alto);
      ctx.strokeStyle = COLORES.borde2;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, medio + 0.5); ctx.lineTo(ancho, medio + 0.5); ctx.stroke();
      for (let i = 0; i < v.length; i++) {
        const altoBarra = (v[i] / escala) * (medio - 4);
        ctx.fillStyle = resaltados.has(i) ? COLORES.consulta : (v[i] >= 0 ? o.color : alfa(o.color, 0.6));
        const x = i * w;
        ctx.fillRect(x, altoBarra >= 0 ? medio - altoBarra : medio, Math.max(1, w - (w > 3 ? 0.5 : 0)), Math.abs(altoBarra) || 0.5);
      }
      ctx.fillStyle = COLORES.texto3;
      ctx.font = '10px "Cascadia Mono", Consolas, monospace';
      ctx.fillText(`+${escala.toFixed(3)}`, 4, 11);
      ctx.fillText(`−${escala.toFixed(3)}`, 4, alto - 4);
      ctx.textAlign = 'right';
      ctx.fillText(`${v.length} dimensiones`, ancho - 4, 11);
      ctx.textAlign = 'left';
    },
  });
  lienzo.canvas.addEventListener('mousemove', (e) => {
    const r = lienzo.canvas.getBoundingClientRect();
    const i = Math.floor(((e.clientX - r.left) / r.width) * datos.length);
    if (i >= 0 && i < datos.length) mostrarTooltip(e.clientX, e.clientY, `dimensión ${i}\nvalor ${formatear(datos[i], 4, { signo: true })}`);
  });
  lienzo.canvas.addEventListener('mouseleave', ocultarTooltip);
  if (o.lectura) envoltura.append(lectura(o.lectura));
  return {
    el: envoltura,
    actualizar(v, op2 = {}) {
      const viejo = mostrado;
      datos = Float32Array.from(v);
      if (op2.resaltar) resaltados = new Set(op2.resaltar);
      cancelar();
      cancelar = interpolar(o.animar ? viejo : null, datos, 500, (x) => { mostrado = x; lienzo.redibujar(); });
    },
    resaltar(indices) { resaltados = new Set(indices); lienzo.redibujar(); },
    destruir() { cancelar(); lienzo.destruir(); envoltura.remove(); },
  };
}

// ------------------------------------------------------------------ mapa de calor
/**
 * Dibuja un vector como rejilla de colores (32×32 para 1024 dims). Escala divergente:
 * cian = positivo, naranja = negativo, oscuro = cerca de 0. Incluye leyenda de la escala.
 * @param {HTMLElement} contenedor
 * @param {number[]} vector
 * @param {{columnas?:number, escala?:number, lectura?:string|false, animar?:boolean, tamanoMax?:number}} [op]
 * @returns {{el:HTMLElement, actualizar:(v:number[])=>void, destruir:()=>void}}
 * @example heatmapVector(panel.cuerpo, r.vector, { columnas: 32 })
 */
export function heatmapVector(contenedor, vector, op = {}) {
  const o = { columnas: 32, lectura: 'cada cuadrito es una dimensión · color más intenso = número más grande', animar: true, tamanoMax: 420, ...op };
  let datos = Float32Array.from(vector || []);
  let mostrado = datos;
  let cancelar = () => {};
  const envoltura = h('div', { class: 'pila', style: { gap: '6px', maxWidth: `${o.tamanoMax}px` } });
  contenedor.append(envoltura);
  const filas = () => Math.ceil((datos.length || 1) / o.columnas);
  const fondo = [11, 17, 29];
  const pos = [34, 211, 238];
  const neg = [255, 138, 76];
  const mezcla = (a, b, t) => `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
  const lienzo = crearLienzo(envoltura, {
    alto: (ancho) => Math.round((ancho / o.columnas) * filas()),
    dibujar: (ctx, ancho) => {
      const lado = ancho / o.columnas;
      const escala = o.escala || maxAbs(datos);
      for (let i = 0; i < mostrado.length; i++) {
        const t = Math.min(1, Math.abs(mostrado[i]) / escala);
        ctx.fillStyle = mezcla(fondo, mostrado[i] >= 0 ? pos : neg, Math.pow(t, 0.7));
        ctx.fillRect((i % o.columnas) * lado, Math.floor(i / o.columnas) * lado, lado - (lado > 6 ? 1 : 0), lado - (lado > 6 ? 1 : 0));
      }
    },
  });
  lienzo.canvas.addEventListener('mousemove', (e) => {
    const r = lienzo.canvas.getBoundingClientRect();
    const col = Math.floor(((e.clientX - r.left) / r.width) * o.columnas);
    const fila = Math.floor(((e.clientY - r.top) / r.height) * filas());
    const i = fila * o.columnas + col;
    if (i >= 0 && i < datos.length) mostrarTooltip(e.clientX, e.clientY, `fila ${fila}, columna ${col}\ndimensión ${i}\nvalor ${formatear(datos[i], 4, { signo: true })}`);
  });
  lienzo.canvas.addEventListener('mouseleave', ocultarTooltip);
  const etqMin = h('span');
  const etqMax = h('span');
  const escalaEl = h('div', { class: 'escala-divergente' }, etqMin,
    h('div', { class: 'gradiente', style: { background: `linear-gradient(90deg, ${COLORES.negativo}, #0b111d 50%, ${COLORES.positivo})` } }), etqMax);
  envoltura.append(escalaEl);
  const ponerEscala = () => { const e = o.escala || maxAbs(datos); etqMin.textContent = `−${e.toFixed(3)}`; etqMax.textContent = `+${e.toFixed(3)}`; };
  ponerEscala();
  if (o.lectura) envoltura.append(lectura(o.lectura));
  return {
    el: envoltura,
    actualizar(v) {
      const viejo = mostrado;
      datos = Float32Array.from(v);
      ponerEscala();
      cancelar();
      cancelar = interpolar(o.animar ? viejo : null, datos, 500, (x) => { mostrado = x; lienzo.redibujar(); });
    },
    destruir() { cancelar(); lienzo.destruir(); envoltura.remove(); },
  };
}

// ------------------------------------------------------------------ barras horizontales
/**
 * Barras horizontales animadas (rankings de score, comparaciones).
 * @param {HTMLElement} contenedor
 * @param {{etiqueta:string, valor:number, color?:string, detalle?:string, id?:string}[]} datos
 * @param {{max?:number, min?:number, formato?:(v:number)=>string, animar?:boolean, alClic?:(d:any)=>void, lectura?:string|false}} [op]
 *   Si algún valor es negativo (o min < 0), las barras salen de una línea de cero.
 * @returns {{el:HTMLElement, actualizar:(datos:any[])=>void}}
 * @example barras(p.cuerpo, top.map(t => ({ etiqueta: t.seccion, valor: t.score, color: COLORES.top })), { max: 1 })
 */
export function barras(contenedor, datos = [], op = {}) {
  const o = { formato: (v) => formatear(v, 3), animar: true, lectura: 'barra más larga = valor más alto', ...op };
  const lista = h('div', { class: 'barras' });
  const el = h('div', {}, lista);
  if (o.lectura) el.append(lectura(o.lectura));
  contenedor.append(el);
  function actualizar(nuevos) {
    const valores = nuevos.map((d) => d.valor);
    const max = o.max ?? Math.max(0, ...valores);
    const min = o.min ?? Math.min(0, ...valores);
    const rango = max - min || 1;
    const cero = ((0 - min) / rango) * 100;
    // reutiliza filas existentes para que la transición sea suave
    while (lista.children.length > nuevos.length) lista.lastElementChild.remove();
    nuevos.forEach((d, i) => {
      let fila = lista.children[i];
      if (!fila) {
        fila = h('div', { class: 'barra-fila' },
          h('span', { class: 'barra-etq' }),
          h('div', { class: 'barra-pista' }, h('div', { class: 'barra-relleno' })),
          h('span', { class: 'barra-valor' }));
        lista.append(fila);
      }
      const [etq, pista, valor] = fila.children;
      const relleno = pista.firstElementChild;
      etq.textContent = d.etiqueta;
      etq.title = d.detalle || d.etiqueta;
      if (d.detalle) fila.dataset.tip = d.detalle; else delete fila.dataset.tip;
      valor.textContent = o.formato(d.valor);
      fila.classList.toggle('clicable', !!o.alClic);
      fila.onclick = o.alClic ? () => o.alClic(d) : null;
      relleno.style.background = d.color || COLORES.vector;
      pista.querySelector('.barra-cero')?.remove();
      if (min < 0) pista.append(h('div', { class: 'barra-cero', style: { left: `${cero}%` } }));
      const inicio = d.valor >= 0 ? cero : ((d.valor - min) / rango) * 100;
      const ancho = (Math.abs(d.valor) / rango) * 100;
      const aplicar = () => { relleno.style.left = `${inicio}%`; relleno.style.width = `${Math.max(0.5, ancho)}%`; };
      if (o.animar && !relleno.dataset.listo && !movimientoReducido()) {
        relleno.style.left = `${cero}%`;
        relleno.style.width = '0%';
        relleno.dataset.listo = '1';
        requestAnimationFrame(() => requestAnimationFrame(aplicar));
      } else {
        relleno.dataset.listo = '1';
        aplicar();
      }
    });
  }
  actualizar(datos);
  return { el, actualizar };
}

// ------------------------------------------------------------------ medidor (velocímetro)
/**
 * Semicírculo tipo velocímetro (ideal para el coseno: −1 … 1).
 * @param {HTMLElement} contenedor
 * @param {number} valor
 * @param {{min?:number, max?:number, etiqueta?:string, decimales?:number,
 *          zonas?:{desde:number, hasta:number, color:string, nombre?:string}[]}} [op]
 * @returns {{el:HTMLElement, actualizar:(v:number)=>void}}
 * @example const m = medidor(p.cuerpo, 0.82, { etiqueta: 'similitud coseno' }); m.actualizar(0.31);
 */
export function medidor(contenedor, valor = 0, op = {}) {
  const o = {
    min: -1, max: 1, etiqueta: 'similitud coseno', decimales: 3,
    zonas: [
      { desde: -1, hasta: 0, color: COLORES.error, nombre: 'opuestos' },
      { desde: 0, hasta: 0.5, color: COLORES.consulta, nombre: 'poco relacionados' },
      { desde: 0.5, hasta: 1, color: COLORES.top, nombre: 'muy parecidos' },
    ],
    ...op,
  };
  const cx = 100;
  const cy = 100;
  const R = 80;
  const angulo = (v) => Math.PI * (1 - (Math.min(o.max, Math.max(o.min, v)) - o.min) / (o.max - o.min));
  const punto = (a, r = R) => [cx + r * Math.cos(a), cy - r * Math.sin(a)];
  const arco = (v1, v2, r = R) => {
    const [x1, y1] = punto(angulo(v1), r);
    const [x2, y2] = punto(angulo(v2), r);
    return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
  };
  const svg = h('svg:svg', { viewBox: '0 0 200 122', role: 'img', 'aria-label': o.etiqueta });
  svg.append(h('svg:path', { d: arco(o.min, o.max), fill: 'none', stroke: COLORES.borde2, 'stroke-width': 14 }));
  for (const z of o.zonas) svg.append(h('svg:path', { d: arco(z.desde, z.hasta), fill: 'none', stroke: alfa(z.color, 0.55), 'stroke-width': 10 }));
  for (const v of [o.min, (o.min + o.max) / 2, o.max]) {
    const [x1, y1] = punto(angulo(v), R + 9);
    const [x2, y2] = punto(angulo(v), R - 9);
    svg.append(h('svg:line', { x1, y1, x2, y2, stroke: COLORES.texto3, 'stroke-width': 1 }));
    const [tx, ty] = punto(angulo(v), R + 17);
    svg.append(h('svg:text', { x: tx, y: ty + 3, 'text-anchor': 'middle', 'font-size': 9, fill: COLORES.texto2, 'font-family': 'Cascadia Mono, Consolas, monospace' }, String(+v.toFixed(2))));
  }
  const aguja = h('svg:g', { class: 'aguja' },
    h('svg:line', { x1: cx, y1: cy, x2: cx, y2: cy - R + 6, stroke: COLORES.texto, 'stroke-width': 3, 'stroke-linecap': 'round' }),
    h('svg:circle', { cx, cy, r: 6, fill: COLORES.texto }));
  svg.append(aguja);
  const valorEl = h('div', { class: 'medidor-valor' });
  const zonaEl = h('div', { class: 'medidor-etq' });
  const el = h('div', { class: 'medidor' }, svg, valorEl, h('div', { class: 'medidor-etq' }, o.etiqueta), zonaEl);
  contenedor.append(el);
  function actualizar(v) {
    const grados = 90 - (angulo(v) * 180) / Math.PI;
    aguja.style.transform = `rotate(${grados}deg)`;
    valorEl.textContent = formatear(v, o.decimales);
    const z = o.zonas.find((zz) => v >= zz.desde && v <= zz.hasta);
    zonaEl.textContent = z?.nombre ? `→ ${z.nombre}` : '';
    zonaEl.style.color = z?.color || COLORES.texto2;
    valorEl.style.color = z?.color || COLORES.texto;
  }
  actualizar(valor);
  return { el, actualizar };
}

// ------------------------------------------------------------------ fichas de tokens
/** Texto visible de un token: '▁' (inicio de palabra en SentencePiece) se muestra como '␣'. */
function textoToken(t) {
  const frag = document.createDocumentFragment();
  const s = t.texto ?? String(t);
  if (s.startsWith('▁')) { frag.append(h('span', { class: 'espacio' }, '␣')); frag.append(s.slice(1)); } else frag.append(s);
  return frag;
}

/**
 * Fichas de tokens con colores alternos y el id numérico debajo.
 * @param {HTMLElement} contenedor
 * @param {({texto:string, id?:number|null, especial?:boolean}|string)[]} tokens
 * @param {{mostrarId?:boolean, escalonado?:number, alPasar?:(t:any, i:number)=>void, alClic?:(t:any, i:number)=>void}} [op]
 * @returns {{el:HTMLElement, actualizar:(tokens:any[])=>void, resaltar:(i:number|null)=>void}}
 * @example
 *   const r = await post('/api/tokenizar', { texto: 'hola mundo' });
 *   chipsTokens(p.cuerpo, r.tokens);   // <s> ␣hola ␣mundo </s>
 */
export function chipsTokens(contenedor, tokens = [], op = {}) {
  const o = { mostrarId: true, escalonado: 35, ...op };
  const el = h('div', { class: 'tokens' });
  contenedor.append(el);
  function actualizar(nuevos) {
    vaciar(el);
    let alterno = 0;
    nuevos.forEach((t0, i) => {
      const t = typeof t0 === 'string' ? { texto: t0 } : t0;
      const clase = t.especial ? 'especial' : `t${alterno++ % 3}`;
      const tip = t.especial
        ? `token especial ${t.texto}${t.id != null ? ` · id ${t.id}` : ''}\n(marca de inicio/fin que añade el modelo)`
        : `token #${i}${t.id != null ? ` · id ${t.id}` : ''}\n"${t.texto}"${String(t.texto).startsWith('▁') ? '\n␣ = aquí empieza una palabra nueva' : ''}`;
      const ficha = h('span', {
        class: `token ${clase}`, 'data-tip': tip, tabindex: o.alClic ? 0 : null,
        style: { animationDelay: movimientoReducido() ? '0ms' : `${Math.min(i, 40) * o.escalonado}ms` },
        onmouseenter: o.alPasar ? () => o.alPasar(t, i) : null,
        onclick: o.alClic ? () => o.alClic(t, i) : null,
      }, h('span', { class: 't-texto' }, textoToken(t)), o.mostrarId ? h('span', { class: 't-id' }, t.id != null ? String(t.id) : '—') : null);
      el.append(ficha);
    });
  }
  actualizar(tokens);
  return {
    el,
    actualizar,
    resaltar(i) { [...el.children].forEach((c, j) => c.classList.toggle('resaltado', j === i)); },
  };
}
