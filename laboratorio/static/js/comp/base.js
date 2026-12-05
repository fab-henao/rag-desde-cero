/**
 * comp/base.js — piezas básicas compartidas (colores, DOM, texto con glosario, tooltip, panel, controles).
 * No importes este archivo directamente: usa js/componentes.js, que lo reexporta todo.
 */

// ------------------------------------------------------------------ colores semánticos
/** Colores semánticos fijos del laboratorio (mismos valores que las variables CSS). */
export const COLORES = Object.freeze({
  vector: '#22d3ee',    // vectores / embeddings
  consulta: '#f5b43c',  // la pregunta / consulta
  top: '#3ddc84',       // resultados top-k / correcto
  llm: '#e05cc8',       // LLM / generación
  bm25: '#8b7cf6',      // BM25 / palabras clave
  error: '#ff5d5d',     // error / fallo
  positivo: '#22d3ee',
  negativo: '#ff8a4c',
  texto: '#d7dee9',
  texto2: '#7d8aa3',
  texto3: '#56627a',
  borde: '#1f2a3d',
  borde2: '#2b3a55',
  panel: '#111827',
  fondo: '#0a0e17',
});

/** Paleta fija de 6 tonos para documentos fuente (índice = orden alfabético del archivo). */
export const PALETA_FUENTES = Object.freeze(['#5b8def', '#ff8a4c', '#b5e04a', '#ff7eb6', '#3cc9a8', '#d9c27a']);

/**
 * Color de un documento fuente.
 * @param {number|string} fuente  índice (fuente_indice de la API) o nombre de archivo
 * @param {string[]} [fuentes]    lista ordenada de fuentes (si pasas un nombre)
 * @returns {string}
 * @example colorFuente(p.fuente_indice)  // '#5b8def'
 */
export function colorFuente(fuente, fuentes) {
  let i = typeof fuente === 'number' ? fuente : (fuentes || []).indexOf(fuente);
  if (i < 0) i = [...String(fuente)].reduce((a, c) => a + c.charCodeAt(0), 0);
  return PALETA_FUENTES[i % PALETA_FUENTES.length];
}

/** Color con transparencia: alfa('#22d3ee', 0.3) → 'rgba(34,211,238,0.3)'. */
export function alfa(hex, a) {
  const n = parseInt(hex.replace('#', ''), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ------------------------------------------------------------------ movimiento y tiempo
/** true si el sistema pide reducir animaciones (prefers-reduced-motion). */
export function movimientoReducido() {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
}

/**
 * Espera `ms` milisegundos (cancelable con un AbortSignal).
 * @param {number} ms
 * @param {AbortSignal} [senal]
 */
export function esperar(ms, senal) {
  return new Promise((resolver, rechazar) => {
    if (senal?.aborted) return rechazar(new DOMException('Cancelado', 'AbortError'));
    const t = setTimeout(resolver, Math.max(0, ms));
    senal?.addEventListener('abort', () => { clearTimeout(t); rechazar(new DOMException('Cancelado', 'AbortError')); }, { once: true });
  });
}

/** Curvas de animación. */
export const suavizado = {
  salida: (t) => 1 - Math.pow(1 - t, 3),
  entradaSalida: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
};

// ------------------------------------------------------------------ DOM
/**
 * Crea un elemento (hyperscript).
 * @param {string} etiqueta  'div', 'button', 'svg:circle' (prefijo svg: para SVG)
 * @param {Object<string, any>} [attrs]  class, style (string u objeto), on* (funciones), dataset, y atributos normales
 * @param {...any} hijos  strings, números, nodos, arrays o null
 * @returns {HTMLElement}
 * @example h('button', { class: 'btn', onclick: () => alert('hola') }, 'Púlsame')
 */
export function h(etiqueta, attrs = {}, ...hijos) {
  const esSvg = etiqueta.startsWith('svg:');
  const el = esSvg ? document.createElementNS('http://www.w3.org/2000/svg', etiqueta.slice(4)) : document.createElement(etiqueta);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  agregar(el, hijos);
  return el;
}

function agregar(el, hijos) {
  for (const hijo of hijos.flat(Infinity)) {
    if (hijo === null || hijo === undefined || hijo === false) continue;
    el.append(hijo instanceof Node ? hijo : document.createTextNode(String(hijo)));
  }
}

/** Convierte string|Node|función en Node (los strings pasan por conGlosario). */
export function aNodo(contenido) {
  if (contenido === null || contenido === undefined) return document.createTextNode('');
  if (contenido instanceof Node) return contenido;
  if (typeof contenido === 'function') return aNodo(contenido());
  return conGlosario(String(contenido));
}

/** Vacía un elemento. */
export function vaciar(el) { while (el.firstChild) el.firstChild.remove(); return el; }

// ------------------------------------------------------------------ texto con glosario
/**
 * Convierte texto con marcas sencillas en nodos:
 *   [[coseno]] o [[coseno|el coseno]] → enlace al glosario
 *   **negrita**  ·  `código`
 * @param {string} texto
 * @returns {DocumentFragment}
 * @example panelEl.append(conGlosario('El [[coseno]] mide el **ángulo** entre dos [[vector|vectores]].'))
 */
export function conGlosario(texto) {
  const frag = document.createDocumentFragment();
  const re = /\[\[([^\]|]+)(?:\|([^\]]+))?\]\]|\*\*([^*]+)\*\*|`([^`]+)`/g;
  let ultimo = 0;
  let m;
  while ((m = re.exec(texto))) {
    if (m.index > ultimo) frag.append(texto.slice(ultimo, m.index));
    if (m[1]) frag.append(terminoGlosario(m[1].trim(), (m[2] || m[1]).trim()));
    else if (m[3]) frag.append(h('strong', {}, m[3]));
    else if (m[4]) frag.append(h('code', {}, m[4]));
    ultimo = re.lastIndex;
  }
  if (ultimo < texto.length) frag.append(texto.slice(ultimo));
  return frag;
}

/**
 * Markdown mínimo y seguro (para el glosario y explicaciones largas): párrafos, listas "- ",
 * bloques ```código```, `código`, **negrita**, [[término]] y líneas "$$fórmula$$".
 * @param {string} md
 * @returns {DocumentFragment}
 */
export function markdown(md) {
  const frag = document.createDocumentFragment();
  if (!md) return frag;
  const bloques = String(md).replace(/\r\n/g, '\n').split(/```/);
  bloques.forEach((bloque, i) => {
    if (i % 2 === 1) {
      const lineas = bloque.split('\n');
      const lenguaje = lineas[0].trim();
      const codigo = (lenguaje && !lenguaje.includes(' ') ? lineas.slice(1) : lineas).join('\n').replace(/\n$/, '');
      frag.append(h('pre', {}, h('code', {}, codigo)));
      return;
    }
    const lineas = bloque.split('\n');
    const esVineta = (x) => /^\s*[-*•]\s+/.test(x);
    const esNumero = (x) => /^\s*\d+[.)]\s+/.test(x);
    let parrafo = [];
    const cerrar = () => {
      if (!parrafo.length) return;
      const p = h('p');
      parrafo.forEach((l, j) => { if (j) p.append(h('br')); p.append(conGlosario(l)); });
      frag.append(p);
      parrafo = [];
    };
    for (let j = 0; j < lineas.length; j++) {
      const l = lineas[j];
      const t = l.trim();
      if (!t) { cerrar(); continue; }
      const titulo = /^(#{1,6})\s+(.*)$/.exec(t);
      if (titulo) { cerrar(); frag.append(h(titulo[1].length <= 2 ? 'h3' : 'h4', { class: 'md-titulo' }, conGlosario(titulo[2]))); continue; }
      if (/^\$\$.*\$\$$/.test(t)) { cerrar(); frag.append(h('div', { class: 'formula' }, t.slice(2, -2).trim())); continue; }
      if (esVineta(l) || esNumero(l)) {
        cerrar();
        const numerada = esNumero(l);
        const prueba = numerada ? esNumero : esVineta;
        const quitar = numerada ? /^\s*\d+[.)]\s+/ : /^\s*[-*•]\s+/;
        const lista = h(numerada ? 'ol' : 'ul');
        while (j < lineas.length && prueba(lineas[j])) {
          lista.append(h('li', {}, conGlosario(lineas[j].replace(quitar, ''))));
          j++;
        }
        j--;
        frag.append(lista);
        continue;
      }
      parrafo.push(l);
    }
    cerrar();
  });
  return frag;
}

// ------------------------------------------------------------------ glosario
/**
 * Enlace a un término del glosario: al hacer clic abre el cajón lateral.
 * @param {string} id     id del término en datos/glosario.json (p. ej. 'coseno')
 * @param {string} [texto] texto visible (por defecto, el id)
 * @returns {HTMLAnchorElement}
 * @example parrafo.append('Mide el ', terminoGlosario('coseno', 'coseno'), ' entre vectores.')
 */
export function terminoGlosario(id, texto) {
  return h('a', {
    class: 'termino', href: `#glosario?t=${encodeURIComponent(id)}`, 'data-termino': id,
    title: 'Abrir en el glosario',
    onclick: (e) => { e.preventDefault(); abrirGlosario(id); },
  }, texto ?? id);
}

/**
 * Abre el cajón lateral del glosario en un término.
 * @param {string} id
 */
export async function abrirGlosario(id) {
  const m = await import('../estaciones/glosario.js');
  return m.abrirCajon(id);
}

// ------------------------------------------------------------------ tooltip global
let tooltipEl = null;
/**
 * Muestra el tooltip global cerca de (x, y) en coordenadas de ventana.
 * @param {number} x
 * @param {number} y
 * @param {string|Node} contenido
 */
export function mostrarTooltip(x, y, contenido) {
  tooltipEl ||= document.getElementById('tooltip') || document.body.appendChild(h('div', { class: 'tooltip', role: 'tooltip' }));
  vaciar(tooltipEl).append(contenido instanceof Node ? contenido : document.createTextNode(String(contenido)));
  tooltipEl.classList.add('visible');
  const r = tooltipEl.getBoundingClientRect();
  let left = x + 14;
  let top = y + 14;
  if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
  tooltipEl.style.left = `${Math.max(8, left)}px`;
  tooltipEl.style.top = `${Math.max(8, top)}px`;
}
/** Oculta el tooltip global. */
export function ocultarTooltip() { tooltipEl?.classList.remove('visible'); }

// Cualquier elemento con data-tip="texto" muestra ese texto al pasar el ratón.
if (!window.__labTooltips) {
  window.__labTooltips = true;
  document.addEventListener('mouseover', (e) => {
    const el = e.target.closest?.('[data-tip]');
    if (el) mostrarTooltip(e.clientX, e.clientY, el.dataset.tip);
  });
  document.addEventListener('mousemove', (e) => {
    const el = e.target.closest?.('[data-tip]');
    if (el) mostrarTooltip(e.clientX, e.clientY, el.dataset.tip);
  });
  document.addEventListener('mouseout', (e) => {
    if (e.target.closest?.('[data-tip]') && !e.relatedTarget?.closest?.('[data-tip]')) ocultarTooltip();
  });
}

// ------------------------------------------------------------------ panel HUD
/**
 * Panel con encabezado HUD: número + TÍTULO + estado, y la línea "Qué estás viendo:".
 * @param {{numero?:string|number, titulo:string, queVes?:string|Node, ayuda?:string|Node, estado?:string,
 *          acento?:'consulta'|'top'|'llm'|'bm25'|'error', clase?:string, sinRelleno?:boolean}} op
 * @returns {HTMLElement & {cuerpo:HTMLElement, ponerEstado:(texto:string|null, tipo?:'vivo'|'ok'|'error'|'')=>void}}
 * @example
 *   const p = panel({ numero: 1, titulo: 'Tokens', queVes: 'Tu frase partida en [[token|tokens]].' });
 *   contenedor.append(p);  p.cuerpo.append(...);  p.ponerEstado('vivo');   // "● EN VIVO"
 */
export function panel(op) {
  const { numero, titulo, queVes, ayuda, estado, acento, clase = '', sinRelleno = false } = op;
  const estadoEl = h('span', { class: 'panel-estado' });
  const cab = h('div', { class: 'panel-cab' },
    numero !== undefined && numero !== null ? h('span', { class: 'panel-num' }, String(numero).padStart(2, '0')) : null,
    h('h2', { class: 'panel-titulo' }, titulo),
    estadoEl);
  const el = h('section', { class: `panel ${acento ? 'acento-' + acento : ''} ${clase}`.trim() }, cab);
  if (ayuda) {
    const caja = h('div', { class: 'panel-ayuda oculto' }, aNodo(ayuda));
    const btn = h('button', {
      class: 'panel-ayuda-btn', 'aria-expanded': 'false', 'aria-label': 'Más ayuda', title: 'Más ayuda',
      onclick: () => {
        const abierto = caja.classList.toggle('oculto') === false;
        btn.setAttribute('aria-expanded', String(abierto));
      },
    }, '?');
    cab.append(btn);
    el.append(caja);
  }
  if (queVes) el.append(h('div', { class: 'panel-quees' }, h('b', {}, 'Qué estás viendo:'), aNodo(queVes)));
  const cuerpo = h('div', { class: `panel-cuerpo ${sinRelleno ? 'sin-relleno' : ''}` });
  el.append(cuerpo);
  el.cuerpo = cuerpo;
  el.ponerEstado = (texto, tipo = '') => {
    vaciar(estadoEl);
    estadoEl.className = 'panel-estado';
    if (texto === 'vivo') { texto = 'EN VIVO'; tipo = 'vivo'; }
    if (!texto) return;
    if (tipo) estadoEl.classList.add(tipo);
    const puntoClase = { vivo: 'vivo', ok: 'ok', error: 'mal' }[tipo] || '';
    estadoEl.append(h('span', { class: `punto ${puntoClase}` }), texto);
  };
  if (estado) el.ponerEstado(estado);
  return el;
}

/** Frase de lectura bajo un gráfico: "↳ barras más altas = más parecido". */
export function lectura(texto) { return h('p', { class: 'lectura' }, aNodo(texto)); }

/**
 * Leyenda de colores.
 * @param {HTMLElement|null} contenedor
 * @param {{color:string, etiqueta:string, forma?:'cuadro'|'circulo'|'linea'}[]} items
 * @returns {HTMLElement}
 * @example leyenda(p.cuerpo, [{ color: COLORES.consulta, etiqueta: 'tu pregunta' }, { color: COLORES.top, etiqueta: 'top-k' }])
 */
export function leyenda(contenedor, items) {
  const el = h('div', { class: 'leyenda' }, items.map((it) =>
    h('span', { class: 'leyenda-item' },
      h('span', { class: `leyenda-muestra ${it.forma === 'circulo' ? 'circulo' : it.forma === 'linea' ? 'linea' : ''}`, style: { background: it.color } }),
      aNodo(it.etiqueta))));
  contenedor?.append(el);
  return el;
}

/** Leyenda estándar de los colores semánticos. */
export function leyendaSemantica(contenedor, claves = ['vector', 'consulta', 'top', 'llm', 'bm25', 'error']) {
  const nombres = { vector: 'vectores', consulta: 'tu pregunta', top: 'resultados top-k', llm: 'LLM / generación', bm25: 'BM25 / palabras', error: 'error' };
  return leyenda(contenedor, claves.map((c) => ({ color: COLORES[c], etiqueta: nombres[c] })));
}

/**
 * Chip pequeño.
 * @param {string} texto
 * @param {'vector'|'consulta'|'top'|'llm'|'bm25'|'error'|''} [tipo]
 */
export function chip(texto, tipo = '') { return h('span', { class: `chip ${tipo ? 'chip-' + tipo : ''}` }, texto); }

/**
 * Indicador de carga dentro de un contenedor (lo vacía).
 * @param {HTMLElement} contenedor
 * @param {string} [texto]
 * @returns {HTMLElement}
 */
export function cargando(contenedor, texto = 'Cargando…') {
  const el = h('div', { class: 'cargando', role: 'status' }, h('span', { class: 'girador' }), texto);
  vaciar(contenedor).append(el);
  return el;
}

/**
 * Muestra un error claro (con "cómo arreglarlo") dentro de un contenedor.
 * @param {HTMLElement} contenedor
 * @param {Error & {comoArreglar?:string}} err
 * @param {{reintentar?:()=>void, vaciarAntes?:boolean}} [op]
 */
export function mostrarError(contenedor, err, op = {}) {
  const el = h('div', { class: 'caja-error', role: 'alert' },
    h('div', { class: 'titulo' }, '✖ Algo falló'),
    h('div', {}, err?.message || String(err)),
    err?.comoArreglar ? h('div', { class: 'secundario', style: { marginTop: '4px' } }, 'Cómo arreglarlo: ', err.comoArreglar) : null,
    op.reintentar ? h('div', { style: { marginTop: '8px' } }, h('button', { class: 'btn btn-chico', onclick: op.reintentar }, '↻ Reintentar')) : null);
  if (op.vaciarAntes !== false) vaciar(contenedor);
  contenedor.append(el);
  return el;
}

/**
 * Formatea un número con signo opcional.
 * @param {number} n
 * @param {number} [decimales=3]
 * @param {{signo?:boolean}} [op]
 */
export function formatear(n, decimales = 3, op = {}) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const s = Number(n).toFixed(decimales);
  return op.signo && n > 0 ? `+${s}` : s;
}

// ------------------------------------------------------------------ controles
/**
 * Botones segmentados (elegir una opción).
 * @param {HTMLElement|null} contenedor
 * @param {{valor:string, texto:string, tip?:string}[]} opciones
 * @param {{valor?:string, alCambiar?:(valor:string)=>void, etiqueta?:string}} [op]
 * @returns {{el:HTMLElement, valor:()=>string, poner:(v:string)=>void}}
 * @example segmentado(fila, [{valor:'vectorial',texto:'VECTORIAL'},{valor:'bm25',texto:'BM25'}], {alCambiar: m => buscar(m)})
 */
export function segmentado(contenedor, opciones, op = {}) {
  let actual = op.valor ?? opciones[0]?.valor;
  const botones = opciones.map((o) => h('button', {
    type: 'button', 'aria-pressed': String(o.valor === actual), 'data-tip': o.tip || null,
    onclick: () => { poner(o.valor); op.alCambiar?.(o.valor); },
  }, o.texto));
  const el = h('div', { class: 'segmentado', role: 'group', 'aria-label': op.etiqueta || null }, botones);
  function poner(v) {
    actual = v;
    botones.forEach((b, i) => b.setAttribute('aria-pressed', String(opciones[i].valor === v)));
  }
  contenedor?.append(el);
  return { el, valor: () => actual, poner };
}

/**
 * Deslizador con etiqueta y valor visible.
 * @param {HTMLElement|null} contenedor
 * @param {{etiqueta:string, min:number, max:number, paso?:number, valor:number, formato?:(v:number)=>string,
 *          alCambiar?:(v:number)=>void, alSoltar?:(v:number)=>void}} op
 * @returns {{el:HTMLElement, input:HTMLInputElement, valor:()=>number, poner:(v:number)=>void}}
 */
export function deslizador(contenedor, op) {
  const fmt = op.formato || ((v) => String(v));
  const valorEl = h('span', { class: 'mono', style: { color: 'var(--c-vector)' } }, fmt(op.valor));
  const input = h('input', { type: 'range', min: op.min, max: op.max, step: op.paso ?? 1, value: op.valor, 'aria-label': op.etiqueta });
  input.addEventListener('input', () => { valorEl.textContent = fmt(+input.value); op.alCambiar?.(+input.value); });
  input.addEventListener('change', () => op.alSoltar?.(+input.value));
  const el = h('label', { class: 'pila', style: { gap: '4px' } },
    h('span', { class: 'fila-entre' }, h('span', { class: 'etiqueta' }, op.etiqueta), valorEl), input);
  contenedor?.append(el);
  return {
    el, input, valor: () => +input.value,
    poner: (v) => { input.value = v; valorEl.textContent = fmt(+v); },
  };
}

/**
 * Tabla simple.
 * @param {HTMLElement|null} contenedor
 * @param {{clave:string, titulo:string, clase?:string, formato?:(v:any, fila:any)=>any}[]} columnas
 * @param {any[]} filas
 * @param {{alClic?:(fila:any)=>void, maxAlto?:string}} [op]
 * @returns {{el:HTMLElement, actualizar:(filas:any[])=>void}}
 */
export function tabla(contenedor, columnas, filas = [], op = {}) {
  const tbody = h('tbody');
  const el = h('div', { class: 'tabla-envoltura', style: op.maxAlto ? { maxHeight: op.maxAlto } : null },
    h('table', { class: 'tabla' }, h('thead', {}, h('tr', {}, columnas.map((c) => h('th', { class: c.clase || '' }, c.titulo)))), tbody));
  function actualizar(nuevas) {
    vaciar(tbody);
    for (const f of nuevas) {
      const tr = h('tr', { style: op.alClic ? { cursor: 'pointer' } : null, onclick: op.alClic ? () => op.alClic(f) : null },
        columnas.map((c) => {
          const v = c.formato ? c.formato(f[c.clave], f) : f[c.clave];
          return h('td', { class: c.clase || '' }, v instanceof Node ? v : String(v ?? ''));
        }));
      tbody.append(tr);
    }
  }
  actualizar(filas);
  contenedor?.append(el);
  return { el, actualizar };
}

// ------------------------------------------------------------------ lienzo (canvas) con alta resolución
/**
 * Crea un <canvas> que ocupa el ancho del contenedor, nítido en pantallas HiDPI y que se redibuja al cambiar de tamaño.
 * @param {HTMLElement} contenedor
 * @param {{alto?:number|((ancho:number)=>number), clase?:string, dibujar:(ctx:CanvasRenderingContext2D, ancho:number, alto:number)=>void}} op
 * @returns {{el:HTMLElement, canvas:HTMLCanvasElement, ctx:CanvasRenderingContext2D, redibujar:()=>void, ancho:()=>number, alto:()=>number, destruir:()=>void}}
 */
export function crearLienzo(contenedor, op) {
  const canvas = h('canvas');
  const el = h('div', { class: `lienzo ${op.clase || ''}` }, canvas);
  contenedor.append(el);
  const ctx = canvas.getContext('2d');
  let ancho = 0;
  let alto = 0;
  function medir() {
    const nuevoAncho = Math.max(10, el.clientWidth || contenedor.clientWidth || 600);
    const nuevoAlto = typeof op.alto === 'function' ? op.alto(nuevoAncho) : (op.alto ?? 160);
    const dpr = window.devicePixelRatio || 1;
    if (nuevoAncho !== ancho || nuevoAlto !== alto || canvas.width !== Math.round(nuevoAncho * dpr)) {
      ancho = nuevoAncho;
      alto = nuevoAlto;
      canvas.width = Math.round(ancho * dpr);
      canvas.height = Math.round(alto * dpr);
      canvas.style.height = `${alto}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }
  function redibujar() {
    medir();
    ctx.clearRect(0, 0, ancho, alto);
    op.dibujar(ctx, ancho, alto);
  }
  const ro = new ResizeObserver(() => redibujar());
  ro.observe(el);
  redibujar();
  return { el, canvas, ctx, redibujar, ancho: () => ancho, alto: () => alto, destruir: () => { ro.disconnect(); el.remove(); } };
}
