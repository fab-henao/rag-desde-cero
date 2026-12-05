/**
 * _rest-vista.js — piezas compartidas por las estaciones #texto-vector y #qdrant (no es una estación).
 *   cargarCss(id)            → carga css/estaciones/<id>.css (+ _rest-vista.css) y devuelve la función que los quita
 *   jsonVista(obj, op)       → <pre> con JSON coloreado (claves, textos, números) y claves resaltadas
 *   registroRest(reg, op)    → "PETICIÓN → RESPUESTA" de una llamada real a la API REST de Qdrant
 *   miniBarcode(vector, op)  → <canvas> pequeño con el código de barras de un vector
 *   idCorto(id)              → '03dc6380…'
 */
import { COLORES, alfa, h } from '../componentes.js';

/** Carga la hoja de estilos de una estación; devuelve una función que la quita. */
export function cargarCss(id) {
  const enlaces = [`css/estaciones/_rest-vista.css`, `css/estaciones/${id}.css`].map((href) => {
    const l = h('link', { rel: 'stylesheet', href, 'data-css-estacion': id });
    document.head.append(l);
    return l;
  });
  return () => enlaces.forEach((l) => l.remove());
}

/** '03dc6380-9660-…' → '03dc6380…' */
export function idCorto(id) {
  const s = String(id ?? '');
  return s.length > 10 ? `${s.slice(0, 8)}…` : s;
}

// ------------------------------------------------------------------ JSON coloreado
/**
 * JSON legible y coloreado. Las claves de `resaltar` (p. ej. ['filter']) se pintan en ámbar.
 * Las cadenas "… N números más" (vectores recortados por el servidor) se ven atenuadas.
 * @param {any} obj
 * @param {{resaltar?:string[], maxAlto?:string, clase?:string}} [op]
 */
export function jsonVista(obj, op = {}) {
  const resaltar = new Set(op.resaltar || []);
  const pre = h('pre', { class: `rv-json ${op.clase || ''}`, style: op.maxAlto ? { maxHeight: op.maxAlto } : null });
  const s = (clase, texto) => h('span', { class: clase }, texto);
  const sangria = (n) => '  '.repeat(n);

  function valor(v, nivel, destino) {
    if (v === null) { destino.append(s('j-lit', 'null')); return; }
    if (typeof v === 'boolean') { destino.append(s('j-lit', String(v))); return; }
    if (typeof v === 'number') { destino.append(s('j-num', String(v))); return; }
    if (typeof v === 'string') {
      if (/^… \d+ (números|caracteres) más/.test(v) || /^… \(\d+ caracteres más\)/.test(v)) destino.append(s('j-corte', v));
      else destino.append(s('j-cadena', JSON.stringify(v)));
      return;
    }
    if (Array.isArray(v)) {
      const compacto = v.every((x) => x === null || typeof x !== 'object');
      if (compacto) {
        destino.append(s('j-punt', '['));
        v.forEach((x, i) => { if (i) destino.append(s('j-punt', ', ')); valor(x, nivel + 1, destino); });
        destino.append(s('j-punt', ']'));
        return;
      }
      destino.append(s('j-punt', '[\n'));
      v.forEach((x, i) => {
        destino.append(sangria(nivel + 1));
        valor(x, nivel + 1, destino);
        destino.append(s('j-punt', i < v.length - 1 ? ',\n' : '\n'));
      });
      destino.append(sangria(nivel), s('j-punt', ']'));
      return;
    }
    const claves = Object.keys(v);
    if (!claves.length) { destino.append(s('j-punt', '{}')); return; }
    destino.append(s('j-punt', '{\n'));
    claves.forEach((k, i) => {
      const linea = resaltar.has(k) ? h('span', { class: 'j-resaltado' }) : destino;
      if (linea !== destino) destino.append(linea);
      linea.append(sangria(nivel + 1), s('j-clave', JSON.stringify(k)), s('j-punt', ': '));
      valor(v[k], nivel + 1, linea);
      destino.append(s('j-punt', i < claves.length - 1 ? ',\n' : '\n'));
    });
    destino.append(sangria(nivel), s('j-punt', '}'));
  }
  valor(obj, 0, pre);
  return pre;
}

// ------------------------------------------------------------------ petición → respuesta
/**
 * Bloque "PETICIÓN → RESPUESTA" de una llamada REST real a Qdrant (formato `registros` de la API de la estación).
 * @param {{metodo:string, url:string, cuerpo:any, estado:number, ms:number, respuesta:any}} reg
 * @param {{resaltar?:string[], titulo?:string, maxAlto?:string, compacto?:boolean}} [op]
 */
export function registroRest(reg, op = {}) {
  if (!reg) return h('div');
  const ok = reg.estado < 400;
  const cab = h('div', { class: 'rv-cab' },
    h('span', { class: `rv-metodo rv-${reg.metodo.toLowerCase()}` }, reg.metodo),
    h('span', { class: 'rv-url' }, reg.url),
    h('span', { class: `rv-estado ${ok ? 'ok' : 'mal'}` }, `${reg.estado} ${ok ? 'OK' : 'ERROR'}`),
    h('span', { class: 'rv-ms' }, `${reg.ms} ms`));
  const pet = h('div', { class: 'rv-lado' },
    h('div', { class: 'rv-lado-etq' }, h('b', {}, 'ANTES · '), 'lo que envías (petición)'),
    reg.cuerpo == null ? h('div', { class: 'rv-vacio' }, `(sin cuerpo: un ${reg.metodo} solo necesita la URL)`) : jsonVista(reg.cuerpo, { resaltar: op.resaltar, maxAlto: op.maxAlto || '260px' }));
  const res = h('div', { class: 'rv-lado' },
    h('div', { class: 'rv-lado-etq' }, h('b', {}, 'DESPUÉS · '), 'lo que contesta Qdrant (respuesta)'),
    jsonVista(reg.respuesta, { maxAlto: op.maxAlto || '260px' }));
  return h('div', { class: `rv-registro ${op.compacto ? 'compacto' : ''}` },
    op.titulo ? h('div', { class: 'rv-titulo' }, op.titulo) : null,
    cab, h('div', { class: 'rv-cols' }, pet, h('div', { class: 'rv-flecha', 'aria-hidden': 'true' }, '→'), res));
}

/** Lista de registros como acordeón (el último abierto). */
export function listaRegistros(registros, op = {}) {
  const el = h('div', { class: 'rv-lista' });
  (registros || []).forEach((r, i) => {
    const abierto = op.abrir ? op.abrir(r, i) : i === registros.length - 1;
    const d = h('details', { class: 'rv-det', open: abierto || null },
      h('summary', {}, h('span', { class: `rv-metodo rv-${r.metodo.toLowerCase()}` }, r.metodo), ' ',
        h('span', { class: 'rv-url' }, r.url.replace(/^https?:\/\/[^/]+/, '')),
        h('span', { class: 'rv-ms' }, ` · ${r.ms} ms`),
        op.nota ? h('span', { class: 'rv-nota' }, op.nota(r, i) || '') : null),
      registroRest(r, { resaltar: op.resaltar, compacto: true }));
    el.append(d);
  });
  return el;
}

// ------------------------------------------------------------------ mini código de barras
/**
 * Código de barras pequeño (para tablas). Dibuja los valores dados (p. ej. las primeras 128 dimensiones).
 * @param {number[]} vector
 * @param {{ancho?:number, alto?:number, color?:string, escala?:number, tip?:string}} [op]
 */
export function miniBarcode(vector, op = {}) {
  const ancho = op.ancho ?? 128;
  const alto = op.alto ?? 22;
  const dpr = window.devicePixelRatio || 1;
  const c = h('canvas', { class: 'rv-mini', width: Math.round(ancho * dpr), height: Math.round(alto * dpr), 'data-tip': op.tip || null });
  c.style.width = `${ancho}px`;
  c.style.height = `${alto}px`;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#080c15';
  ctx.fillRect(0, 0, ancho, alto);
  const v = vector || [];
  const escala = op.escala || Math.max(1e-6, ...v.map((x) => Math.abs(x)));
  const w = ancho / Math.max(1, v.length);
  const medio = alto / 2;
  const color = op.color || COLORES.vector;
  v.forEach((x, i) => {
    const a = (x / escala) * (medio - 1);
    ctx.fillStyle = x >= 0 ? color : alfa(color, 0.6);
    ctx.fillRect(i * w, a >= 0 ? medio - a : medio, Math.max(0.8, w - 0.3), Math.abs(a) || 0.5);
  });
  return c;
}
