/**
 * api.js — hablar con el servidor del laboratorio.
 *
 *   import { get, post, streamSSE, leerStream, toast, ErrorApi } from '../api.js';
 *
 *   const estado = await get('/api/estado');
 *   const r = await post('/api/embed', { texto: 'hola' });
 *   for await (const ev of streamSSE('/api/rag', { pregunta: '¿Horario?' })) { ... }
 *
 * Si algo falla se muestra un toast con el mensaje en español (y cómo arreglarlo),
 * salvo que pases { silencioso: true }. Siempre se lanza ErrorApi para que la estación decida.
 */

export class ErrorApi extends Error {
  /**
   * @param {string} mensaje
   * @param {{estado?:number, comoArreglar?:string, servicio?:string, datos?:any}} [extra]
   */
  constructor(mensaje, extra = {}) {
    super(mensaje);
    this.name = 'ErrorApi';
    this.estado = extra.estado ?? 0;
    this.comoArreglar = extra.comoArreglar ?? '';
    this.servicio = extra.servicio ?? '';
    this.datos = extra.datos;
  }
}

/**
 * Petición JSON genérica.
 * @param {string} ruta  p. ej. '/api/embed'
 * @param {{metodo?:string, cuerpo?:any, silencioso?:boolean, senal?:AbortSignal}} [op]
 * @returns {Promise<any>}
 */
export async function pedir(ruta, op = {}) {
  const { metodo = 'GET', cuerpo, silencioso = false, senal } = op;
  let resp;
  try {
    resp = await fetch(ruta, {
      method: metodo,
      headers: cuerpo !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: cuerpo !== undefined ? JSON.stringify(cuerpo) : undefined,
      signal: senal,
    });
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    const err = new ErrorApi('No puedo conectar con el servidor del laboratorio.', {
      comoArreglar: '¿Cerraste la ventana del laboratorio? Vuelve a abrir INICIAR.bat.',
    });
    if (!silencioso) toastError(err);
    throw err;
  }
  let datos = null;
  const tipo = resp.headers.get('content-type') || '';
  if (tipo.includes('application/json')) {
    try { datos = await resp.json(); } catch { datos = null; }
  } else {
    datos = await resp.text();
  }
  if (!resp.ok) {
    const err = new ErrorApi(mensajeDeError(datos, resp.status), {
      estado: resp.status,
      comoArreglar: (datos && datos.como_arreglar) || '',
      servicio: (datos && datos.servicio) || '',
      datos,
    });
    if (!silencioso) toastError(err);
    throw err;
  }
  return datos;
}

function mensajeDeError(datos, estado) {
  if (datos && typeof datos === 'object') {
    if (datos.error) return datos.error;
    if (Array.isArray(datos.detail)) {
      // errores de validación de FastAPI
      return 'Datos no válidos: ' + datos.detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
    }
    if (datos.detail) return String(datos.detail);
  }
  if (typeof datos === 'string' && datos.trim()) return datos.slice(0, 300);
  return `El servidor respondió con el código ${estado}.`;
}

/** GET JSON. */
export const get = (ruta, op = {}) => pedir(ruta, { ...op, metodo: 'GET' });
/** POST JSON. */
export const post = (ruta, cuerpo = {}, op = {}) => pedir(ruta, { ...op, metodo: 'POST', cuerpo });

/**
 * Lee un stream SSE enviado por POST (fetch + ReadableStream). Cada evento "data: {...}" se entrega ya parseado.
 * @param {string} ruta
 * @param {any} cuerpo
 * @param {{senal?:AbortSignal, silencioso?:boolean}} [op]
 * @returns {AsyncGenerator<any>}
 * @example
 *   for await (const ev of streamSSE('/api/rag', { pregunta, k: 4 })) {
 *     if (ev.paso === 'token') salida.textContent += ev.texto;
 *   }
 */
export async function* streamSSE(ruta, cuerpo, op = {}) {
  const { senal, silencioso = false } = op;
  let resp;
  try {
    resp = await fetch(ruta, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(cuerpo),
      signal: senal,
    });
  } catch (e) {
    if (e.name === 'AbortError') return;
    const err = new ErrorApi('No puedo conectar con el servidor del laboratorio.');
    if (!silencioso) toastError(err);
    throw err;
  }
  if (!resp.ok) {
    let datos = null;
    try { datos = await resp.json(); } catch { /* sin cuerpo */ }
    const err = new ErrorApi(mensajeDeError(datos, resp.status), {
      estado: resp.status, comoArreglar: datos?.como_arreglar || '', servicio: datos?.servicio || '', datos,
    });
    if (!silencioso) toastError(err);
    throw err;
  }
  const lector = resp.body.getReader();
  const decodificador = new TextDecoder('utf-8');
  let bufer = '';
  try {
    while (true) {
      const { value, done } = await lector.read();
      if (done) break;
      bufer += decodificador.decode(value, { stream: true });
      let corte;
      while ((corte = bufer.indexOf('\n\n')) !== -1) {
        const bloque = bufer.slice(0, corte);
        bufer = bufer.slice(corte + 2);
        const datos = bloque.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trimStart()).join('\n');
        if (!datos) continue;
        let ev;
        try { ev = JSON.parse(datos); } catch { ev = { paso: 'texto', texto: datos }; }
        if (ev.paso === 'error' && !silencioso) {
          toastError(new ErrorApi(ev.error || 'Error durante el streaming', { comoArreglar: ev.como_arreglar }));
        }
        yield ev;
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') return;
    throw e;
  } finally {
    try { lector.releaseLock(); } catch { /* ya liberado */ }
  }
}

/**
 * Variante con callback de streamSSE.
 * @param {string} ruta
 * @param {any} cuerpo
 * @param {(ev:any)=>void} alEvento
 * @param {{senal?:AbortSignal, silencioso?:boolean}} [op]
 * @returns {Promise<any[]>} todos los eventos recibidos
 */
export async function leerStream(ruta, cuerpo, alEvento, op = {}) {
  const eventos = [];
  for await (const ev of streamSSE(ruta, cuerpo, op)) {
    eventos.push(ev);
    alEvento?.(ev);
  }
  return eventos;
}

// ------------------------------------------------------------------ toasts
/**
 * Muestra una notificación abajo a la derecha.
 * @param {string} mensaje
 * @param {{tipo?:'info'|'ok'|'error'|'aviso', detalle?:string, duracion?:number}} [op]
 */
export function toast(mensaje, op = {}) {
  const { tipo = 'info', detalle = '', duracion = tipo === 'error' ? 9000 : 4500 } = op;
  const zona = document.getElementById('toasts');
  if (!zona) { console.warn(mensaje, detalle); return; }
  const el = document.createElement('div');
  el.className = `toast ${tipo}`;
  el.setAttribute('role', tipo === 'error' ? 'alert' : 'status');
  const m = document.createElement('div');
  m.textContent = mensaje;
  const cerrar = document.createElement('button');
  cerrar.setAttribute('aria-label', 'Cerrar aviso');
  cerrar.textContent = '×';
  cerrar.onclick = () => el.remove();
  el.append(m, cerrar);
  if (detalle) {
    const d = document.createElement('div');
    d.className = 'toast-detalle';
    d.textContent = detalle;
    el.append(d);
  }
  zona.append(el);
  while (zona.children.length > 4) zona.firstElementChild.remove();
  if (duracion > 0) setTimeout(() => el.remove(), duracion);
  return el;
}

/** @param {ErrorApi|Error} err */
export function toastError(err) {
  return toast(err.message, { tipo: 'error', detalle: err.comoArreglar ? `Cómo arreglarlo: ${err.comoArreglar}` : '' });
}
