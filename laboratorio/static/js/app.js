/**
 * app.js — arranque del laboratorio: navegación, router por hash, indicadores de servicios y contexto (ctx)
 * que reciben las estaciones.
 *
 * Rutas: #inicio, #texto-vector, #similitud, #mapa, #trocear, #rag, #qdrant, #progreso, #glosario
 * Parámetros opcionales: #mapa?modo=hibrido&q=horario  → ctx.params = { modo: 'hibrido', q: 'horario' }
 */
import * as api from './api.js';
import * as componentes from './componentes.js';
import { ESTACIONES, estacionPorId } from './catalogo.js';

const { h, vaciar, mostrarError } = componentes;
const principal = document.getElementById('principal');
const nav = document.getElementById('nav-estaciones');

let actual = null;          // { id, modulo, limpiezas: [], control }
let ultimoEstado;           // undefined = todavía no se consultó; null = el servidor no respondió
const oyentesEstado = new Set();
let navegacionId = 0;

// ------------------------------------------------------------------ navegación
function pintarNav() {
  vaciar(nav);
  for (const e of ESTACIONES.filter((x) => x.enNav)) {
    nav.append(h('a', { href: `#${e.id}`, 'data-estacion': e.id, title: e.titulo },
      h('span', { class: 'nav-icono', 'aria-hidden': 'true' }, e.icono), e.corto));
  }
}

function leerRuta() {
  const crudo = decodeURIComponent(location.hash.replace(/^#/, '')) || 'inicio';
  const [id, consulta = ''] = crudo.split('?');
  const params = Object.fromEntries(new URLSearchParams(consulta));
  return { id: id || 'inicio', params };
}

/**
 * Navega a una estación.
 * @param {string} id
 * @param {Object<string,string>} [params]
 */
export function navegar(id, params) {
  const q = params && Object.keys(params).length ? `?${new URLSearchParams(params)}` : '';
  location.hash = `#${id}${q}`;
}

async function existeArchivo(url) {
  try {
    const r = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    return r.ok;
  } catch {
    return false;
  }
}

function desmontarActual() {
  if (!actual) return;
  try { actual.control.abort(); } catch { /* nada */ }
  for (const fn of actual.limpiezas.splice(0)) { try { fn(); } catch (e) { console.error(e); } }
  try { actual.modulo?.desmontar?.(); } catch (e) { console.error('Error al desmontar', actual.id, e); }
  componentes.ocultarTooltip();
  actual = null;
}

function enConstruccion(contenedor, meta, id) {
  vaciar(contenedor).append(h('div', { class: 'estacion' },
    h('div', { class: 'panel' }, h('div', { class: 'construccion' },
      h('div', { class: 'grande' }, meta?.icono || '⚙'),
      h('h1', { class: 'mono', style: { letterSpacing: '0.08em', textTransform: 'uppercase', fontSize: '20px' } }, meta?.titulo || id),
      h('p', { class: 'secundario' }, 'Esta estación está en construcción. Vuelve en un rato.'),
      meta?.aprendes ? h('p', { style: { maxWidth: '60ch' } }, meta.aprendes) : null,
      h('a', { class: 'btn', href: '#inicio' }, '⌂ Volver al panel de control')))));
}

async function enrutar() {
  const { id, params } = leerRuta();
  const miNavegacion = ++navegacionId;
  const meta = estacionPorId(id);
  nav.querySelectorAll('a').forEach((a) => {
    if (a.dataset.estacion === id) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  document.title = meta ? `${meta.titulo} · Laboratorio RAG` : 'Laboratorio RAG';

  // Misma estación, solo cambian parámetros: avisa a la estación si quiere reaccionar sin remontar.
  if (actual && actual.id === id && typeof actual.modulo?.alCambiarParams === 'function') {
    actual.ctx.params = params;
    actual.modulo.alCambiarParams(params);
    return;
  }

  desmontarActual();
  if (!meta) {
    vaciar(principal).append(h('div', { class: 'vacio' }, `No existe la estación "${id}". `, h('a', { href: '#inicio' }, 'Volver al inicio')));
    return;
  }
  componentes.cargando(principal, `Cargando ${meta.titulo}…`);
  const url = `./estaciones/${id}.js`;
  if (!(await existeArchivo(new URL(url, import.meta.url)))) {
    if (miNavegacion === navegacionId) enConstruccion(principal, meta, id);
    return;
  }
  let modulo;
  try {
    modulo = (await import(url)).default;
  } catch (e) {
    console.error(e);
    if (miNavegacion !== navegacionId) return;
    vaciar(principal);
    mostrarError(principal, Object.assign(new Error(`La estación "${meta.titulo}" tiene un error y no se pudo cargar: ${e.message}`), {
      comoArreglar: 'Abre la consola del navegador (F12) para ver el detalle.',
    }));
    return;
  }
  if (miNavegacion !== navegacionId) return;
  if (!modulo || typeof modulo.montar !== 'function') {
    enConstruccion(principal, meta, id);
    return;
  }

  const contenedor = h('div', { class: 'estacion', 'data-estacion': id });
  vaciar(principal).append(contenedor);
  const registro = { id, modulo, limpiezas: [], control: new AbortController(), ctx: null };
  actual = registro;
  const ctx = crearCtx(registro, params);
  registro.ctx = ctx;
  try {
    await modulo.montar(contenedor, ctx);
  } catch (e) {
    console.error(e);
    if (actual === registro && !(e && e.name === 'AbortError')) {
      mostrarError(contenedor, e, { vaciarAntes: false, reintentar: () => { desmontarActual(); enrutar(); } });
    }
  }
  window.scrollTo({ top: 0 });
  principal.focus({ preventScroll: true });
}

/**
 * Contexto que recibe montar(contenedor, ctx).
 * @returns {object}
 */
function crearCtx(registro, params) {
  return {
    /** id de la estación */
    id: registro.id,
    /** parámetros del hash (#mapa?modo=hibrido → {modo:'hibrido'}) */
    params,
    /** helpers de red: ctx.api.get / post / streamSSE / leerStream / toast */
    api,
    /** toda la librería visual (igual que importar ../componentes.js) */
    componentes,
    /** se aborta al salir de la estación: pásala a fetch/stream como { senal: ctx.senal } */
    senal: registro.control.signal,
    navegar,
    toast: api.toast,
    abrirGlosario: componentes.abrirGlosario,
    /** último /api/estado conocido: objeto, null (sin servidor) o undefined (aún consultando) */
    estado: () => ultimoEstado,
    /** suscribirse a cambios de /api/estado (cada 10 s); se desuscribe solo al salir */
    alEstado(fn) {
      oyentesEstado.add(fn);
      registro.limpiezas.push(() => oyentesEstado.delete(fn));
      if (ultimoEstado) fn(ultimoEstado);
    },
    /** fuerza una consulta inmediata de /api/estado */
    refrescarEstado: () => consultarEstado(),
    /** registra una función de limpieza que se ejecuta al salir */
    alSalir(fn) { registro.limpiezas.push(fn); },
    /** setInterval/setTimeout que se cancelan solos al salir */
    intervalo(fn, ms) { const t = setInterval(fn, ms); registro.limpiezas.push(() => clearInterval(t)); return t; },
    temporizador(fn, ms) { const t = setTimeout(fn, ms); registro.limpiezas.push(() => clearTimeout(t)); return t; },
  };
}

// ------------------------------------------------------------------ indicadores de servicios
function ponerIndicador(id, clase, texto, tip) {
  const el = document.getElementById(id);
  if (!el) return;
  el.querySelector('.punto').className = `punto ${clase}`;
  el.querySelector('.indicador-txt').textContent = texto;
  if (tip) el.dataset.tip = tip;
}

async function consultarEstado() {
  try {
    const e = await api.get('/api/estado', { silencioso: true });
    ultimoEstado = e;
    const o = e.servicios.ollama;
    const q = e.servicios.qdrant;
    const faltan = e.modelos.requeridos.filter((m) => !m.instalado);
    ponerIndicador('ind-ollama', o.ok ? (faltan.length ? 'aviso' : 'ok') : 'mal',
      o.ok ? (faltan.length ? 'falta modelo' : `${Math.round(o.ms)} ms`) : 'apagado',
      o.ok ? (faltan.length ? `Falta: ${faltan.map((m) => m.nombre).join(', ')}` : o.mensaje) : `${o.mensaje}\n${o.como_arreglar || ''}`);
    ponerIndicador('ind-qdrant', q.ok ? 'ok' : 'mal', q.ok ? `${Math.round(q.ms)} ms` : 'apagado', q.ok ? q.mensaje : `${q.mensaje}\n${q.como_arreglar || ''}`);
    const lab = e.coleccion_lab;
    ponerIndicador('ind-datos', lab.existe ? 'ok' : 'aviso', lab.existe ? `${lab.puntos} trozos` : 'sin preparar',
      lab.existe ? `Colección ${lab.nombre} lista` : 'Ve al Panel de control y pulsa "Preparar datos de práctica"');
  } catch (err) {
    ultimoEstado = null;
    ['ind-ollama', 'ind-qdrant', 'ind-datos'].forEach((id) => ponerIndicador(id, 'mal', 'sin servidor', 'El servidor del laboratorio no responde. ¿Cerraste la ventana? Abre INICIAR.bat.'));
  }
  for (const fn of oyentesEstado) { try { fn(ultimoEstado); } catch (e) { console.error(e); } }
  return ultimoEstado;
}

let temporizadorEstado = null;
function programarEstado() {
  clearInterval(temporizadorEstado);
  temporizadorEstado = setInterval(() => { if (!document.hidden) consultarEstado(); }, 10000);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden) consultarEstado(); });

// ------------------------------------------------------------------ cajón del glosario (cerrar)
function prepararCajon() {
  const cerrar = async () => (await import('./estaciones/glosario.js')).cerrarCajon();
  document.getElementById('cajon-cerrar')?.addEventListener('click', cerrar);
  document.getElementById('cajon-velo')?.addEventListener('click', cerrar);
  document.getElementById('cajon-ver-todo')?.addEventListener('click', cerrar);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && document.getElementById('cajon-glosario')?.classList.contains('abierto')) cerrar();
  });
}

// ------------------------------------------------------------------ inicio
pintarNav();
prepararCajon();
window.addEventListener('hashchange', enrutar);
consultarEstado();
programarEstado();
enrutar();

// Para depurar desde la consola del navegador.
window.lab = { api, componentes, navegar, estado: () => ultimoEstado };
