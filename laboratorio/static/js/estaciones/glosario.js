/**
 * Estación #glosario: página completa del glosario + cajón lateral (abrirCajon / cerrarCajon)
 * que usan terminoGlosario() y abrirGlosario() de componentes.js.
 *
 * Datos: GET /api/glosario → contenido de datos/glosario.json. Esquema esperado (ver CONTRATO.md):
 *   { "terminos": [ { "id", "termino", "nivel", "categoria", "en_una_frase", "analogia", "de_donde_sale",
 *                     "profundizar": "markdown" | { "texto", "formula", "ejemplo", "codigo" },
 *                     "estacion", "relacionados": [ids], "alias": [..] } ] }
 * El lector es tolerante con nombres alternativos de campos (frase/definicion, origen, ver_tambien...).
 */
import { get } from '../api.js';
import { COLORES, chip, cargando, h, markdown, vaciar } from '../componentes.js';
import { NIVELES, estacionPorId } from '../catalogo.js';

let cache = null;
let cargaEnCurso = null;

const primero = (obj, claves) => {
  for (const k of claves) {
    const v = obj?.[k];
    if (v !== undefined && v !== null && v !== '') return v;
  }
  return undefined;
};

function normalizarId(s) {
  return String(s || '').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
}

/** Convierte una entrada del JSON (con nombres de campo variables) a un formato único. */
function normalizar(t) {
  const nombre = primero(t, ['termino', 'nombre', 'titulo', 'title', 'id']) || '¿?';
  const id = String(primero(t, ['id', 'clave', 'slug']) || normalizarId(nombre));
  const prof = primero(t, ['profundizar', 'profundiza', 'matematica', 'detalle']);
  let profundizar = { texto: '', formula: '', ejemplo: '', codigo: '' };
  if (typeof prof === 'string') profundizar.texto = prof;
  else if (prof && typeof prof === 'object') {
    profundizar = {
      texto: primero(prof, ['texto', 'explicacion', 'matematica', 'descripcion']) || '',
      formula: primero(prof, ['formula', 'fórmula', 'ecuacion']) || '',
      ejemplo: primero(prof, ['ejemplo', 'ejemplo_resuelto', 'ejemplo_numerico']) || '',
      codigo: primero(prof, ['codigo', 'código', 'python']) || '',
    };
  }
  profundizar.formula ||= primero(t, ['formula']) || '';
  profundizar.ejemplo ||= primero(t, ['ejemplo', 'ejemplo_resuelto']) || '';
  profundizar.codigo ||= primero(t, ['codigo']) || '';
  let estacion = primero(t, ['estacion', 'pruebalo', 'prueba', 'estacion_lab']);
  if (estacion && typeof estacion === 'object') estacion = primero(estacion, ['estacion', 'id', 'ruta']);
  if (typeof estacion === 'string') estacion = estacion.replace(/^#/, '').split('?')[0];
  const lista = (v) => (Array.isArray(v) ? v : typeof v === 'string' ? v.split(',').map((s) => s.trim()).filter(Boolean) : []);
  return {
    id,
    nombre,
    nivel: primero(t, ['nivel', 'nivel_curso']),
    categoria: primero(t, ['categoria', 'categoría', 'tema']) || 'General',
    frase: primero(t, ['en_una_frase', 'una_frase', 'frase', 'definicion', 'corta', 'resumen']) || '',
    analogia: primero(t, ['analogia', 'analogía']) || '',
    origen: primero(t, ['de_donde_sale', 'origen', 'de_donde_viene', 'historia']) || '',
    profundizar,
    estacion: estacion || '',
    relacionados: lista(primero(t, ['relacionados', 'ver_tambien', 'relacionado'])),
    alias: lista(primero(t, ['alias', 'sinonimos', 'sinónimos'])).map(String),
    ejemploVisual: primero(t, ['ejemplo_visual', 'asi_se_ve', 'visual']) || '',
    errores: primero(t, ['errores_comunes', 'errores', 'cuidado']) || '',
    original: t,
  };
}

/** Carga (una vez) el glosario. Si viene vacío, lo vuelve a pedir la próxima vez. */
export async function cargarGlosario(forzar = false) {
  if (cache && cache.length && !forzar) return cache;
  if (cargaEnCurso) return cargaEnCurso;
  cargaEnCurso = (async () => {
    try {
      const datos = await get('/api/glosario', { silencioso: true });
      cache = (datos.terminos || []).map(normalizar);
      return cache;
    } catch {
      return cache || [];
    } finally {
      cargaEnCurso = null;
    }
  })();
  return cargaEnCurso;
}

/** Busca un término por id, nombre o alias (sin tildes ni mayúsculas). */
export function buscarTermino(lista, id) {
  const clave = normalizarId(id);
  return lista.find((t) => normalizarId(t.id) === clave)
    || lista.find((t) => normalizarId(t.nombre) === clave)
    || lista.find((t) => t.alias.some((a) => normalizarId(a) === clave))
    || null;
}

// ------------------------------------------------------------------ render de un término (4 capas)
function nombreNivel(n) {
  const nv = NIVELES.find((x) => x.n === Number(n));
  return nv ? `Nivel ${nv.n} · ${nv.titulo}` : `Nivel ${n}`;
}

/**
 * Pinta un término con sus 4 capas desplegables + Pruébalo + relacionados.
 * @param {object} t término normalizado
 * @param {{abrirPrimera?:boolean, alRelacionado?:(id:string)=>void, lista?:object[]}} [op]
 */
export function renderTermino(t, op = {}) {
  const { abrirPrimera = true, alRelacionado = abrirCajon, lista = cache || [] } = op;
  const el = h('article', { class: 'termino-ficha' });
  el.append(h('div', { class: 'termino-nombre' }, t.nombre));
  el.append(h('div', { class: 'termino-meta' },
    t.nivel !== undefined ? chip(nombreNivel(t.nivel), 'vector') : null,
    t.categoria ? chip(t.categoria) : null,
    t.alias.length ? h('span', { class: 'secundario', style: { fontSize: '12px' } }, `también: ${t.alias.join(', ')}`) : null));

  const capa = (n, titulo, contenido, abierta) => {
    if (!contenido || (contenido instanceof DocumentFragment && !contenido.childNodes.length)) return null;
    const d = h('details', { class: 'capa' }, h('summary', {}, h('span', { class: 'capa-n' }, n), titulo), h('div', { class: 'capa-cuerpo' }, contenido));
    if (abierta) d.open = true;
    return d;
  };
  const prof = document.createDocumentFragment();
  if (t.profundizar.texto) prof.append(markdown(t.profundizar.texto));
  if (t.profundizar.formula) prof.append(h('div', { class: 'formula' }, t.profundizar.formula));
  if (t.profundizar.ejemplo) prof.append(h('div', { class: 'etiqueta', style: { marginTop: '8px' } }, 'Ejemplo resuelto'), markdown(t.profundizar.ejemplo));
  if (t.profundizar.codigo) prof.append(h('div', { class: 'etiqueta', style: { marginTop: '8px' } }, 'En código'), h('pre', {}, h('code', {}, t.profundizar.codigo)));
  if (t.errores) prof.append(h('div', { class: 'etiqueta', style: { marginTop: '8px', color: COLORES.error } }, 'Errores comunes'), markdown(t.errores));

  el.append(h('div', { class: 'capas' },
    capa('1', 'En una frase', t.frase ? markdown(t.frase) : null, abrirPrimera),
    capa('2', 'Analogía', t.analogia ? markdown(t.analogia) : null, false),
    capa('3', '¿De dónde sale?', t.origen ? markdown(t.origen) : null, false),
    capa('4', 'Profundizar', prof.childNodes.length ? prof : null, false)));

  const est = t.estacion ? estacionPorId(t.estacion) : null;
  if (t.ejemploVisual) {
    el.append(h('div', { class: 'caja-info', style: { marginTop: '12px' } },
      h('div', { class: 'etiqueta', style: { color: COLORES.vector, marginBottom: '4px' } }, 'Así se ve en el laboratorio'),
      markdown(t.ejemploVisual)));
  }
  const acciones = h('div', { class: 'fila', style: { marginTop: '12px' } });
  if (est) {
    acciones.append(h('a', { class: 'btn btn-primario', href: `#${est.id}`, onclick: () => cerrarCajon() }, `▶ Pruébalo en "${est.titulo}"`));
  }
  if (acciones.childNodes.length) el.append(acciones);

  if (t.relacionados.length) {
    el.append(h('div', { class: 'etiqueta', style: { marginTop: '14px' } }, 'Términos relacionados'));
    el.append(h('div', { class: 'relacionados' }, t.relacionados.map((rid) => {
      const r = buscarTermino(lista, rid);
      return h('button', { class: 'chip chip-vector', type: 'button', onclick: () => alRelacionado(r ? r.id : rid) }, r ? r.nombre : rid);
    })));
  }
  return el;
}

// ------------------------------------------------------------------ cajón lateral
const historial = [];

/**
 * Abre el cajón lateral del glosario en el término `id`.
 * @param {string} id
 */
export async function abrirCajon(id) {
  const cajon = document.getElementById('cajon-glosario');
  const velo = document.getElementById('cajon-velo');
  const cuerpo = document.getElementById('cajon-cuerpo');
  if (!cajon || !cuerpo) return;
  cajon.classList.add('abierto');
  cajon.setAttribute('aria-hidden', 'false');
  velo?.classList.add('abierto');
  cargando(cuerpo, 'Buscando en el glosario…');
  const lista = await cargarGlosario();
  const t = buscarTermino(lista, id);
  vaciar(cuerpo);
  if (historial.length) {
    cuerpo.append(h('button', { class: 'btn btn-chico btn-fantasma', style: { marginBottom: '10px' }, onclick: () => { historial.pop(); const prev = historial.pop(); if (prev) abrirCajon(prev); } }, '← Atrás'));
  }
  if (!t) {
    cuerpo.append(h('div', { class: 'caja-aviso' },
      h('strong', {}, `"${id}" `), lista.length ? 'todavía no está en el glosario.' : 'El glosario todavía se está escribiendo (datos/glosario.json no existe o está vacío).'),
    h('p', { style: { marginTop: '12px' } }, h('a', { href: `#glosario?q=${encodeURIComponent(id)}`, onclick: () => cerrarCajon() }, 'Buscar en el glosario completo →')));
  } else {
    if (historial[historial.length - 1] !== t.id) historial.push(t.id);
    cuerpo.append(renderTermino(t, { lista }));
  }
  document.getElementById('cajon-cerrar')?.focus();
}

/** Cierra el cajón lateral. */
export function cerrarCajon() {
  const cajon = document.getElementById('cajon-glosario');
  cajon?.classList.remove('abierto');
  cajon?.setAttribute('aria-hidden', 'true');
  document.getElementById('cajon-velo')?.classList.remove('abierto');
  historial.length = 0;
}

// ------------------------------------------------------------------ página completa

export default {
  id: 'glosario',
  titulo: 'Glosario',
  icono: '❖',

  async montar(contenedor, ctx) {
    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '❖'), 'Glosario'),
        h('p', { class: 'subtitulo' }, 'Cada palabra técnica del curso explicada en 4 capas: en una frase → analogía → ¿de dónde sale? → profundizar (con la matemática resuelta y el código). Empieza por la primera y baja solo si quieres más.')),
      h('span', { class: 'etiqueta-nivel' }, 'Todos los niveles')));

    const buscador = h('input', { type: 'search', placeholder: 'Buscar: coseno, token, chunk…', 'aria-label': 'Buscar término', value: ctx.params.q || '', style: { flex: '1', minWidth: '220px' } });
    const selNivel = h('select', { 'aria-label': 'Filtrar por nivel' }, h('option', { value: '' }, 'Todos los niveles'),
      NIVELES.map((n) => h('option', { value: String(n.n) }, `Nivel ${n.n} · ${n.titulo}`)));
    const selCat = h('select', { 'aria-label': 'Filtrar por categoría' }, h('option', { value: '' }, 'Todas las categorías'));
    const contador = h('span', { class: 'etiqueta' });
    const controles = h('div', { class: 'panel' }, h('div', { class: 'panel-cuerpo fila' }, buscador, selNivel, selCat, contador));
    const lista = h('div', { class: 'glosario-lista' });
    contenedor.append(controles, lista);

    cargando(lista, 'Cargando glosario…');
    const terminos = await cargarGlosario(true);
    if (ctx.senal.aborted) return;
    const categorias = [...new Set(terminos.map((t) => t.categoria))].sort((a, b) => a.localeCompare(b, 'es'));
    categorias.forEach((c) => selCat.append(h('option', { value: c }, c)));

    function pintar() {
      const q = normalizarId(buscador.value).replace(/_/g, ' ').trim();
      const nv = selNivel.value;
      const cat = selCat.value;
      const filtrados = terminos.filter((t) => {
        if (nv !== '' && String(t.nivel) !== nv) return false;
        if (cat && t.categoria !== cat) return false;
        if (!q) return true;
        const pajar = normalizarId([t.nombre, t.id, t.frase, ...t.alias].join(' ')).replace(/_/g, ' ');
        return pajar.includes(q);
      }).sort((a, b) => a.nombre.localeCompare(b.nombre, 'es'));
      contador.textContent = `${filtrados.length} de ${terminos.length} términos`;
      vaciar(lista);
      if (!terminos.length) {
        lista.append(h('div', { class: 'panel vacio', style: { gridColumn: '1 / -1' } },
          h('p', {}, 'El glosario todavía se está escribiendo.'),
          h('p', { class: 'secundario' }, 'Cuando exista datos/glosario.json, aparecerá aquí sin reiniciar nada. Recarga la página en un rato.')));
        return;
      }
      if (!filtrados.length) {
        lista.append(h('div', { class: 'vacio', style: { gridColumn: '1 / -1' } }, 'Ningún término coincide. Prueba con otra palabra o quita los filtros.'));
        return;
      }
      let letra = '';
      for (const t of filtrados) {
        const l = t.nombre[0].toUpperCase().normalize('NFD')[0];
        if (l !== letra && !q) { letra = l; lista.append(h('div', { class: 'glosario-letra' }, letra)); }
        const tarjeta = h('div', { class: 'panel glosario-tarjeta', id: `t-${t.id}` }, renderTermino(t, { abrirPrimera: true, lista: terminos, alRelacionado: (rid) => irA(rid) }));
        lista.append(tarjeta);
      }
    }
    function irA(id) {
      const t = buscarTermino(terminos, id);
      if (!t) return abrirCajon(id);
      buscador.value = '';
      selNivel.value = '';
      selCat.value = '';
      pintar();
      const el = document.getElementById(`t-${t.id}`);
      el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      el?.animate?.([{ boxShadow: `0 0 0 2px ${COLORES.consulta}` }, { boxShadow: '0 0 0 0 transparent' }], { duration: 1600 });
    }
    buscador.addEventListener('input', pintar);
    selNivel.addEventListener('change', pintar);
    selCat.addEventListener('change', pintar);
    pintar();
    if (ctx.params.t) ctx.temporizador(() => irA(ctx.params.t), 80);  // después del scroll al inicio que hace el router
  },

  alCambiarParams(params) {
    if (params.t) abrirCajon(params.t);
  },

  desmontar() {
  },
};

