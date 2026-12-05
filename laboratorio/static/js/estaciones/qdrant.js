/**
 * Estación #qdrant — DENTRO DE QDRANT.
 *
 * 01 · La colección como una tabla (paginada; clic → detalle).
 * 02 · Detalle de un punto: payload JSON + los 1024 números.
 * 03 · Filtrar por payload: la petición REST real (ANTES) → qué hace Qdrant (MEDIO) → la respuesta (DESPUÉS).
 * 04 · Insertar y borrar en vivo en lab_experimentos (upsert, contador, predicción del id estable).
 * 05 · La colección por dentro + enlace al panel oficial de Qdrant.
 * 06 · ¿Cómo encuentra rápido? HNSW de juguete vs fuerza bruta, lado a lado, recall vs velocidad, M y ef_construct.
 * 07 · Si cambias la métrica → pasa esto.  08 · Exacta vs aproximada cuando N crece.
 * 🔎 09 · group_by.  10 · recomendación.  11 · actualizar un documento sin dejar basura.
 *
 * Submódulos (laboratorio/static/js/estaciones/qdrant/):
 *   juguete.js (HNSW e IVF de juguete) · filtros.js (03·B–E) · insercion.js (04·B) · ficha.js (05·B–E)
 *   hnsw_extra.js (06·B–E) · paneles.js (07–11) · util.js
 *
 * Endpoints propios: /api/qdrant_vista/{colecciones, puntos, punto, insertar, borrar, vaciar} (laboratorio/api/qdrant_vista.py)
 * y /api/qdrant_extra/* (laboratorio/api/qdrant_extra.py: experimentos con colecciones lab_qdrant_*).
 * Todo lo que toca Qdrant pasa por su API REST real y el servidor devuelve cada petición/respuesta en `registros`.
 */
import { get, post } from '../api.js';
import {
  COLORES, alfa, antesMedioDespues, barcodeVector, barras, cargando, chip, colorFuente, conGlosario, crearLienzo,
  deslizador, esperar, experimento, formatear, h, heatmapVector, lectura, leyenda, movimientoReducido, mostrarError,
  panel, segmentado, tuberia, vaciar,
} from '../componentes.js';
import { cargarCss, idCorto, jsonVista, listaRegistros, miniBarcode, registroRest } from './_rest-vista.js';
import { extrasFicha } from './qdrant/ficha.js';
import { extrasFiltro } from './qdrant/filtros.js';
import { extrasHnsw } from './qdrant/hnsw_extra.js';
import { extrasInsertar } from './qdrant/insercion.js';
import { buscarFuerzaBruta, buscarHnsw, crearMundo, distancia, medirHnsw, mulberry32 } from './qdrant/juguete.js';
import { panelesNuevos } from './qdrant/paneles.js';

let limpiezas = [];

const LAB = 'lab_nebula';
const EXP = 'lab_experimentos';
const recorta = (s, n) => { const t = String(s ?? '').replace(/\s+/g, ' ').trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };

// ------------------------------------------------------------------ estado compartido por los paneles
function crearEstado() {
  return {
    info: null,               // /colecciones
    coleccion: LAB,
    fuente: '',
    limite: 10,
    offsets: [null],
    pagina: 0,
    ultima: null,             // última respuesta de /puntos
    seleccion: null,          // id seleccionado
    resaltarId: null,         // fila recién insertada
    oyentes: { tabla: [], detalle: [], peticion: [], info: [] },
  };
}

function emitir(st, evento, dato) { st.oyentes[evento].forEach((fn) => fn(dato)); }

function infoDe(st, nombre) { return st.info?.colecciones.find((c) => c.nombre === nombre) || null; }

async function cargarInfo(st, ctx) {
  st.info = await get('/api/qdrant_vista/colecciones', { senal: ctx.senal });
  emitir(st, 'info', st.info);
  return st.info;
}

async function cargarPagina(st, ctx) {
  const r = await post('/api/qdrant_vista/puntos', {
    coleccion: st.coleccion, limite: st.limite, offset: st.offsets[st.pagina], fuente: st.fuente || null,
  }, { senal: ctx.senal });
  st.ultima = r;
  emitir(st, 'tabla', r);
  emitir(st, 'peticion', r);
  return r;
}

function colorDeFuente(st, fuente) {
  const fuentes = infoDe(st, LAB)?.fuentes || [];
  return colorFuente(fuente, fuentes);
}

// ------------------------------------------------------------------ 01 · tabla
function panelTabla(rejilla, st, ctx) {
  const p = panel({
    numero: 1, titulo: 'La colección como una tabla', clase: 'col-8',
    queVes: 'Lo que hay guardado en [[qdrant|Qdrant]], fila a fila. Cada fila es un [[punto]]: un **id**, un **vector** de 1024 números (el mini código de barras) y un [[payload]] con el texto y de dónde viene. Haz clic en una fila para verla entera.',
    ayuda: 'Una [[coleccion|colección]] es como una tabla de una base de datos, pero cada fila trae un [[vector]]. **lab_nebula** son los 40 [[chunk|trozos]] de Nébula Café que usan todas las estaciones (solo lectura). **lab_experimentos** es tu caja de pruebas: lo que guardas en "Del texto al vector" o insertas aquí abajo. Qdrant entrega las filas por páginas, ordenadas por id (por eso parecen desordenadas).',
  });
  rejilla.append(p);
  const selColeccion = segmentado(null, [{ valor: LAB, texto: 'lab_nebula' }, { valor: EXP, texto: 'lab_experimentos' }], {
    valor: st.coleccion, etiqueta: 'Colección',
    alCambiar: (v) => { st.coleccion = v; st.fuente = ''; st.offsets = [null]; st.pagina = 0; recargar(); },
  });
  const selFuente = h('select', { 'aria-label': 'Filtrar por fuente', class: 'qd-select' });
  selFuente.onchange = () => { st.fuente = selFuente.value; st.offsets = [null]; st.pagina = 0; recargar(); };
  const btnAnt = h('button', { class: 'btn btn-chico', title: 'Página anterior' }, '◀ Anterior');
  const btnSig = h('button', { class: 'btn btn-chico', title: 'Página siguiente' }, 'Siguiente ▶');
  const rango = h('span', { class: 'mono secundario qd-rango' }, '');
  p.cuerpo.append(h('div', { class: 'fila-entre qd-barra' },
    h('div', { class: 'fila' }, h('span', { class: 'etiqueta' }, 'colección'), selColeccion.el, h('span', { class: 'etiqueta' }, 'filtro'), selFuente),
    h('div', { class: 'fila' }, rango, btnAnt, btnSig)));
  p.cuerpo.append(h('div', { class: 'qd-anatomia' },
    h('span', { class: 'etiqueta' }, 'ANATOMÍA DE UN PUNTO:'),
    h('span', { class: 'qd-anat id' }, 'id'), '+', h('span', { class: 'qd-anat vec' }, 'vector (1024 números)'), '+', h('span', { class: 'qd-anat pay' }, 'payload (JSON: texto, fuente…)')));
  const cuerpoTabla = h('div', { class: 'qd-tabla-cont' });
  p.cuerpo.append(cuerpoTabla);
  p.cuerpo.append(lectura('mini código de barras = las primeras 128 de las 1024 dimensiones del vector · clic en una fila = detalle completo'));

  btnAnt.onclick = () => { if (st.pagina > 0) { st.pagina--; recargar(); } };
  btnSig.onclick = () => { if (st.ultima?.siguiente != null) { st.offsets[st.pagina + 1] = st.ultima.siguiente; st.pagina++; recargar(); } };

  function pintarFuentes() {
    const fuentes = infoDe(st, st.coleccion)?.fuentes || [];
    vaciar(selFuente).append(h('option', { value: '' }, 'todas las fuentes'), ...fuentes.map((f) => h('option', { value: f }, `fuente = ${f}`)));
    selFuente.value = fuentes.includes(st.fuente) ? st.fuente : '';
  }
  function pintarSegmentos() {
    const [b1, b2] = selColeccion.el.children;
    const i1 = infoDe(st, LAB);
    const i2 = infoDe(st, EXP);
    b1.textContent = `lab_nebula · ${i1?.existe ? i1.puntos : '—'}`;
    b2.textContent = `lab_experimentos · ${i2?.existe ? i2.puntos : 0}`;
    b1.dataset.tip = 'Los 40 trozos de Nébula Café (solo lectura)';
    b2.dataset.tip = 'Tu caja de pruebas: aquí puedes insertar y borrar';
    selColeccion.poner(st.coleccion);
  }
  st.oyentes.info.push(() => { pintarSegmentos(); pintarFuentes(); });

  async function recargar() {
    pintarSegmentos();
    pintarFuentes();
    p.ponerEstado('vivo');
    cargando(cuerpoTabla, 'Pidiendo una página a Qdrant…');
    try {
      await cargarPagina(st, ctx);
      p.ponerEstado(null);
    } catch (e) {
      if (e.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(cuerpoTabla, e, { reintentar: recargar });
    }
  }
  st.recargarTabla = recargar;

  st.oyentes.tabla.push((r) => {
    vaciar(cuerpoTabla);
    const desde = st.pagina * st.limite;
    rango.textContent = r.total ? `${desde + 1}–${desde + r.filas.length} de ${r.total}${r.filtro ? ` (filtrados de ${r.total_coleccion})` : ''}` : '0 puntos';
    btnAnt.disabled = st.pagina === 0;
    btnSig.disabled = r.siguiente == null;
    if (!r.existe || !r.filas.length) {
      cuerpoTabla.append(h('div', { class: 'vacio' }, st.coleccion === EXP
        ? conGlosario('Tu colección **lab_experimentos** está vacía. Inserta un texto en el panel 04 o guarda uno en la estación "Del texto al vector".')
        : 'No hay puntos que cumplan el filtro.'));
      return;
    }
    const esExp = st.coleccion === EXP;
    const tbody = h('tbody');
    r.filas.forEach((f, i) => {
      const tr = h('tr', {
        class: `qd-fila ${st.seleccion === f.id ? 'sel' : ''} ${st.resaltarId === f.id ? 'nueva' : ''}`, tabindex: 0,
        onclick: () => seleccionar(f.id),
        onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); seleccionar(f.id); } },
      },
      h('td', { class: 'num secundario' }, String(desde + i + 1)),
      h('td', { class: 'mono qd-id', 'data-tip': `id completo:\n${f.id}` }, idCorto(f.id)),
      h('td', {}, h('span', { class: 'qd-fuente' }, h('span', { class: 'qd-punto', style: { background: colorDeFuente(st, f.fuente) } }), f.fuente)),
      h('td', { class: 'secundario qd-seccion' }, esExp ? `${f.origen || '—'}${f.creado ? ` · ${f.creado.slice(11, 16)}` : ''}` : recorta(f.seccion, 26)),
      h('td', { class: 'qd-texto', 'data-tip': recorta(f.texto, 400) }, recorta(f.texto.replace(/^.*? — .*?\n/, ''), 70)),
      h('td', {}, miniBarcode(f.mini, { ancho: 110, alto: 20 })),
      esExp ? h('td', {}, h('button', {
        class: 'btn btn-chico btn-peligro', title: 'Borrar este punto', 'aria-label': 'Borrar este punto',
        onclick: (e) => { e.stopPropagation(); st.borrar?.(f.id, f.texto); },
      }, '🗑')) : null);
      tbody.append(tr);
    });
    cuerpoTabla.append(h('div', { class: 'tabla-envoltura' }, h('table', { class: 'tabla qd-tabla' },
      h('thead', {}, h('tr', {}, h('th', {}, '#'), h('th', {}, 'id'), h('th', {}, 'fuente'), h('th', {}, esExp ? 'origen · hora' : 'sección'),
        h('th', {}, 'texto (inicio)'), h('th', {}, 'vector'), esExp ? h('th', {}, '') : null)), tbody)));
    if (st.resaltarId) setTimeout(() => { st.resaltarId = null; }, 2500);
  });

  function seleccionar(id) {
    st.seleccion = id;
    cuerpoTabla.querySelectorAll('.qd-fila').forEach((tr) => tr.classList.toggle('sel', tr.querySelector('.qd-id')?.dataset.tip.endsWith(id)));
    emitir(st, 'detalle', id);
  }
  st.seleccionar = seleccionar;
  return { recargar };
}

// ------------------------------------------------------------------ 02 · detalle
function panelDetalle(rejilla, st, ctx) {
  const p = panel({
    numero: 2, titulo: 'Detalle del punto', clase: 'col-4',
    queVes: 'Un [[punto]] completo, tal como lo devuelve Qdrant: su [[payload]] en [[json|JSON]] y los 1024 números de su [[vector]].',
  });
  rejilla.append(p);
  let destruir = [];
  const vacio = () => { destruir.forEach((f) => f()); destruir = []; vaciar(p.cuerpo).append(h('div', { class: 'vacio' }, '← Haz clic en una fila de la tabla para ver aquí el punto entero.')); };
  vacio();
  st.limpiarDetalle = vacio;
  let turno = 0;
  st.oyentes.detalle.push(async (id) => {
    const mio = ++turno;
    destruir.forEach((f) => f()); destruir = [];
    cargando(p.cuerpo, 'GET al punto…');
    p.ponerEstado('vivo');
    let r;
    try {
      r = await get(`/api/qdrant_vista/punto?coleccion=${encodeURIComponent(st.coleccion)}&id=${encodeURIComponent(id)}`, { senal: ctx.senal });
    } catch (e) {
      if (e.name === 'AbortError' || mio !== turno) return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(p.cuerpo, e);
      return;
    }
    if (mio !== turno) return;
    p.ponerEstado(null);
    vaciar(p.cuerpo);
    p.cuerpo.append(
      h('div', { class: 'qd-det-sec' }, h('span', { class: 'qd-anat id' }, 'id'), h('code', { class: 'qd-det-id' }, r.id)),
      h('div', { class: 'qd-det-sec' }, h('span', { class: 'qd-anat pay' }, 'payload'), jsonVista(r.payload, { maxAlto: '220px', clase: 'qd-json-payload' })),
      h('div', { class: 'qd-det-sec' }, h('span', { class: 'qd-anat vec' }, `vector · ${r.dimensiones} números`)));
    const vecCont = h('div', { class: 'pila', style: { gap: '6px' } });
    p.cuerpo.append(vecCont);
    destruir.push(barcodeVector(vecCont, r.vector, { alto: 70, lectura: false }).destruir);
    destruir.push(heatmapVector(vecCont, r.vector, { tamanoMax: 220, lectura: 'el mismo vector en 32 × 32 · pasa el ratón para ver cada número' }).destruir);
    p.cuerpo.append(h('div', { class: 'fila', style: { marginTop: '6px' } },
      chip(`norma ${formatear(r.norma, 3)}`, 'vector'), chip(`primeros: ${r.vector.slice(0, 3).map((x) => formatear(x, 3)).join(', ')}…`)));
    p.cuerpo.append(h('details', { class: 'qd-detalles' }, h('summary', {}, 'Ver la petición real (GET)'), registroRest(r.registro)));
    if (st.coleccion === EXP) {
      p.cuerpo.append(h('button', { class: 'btn btn-peligro', style: { marginTop: '8px' }, onclick: () => st.borrar?.(r.id, r.payload.texto) }, '🗑 Borrar este punto'));
    }
  });
}

// ------------------------------------------------------------------ 03 · filtrar por payload
function panelPeticion(rejilla, st, ctx) {
  const p = panel({
    numero: 3, titulo: 'Filtrar por payload: la petición real', acento: 'consulta', clase: 'col-12',
    queVes: 'Cada vez que la tabla pide una página, viaja esta petición a la API REST de Qdrant. Elige una fuente para añadir un [[filtro]] sobre el [[payload]]: verás la petición **antes**, lo que hace Qdrant **en medio** y la respuesta **después**.',
    ayuda: 'Es una petición [[api-endpoint|HTTP]] de verdad (`POST /collections/<colección>/points/scroll`) con un cuerpo en [[json|JSON]]. El filtro `{"must": [{"key": "fuente", "match": {"value": "menu.md"}}]}` se lee: "deben cumplir que la clave "fuente" valga "menu.md"". Los mismos filtros sirven al **buscar** por vector: así limitas una búsqueda a un documento. Puedes copiar la petición como `curl` y ejecutarla tú mismo en una terminal.',
  });
  rejilla.append(p);
  const chips = h('div', { class: 'fila qd-chips-fuente' });
  const zona = h('div');
  p.cuerpo.append(h('div', { class: 'fila' }, h('span', { class: 'etiqueta' }, 'filtrar por fuente:'), chips), zona);
  cargando(zona, 'Esperando la primera petición…');

  function pintarChips() {
    const fuentes = infoDe(st, st.coleccion)?.fuentes || [];
    vaciar(chips).append(
      h('button', { class: `btn btn-chico ${!st.fuente ? 'activo' : ''}`, onclick: () => aplicar('') }, 'sin filtro'),
      ...fuentes.map((f) => h('button', { class: `btn btn-chico ${st.fuente === f ? 'activo' : ''}`, onclick: () => aplicar(f) },
        h('span', { class: 'qd-punto', style: { background: colorDeFuente(st, f) } }), f)));
  }
  function aplicar(f) { st.fuente = f; st.offsets = [null]; st.pagina = 0; st.recargarTabla?.(); }
  st.oyentes.info.push(pintarChips);

  st.oyentes.peticion.push((r) => {
    pintarChips();
    vaciar(zona);
    if (!r.existe) { zona.append(h('div', { class: 'vacio' }, 'La colección todavía no existe: no hay petición que mostrar.')); return; }
    const [scroll, count] = r.registros;
    const filtro = r.filtro;
    const amd = antesMedioDespues(zona, { etiquetas: ['ANTES · la petición que envías', 'LO DEL MEDIO · qué hace Qdrant', 'DESPUÉS · lo que te devuelve'] });
    const curl = `curl -X ${scroll.metodo} "${scroll.url}" -H "Content-Type: application/json" -d '${JSON.stringify(scroll.cuerpo)}'`;
    const btnCopiar = h('button', {
      class: 'btn btn-chico btn-fantasma',
      onclick: async () => { try { await navigator.clipboard.writeText(curl); ctx.toast('Petición copiada como curl', { tipo: 'ok' }); } catch { ctx.toast('No pude copiar al portapapeles', { tipo: 'aviso' }); } },
    }, '⧉ Copiar como curl');
    amd.antes.append(
      h('div', { class: 'rv-cab' }, h('span', { class: `rv-metodo rv-${scroll.metodo.toLowerCase()}` }, scroll.metodo), h('span', { class: 'rv-url' }, scroll.url)),
      jsonVista(scroll.cuerpo, { resaltar: ['filter'], maxAlto: '300px' }),
      h('div', { class: 'fila', style: { marginTop: '6px' } }, btnCopiar));
    const total = r.total_coleccion;
    const pasan = r.total;
    if (filtro) {
      const valor = filtro.must[0].match.value;
      amd.medio.append(
        h('p', {}, conGlosario(`Qdrant mira el [[payload]] de cada uno de los **${total}** puntos y se pregunta: ¿su \`fuente\` es \`"${valor}"\`? Solo los que dicen que sí pasan.`)),
        h('div', { class: 'qd-embudo' }, h('div', { class: 'qd-embudo-a' }, `${total} puntos`), h('div', { class: 'qd-embudo-f' }, `fuente = "${valor}"`), h('div', { class: 'qd-embudo-b' }, `${pasan} pasan`)));
      barras(amd.medio, [
        { etiqueta: 'en la colección', valor: total, color: COLORES.texto2 },
        { etiqueta: 'cumplen el filtro', valor: pasan, color: COLORES.top },
      ], { max: total, formato: (v) => String(v), lectura: 'el filtro descarta puntos antes de devolverlos' });
    } else {
      amd.medio.append(
        h('p', {}, conGlosario(`Sin [[filtro]]: Qdrant recorre la colección por orden de id y ${total <= st.limite ? `te los da todos (son **${total}**).` : `te da los primeros **${st.limite}** de ${total}.`} Para la página siguiente le pasas el \`offset\` que te devolvió (\`next_page_offset\`).`)),
        h('div', { class: 'caja-aviso' }, '👉 Pulsa una fuente de arriba (por ejemplo menu.md) y mira cómo cambia la petición: aparece "filter" en ámbar.'));
    }
    amd.medio.append(h('div', { class: 'qd-mini-reg' }, h('span', { class: 'etiqueta' }, 'y para saber el total, otra petición:'),
      h('div', { class: 'rv-cab' }, h('span', { class: 'rv-metodo rv-post' }, 'POST'), h('span', { class: 'rv-url' }, count.url.replace(/^https?:\/\/[^/]+/, '')), h('span', { class: 'rv-ms' }, `→ count = ${pasan} · ${count.ms} ms`))));
    amd.despues.append(
      h('div', { class: 'rv-cab' }, h('span', { class: `rv-estado ${scroll.estado < 400 ? 'ok' : 'mal'}` }, `${scroll.estado} OK`), h('span', { class: 'rv-ms' }, `${scroll.ms} ms · ${r.filas.length} puntos en esta página`)),
      jsonVista(scroll.respuesta, { maxAlto: '300px' }),
      lectura('los vectores vienen recortados para que se lean ("… 1020 números más")'));
  });
  extrasFiltro(p.cuerpo, p, ctx);
}

// ------------------------------------------------------------------ 04 · insertar / borrar
function panelInsertar(rejilla, st, ctx) {
  const p = panel({
    numero: 4, titulo: 'Insertar y borrar en vivo', acento: 'top', clase: 'col-7',
    queVes: 'Escribe un texto propio y mételo en tu colección **lab_experimentos**. Verás el [[embedding]], la petición de guardado (upsert), la respuesta de Qdrant y el contador de [[punto|puntos]] subiendo. Desde la tabla o el detalle puedes borrar tus puntos.',
    ayuda: '**Upsert** = "update + insert": si el id no existe, inserta; si ya existe, sobrescribe. El id aquí sale del propio texto ([[id-estable]]), así que guardar el mismo texto dos veces no duplica filas. lab_nebula no se toca: es de solo lectura porque la usan las demás estaciones.',
  });
  rejilla.append(p);
  const texto = h('textarea', { rows: 2, maxlength: 2000, placeholder: 'Escribe una frase propia, por ejemplo: "Los martes hay 2x1 en capuchinos"', 'aria-label': 'Texto a insertar' });
  const fuente = h('input', { type: 'text', value: 'mis_textos', maxlength: 60, 'aria-label': 'Fuente (payload)', class: 'qd-fuente-input' });
  const btn = h('button', { class: 'btn btn-primario' }, '⬆ Insertar (upsert)');
  const contN = h('b', { class: 'qd-contador-n' }, '—');
  const contNota = h('span', { class: 'secundario qd-contador-nota' }, '');
  const btnVaciar = h('button', { class: 'btn btn-chico btn-peligro', title: 'Borra la colección lab_experimentos entera' }, 'Vaciar mi colección');
  p.cuerpo.append(h('div', { class: 'qd-insertar' },
    h('div', { class: 'pila', style: { gap: '6px' } }, texto,
      h('div', { class: 'fila' }, h('span', { class: 'etiqueta' }, 'payload.fuente'), fuente, btn)),
    h('div', { class: 'qd-contador' }, h('span', { class: 'etiqueta' }, 'PUNTOS EN lab_experimentos'), contN, contNota, btnVaciar)));
  const tub = tuberia(p.cuerpo, [
    { id: 'embed', titulo: 'Embedding', icono: '◈', color: COLORES.vector, detalle: 'bge-m3 convierte tu texto en un [[vector]] de 1024 números.' },
    { id: 'upsert', titulo: 'PUT upsert', icono: '⬆', color: COLORES.top, detalle: 'Se envía a Qdrant: id + vector + [[payload]].' },
    { id: 'respuesta', titulo: 'Qdrant responde', icono: '✉', color: COLORES.top, detalle: 'Con `?wait=true` Qdrant contesta cuando el punto ya está guardado: `"status": "completed"`.' },
    { id: 'contador', titulo: 'Contador', icono: '#', color: COLORES.top, detalle: 'Se cuentan los puntos otra vez (POST …/points/count).' },
  ]);
  const regs = h('div', { class: 'qd-regs' });
  p.cuerpo.append(h('div', { class: 'etiqueta', style: { margin: '10px 0 6px' } }, 'TODAS LAS PETICIONES REALES DE LA ÚLTIMA OPERACIÓN'), regs);
  regs.append(h('div', { class: 'secundario', style: { fontSize: '13px' } }, 'Aún no has hecho nada. Inserta un texto y aquí verás cada petición con su respuesta.'));

  const notaReg = (r) => {
    if (r.url.endsWith('/exists')) return '¿existe la colección?';
    if (r.metodo === 'PUT' && /\/collections\/[^/]+$/.test(r.url.replace(/\?.*$/, ''))) return 'crear la colección (1024 dims, coseno)';
    if (r.url.includes('/points/count')) return `contar → ${r.respuesta?.result?.count ?? '?'}`;
    if (r.metodo === 'PUT') return 'el upsert (guardar)';
    if (r.url.includes('/points/delete')) return 'borrar';
    if (r.metodo === 'DELETE') return 'borrar la colección entera';
    return '';
  };
  const pintarRegs = (registros, clave) => {
    vaciar(regs).append(listaRegistros(registros, { abrir: (r) => clave(r), nota: notaReg }));
  };
  function ponerContador(n, nota = '', salto = false) {
    contN.textContent = String(n);
    contNota.textContent = nota;
    if (salto) { contN.classList.remove('qd-salta'); void contN.offsetWidth; contN.classList.add('qd-salta'); }
  }
  st.oyentes.info.push((info) => { const i = info.colecciones.find((c) => c.nombre === EXP); ponerContador(i?.existe ? i.puntos : 0, contNota.textContent); });

  async function animarContador(a, b) {
    if (a === b || movimientoReducido()) { ponerContador(b, '', a !== b); return; }
    const paso = a < b ? 1 : -1;
    for (let n = a; n !== b; n += paso) { ponerContador(n); await esperar(140).catch(() => {}); }
    ponerContador(b, '', true);
  }

  async function insertar(t, f, { silencioso = false } = {}) {
    btn.disabled = true;
    p.ponerEstado('vivo');
    tub.reiniciar();
    tub.activar('embed');
    try {
      const r = await post('/api/qdrant_vista/insertar', { texto: t, fuente: f }, { senal: ctx.senal });
      const put = r.registros.find((x) => x.metodo === 'PUT' && x.url.includes('/points'));
      tub.completar('embed', `${r.ms_embed} ms`);
      tub.activar('upsert');
      await esperar(movimientoReducido() ? 0 : 450, ctx.senal);
      tub.completar('upsert', `${put?.ms ?? '?'} ms`);
      tub.activar('respuesta');
      await esperar(movimientoReducido() ? 0 : 450, ctx.senal);
      tub.completar('respuesta', put?.respuesta?.result?.status || 'ok');
      tub.activar('contador');
      await animarContador(r.conteo_antes, r.conteo_despues);
      contNota.textContent = r.nuevo ? `${r.conteo_antes} → ${r.conteo_despues}: fila nueva` : `${r.conteo_antes} → ${r.conteo_despues}: mismo id, se sobrescribió`;
      tub.completar('contador', r.nuevo ? `${r.conteo_antes} → ${r.conteo_despues}` : 'sin cambio');
      pintarRegs(r.registros, (x) => x === put);
      p.ponerEstado('GUARDADO', 'ok');
      if (!silencioso) {
        await cargarInfo(st, ctx);
        st.coleccion = EXP; st.fuente = ''; st.offsets = [null]; st.pagina = 0; st.resaltarId = r.id;
        await st.recargarTabla?.();
        st.seleccionar?.(r.id);
      }
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { tub.error('embed', 'falló'); p.ponerEstado('ERROR', 'error'); ctx.toast(e.message, { tipo: 'error' }); }
      throw e;
    } finally {
      btn.disabled = false;
    }
  }
  btn.onclick = () => {
    const t = texto.value.trim();
    if (!t) { ctx.toast('Escribe un texto primero.', { tipo: 'aviso' }); texto.focus(); return; }
    insertar(t, fuente.value.trim() || 'mis_textos').catch(() => {});
  };

  st.borrar = async (id, txt) => {
    if (!window.confirm(`¿Borrar este punto de lab_experimentos?\n\n"${recorta(txt, 80)}"\n\nNo se puede deshacer (pero puedes volver a insertarlo).`)) return;
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/qdrant_vista/borrar', { id }, { senal: ctx.senal });
      tub.reiniciar();
      pintarRegs(r.registros, (x) => x.url.includes('/delete'));
      await animarContador(r.conteo_antes, r.conteo_despues);
      contNota.textContent = `${r.conteo_antes} → ${r.conteo_despues}: punto borrado`;
      p.ponerEstado('BORRADO', 'ok');
      ctx.toast('Punto borrado de lab_experimentos', { tipo: 'ok' });
      st.seleccion = null;
      st.limpiarDetalle?.();
      await cargarInfo(st, ctx);
      st.coleccion = EXP;
      if (st.pagina > 0 && st.ultima?.filas.length === 1) st.pagina--;
      await st.recargarTabla?.();
    } catch (e) {
      if (e.name !== 'AbortError') p.ponerEstado('ERROR', 'error');
    }
  };

  btnVaciar.onclick = async () => {
    if (!window.confirm('¿Borrar TODA tu colección lab_experimentos (todos tus puntos)?\n\nNo afecta a lab_nebula. No se puede deshacer.')) return;
    try {
      const r = await post('/api/qdrant_vista/vaciar', {}, { senal: ctx.senal });
      pintarRegs(r.registros, () => true);
      ponerContador(0, 'colección borrada', true);
      st.seleccion = null; st.limpiarDetalle?.();
      await cargarInfo(st, ctx);
      st.offsets = [null]; st.pagina = 0;
      await st.recargarTabla?.();
    } catch { /* toast ya mostrado */ }
  };

  // predicción: el mismo texto dos veces
  const expCont = h('div', { style: { marginTop: '14px' } });
  p.cuerpo.append(expCont);
  experimento(expCont, {
    siHaces: 'Insertas **exactamente el mismo texto dos veces seguidas** en lab_experimentos.',
    pregunta: '¿Qué pasa con el contador de puntos?',
    opciones: ['Sube 2: quedan dos filas iguales', 'Sube 1 y la segunda vez no cambia: mismo texto → mismo id → se sobrescribe', 'La segunda vez Qdrant da un error de "duplicado"'],
    correcta: 1,
    ejecutar: async (res) => {
      const t = `Prueba de upsert de las ${new Date().toLocaleTimeString('es')}`;
      try {
        const r1 = await insertar(t, 'prueba_upsert', { silencioso: true });
        const r2 = await insertar(t, 'prueba_upsert', { silencioso: true });
        res.append(h('table', { class: 'tabla' },
          h('thead', {}, h('tr', {}, h('th', {}, 'intento'), h('th', {}, 'id'), h('th', { class: 'num' }, 'antes'), h('th', { class: 'num' }, 'después'))),
          h('tbody', {}, [['1ª vez', r1], ['2ª vez', r2]].map(([n, r]) => h('tr', {}, h('td', {}, n), h('td', { class: 'mono' }, idCorto(r.id)), h('td', { class: 'num' }, r.conteo_antes),
            h('td', { class: 'num', style: { color: r.nuevo ? COLORES.top : COLORES.texto2 } }, r.conteo_despues))))));
        res.append(lectura(`texto insertado: "${t}" · los dos ids son iguales`));
        await cargarInfo(st, ctx);
        if (st.coleccion === EXP) await st.recargarTabla?.();
        return { r1, r2 };
      } catch (e) {
        if (e.name !== 'AbortError') mostrarError(res, e);
        return null;
      }
    },
    explicacion: (_e, _a, r) => (r
      ? `1ª vez: ${r.r1.conteo_antes} → ${r.r1.conteo_despues}. 2ª vez: ${r.r2.conteo_antes} → ${r.r2.conteo_despues}. El id se calcula a partir del texto ([[id-estable]]): mismo texto → mismo id. Un **upsert** con un id que ya existe no crea otra fila: la sobrescribe. Así puedes volver a indexar tus documentos sin llenarlos de duplicados.`
      : 'No pude comprobarlo en vivo (mira el error de arriba). La idea: mismo texto → mismo id ([[id-estable]]) → el upsert sobrescribe la fila en vez de duplicarla.'),
  });
  extrasInsertar(p.cuerpo, p, ctx);
}

// ------------------------------------------------------------------ 05 · por dentro + panel oficial
function panelOficial(rejilla, st, ctx) {
  const p = panel({
    numero: 5, titulo: 'La colección por dentro y el panel oficial', clase: 'col-5',
    queVes: 'La "ficha técnica" de cada [[coleccion|colección]] tal como la da Qdrant, y un enlace a su propio panel web para que explores por tu cuenta.',
  });
  rejilla.append(p);
  const cont = h('div', { class: 'pila' });
  p.cuerpo.append(cont);
  st.oyentes.info.push((info) => {
    vaciar(cont);
    const filas = [
      ['dimensiones', (c) => c.dimensiones, 'cuántos números tiene cada [[vector]]'],
      ['distancia', (c) => c.distancia, 'cómo se mide el parecido ([[coseno]])'],
      ['puntos', (c) => c.puntos, 'filas guardadas'],
      ['estado', (c) => c.estado, 'green = todo listo · yellow = optimizando (ver 05·B)'],
      ['segmentos', (c) => c.segmentos, 'trozos internos en disco ([[segmento|segmentos]])'],
      ['hnsw m', (c) => c.hnsw?.m, 'vecinos por punto en el grafo [[hnsw|HNSW]]'],
      ['hnsw ef_construct', (c) => c.hnsw?.ef_construct, 'cuidado al construir el grafo'],
      ['indexados con HNSW', (c) => c.vectores_indexados, 'vectores que ya están en el grafo'],
      ['umbral para indexar', (c) => c.indexing_threshold, 'a partir de cuántos vectores construye el grafo'],
    ];
    const cols = info.colecciones.filter((c) => c.existe);
    cont.append(h('div', { class: 'tabla-envoltura' }, h('table', { class: 'tabla qd-ficha' },
      h('thead', {}, h('tr', {}, h('th', {}, 'propiedad'), ...cols.map((c) => h('th', {}, c.nombre)))),
      h('tbody', {}, filas.map(([nombre, fn, tip]) => h('tr', {},
        h('td', {}, h('span', { class: 'mono' }, nombre), h('div', { class: 'secundario qd-ficha-tip' }, conGlosario(tip))),
        ...cols.map((c) => h('td', { class: 'num' }, String(fn(c) ?? '—')))))))));
    const lab = info.colecciones.find((c) => c.nombre === LAB && c.existe);
    if (lab) {
      cont.append(h('div', { class: 'caja-info' }, conGlosario(`Dato real: lab_nebula tiene **${lab.vectores_indexados}** de ${lab.puntos} vectores en el grafo [[hnsw|HNSW]]. Qdrant solo lo construye cuando una colección supera **${lab.indexing_threshold}** vectores: con tan pocos, comparar con todos ([[busqueda-exacta]]) tarda microsegundos. El panel 06 te muestra qué pasa cuando hay muchos.`)));
    }
    cont.append(h('a', { class: 'btn btn-primario qd-dashboard', href: info.dashboard, target: '_blank', rel: 'noopener' }, '↗ Abrir el panel oficial de Qdrant'));
    cont.append(h('ul', { class: 'qd-lista' },
      h('li', {}, conGlosario('**Collections** → lab_nebula → "Points": la misma tabla de arriba, con su [[payload]].')),
      h('li', {}, conGlosario('**Console**: escribe peticiones REST como las del panel 03 (pega el JSON y pruébalo).')),
      h('li', {}, conGlosario('**Visualize**: un mapa de los vectores, parecido a la estación "Mapa del significado".'))));
    const otras = info.todas.filter((c) => !c.del_laboratorio).map((c) => c.nombre);
    if (otras.length) cont.append(h('p', { class: 'secundario qd-otras' }, `Otras colecciones en tu Qdrant (de los niveles del curso; el laboratorio no las toca): ${otras.join(', ')}.`));
  });
  extrasFicha(p.cuerpo, p, ctx);
}

// ------------------------------------------------------------------ 06 · HNSW de juguete (algoritmos en qdrant/juguete.js)
/** Estado acumulado tras reproducir los k primeros eventos (idempotente: se recalcula en cada cuadro). */
function acumular(eventos, k) {
  const s = { visitados: new Set(), movimientos: [], piso: 2, actual: null, mejor: -1, n: 0, fin: false, ultimo: null };
  for (let i = 0; i < Math.min(k, eventos.length); i++) {
    const e = eventos[i];
    s.ultimo = e;
    s.n = e.n ?? s.n;
    if (e.mejor !== undefined && e.mejor >= 0) s.mejor = e.mejor;
    if (e.piso !== undefined) s.piso = e.piso;
    if (e.tipo === 'comparar') s.visitados.add(e.id);
    if (e.tipo === 'entrada') s.actual = e.id;
    if (e.tipo === 'mover') { s.movimientos.push(e); s.actual = e.hacia; }
    if (e.tipo === 'bajar') s.actual = e.id;
    if (e.tipo === 'fin') { s.fin = true; s.mejor = e.id; }
  }
  return s;
}

function panelHnsw(rejilla, st, ctx) {
  const p = panel({
    numero: 6, titulo: '¿Cómo encuentra rápido? HNSW', acento: 'consulta', clase: 'col-12',
    queVes: 'Un juguete con 80 puntos en 2D y una consulta (la estrella ámbar). A la izquierda, la [[busqueda-exacta|fuerza bruta]] compara con **todos**. A la derecha, [[hnsw|HNSW]] salta de vecino en vecino por "pisos" acercándose a la consulta y compara con muy pocos. Mira los contadores. Haz clic en un mapa para mover la consulta.',
    ayuda: 'HNSW construye un **grafo por pisos**: arriba pocos puntos con enlaces largos (para cruzar el mapa rápido), abajo todos los puntos con enlaces cortos (para afinar). La búsqueda entra por arriba, baja piso a piso y en cada uno salta al vecino más cercano a la consulta. Es una búsqueda **aproximada** ([[ann|ANN]]): casi siempre encuentra el más cercano, pero no siempre. El parámetro **ef** decide cuántos candidatos vigila abajo: más ef = más comparaciones pero más [[recall]]. Al construir, cada punto se une a **M** vecinos ([[parametro-m]]; en el piso 0 hasta 2·M) elegidos tras buscar con **ef_construct** candidatos ([[ef-construct]]). Qdrant usa este mismo algoritmo (m = 16, ef_construct = 100) cuando una colección tiene miles de vectores. En el HNSW real la probabilidad de subir de piso depende de M; aquí los pisos se fijan para que el dibujo no salte al mover M.',
  });
  rejilla.append(p);
  let M = 2;
  let efc = 16;
  let mundo = crearMundo({ M, efc });
  let q = { x: 0.62, y: 0.55 };
  let ef = 1;
  let velocidad = 1;
  let t = 0;
  let pausado = false;
  let raf = 0;
  let ultimo = 0;
  let fb;
  let hn;
  const DUR = 95;

  const btnPlay = h('button', { class: 'btn btn-icono', title: 'Reproducir / pausar', 'aria-label': 'Reproducir o pausar' }, '⏯');
  const btnRep = h('button', { class: 'btn btn-icono', title: 'Repetir esta búsqueda', 'aria-label': 'Repetir' }, '⟲');
  const btnAzar = h('button', { class: 'btn btn-chico' }, '🎲 Consulta al azar');
  const controles = h('div', { class: 'fila qd-hnsw-controles' }, btnPlay, btnRep, btnAzar, h('span', { class: 'etiqueta' }, 'velocidad'));
  segmentado(controles, [{ valor: '0.5', texto: '0.5×' }, { valor: '1', texto: '1×' }, { valor: '2', texto: '2×' }, { valor: '4', texto: '4×' }], { valor: '1', alCambiar: (v) => { velocidad = +v; } });
  const efCont = h('div', { class: 'qd-ef' });
  controles.append(efCont);
  deslizador(efCont, { etiqueta: 'ef de HNSW (candidatos que vigila)', min: 1, max: 8, paso: 1, valor: ef, alSoltar: (v) => { ef = v; recalcular(); pintarStats(); } });
  p.cuerpo.append(controles);
  // Construcción del grafo: M y ef_construct (N3.14, N3.15)
  const construir = h('div', { class: 'fila qd-hnsw-controles qx-construir' }, h('span', { class: 'etiqueta' }, 'al construir · M (vecinos por nodo)'));
  segmentado(construir, [2, 4, 8, 16].map((v) => ({ valor: String(v), texto: String(v) })), { valor: String(M), alCambiar: (v) => { M = +v; reconstruir(); } });
  construir.append(h('span', { class: 'etiqueta' }, 'ef_construct'));
  segmentado(construir, [1, 2, 4, 16, 64].map((v) => ({ valor: String(v), texto: String(v) })), { valor: String(efc), alCambiar: (v) => { efc = +v; reconstruir(); } });
  const stats = h('div', { class: 'qx-stats' });
  p.cuerpo.append(construir, stats);
  function pintarStats() {
    const r = medirHnsw(mundo, ef);
    const [e0, e1, e2] = mundo.enlacesPorPiso;
    vaciar(stats).append(
      h('span', { 'data-tip': `piso 0: ${e0} · piso 1: ${e1} · piso 2: ${e2} (enlaces de ida; cada uno es un id de 4 bytes)` }, h('b', {}, String(mundo.enlaces)), ' enlaces'),
      h('span', { 'data-tip': 'fórmula de Qdrant para el piso 0: N × m × 2 × 4 bytes' }, 'memoria ≈ ', h('b', {}, `${mundo.enlaces * 4} B`), ` (fórmula 80 × ${M} × 2 × 4 = ${80 * M * 8} B)`),
      h('span', { 'data-tip': 'distancias calculadas mientras se insertaban los 80 puntos' }, 'construir: ', h('b', {}, `${mundo.compsConstruccion.toLocaleString('es')} distancias`), ` (${mundo.msConstruccion.toFixed(1)} ms)`),
      h('span', { 'data-tip': '500 consultas al azar con el ef de arriba' }, `recall con ef = ${ef}: `, h('b', { style: { color: COLORES.top } }, `${Math.round(r.recall * 100)} %`), ` · ${r.comps.toFixed(1)} comparaciones de media`));
  }
  function reconstruir() {
    mundo = crearMundo({ M, efc });
    pintarStats();
    visto = true;
    recalcular();
  }
  leyenda(p.cuerpo, [
    { color: COLORES.consulta, etiqueta: '★ la consulta / camino recorrido' },
    { color: COLORES.vector, etiqueta: 'puntos (más brillantes = ya comparados)', forma: 'circulo' },
    { color: COLORES.top, etiqueta: 'mejor encontrado hasta ahora', forma: 'circulo' },
    { color: COLORES.error, etiqueta: 'el verdadero más cercano, si HNSW no lo encontró', forma: 'circulo' },
    { color: COLORES.texto2, etiqueta: 'anillos = puntos de los pisos de arriba', forma: 'linea' },
  ]);

  const lados = h('div', { class: 'qd-hnsw-lados' });
  p.cuerpo.append(lados);
  function crearLado(titulo, sub) {
    const cont = h('div', { class: 'qd-hnsw-lado' });
    const contador = h('b', { class: 'qd-hnsw-n' }, '0');
    const estado = h('div', { class: 'qd-hnsw-estado' }, '');
    cont.append(h('div', { class: 'fila-entre' }, h('div', {}, h('div', { class: 'qd-hnsw-tit' }, titulo), h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, sub)),
      h('div', { class: 'qd-hnsw-cont' }, h('span', { class: 'etiqueta' }, 'comparaciones'), h('span', {}, contador, h('span', { class: 'secundario' }, ' / 80')))));
    const lienzoCont = h('div', { class: 'qd-hnsw-lienzo' });
    cont.append(lienzoCont, estado);
    lados.append(cont);
    return { cont, contador, estado, lienzoCont, lienzo: null };
  }
  const L = crearLado('FUERZA BRUTA', 'compara la consulta con los 80 puntos, uno por uno');
  const R = crearLado('HNSW (simplificado)', 'entra por el piso de arriba y salta hacia la consulta');
  const pisos = h('div', { class: 'qd-pisos' });
  R.cont.append(pisos);
  const resumen = h('div', { class: 'qd-hnsw-resumen' });
  p.cuerpo.append(resumen);

  const PAD = 18;
  const aPx = (x, y, w, alto) => [PAD + x * (w - 2 * PAD), PAD + y * (alto - 2 * PAD)];
  function estrella(ctx2, x, y, r) {
    ctx2.beginPath();
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5; const rr = i % 2 ? r * 0.45 : r; ctx2.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    ctx2.closePath();
  }
  function dibujar(ctx2, w, alto, lado) {
    const res = lado === 'L' ? fb : hn;
    if (!res) return;
    const k = Math.floor(t / DUR);
    const s = acumular(res.eventos, k);
    ctx2.fillStyle = '#080c15';
    ctx2.fillRect(0, 0, w, alto);
    // aristas del piso actual (solo HNSW)
    if (lado === 'R') {
      const m = mundo.vecinos[s.piso];
      ctx2.strokeStyle = s.piso === 0 ? 'rgba(125,138,163,0.13)' : 'rgba(125,138,163,0.32)';
      ctx2.lineWidth = s.piso === 0 ? 1 : 1.3;
      const hechos = new Set();
      m.forEach((vs, id) => vs.forEach((v) => {
        const clave = id < v ? `${id}-${v}` : `${v}-${id}`;
        if (hechos.has(clave)) return;
        hechos.add(clave);
        const [x1, y1] = aPx(mundo.pts[id].x, mundo.pts[id].y, w, alto);
        const [x2, y2] = aPx(mundo.pts[v].x, mundo.pts[v].y, w, alto);
        ctx2.beginPath(); ctx2.moveTo(x1, y1); ctx2.lineTo(x2, y2); ctx2.stroke();
      }));
    }
    // camino recorrido
    ctx2.strokeStyle = COLORES.consulta;
    ctx2.lineWidth = 2.4;
    for (const mv of s.movimientos) {
      const [x1, y1] = aPx(mundo.pts[mv.desde].x, mundo.pts[mv.desde].y, w, alto);
      const [x2, y2] = aPx(mundo.pts[mv.hacia].x, mundo.pts[mv.hacia].y, w, alto);
      ctx2.beginPath(); ctx2.moveTo(x1, y1); ctx2.lineTo(x2, y2); ctx2.stroke();
      const a = Math.atan2(y2 - y1, x2 - x1);
      ctx2.beginPath(); ctx2.moveTo(x2 - 6 * Math.cos(a) - 4 * Math.sin(a), y2 - 6 * Math.sin(a) + 4 * Math.cos(a));
      ctx2.lineTo(x2, y2); ctx2.lineTo(x2 - 6 * Math.cos(a) + 4 * Math.sin(a), y2 - 6 * Math.sin(a) - 4 * Math.cos(a)); ctx2.stroke();
    }
    // comparación actual
    const [qx, qy] = aPx(q.x, q.y, w, alto);
    if (s.ultimo?.tipo === 'comparar' && !s.fin) {
      const pt = mundo.pts[s.ultimo.id];
      const [px, py] = aPx(pt.x, pt.y, w, alto);
      ctx2.strokeStyle = alfa(COLORES.consulta, 0.7);
      ctx2.lineWidth = 1;
      ctx2.setLineDash([4, 4]);
      ctx2.beginPath(); ctx2.moveTo(qx, qy); ctx2.lineTo(px, py); ctx2.stroke();
      ctx2.setLineDash([]);
    }
    // puntos
    for (const pt of mundo.pts) {
      const [px, py] = aPx(pt.x, pt.y, w, alto);
      const enPiso = lado === 'L' || pt.piso >= s.piso;
      const visto = s.visitados.has(pt.id);
      const r = lado === 'R' ? 3 + pt.piso * 1.3 : 3.5;
      ctx2.beginPath(); ctx2.arc(px, py, r, 0, Math.PI * 2);
      ctx2.fillStyle = alfa(COLORES.vector, visto ? 1 : enPiso ? 0.38 : 0.12);
      ctx2.fill();
      if (lado === 'R' && pt.piso > 0) {
        ctx2.strokeStyle = alfa('#d7dee9', enPiso ? 0.7 : 0.25);
        ctx2.lineWidth = 1;
        for (let a = 1; a <= pt.piso; a++) { ctx2.beginPath(); ctx2.arc(px, py, r + 2.5 * a, 0, Math.PI * 2); ctx2.stroke(); }
      }
    }
    // explorando
    if (lado === 'R' && s.actual != null && !s.fin) {
      const pt = mundo.pts[s.actual];
      const [px, py] = aPx(pt.x, pt.y, w, alto);
      ctx2.strokeStyle = COLORES.consulta; ctx2.lineWidth = 2;
      ctx2.beginPath(); ctx2.arc(px, py, 11, 0, Math.PI * 2); ctx2.stroke();
    }
    // mejor hasta ahora
    if (s.mejor >= 0) {
      const pt = mundo.pts[s.mejor];
      const [px, py] = aPx(pt.x, pt.y, w, alto);
      ctx2.strokeStyle = COLORES.top; ctx2.lineWidth = 2.5;
      ctx2.beginPath(); ctx2.arc(px, py, 8, 0, Math.PI * 2); ctx2.stroke();
      if (s.fin) { ctx2.strokeStyle = alfa(COLORES.top, 0.8); ctx2.lineWidth = 1.5; ctx2.beginPath(); ctx2.moveTo(qx, qy); ctx2.lineTo(px, py); ctx2.stroke(); }
    }
    // el verdadero, si HNSW falló
    if (lado === 'R' && s.fin && hn.mejor !== fb.mejor) {
      const pt = mundo.pts[fb.mejor];
      const [px, py] = aPx(pt.x, pt.y, w, alto);
      ctx2.strokeStyle = COLORES.error; ctx2.lineWidth = 2; ctx2.setLineDash([3, 3]);
      ctx2.beginPath(); ctx2.arc(px, py, 12, 0, Math.PI * 2); ctx2.stroke(); ctx2.setLineDash([]);
    }
    // consulta
    estrella(ctx2, qx, qy, 10);
    ctx2.fillStyle = COLORES.consulta; ctx2.fill();
    ctx2.strokeStyle = '#0a0e17'; ctx2.lineWidth = 1.5; ctx2.stroke();
  }

  L.lienzo = crearLienzo(L.lienzoCont, { alto: 330, dibujar: (c2, w, a) => dibujar(c2, w, a, 'L') });
  R.lienzo = crearLienzo(R.lienzoCont, { alto: 330, dibujar: (c2, w, a) => dibujar(c2, w, a, 'R') });
  limpiezas.push(() => { cancelAnimationFrame(raf); L.lienzo.destruir(); R.lienzo.destruir(); });
  [L, R].forEach((lado) => {
    lado.lienzo.canvas.style.cursor = 'crosshair';
    lado.lienzo.canvas.setAttribute('role', 'img');
    lado.lienzo.canvas.setAttribute('aria-label', 'Mapa de 80 puntos; haz clic para poner la consulta');
    lado.lienzo.canvas.addEventListener('click', (e) => {
      const r = lado.lienzo.canvas.getBoundingClientRect();
      const x = (e.clientX - r.left - PAD) / (r.width - 2 * PAD);
      const y = (e.clientY - r.top - PAD) / (r.height - 2 * PAD);
      q = { x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y)) };
      visto = true;
      recalcular();
    });
  });

  const nombresPiso = ['piso 0 · todos los puntos, enlaces cortos', 'piso 1 · algunos puntos', 'piso 2 · muy pocos, enlaces largos (entrada)'];
  function pintarTextos() {
    const kL = Math.floor(t / DUR);
    const sL = acumular(fb.eventos, kL);
    const sR = acumular(hn.eventos, kL);
    L.contador.textContent = String(sL.n);
    R.contador.textContent = String(sR.n);
    const dL = sL.mejor >= 0 ? distancia(mundo, q, sL.mejor) : null;
    L.estado.textContent = sL.fin ? `✔ Terminó: el más cercano es el punto #${fb.mejor} (distancia ${formatear(dL, 3)}) tras ${fb.comparaciones} comparaciones.` : `Comparando… mejor hasta ahora: ${sL.mejor >= 0 ? `#${sL.mejor} (${formatear(dL, 3)})` : '—'}`;
    const acierto = hn.mejor === fb.mejor;
    const textoR = {
      entrada: `Entra por el punto #${hn.eventos[0].id}, en el piso de arriba.`,
      comparar: `Piso ${sR.piso}: mide la distancia de los vecinos del punto actual a la consulta.`,
      mover: `Piso ${sR.piso}: salta al vecino que está más cerca de la consulta.`,
      bajar: `Ya no hay vecinos más cercanos en este piso → baja al piso ${sR.piso}.`,
    }[sR.ultimo?.tipo] || 'Pulsa ⏯ para empezar.';
    R.estado.textContent = sR.fin
      ? (acierto ? `✔ Terminó: encontró el mismo punto #${hn.mejor} con solo ${hn.comparaciones} comparaciones.` : `≈ Terminó con ${hn.comparaciones} comparaciones en el punto #${hn.mejor} (distancia ${formatear(distancia(mundo, q, hn.mejor), 3)}), pero el más cercano era el #${fb.mejor} (${formatear(distancia(mundo, q, fb.mejor), 3)}). Por eso es aproximado.`)
      : textoR;
    R.estado.classList.toggle('mal', sR.fin && !acierto);
    vaciar(pisos).append(...[2, 1, 0].map((l) => h('div', { class: `qd-piso ${sR.piso === l && !sR.fin ? 'activo' : ''}` },
      h('span', { class: 'mono' }, `${mundo.conteo[l]} pts`), nombresPiso[l])));
    const terminado = sL.fin && sR.fin;
    if (terminado && !resumen.dataset.listo) {
      resumen.dataset.listo = '1';
      vaciar(resumen);
      barras(resumen, [
        { etiqueta: 'fuerza bruta', valor: fb.comparaciones, color: COLORES.texto2 },
        { etiqueta: `HNSW (ef = ${ef})`, valor: hn.comparaciones, color: acierto ? COLORES.top : COLORES.consulta },
      ], { max: 80, formato: (v) => `${v} comp.`, lectura: `menos comparaciones = más rápido · aquí HNSW hizo ${Math.round((hn.comparaciones / fb.comparaciones) * 100)} % del trabajo${acierto ? ' y acertó' : ' y falló por poco'}` });
    } else if (!terminado && resumen.dataset.listo) {
      delete resumen.dataset.listo;
      vaciar(resumen);
    }
    return terminado;
  }

  function cuadro(ahora) {
    raf = 0;
    const dt = ultimo ? ahora - ultimo : 0;
    ultimo = ahora;
    if (!pausado) t += dt * velocidad;
    L.lienzo.redibujar();
    R.lienzo.redibujar();
    const terminado = pintarTextos();
    if (terminado) { pausado = true; p.ponerEstado(null); ultimo = 0; return; }
    if (!pausado && p.isConnected) raf = requestAnimationFrame(cuadro);
  }
  function arrancar() {
    pausado = false;
    ultimo = 0;
    p.ponerEstado('vivo');
    if (!raf) raf = requestAnimationFrame(cuadro);
  }
  function recalcular() {
    fb = buscarFuerzaBruta(mundo, q);
    hn = buscarHnsw(mundo, q, ef);
    t = 0;
    if (movimientoReducido()) { t = (fb.eventos.length + 1) * DUR; pausado = true; L.lienzo.redibujar(); R.lienzo.redibujar(); pintarTextos(); return; }
    if (!visto) { pausado = true; L.lienzo.redibujar(); R.lienzo.redibujar(); pintarTextos(); return; }
    arrancar();
  }
  // La animación arranca sola la primera vez que el panel se ve en pantalla.
  let visto = false;
  const observador = new IntersectionObserver((entradas) => {
    if (entradas.some((e) => e.isIntersecting) && !visto) { visto = true; observador.disconnect(); if (t === 0) arrancar(); }
  }, { threshold: 0.35 });
  observador.observe(lados);
  limpiezas.push(() => observador.disconnect());
  btnPlay.onclick = () => {
    const fin = t >= (fb.eventos.length + 1) * DUR;
    if (fin) { t = 0; arrancar(); return; }
    if (pausado) arrancar(); else { pausado = true; p.ponerEstado('PAUSA'); }
  };
  btnRep.onclick = () => { visto = true; t = 0; arrancar(); };
  btnAzar.onclick = () => { visto = true; q = { x: 0.08 + Math.random() * 0.84, y: 0.08 + Math.random() * 0.84 }; recalcular(); };

  // experimento: recall vs velocidad
  const expCont = h('div', { class: 'qd-hnsw-exp' });
  p.cuerpo.append(expCont);
  experimento(expCont, {
    siHaces: 'Lanzas **500 consultas al azar** contra los dos métodos y cuentas cuántas veces HNSW encuentra exactamente el vecino más cercano.',
    pregunta: '¿HNSW encuentra SIEMPRE el vecino más cercano?',
    opciones: ['Sí, siempre: solo que más rápido', 'Casi siempre: a veces se queda con uno muy cercano que no es el mejor', 'Nunca: solo da algo aproximado'],
    correcta: 1,
    ejecutar: async (res) => {
      const rnd = mulberry32(2024);
      const filas = [];
      for (let e = 1; e <= 8; e++) {
        let aciertos = 0;
        let comps = 0;
        const N = 500;
        for (let i = 0; i < N; i++) {
          const qq = { x: 0.04 + rnd() * 0.92, y: 0.04 + rnd() * 0.92 };
          const a = buscarFuerzaBruta(mundo, qq).mejor;
          const b = buscarHnsw(mundo, qq, e);
          if (a === b.mejor) aciertos++;
          comps += b.comparaciones;
        }
        filas.push({ ef: e, recall: aciertos / N, comps: comps / N });
      }
      const g = h('div', { class: 'qd-hnsw-tabla' });
      res.append(g);
      const c1 = h('div');
      const c2 = h('div');
      g.append(c1, c2);
      c1.append(h('div', { class: 'etiqueta' }, 'RECALL · % de veces que acierta el más cercano'));
      barras(c1, filas.map((f) => ({ etiqueta: `ef = ${f.ef}`, valor: f.recall * 100, color: f.ef === ef ? COLORES.top : alfa(COLORES.top, 0.5) })), { max: 100, formato: (v) => `${v.toFixed(0)} %`, lectura: 'más ef → acierta más veces' });
      c2.append(h('div', { class: 'etiqueta' }, 'COMPARACIONES MEDIAS (fuerza bruta = 80)'));
      barras(c2, filas.map((f) => ({ etiqueta: `ef = ${f.ef}`, valor: f.comps, color: f.ef === ef ? COLORES.consulta : alfa(COLORES.consulta, 0.5) })), { max: 80, formato: (v) => v.toFixed(1), lectura: 'más ef → más trabajo (más lento)' });
      return filas;
    },
    explicacion: (_e, _a, filas) => {
      if (!filas?.length) return 'No pude calcularlo.';
      const f1 = filas[0];
      const f8 = filas[filas.length - 1];
      return `Con ef = 1 acierta el ${(f1.recall * 100).toFixed(0)} % de las veces comparando con ~${f1.comps.toFixed(0)} de 80 puntos; con ef = 8, el ${(f8.recall * 100).toFixed(0)} % comparando con ~${f8.comps.toFixed(0)}. Ese es el trato de [[hnsw|HNSW]]: cambias un poco de [[recall]] (exactitud) por muchísima velocidad. Con 80 puntos da igual, pero con 10 millones la fuerza bruta haría 10 millones de comparaciones por pregunta y HNSW unos pocos cientos. Por eso se llama búsqueda aproximada ([[ann|ANN]]).`;
    },
  });

  extrasHnsw(p.cuerpo, p, ctx);
  recalcular();
  pintarStats();
}

// ------------------------------------------------------------------ estación
export default {
  id: 'qdrant',
  titulo: 'Dentro de Qdrant',
  icono: '▦',

  async montar(contenedor, ctx) {
    limpiezas = [cargarCss('qdrant')];
    const st = crearEstado();
    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '▦'), 'Dentro de Qdrant'),
        h('p', { class: 'subtitulo' }, conGlosario('[[qdrant|Qdrant]] es la [[base-de-datos-vectorial]] del curso. Aquí la abres como si fuera una tabla, ves las peticiones reales que recibe, insertas y borras en vivo, y descubres cómo encuentra el vecino más cercano sin compararlo con todo ([[hnsw|HNSW]]).'))),
      h('div', { class: 'fila' },
        h('a', { class: 'btn btn-chico btn-fantasma', href: 'http://localhost:6333/dashboard', target: '_blank', rel: 'noopener', 'data-tip': 'El panel web que trae Qdrant (se abre en otra pestaña)' }, '↗ Panel oficial de Qdrant'),
        h('span', { class: 'etiqueta-nivel' }, 'Nivel 3 · Bases vectoriales'))));
    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);
    panelTabla(rejilla, st, ctx);
    panelDetalle(rejilla, st, ctx);
    panelPeticion(rejilla, st, ctx);
    panelInsertar(rejilla, st, ctx);
    panelOficial(rejilla, st, ctx);
    panelHnsw(rejilla, st, ctx);
    panelesNuevos(rejilla, ctx);

    try {
      await cargarInfo(st, ctx);
    } catch (e) {
      if (e.name === 'AbortError') return;
      const caja = h('div');
      rejilla.prepend(caja);
      caja.style.gridColumn = 'span 12';
      mostrarError(caja, e, { reintentar: () => ctx.navegar('qdrant', { r: Date.now() }) });
      return;
    }
    if (!infoDe(st, LAB)?.existe) st.coleccion = EXP;
    await st.recargarTabla();
  },

  desmontar() {
    limpiezas.forEach((f) => { try { f(); } catch { /* nada */ } });
    limpiezas = [];
  },
};
