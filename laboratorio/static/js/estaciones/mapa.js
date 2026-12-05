/**
 * Estación #mapa — EL MAPA DEL SIGNIFICADO.
 *
 * 01 Mapa 2D (PCA) de los trozos de lab_nebula + buscador con la búsqueda animada en 5 pasos
 * 02 Resultados top-k            03 Detalle de un trozo (vecinos reales en 1024D vs vecinos en el mapa)
 * 04 Qué significan los ejes y los cuadrantes (calculado: fuentes, palabras y trozos en cada punta)
 * 05 La sombra: de 1024 a 2 dimensiones (analogía interactiva + varianza explicada)
 * 06 Vectorial vs BM25 vs híbrida (casos guiados con predicción + rankings con flechas)
 * 07 RRF con la cuenta visible   08 Pregunta fuera de dominio y umbral de score
 * 09–17 🔎 Profundizar (opcionales, en estaciones/mapa/*.js): contrastivo · PCA/t-SNE/UMAP · centroides y k-means ·
 *       duplicados · MMR · k1 y b de BM25 · errores de tipeo · fusión ponderada α · trozos populares (hubs)
 *
 * Endpoints: /api/coleccion/puntos, /api/buscar (comunes), /api/mapa/{ejes,sugerencias,comparar} (api/mapa.py) y
 * /api/mapa/{proyeccion,grupos,duplicados,mmr_curva,hubs,bm25_stats,tipeo,tipeo_curva,fusion_curva} (api/mapa_extra.py).
 * Parámetros del hash: #mapa?q=texto (busca al entrar) · #mapa?modo=hibrido&q=texto (compara modos).
 */
import { get, post } from '../api.js';
import {
  COLORES, PALETA_FUENTES, alfa, animadorPasos, antesMedioDespues, barcodeVector, barras, cargando, colorFuente,
  conGlosario, crearLienzo, deslizador, dispersion, experimento, formatear, h, mostrarError,
  movimientoReducido, panel, prediccion, segmentado, suavizado, tabla, toast, vaciar,
} from '../componentes.js';
import { enlaceProfundizar, montarProfundizar } from './mapa/index.js';

const K_API = 10;          // pedimos siempre 10 al servidor y recortamos a k en el navegador
const N_COMPARAR = 8;      // filas visibles en cada ranking del panel 06
const FILA_RV = 24;        // alto de fila del ranking en vivo

const NOMBRES = {
  'historia.md': ['Historia', 'historia'],
  'maquina_vesta_3000.md': ['Máquina Vesta 3000', 'máquina'],
  'menu.md': ['Menú', 'menú'],
  'politicas_empleados.md': ['Políticas de empleados', 'políticas'],
  'preguntas_frecuentes.md': ['Preguntas frecuentes', 'preguntas frec.'],
  'sostenibilidad.md': ['Sostenibilidad', 'sostenibilidad'],
};
const nombreFuente = (f) => NOMBRES[f]?.[0] || String(f || '').replace(/\.md$/, '').replace(/_/g, ' ');
const cortoFuente = (f) => NOMBRES[f]?.[1] || nombreFuente(f);
const pct = (v, d = 1) => `${(v * 100).toFixed(d).replace(/\.0$/, '')} %`;
const recortar = (s, n) => { const t = String(s ?? '').replace(/\s+/g, ' ').trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };
const cuerpoTrozo = (texto) => String(texto || '').split('\n').slice(1).join('\n').trim() || String(texto || '');
const cuadranteDe = (x, y) => (x >= 0 ? (y >= 0 ? 'I' : 'IV') : (y >= 0 ? 'II' : 'III'));

/** Casos guiados del panel 06 (comprobados con los datos reales de lab_nebula). */
const CASOS = [
  {
    id: 'codigo', corto: 'CASO 1 · UN CÓDIGO', pregunta: 'código NB-2207', contiene: 'NB-2207',
    contexto: 'El servicio técnico pide un **código de cliente**: NB-2207. Ese código solo aparece, tal cual, en el trozo «Servicio técnico».',
    pregunta_pred: 'Buscas «código NB-2207». ¿Qué búsqueda pone PRIMERO el trozo correcto?',
    opciones: ['La vectorial (por significado)', 'BM25 (por palabras exactas)', 'Las dos por igual'], correcta: 1,
  },
  {
    id: 'perrito', corto: 'CASO 2 · SINÓNIMOS', pregunta: '¿se permiten perritos en la cafetería?', contiene: 'perros y gatos',
    contexto: 'Los documentos hablan de «mascotas» y de «perros y gatos». Nunca escriben «perritos», ni «permiten», ni «cafetería».',
    pregunta_pred: '¿Qué búsqueda pone primero el trozo de las mascotas?',
    opciones: ['La vectorial (por significado)', 'BM25 (por palabras exactas)', 'Ninguna de las dos'], correcta: 0,
  },
  {
    id: 'e47', corto: 'CASO 3 · ¿EMPATE?', pregunta: 'error E-47', contiene: 'E-47',
    contexto: 'El código E-47 está en el trozo «Códigos de error» de la máquina Vesta 3000. La pregunta es corta y lleva la palabra exacta.',
    pregunta_pred: '¿Qué pasará con el trozo «Códigos de error»?',
    opciones: ['Solo BM25 lo pone primero', 'Solo la vectorial lo pone primero', 'Las dos lo ponen primero'], correcta: 2,
  },
];

let E = null; // estado de la estación (se crea en montar y se borra en desmontar)

// =============================================================================================
// utilidades
// =============================================================================================
function hexMezcla(a, b, t) {
  const na = parseInt(a.slice(1), 16);
  const nb = parseInt(b.slice(1), 16);
  const c = [16, 8, 0].map((s) => Math.round(((na >> s) & 255) + (((nb >> s) & 255) - ((na >> s) & 255)) * t));
  return `#${c.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
}
const COLOR_TENUE = '#243049';
const colorSimilitud = (t) => hexMezcla(COLOR_TENUE, COLORES.consulta, Math.pow(Math.max(0, Math.min(1, t)), 0.85));

function coseno(a, b) {
  let p = 0; let na = 0; let nb = 0;
  for (let i = 0; i < a.length; i++) { p += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return p / (Math.sqrt(na * nb) || 1);
}
const maxAbs = (v) => v.reduce((m, x) => Math.max(m, Math.abs(x)), 0) || 1;

function caja(titulo, valor) {
  const valorEl = h('span', { class: 'valor' }, valor || '');
  const cuerpo = h('div');
  const el = h('div', { class: 'mapa-caja' }, h('div', { class: 'mapa-caja-titulo' }, h('span', {}, conGlosario(titulo)), valorEl), cuerpo);
  el.cuerpo = cuerpo;
  el.valor = valorEl;
  return el;
}

// =============================================================================================
// ranking que se reordena en vivo (filas con posición absoluta que se deslizan)
// =============================================================================================
function rankingVivo(contenedor, { filas = 10, alClic } = {}) {
  const el = h('div', { class: 'ranking-vivo', style: { height: `${filas * FILA_RV}px` } });
  const vacio = h('div', { class: 'mapa-vacio-mini' }, 'Aquí verás cómo se ordenan los trozos mientras el radar los compara con tu pregunta.');
  el.append(vacio);
  contenedor.append(el);
  const nodos = new Map();
  function actualizar(items) {
    vacio.style.display = items.length ? 'none' : '';
    const visibles = items.slice(0, filas);
    const ids = new Set(visibles.map((i) => i.id));
    for (const [id, nodo] of nodos) {
      if (!ids.has(id)) {
        nodos.delete(id);
        nodo.classList.add('sale');
        setTimeout(() => nodo.remove(), 280);
      }
    }
    visibles.forEach((it, i) => {
      let nodo = nodos.get(it.id);
      if (!nodo) {
        nodo = h('div', { class: 'rv-fila entra', onclick: () => alClic?.(it.id) },
          h('span', { class: 'rv-pos' }), h('span', { class: 'rv-muestra' }), h('span', { class: 'rv-etq' }),
          h('span', { class: 'rv-pista' }, h('span', { class: 'rv-barra' })), h('span', { class: 'rv-valor' }));
        nodo.style.transform = `translateY(${filas * FILA_RV}px)`;
        el.append(nodo);
        nodos.set(it.id, nodo);
        void nodo.offsetWidth; // fija el estado inicial (abajo, transparente) para que la entrada se anime
        nodo.classList.remove('entra');
      }
      const [pos, muestra, etq, pista, valor] = nodo.children;
      pos.textContent = `#${i + 1}`;
      muestra.style.background = it.color;
      etq.textContent = it.etiqueta;
      nodo.dataset.tip = it.tip || it.etiqueta;
      pista.firstElementChild.style.width = `${Math.max(1, Math.min(100, it.valor * 100))}%`;
      valor.textContent = formatear(it.valor, 3);
      nodo.classList.toggle('top', !!it.top);
      nodo.style.transform = `translateY(${i * FILA_RV}px)`;
    });
  }
  return { el, actualizar };
}

// =============================================================================================
// estación
// =============================================================================================
export default {
  id: 'mapa',
  titulo: 'Mapa del significado',
  icono: '⊹',

  async montar(contenedor, ctx) {
    E = { ctx, limpiezas: [], gen: 0, escenaIndice: -1, k: 4, modoColor: 'similitud', etiquetas: false, fuenteResaltada: null };
    const est = E;
    const link = h('link', { rel: 'stylesheet', href: 'css/estaciones/mapa.css', 'data-css-estacion': 'mapa' });
    const linkExtra = h('link', { rel: 'stylesheet', href: 'css/estaciones/mapa-extra.css', 'data-css-estacion': 'mapa' });
    document.head.append(link, linkExtra);
    est.limpiezas.push(() => { link.remove(); linkExtra.remove(); });

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⊹'), 'El mapa del significado'),
        h('p', { class: 'subtitulo' }, conGlosario('Los trozos de Nébula Café dibujados según lo que significan. Escribe una pregunta y mira cómo se convierte en [[vector]], cómo vuela al mapa, cómo se iluminan los trozos parecidos y cómo se eligen los [[top-k]]. Después compara la búsqueda [[busqueda-semantica|vectorial]], [[bm25|BM25]] e [[busqueda-hibrida|híbrida]].'))),
      h('span', { class: 'etiqueta-nivel' }, 'Niveles 3 y 5 · Bases vectoriales')));
    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    const datosOk = await cargarDatos(rejilla, ctx);
    if (!datosOk || E !== est || ctx.senal.aborted) return;

    // estado que comparten los experimentos "🔎 Profundizar" (paneles 09–17, en estaciones/mapa/)
    est.M = {
      ctx, datos: est.datos, pts: est.pts, ejes: est.ejes, limpiezas: est.limpiezas, paneles: new Map(),
      bus: () => (E === est ? est.bus : null),
      cmp: () => (E === est ? est.cmp : null),
      vivo: () => E === est && !ctx.senal.aborted,
      mostrarDetalle: (id, op) => { if (E === est) mostrarDetalle(id, op); },
    };

    panelMapa(rejilla);
    panelResultados(rejilla);
    panelDetalle(rejilla);
    panelEjes(rejilla);
    panelSombra(rejilla);
    panelModos(rejilla);
    panelRrf(rejilla);
    panelUmbral(rejilla);
    montarProfundizar(rejilla, est.M);

    aplicarParams(ctx.params);
  },

  alCambiarParams(params) { if (E) aplicarParams(params); },

  desmontar() {
    if (!E) return;
    E.gen++;
    cancelAnimationFrame(E.raf);
    cancelAnimationFrame(E.rafSombra);
    try { E.anim?.destruir(); } catch { /* nada */ }
    for (const fn of E.limpiezas.splice(0)) { try { fn(); } catch (e) { console.error(e); } }
    E = null;
  },
};

async function cargarDatos(rejilla, ctx) {
  const p = panel({ numero: 0, titulo: 'Cargando el mapa', estado: 'vivo' });
  rejilla.append(p);
  cargando(p.cuerpo, 'Leyendo los trozos de lab_nebula y calculando los ejes…');
  try {
    const [datos, ejes, sug] = await Promise.all([
      get('/api/coleccion/puntos?incluir_vectores=true', { senal: ctx.senal, silencioso: true }),
      get('/api/mapa/ejes', { senal: ctx.senal, silencioso: true }),
      get('/api/mapa/sugerencias', { senal: ctx.senal, silencioso: true }).catch(() => ({ preguntas: [] })),
    ]);
    if (!E) return false;
    E.datos = datos;
    E.ejes = ejes;
    E.sugerencias = sug.preguntas || [];
    E.pts = new Map();
    E.idsCuadrante = { I: [], II: [], III: [], IV: [] };
    for (const pt of datos.puntos) {
      pt.vectorF = Float32Array.from(pt.vector || []);
      delete pt.vector;
      E.pts.set(pt.id, pt);
      E.idsCuadrante[cuadranteDe(pt.x, pt.y)].push(pt.id);
    }
    p.remove();
    return true;
  } catch (e) {
    if (e.name === 'AbortError' || !E) return false;
    p.ponerEstado('ERROR', 'error');
    mostrarError(p.cuerpo, e, {
      reintentar: async () => { p.remove(); if (await cargarDatos(rejilla, ctx)) location.reload(); },
    });
    if (e.estado === 409) {
      p.cuerpo.append(h('div', { style: { marginTop: '10px' } },
        h('button', { class: 'btn btn-primario', onclick: () => ctx.navegar('inicio') }, '⌂ Ir al Panel de control a preparar los datos')));
    }
    return false;
  }
}

function aplicarParams(params = {}) {
  if (!params.q) return;
  if (params.modo === 'bm25' || params.modo === 'hibrido') {
    E.segCaso?.poner('libre');
    E.elegirCaso?.('libre', params.q);
    E.panelModos?.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });
  } else {
    E.input.value = params.q;
    buscar(params.q);
  }
}

// =============================================================================================
// 01 · MAPA + BUSCADOR
// =============================================================================================
function panelMapa(rejilla) {
  const { datos, ejes } = E;
  const v = ejes.varianza_explicada;
  const p = panel({
    numero: 1, titulo: 'El mapa y tu pregunta', acento: 'consulta',
    queVes: `Cada punto es uno de los ${datos.n} [[chunk|trozos]] de Nébula Café. Puntos cerca = significado parecido. El color dice de qué documento viene. Escribe una pregunta a la derecha y mira, paso a paso, cómo la encuentra la búsqueda.`,
    ayuda: `Cada trozo es un [[vector]] de ${datos.dimensiones} números: imposible de dibujar. La [[pca|PCA]] lo aplasta a 2 números (x, y), como la sombra de un objeto en la pared (panel 05). El eje 1 conserva el ${pct(v[0])} de la información y el eje 2 el ${pct(v[1])}: el mapa es una aproximación. El centro (0, 0) es «el trozo promedio» y los [[cuadrantes]] se numeran como en matemáticas: I arriba a la derecha y luego en contra de las agujas del reloj.`,
  });
  rejilla.append(p);
  E.panel1 = p;
  const izq = h('div', { class: 'mapa-izq' });
  const lado = h('div', { class: 'mapa-lado' });
  p.cuerpo.append(h('div', { class: 'mapa-grid' }, izq, lado));

  // --- el mapa
  const contMapa = h('div');
  izq.append(contMapa);
  const nombresCuad = ejes.cuadrantes.map((c) => (c.dominante ? `${c.cuadrante} · ${cortoFuente(c.dominante)}` : c.cuadrante));
  E.mapa = dispersion(contMapa, datos.puntos.map(puntoMapa), {
    cuadrantes: true, alto: 520, radio: 6,
    ejes: { x: `Eje 1 · PCA (${pct(v[0])} de la información)`, y: `Eje 2 · PCA (${pct(v[1])})` },
    nombresCuadrantes: nombresCuad,
    alPasar: tooltipPunto,
    alClic: (pt) => { if (pt.id !== 'consulta' && E.pts.has(pt.id)) mostrarDetalle(pt.id, { desplazar: true }); },
  });
  E.limpiezas.push(() => E.mapa?.destruir());
  E.overlay = h('canvas', { class: 'mapa-overlay', 'aria-hidden': 'true' });
  E.mapa.el.insertBefore(E.overlay, E.mapa.canvas.nextSibling);

  // --- barra bajo el mapa: leyenda de documentos (clic = resaltar), color, etiquetas
  const ley = h('div', { class: 'mapa-leyenda-fuentes', role: 'group', 'aria-label': 'Documentos: clic para resaltar sus trozos' });
  E.botonesFuente = new Map();
  datos.fuentes.forEach((f, i) => {
    const n = datos.puntos.filter((pt) => pt.fuente === f).length;
    const b = h('button', {
      type: 'button', 'aria-pressed': 'false', 'data-tip': `${f} · ${n} trozos\nclic = resaltar sus puntos en el mapa`,
      onclick: () => resaltarFuente(f),
    }, h('span', { class: 'muestra', style: { background: colorFuente(i) } }), nombreFuente(f));
    E.botonesFuente.set(f, b);
    ley.append(b);
  });
  const gradiente = h('span', { class: 'mapa-gradiente oculto' }, 'similitud con tu pregunta: baja',
    h('span', { class: 'barra-grad', style: { background: `linear-gradient(90deg, ${COLOR_TENUE}, ${COLORES.consulta})` } }), 'alta');
  E.gradiente = gradiente;
  const controles = h('div', { class: 'fila', style: { gap: '8px' } });
  E.segColor = segmentado(controles, [
    { valor: 'documento', texto: 'COLOR: DOCUMENTO', tip: 'Cada documento tiene su color' },
    { valor: 'similitud', texto: 'COLOR: SIMILITUD', tip: 'Más ámbar = más parecido a tu pregunta (después de buscar)' },
  ], { valor: 'documento', alCambiar: (val) => { E.modoColor = val; aplicarColores(); }, etiqueta: 'Colorear puntos por' });
  const btnEtq = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'aria-pressed': 'false', 'data-tip': 'Escribir el nombre de la sección junto a cada punto' }, 'ETIQUETAS');
  btnEtq.onclick = () => {
    E.etiquetas = !E.etiquetas;
    btnEtq.classList.toggle('activo', E.etiquetas);
    btnEtq.setAttribute('aria-pressed', String(E.etiquetas));
    for (const pt of datos.puntos) { const q = E.mapa.obtenerPunto(pt.id); if (q) q.mostrarEtiqueta = E.etiquetas || pt.id === E.detalleId; }
    E.mapa.redibujar();
  };
  controles.append(btnEtq);
  const btnCen = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'aria-pressed': 'false', 'data-tip': 'Dibujar el centroide (trozo promedio) de cada documento' }, 'CENTROIDES');
  btnCen.onclick = () => {
    E.centroides = !E.centroides;
    btnCen.classList.toggle('activo', E.centroides);
    btnCen.setAttribute('aria-pressed', String(E.centroides));
    ponerCentroides();
  };
  controles.append(btnCen);
  izq.append(h('div', { class: 'mapa-barra-mapa' }, ley, controles));
  const leySem = h('div', { class: 'fila-entre' });
  leySem.append(h('div', { class: 'leyenda' },
    h('span', { class: 'leyenda-item' }, h('span', { style: { color: COLORES.consulta, fontSize: '15px' } }, '★'), 'tu pregunta'),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra circulo', style: { background: 'transparent', border: `2px solid ${COLORES.top}` } }), conGlosario('[[top-k]] (los más parecidos)')),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.top } }), 'línea = elegido para la respuesta')), gradiente);
  izq.append(leySem);
  izq.append(h('p', { class: 'lectura' }, conGlosario('puntos cerca = significado parecido · el centro (0,0) es el trozo promedio · pasa el ratón por un punto para leerlo, haz clic para ver el detalle')));
  izq.append(h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap' } },
    enlaceProfundizar(E.M, 9, '¿Por qué lo parecido queda cerca?'), enlaceProfundizar(E.M, 10, 'Otros mapas: t-SNE y UMAP'),
    enlaceProfundizar(E.M, 11, 'Grupos y k-means'), enlaceProfundizar(E.M, 17, 'Trozos populares')));

  // --- animador de pasos (LO DEL MEDIO)
  const cajaAnim = caja('2 · LO DEL MEDIO — la búsqueda paso a paso (clic en un paso para saltar)');
  izq.append(cajaAnim);
  E.anim = animadorPasos(cajaAnim.cuerpo, {
    pasos: pasosBusqueda(),
    alReiniciar: () => escena(-1),
    alCambiar: () => E?.panel1.ponerEstado('vivo'),
    alTerminar: () => E?.panel1.ponerEstado('LISTO', 'ok'),
  });

  // --- columna derecha: ANTES (pregunta), vector, tiempos, ranking
  E.input = h('input', { type: 'search', class: 'campo-consulta', id: 'mapa-q', placeholder: 'Escribe tu pregunta…', autocomplete: 'off', 'aria-label': 'Tu pregunta' });
  E.btnBuscar = h('button', { class: 'btn btn-consulta', type: 'button' }, 'BUSCAR ▶');
  E.btnBuscar.onclick = () => buscar(E.input.value);
  E.input.addEventListener('keydown', (e) => { if (e.key === 'Enter') buscar(E.input.value); });
  const sug = h('div', { class: 'mapa-sugerencias' });
  const elegidas = ['e01', 'e03', 'e04', 'e13', 'e20'];
  const rapidas = E.sugerencias.filter((s) => elegidas.includes(s.id));
  (rapidas.length ? rapidas : E.sugerencias.slice(0, 5)).forEach((s) => sug.append(h('button', {
    type: 'button', class: s.fuera_de_dominio ? 'fuera' : '',
    'data-tip': s.fuera_de_dominio ? 'Pregunta FUERA de los documentos: mira qué pasa' : `La respuesta está en ${s.fuente}`,
    onclick: () => { E.input.value = s.pregunta; buscar(s.pregunta); },
  }, s.pregunta)));
  const sel = h('select', { 'aria-label': 'Más preguntas de prueba' },
    h('option', { value: '' }, `o elige una de las ${E.sugerencias.length} preguntas de prueba…`),
    E.sugerencias.map((s) => h('option', { value: s.pregunta }, `${s.id} · ${s.pregunta}`)));
  sel.onchange = () => { if (sel.value) { E.input.value = sel.value; buscar(sel.value); sel.value = ''; } };
  lado.append(h('div', { class: 'mapa-form' },
    h('label', { class: 'etiqueta', for: 'mapa-q' }, '1 · ANTES — tu pregunta'),
    h('div', { class: 'fila-busqueda' }, E.input, E.btnBuscar), sug, E.sugerencias.length ? sel : null));
  const contK = h('div');
  deslizador(contK, {
    etiqueta: 'k = cuántos resultados quieres', min: 1, max: 10, paso: 1, valor: E.k, formato: (x) => `k = ${x}`,
    alCambiar: (x) => cambiarK(x),
  });
  contK.append(h('p', { class: 'secundario', style: { fontSize: '12px', margin: '4px 0 0' } }, conGlosario('Los k más parecidos son el [[top-k]]. Muévelo después de buscar: los verdes cambian al instante.')));
  lado.append(contK);

  E.cajaVector = caja('① tu pregunta como [[vector]]');
  E.cajaVector.cuerpo.append(h('div', { class: 'mapa-vacio-mini' }, 'Cuando busques, aquí verás los 1024 números de tu pregunta como código de barras ámbar.'));
  lado.append(E.cajaVector);

  E.cajaTiempos = caja('⏱ tiempos reales (medidos en tu PC)');
  E.cajaTiempos.cuerpo.append(h('div', { class: 'mapa-vacio-mini' }, 'Cuánto tarda de verdad cada paso, en milisegundos.'));
  lado.append(E.cajaTiempos);

  const cajaRank = caja('③ ranking en vivo · [[coseno|similitud coseno]]');
  E.ranking = rankingVivo(cajaRank.cuerpo, { filas: 10, alClic: (id) => mostrarDetalle(id, { desplazar: true }) });
  cajaRank.append(h('p', { class: 'lectura' }, 'barra más larga = más parecido a tu pregunta (0 = nada que ver, 1 = mismo significado)'));
  lado.append(cajaRank);
}

/** Centroide (promedio) de cada documento en el mapa principal. Como la PCA es lineal, la sombra del promedio de los
 * vectores es el promedio de las sombras: basta con promediar las (x, y) de sus trozos. */
function ponerCentroides() {
  if (!E?.mapa) return;
  E.datos.fuentes.forEach((f, i) => {
    const id = `centroide-${i}`;
    E.mapa.quitarPunto(id);
    if (!E.centroides) return;
    const suyos = E.datos.puntos.filter((pt) => pt.fuente === f);
    const x = suyos.reduce((s, pt) => s + pt.x, 0) / suyos.length;
    const y = suyos.reduce((s, pt) => s + pt.y, 0) / suyos.length;
    E.mapa.agregarPunto({ id, x, y, color: colorFuente(i), forma: 'diamante', radio: 9, etiqueta: `centro ${cortoFuente(f)}`, mostrarEtiqueta: true,
      datos: { tip: `◆ Centroide de «${nombreFuente(f)}»: el promedio de sus ${suyos.length} trozos.
En el mapa es el promedio de sus puntos (la PCA es lineal).
Más en el panel 11 (centroides y k-means).` } });
  });
}

function puntoMapa(pt) {
  return { id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 6 };
}

function tooltipPunto(pt) {
  if (String(pt.id).startsWith('centroide-')) return pt.datos?.tip || pt.etiqueta;
  if (pt.id === 'consulta') {
    const [x, y] = E.bus?.r.consulta.xy || [pt.x, pt.y];
    return `★ tu pregunta: «${recortar(E.bus?.pregunta, 60)}»\nx = ${formatear(x)}, y = ${formatear(y)} · cuadrante ${cuadranteDe(x, y)}`;
  }
  const meta = E.pts.get(pt.id);
  if (!meta) return pt.etiqueta;
  let s = `${nombreFuente(meta.fuente)} › ${meta.seccion}\n${recortar(cuerpoTrozo(meta.texto), 190)}`;
  const pj = E.bus && E.escenaIndice >= 2 ? E.bus.porId.get(pt.id) : null;
  if (pj) s += `\n\nsimilitud con tu pregunta: ${formatear(pj.score)} (puesto #${pj.rango})`;
  return `${s}\n(clic = ver detalle)`;
}

function resaltarFuente(f) {
  E.fuenteResaltada = E.fuenteResaltada === f ? null : f;
  E.botonesFuente.forEach((b, nombre) => b.setAttribute('aria-pressed', String(nombre === E.fuenteResaltada)));
  restaurarResaltado();
}

function restaurarResaltado() {
  if (!E?.mapa) return;
  if (E.fuenteResaltada) {
    const i = E.datos.fuentes.indexOf(E.fuenteResaltada);
    E.mapa.resaltar(E.datos.puntos.filter((pt) => pt.fuente === E.fuenteResaltada).map((pt) => pt.id), { color: colorFuente(i) });
  } else if (E.bus && E.escenaIndice >= 3) {
    E.mapa.resaltar(topActual().map((t) => t.id), { color: COLORES.top });
  } else {
    E.mapa.resaltar([]);
  }
}

function aplicarColores() {
  if (!E?.mapa) return;
  const porSimilitud = E.bus && E.escenaIndice >= 2 && E.modoColor === 'similitud';
  const { score_min: smin, score_max: smax } = E.bus?.r || {};
  for (const pt of E.datos.puntos) {
    const q = E.mapa.obtenerPunto(pt.id);
    if (!q) continue;
    q.color = porSimilitud ? colorSimilitud((E.bus.porId.get(pt.id).score - smin) / ((smax - smin) || 1)) : colorFuente(pt.fuente_indice);
  }
  E.gradiente.classList.toggle('oculto', !porSimilitud);
  E.segColor.poner(porSimilitud ? 'similitud' : 'documento');
  E.mapa.redibujar();
}

// ---------------------------------------------------------------------------------- búsqueda
async function buscar(texto) {
  const pregunta = String(texto || '').trim();
  if (!pregunta) { E.input.focus(); toast('Escribe una pregunta (o elige una de las sugerencias).', { tipo: 'aviso' }); return; }
  const est = E;
  E.anim.pausar();
  E.panel1.ponerEstado('vivo');
  E.btnBuscar.disabled = true;
  try {
    const r = await post('/api/buscar', { pregunta, k: K_API, modo: 'vectorial' }, { senal: E.ctx.senal });
    if (E !== est) return;
    E.bus = { pregunta, r, porId: new Map(r.puntajes.map((x) => [x.id, x])) };
    E.modoColor = 'similitud';
    E.anim.reiniciar();
    pintarTiempos();
    E.anim.reproducir();
  } catch (e) {
    if (e.name === 'AbortError' || E !== est) return;
    E.panel1.ponerEstado('ERROR', 'error');
    mostrarError(E.cajaVector.cuerpo, e, { reintentar: () => buscar(pregunta) });
  } finally {
    if (E === est) E.btnBuscar.disabled = false;
  }
}

function topActual() {
  return E.bus ? E.bus.r.top.slice(0, E.k) : [];
}

function cambiarK(k) {
  E.k = k;
  if (!E.bus) return;
  if (E.escenaIndice >= 3) marcarTop();
  if (E.escenaIndice >= 4) pintarResultados();
}

function pasosBusqueda() {
  const sinBusqueda = 'Primero escribe una pregunta (arriba a la derecha) y pulsa BUSCAR.';
  return [
    {
      titulo: 'Pregunta → vector', duracion: 1300,
      explicacion: () => (E?.bus ? conGlosario(`El modelo [[bge-m3]] lee «${recortar(E.bus.pregunta, 70)}» y la convierte en un [[vector]] de ${E.bus.r.consulta.vector.length} números: el código de barras ámbar de la derecha. Cada rayita es una [[dimension|dimensión]]. Tardó **${Math.round(E.bus.r.tiempos.ms_embed)} ms** de verdad.`) : sinBusqueda),
      ejecutar: (c) => pasoBusqueda(0, c),
    },
    {
      titulo: 'Vuela al mapa', duracion: 1200,
      explicacion: () => {
        if (!E?.bus) return sinBusqueda;
        const [x, y] = E.bus.r.consulta.xy;
        const c = cuadranteDe(x, y);
        const dom = E.ejes.cuadrantes.find((q) => q.cuadrante === c)?.dominante;
        return conGlosario(`Con la misma [[pca|PCA]] que dibujó el mapa, esos 1024 números se aplastan a solo 2: **x = ${formatear(x)}**, **y = ${formatear(y)}**. La ★ cae en el cuadrante **${c}**${dom ? `, la zona donde abundan los trozos de «${nombreFuente(dom)}»` : ''}.`);
      },
      ejecutar: (c) => pasoBusqueda(1, c),
    },
    {
      titulo: 'Radar: comparar con todos', duracion: 900,
      explicacion: () => (E?.bus ? conGlosario(`La base de datos ([[qdrant|Qdrant]]) compara tu vector con los ${E.datos.n} trozos usando el [[coseno]]. Cada punto se enciende según lo parecido que es: más ámbar = más parecido. El ranking de la derecha se reordena cada vez que aparece un candidato mejor. Ojo: el radar avanza por distancia en el mapa, pero el parecido se mide con las 1024 dimensiones; por eso a veces brilla más un punto lejano.`) : sinBusqueda),
      ejecutar: (c) => pasoBusqueda(2, c),
    },
    {
      titulo: 'Se eligen los top-k', duracion: 1500,
      explicacion: () => (E?.bus ? conGlosario(`Los **k = ${E.k}** trozos con el coseno más alto se marcan en verde, con una línea hacia tu pregunta: son el [[top-k]]. ${fraseSombra()}`) : sinBusqueda),
      ejecutar: (c) => pasoBusqueda(3, c),
    },
    {
      titulo: 'Lista de resultados', duracion: 600,
      explicacion: () => (E?.bus ? conGlosario(`3 · DESPUÉS: la búsqueda devuelve la lista de los ${E.k} trozos con su texto y su score (panel 02, debajo). En [[rag|RAG]] esto es lo que se pega en el [[prompt]] del LLM. Toda la búsqueda real tardó **${Math.round(E.bus.r.tiempos.ms_total)} ms**: la animación va lenta solo para que la veas.`) : sinBusqueda),
      ejecutar: (c) => pasoBusqueda(4, c),
    },
  ];
}

function fraseSombra() {
  const b = E.bus;
  const top = topActual();
  if (!top.length) return '';
  const [qx, qy] = b.r.consulta.xy;
  let cercano = null;
  let dmin = Infinity;
  for (const pt of E.datos.puntos) {
    const d = Math.hypot(pt.x - qx, pt.y - qy);
    if (d < dmin) { dmin = d; cercano = pt; }
  }
  const t1 = top[0];
  if (!cercano || cercano.id === t1.id) {
    return `Esta vez el más parecido («${t1.seccion}», coseno ${formatear(t1.score)}) es también el punto más cercano a la ★ en el mapa.`;
  }
  const pc = b.porId.get(cercano.id);
  return `Fíjate: el punto más cercano a la ★ **en el mapa** es «${cercano.seccion}» (coseno ${formatear(pc.score)}, puesto #${pc.rango}), pero el más parecido **de verdad** es «${t1.seccion}» (coseno ${formatear(t1.score)}). El mapa solo conserva el ${pct(E.ejes.varianza_mapa)} de la información; el parecido real se mide en las 1024 dimensiones.`;
}

async function pasoBusqueda(i, { velocidad = 1, senal } = {}) {
  if (!E?.bus) {
    toast('Primero escribe una pregunta y pulsa BUSCAR.', { tipo: 'aviso' });
    E?.input.focus();
    return;
  }
  await escena(i, { animar: true, velocidad, senal });
}

/** Deja la escena como queda DESPUÉS del paso i (−1 = vacía). Idempotente: se puede saltar a cualquier paso. */
async function escena(i, { animar = false, velocidad = 1, senal } = {}) {
  if (!E?.mapa) return;
  const gen = ++E.gen;
  cancelAnimationFrame(E.raf);
  limpiarOverlay();
  E.escenaIndice = i;
  if (!E.bus || i < 0) {
    E.mapa.quitarPunto('consulta');
    E.mapa.limpiarLineas();
    aplicarColores();
    restaurarResaltado();
    E.ranking.actualizar([]);
    if (!E.bus) return;
    pintarVector(false, true);
    resultadosPendientes();
    return;
  }
  pintarVector(animar && i === 0);
  if (i >= 1) await ponerConsulta(animar && i === 1, velocidad);
  else E.mapa.quitarPunto('consulta');
  if (gen !== E?.gen) return;
  if (i >= 2) await escanearMapa(animar && i === 2, velocidad, senal, gen);
  else { E.escenaIndice = i; aplicarColores(); E.ranking.actualizar([]); }
  if (gen !== E?.gen) return;
  if (i >= 3) marcarTop();
  else { E.mapa.limpiarLineas(); restaurarResaltado(); }
  if (i >= 4) pintarResultados();
  else resultadosPendientes();
}

function pintarVector(animar, vacio = false) {
  const b = E.bus;
  if (vacio) {
    E.barcode?.destruir();
    E.barcode = null;
    E.vectorDe = null;
    vaciar(E.cajaVector.cuerpo).append(h('div', { class: 'mapa-vacio-mini' }, `Pregunta lista: «${recortar(b.pregunta, 60)}». Pulsa ⏯ o un paso para empezar.`));
    E.cajaVector.valor.textContent = '';
    return;
  }
  if (E.vectorDe === b && !animar) return;
  E.barcode?.destruir();
  vaciar(E.cajaVector.cuerpo);
  const vec = b.r.consulta.vector;
  E.cajaVector.cuerpo.append(h('div', { class: 'secundario', style: { fontSize: '12px', marginBottom: '4px' } },
    `«${recortar(b.pregunta, 48)}» → bge-m3 → ${vec.length} números`));
  const escala = maxAbs(vec);
  E.barcode = barcodeVector(E.cajaVector.cuerpo, animar ? new Array(vec.length).fill(0) : vec, { alto: 56, color: COLORES.consulta, escala, lectura: false });
  if (animar) requestAnimationFrame(() => E?.barcode?.actualizar(vec));
  E.cajaVector.valor.textContent = `${Math.round(b.r.tiempos.ms_embed)} ms`;
  E.vectorDe = b;
}

async function ponerConsulta(animar, velocidad) {
  const [x, y] = E.bus.r.consulta.xy;
  const punto = { id: 'consulta', x, y, color: COLORES.consulta, forma: 'estrella', radio: 10, etiqueta: 'tu pregunta', mostrarEtiqueta: true };
  const actual = E.mapa.obtenerPunto('consulta');
  if (!animar && actual && actual.x === x && actual.y === y) return;
  E.mapa.quitarPunto('consulta');
  // si la estrella caería fuera de la vista (por zoom), encuadra antes
  const [sx, sy] = E.mapa.aPantalla(x, y);
  const r = E.mapa.canvas.getBoundingClientRect();
  if (sx < 10 || sy < 10 || sx > r.width - 10 || sy > r.height - 10) E.mapa.ajustar();
  if (animar) {
    // respaldo por si el navegador frena requestAnimationFrame (pestaña en segundo plano): no bloquear los pasos
    const dur = 1100 / velocidad;
    await Promise.race([E.mapa.agregarPunto(punto, { desde: 'arriba', duracion: dur }), new Promise((r) => setTimeout(r, dur + 600))]);
  } else await E.mapa.agregarPunto(punto);
}

function itemsRanking(ids, conTop = false) {
  const topSet = conTop ? new Set(topActual().map((t) => t.id)) : null;
  return ids.map((id) => {
    const pj = E.bus.porId.get(id);
    const meta = E.pts.get(id);
    return {
      id, valor: pj.score, etiqueta: meta.seccion, color: colorFuente(meta.fuente_indice), top: topSet?.has(id),
      tip: `${nombreFuente(meta.fuente)} › ${meta.seccion}\ncoseno ${formatear(pj.score)} · puesto #${pj.rango}\nclic = ver detalle`,
    };
  }).sort((a, b) => b.valor - a.valor);
}

function limpiarOverlay() {
  const c = E?.overlay;
  if (!c) return;
  c.getContext('2d').clearRect(0, 0, c.width, c.height);
}

function dibujarRadar(x, y, radio, maxR) {
  const c = E.overlay;
  const cajaEl = E.mapa.el;
  const dpr = window.devicePixelRatio || 1;
  const w = cajaEl.clientWidth;
  const alto = E.mapa.canvas.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(alto * dpr)) {
    c.width = Math.round(w * dpr); c.height = Math.round(alto * dpr);
    c.style.width = `${w}px`; c.style.height = `${alto}px`;
  }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, alto);
  if (radio <= 1) return;
  const relleno = g.createRadialGradient(x, y, Math.max(0, radio - 70), x, y, radio);
  relleno.addColorStop(0, alfa(COLORES.consulta, 0));
  relleno.addColorStop(1, alfa(COLORES.consulta, 0.12));
  g.fillStyle = relleno;
  g.beginPath(); g.arc(x, y, radio, 0, Math.PI * 2); g.fill();
  g.lineWidth = 2;
  g.strokeStyle = alfa(COLORES.consulta, 0.9 - 0.5 * (radio / maxR));
  g.beginPath(); g.arc(x, y, radio, 0, Math.PI * 2); g.stroke();
  g.lineWidth = 1;
  for (const f of [0.66, 0.33]) {
    if (radio * f < 6) continue;
    g.strokeStyle = alfa(COLORES.consulta, 0.22);
    g.beginPath(); g.arc(x, y, radio * f, 0, Math.PI * 2); g.stroke();
  }
  g.font = '10px "Cascadia Mono", Consolas, monospace';
  g.fillStyle = alfa(COLORES.consulta, 0.8);
  g.fillText('comparando…', x + 8, y - radio - 4 > 10 ? y - radio - 4 : y + radio + 12);
}

function escanearMapa(animar, velocidad, senal, gen) {
  const b = E.bus;
  const todos = E.datos.puntos.map((pt) => pt.id);
  const terminar = () => {
    limpiarOverlay();
    E.modoColor = 'similitud';
    aplicarColores();
    E.ranking.actualizar(itemsRanking(todos));
  };
  if (!animar || movimientoReducido()) { terminar(); return Promise.resolve(); }
  const { score_min: smin, score_max: smax } = b.r;
  for (const pt of E.datos.puntos) { const q = E.mapa.obtenerPunto(pt.id); if (q) q.color = COLOR_TENUE; }
  E.gradiente.classList.remove('oculto');
  E.segColor.poner('similitud');
  E.mapa.redibujar();
  E.ranking.actualizar([]);
  const [qx, qy] = E.mapa.aPantalla(...b.r.consulta.xy);
  const lista = E.datos.puntos.map((pt) => {
    const [sx, sy] = E.mapa.aPantalla(pt.x, pt.y);
    return { id: pt.id, d: Math.hypot(sx - qx, sy - qy) };
  }).sort((a, c) => a.d - c.d);
  const maxD = lista[lista.length - 1].d + 30;
  const dur = 2400 / velocidad;
  return new Promise((resolverPromesa) => {
    const t0 = performance.now();
    let i = 0;
    let hecho = false;
    const revelados = [];
    const resolver = () => { hecho = true; clearTimeout(respaldo); resolverPromesa(); };
    // respaldo por si requestAnimationFrame está frenado (pestaña en segundo plano)
    const respaldo = setTimeout(() => {
      if (hecho) return;
      cancelAnimationFrame(E?.raf);
      if (E && gen === E.gen) terminar();
      resolver();
    }, dur + 1500);
    const cuadro = (t) => {
      if (hecho) return;
      if (!E || gen !== E.gen) { limpiarOverlay(); resolver(); return; }
      if (senal?.aborted) { terminar(); resolver(); return; }
      const k = Math.min(1, (t - t0) / dur);
      const radio = maxD * suavizado.entradaSalida(k);
      let cambio = false;
      while (i < lista.length && lista[i].d <= radio) {
        const id = lista[i].id;
        const pj = b.porId.get(id);
        const q = E.mapa.obtenerPunto(id);
        if (q) q.color = colorSimilitud((pj.score - smin) / ((smax - smin) || 1));
        E.mapa.escanear({ [id]: pj.score, __min: smin, __max: smax }, { duracion: 0, color: COLORES.consulta });
        revelados.push(id);
        i++;
        cambio = true;
      }
      if (cambio) { E.ranking.actualizar(itemsRanking(revelados)); E.mapa.redibujar(); }
      dibujarRadar(qx, qy, radio, maxD);
      if (k >= 1) { terminar(); resolver(); return; }
      E.raf = requestAnimationFrame(cuadro);
    };
    E.raf = requestAnimationFrame(cuadro);
  });
}

function marcarTop() {
  const top = topActual();
  const ids = top.map((t) => t.id);
  E.mapa.limpiarLineas();
  E.fuenteResaltada = null;
  E.botonesFuente.forEach((btn) => btn.setAttribute('aria-pressed', 'false'));
  E.mapa.resaltar(ids, { color: COLORES.top });
  if (E.mapa.obtenerPunto('consulta')) {
    E.mapa.lineas('consulta', ids, { color: COLORES.top, pulso: true, textos: top.map((t) => formatear(t.score, 2)) });
  }
  E.ranking.actualizar(itemsRanking(E.datos.puntos.map((pt) => pt.id), true));
}

function pintarTiempos() {
  const t = E.bus.r.tiempos;
  vaciar(E.cajaTiempos.cuerpo);
  E.cajaTiempos.cuerpo.append(
    h('div', { class: 'tiempos-reales' },
      h('div', { class: 't', 'data-tip': 'Ollama + bge-m3 convierten tu pregunta en 1024 números' }, h('span', {}, '① vector'), h('b', {}, `${Math.round(t.ms_embed)} ms`)),
      h('div', { class: 't', 'data-tip': 'Qdrant busca los más parecidos + el cálculo del coseno de los 40 trozos para dibujarlos' }, h('span', {}, '③ búsqueda'), h('b', {}, `${Math.round(t.ms_busqueda)} ms`)),
      h('div', { class: 't' }, h('span', {}, 'total'), h('b', { style: { color: COLORES.consulta } }, `${Math.round(t.ms_total)} ms`))),
    h('p', { class: 'tiempos-nota' }, conGlosario(`La animación dura unos 7 s para que la sigas; la búsqueda real tardó ${Math.round(t.ms_total)} ms (eso es la [[latencia]]). ${E.bus.r.coincide_con_qdrant ? '✔ El top-k de Qdrant coincide con el coseno calculado a mano.' : ''}`)));
}

// =============================================================================================
// 02 · RESULTADOS
// =============================================================================================
function panelResultados(rejilla) {
  const p = panel({
    numero: 2, titulo: 'Resultados: el top-k', clase: 'col-7', acento: 'top',
    queVes: 'Lo que la búsqueda devuelve de verdad: los k trozos más parecidos a tu pregunta, con su texto y su score ([[coseno|similitud coseno]]). En [[rag|RAG]] esto es lo que recibe el LLM para responder.',
    ayuda: 'El score es el [[coseno]] entre el vector de tu pregunta y el del trozo. Como [[bge-m3]] devuelve vectores de [[norma]] 1, el coseno es igual al [[producto-punto|producto punto]]. En la práctica casi nunca baja de 0,1 ni llega a 1: lo importante es la **diferencia** entre unos trozos y otros.',
  });
  rejilla.append(p);
  E.panel2 = p;
  E.resCuerpo = h('div', { class: 'mapa-resultados' });
  p.cuerpo.append(E.resCuerpo);
  p.cuerpo.append(h('p', { class: 'lectura' }, 'barra más larga = más parecido a tu pregunta · escala de 0 (nada que ver) a 1 (mismo significado)'));
  p.cuerpo.append(h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap' } },
    enlaceProfundizar(E.M, 13, '¿Y si los 5 dicen lo mismo? MMR'), enlaceProfundizar(E.M, 12, 'Duplicados que acaparan el top-k')));
  resultadosPendientes();
}

function resultadosPendientes() {
  if (!E?.resCuerpo) return;
  vaciar(E.resCuerpo).append(h('div', { class: 'vacio' },
    E.bus ? 'Los resultados aparecen en el paso 5 de la búsqueda (pulsa ⏯ o el paso «Lista de resultados»).' : 'Haz una búsqueda en el panel 01 y aquí aparecerá la lista de resultados.'));
  E.panel2?.ponerEstado(null);
}

function pintarResultados() {
  const top = topActual();
  vaciar(E.resCuerpo);
  top.forEach((t, i) => {
    const texto = cuerpoTrozo(t.texto);
    const largo = texto.length > 260;
    const txt = h('div', { class: 'txt' }, largo ? recortar(texto, 260) : texto);
    let abierto = false;
    const btnVer = largo ? h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, 'ver todo') : null;
    if (btnVer) btnVer.onclick = () => { abierto = !abierto; txt.textContent = abierto ? texto : recortar(texto, 260); btnVer.textContent = abierto ? 'ver menos' : 'ver todo'; };
    E.resCuerpo.append(h('div', { class: 'resultado-item', style: { animationDelay: movimientoReducido() ? '0ms' : `${i * 70}ms` } },
      h('span', { class: 'pos' }, `#${i + 1}`),
      h('div', { class: 'cab' }, h('span', { class: 'muestra', style: { background: colorFuente(t.fuente_indice) } }),
        h('span', { class: 'sec' }, t.seccion), h('span', { class: 'fte' }, t.fuente)),
      h('div', { class: 'score', 'data-tip': `coseno = ${formatear(t.score, 4)}` },
        h('div', { class: 'pista' }, h('div', { class: 'relleno', style: { width: `${Math.max(1, t.score * 100)}%` } })),
        h('span', { class: 'v' }, formatear(t.score))),
      h('div', {}, txt, h('div', { class: 'acciones' }, btnVer,
        h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => mostrarDetalle(t.id, { desplazar: true }) }, 'ver detalle y vecinos')))));
  });
  E.resCuerpo.append(h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario('¿Y si preguntas algo que no está en los documentos? Igual salen k resultados: lo ves en el panel 08 ([[fuera-de-dominio|fuera de dominio]]).')));
  E.panel2.ponerEstado(`${top.length} RESULTADOS`, 'ok');
}

// =============================================================================================
// 03 · DETALLE DE UN TROZO
// =============================================================================================
function panelDetalle(rejilla) {
  const p = panel({
    numero: 3, titulo: 'Detalle del trozo', clase: 'col-5',
    queVes: 'Un trozo por dentro: su texto completo, dónde cae en el mapa y quiénes son sus vecinos. Compara los vecinos «de verdad» (1024 dimensiones) con los que parecen vecinos en el mapa.',
  });
  rejilla.append(p);
  E.panel3 = p;
  E.detalleCuerpo = h('div', { class: 'detalle-trozo' },
    h('div', { class: 'vacio' }, 'Haz clic en cualquier punto del mapa, en el ranking o en un resultado para ver aquí su detalle.'));
  p.cuerpo.append(E.detalleCuerpo);
}

function mostrarDetalle(id, { desplazar = false } = {}) {
  const pt = E.pts.get(id);
  if (!pt) return;
  if (E.detalleId) { const ant = E.mapa.obtenerPunto(E.detalleId); if (ant) ant.mostrarEtiqueta = E.etiquetas; }
  const q = E.mapa.obtenerPunto(id);
  if (q) q.mostrarEtiqueta = true;
  E.mapa.redibujar();
  E.detalleId = id;

  E.barDetalle?.destruir();
  const c = vaciar(E.detalleCuerpo);
  c.append(h('div', { class: 'detalle-cab' },
    h('span', { class: 'muestra', style: { background: colorFuente(pt.fuente_indice) } }),
    h('span', { class: 'sec' }, pt.seccion), h('span', { class: 'chip' }, pt.fuente)));
  const pj = E.bus?.porId.get(id);
  c.append(h('div', { class: 'detalle-datos' },
    h('div', { class: 'd', 'data-tip': 'Coordenada en el eje 1 (horizontal) del mapa' }, h('span', {}, 'x (eje 1)'), h('b', {}, formatear(pt.x))),
    h('div', { class: 'd', 'data-tip': 'Coordenada en el eje 2 (vertical) del mapa' }, h('span', {}, 'y (eje 2)'), h('b', {}, formatear(pt.y))),
    pj
      ? h('div', { class: 'd', 'data-tip': `Similitud coseno con «${E.bus.pregunta}»` }, h('span', {}, 'vs tu pregunta'), h('b', { style: { color: COLORES.consulta } }, `${formatear(pj.score)} · #${pj.rango}`))
      : h('div', { class: 'd' }, h('span', {}, 'cuadrante'), h('b', {}, cuadranteDe(pt.x, pt.y)))));
  const contBar = h('div');
  c.append(contBar);
  E.barDetalle = barcodeVector(contBar, pt.vectorF, { alto: 40, lectura: `su embedding: ${pt.vectorF.length} números (esto es lo que guarda Qdrant junto al texto)` });
  c.append(h('div', { class: 'detalle-texto' }, pt.texto));

  // vecinos reales (coseno en 1024D) vs vecinos en el mapa (distancia 2D)
  const otros = E.datos.puntos.filter((o) => o.id !== id);
  const porCoseno = otros.map((o) => ({ o, v: coseno(pt.vectorF, o.vectorF) })).sort((a, b) => b.v - a.v).slice(0, 3);
  const porMapa = otros.map((o) => ({ o, v: Math.hypot(o.x - pt.x, o.y - pt.y) })).sort((a, b) => a.v - b.v).slice(0, 3);
  const comunes = new Set(porCoseno.map((x) => x.o.id).filter((oid) => porMapa.some((m) => m.o.id === oid)));
  const lista = (items, fmt) => h('ol', {}, items.map(({ o, v }) => h('li', { class: comunes.has(o.id) ? 'comun' : '' },
    h('button', { type: 'button', onclick: () => mostrarDetalle(o.id), 'data-tip': `${nombreFuente(o.fuente)} › ${o.seccion}` }, recortar(o.seccion, 30)),
    h('span', { class: 'v' }, fmt(v)))));
  c.append(h('div', { class: 'vecinos' },
    h('div', {}, h('h4', {}, conGlosario('Vecinos de verdad · [[coseno]] en 1024D')), lista(porCoseno, (v) => formatear(v))),
    h('div', {}, h('h4', {}, 'Vecinos en el mapa · distancia 2D'), lista(porMapa, (v) => `d ${formatear(v, 3)}`))));
  c.append(h('p', { class: 'lectura' }, comunes.size === 3
    ? 'en verde los que salen en las dos listas · aquí el mapa refleja bien la realidad'
    : `en verde los que salen en las dos listas (${comunes.size} de 3) · el mapa es una sombra: a veces junta trozos que en 1024 dimensiones no se parecen tanto`));
  E.panel3.ponerEstado(cuadranteDe(pt.x, pt.y) ? `CUADRANTE ${cuadranteDe(pt.x, pt.y)}` : null);
  if (desplazar) {
    const r = E.panel3.getBoundingClientRect();
    if (r.top > window.innerHeight - 120 || r.bottom < 80) E.panel3.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'nearest' });
  }
}

// =============================================================================================
// 04 · EJES Y CUADRANTES
// =============================================================================================
function panelEjes(rejilla) {
  const { ejes, datos } = E;
  const p = panel({
    numero: 4, titulo: '¿Qué significan los ejes y los cuadrantes?',
    queVes: 'Los ejes del mapa no traen nombre: los calcula la [[pca|PCA]]. Aquí los «leemos» mirando qué documentos, palabras y trozos quedan en cada punta, y qué hay en cada [[cuadrantes|cuadrante]].',
    ayuda: `Cómo se calcula esto (en el servidor, con numpy): para cada eje se ordenan los ${datos.n} trozos por su coordenada; se mira la media de cada documento y qué palabras aparecen más en los trozos de cada extremo (correlación entre «la palabra está en el trozo» y «la coordenada del trozo»). El signo de un eje es arbitrario: la PCA podría haberlo dibujado al revés y el mapa significaría lo mismo.`,
  });
  rejilla.append(p);
  const ejemplo = datos.puntos[0];
  antesMedioDespues(p.cuerpo, {
    antes: h('div', {}, h('div', { style: { fontWeight: 600 } }, `1 trozo = ${datos.dimensiones} números`),
      h('div', { class: 'mono secundario', style: { fontSize: '12px', marginTop: '4px' } }, `[${Array.from(ejemplo.vectorF.slice(0, 4)).map((x) => formatear(x, 3)).join(', ')}, … ×${datos.dimensiones}]`),
      h('div', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '4px' } }, `«${ejemplo.seccion}» (${ejemplo.fuente})`)),
    medio: conGlosario(`La [[pca|PCA]] busca las 2 direcciones en las que los ${datos.n} trozos **más se diferencian** entre sí (las de más [[varianza-explicada|varianza]]) y mide cada trozo solo en esas 2. Es como elegir desde dónde iluminar para que la sombra muestre lo máximo posible.`),
    despues: h('div', {}, h('div', { style: { fontWeight: 600 } }, '2 números = 1 punto del mapa'),
      h('div', { class: 'mono', style: { fontSize: '13px', marginTop: '4px', color: COLORES.vector } }, `(x = ${formatear(ejemplo.x)}, y = ${formatear(ejemplo.y)})`),
      h('div', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '4px' } }, `cuadrante ${cuadranteDe(ejemplo.x, ejemplo.y)} · conserva el ${pct(ejes.varianza_mapa)} de la información`)),
  });
  const fila = h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(330px, 100%), 1fr))', gap: '14px', marginTop: '14px' } });
  p.cuerpo.append(fila);
  ejes.ejes.forEach((eje) => fila.append(tarjetaEje(eje)));
  fila.append(tarjetaCuadrantes());
}

function tarjetaEje(eje) {
  const horizontal = eje.eje === 1;
  const neg = eje.lado_negativo;
  const pos = eje.lado_positivo;
  const el = h('div', { class: 'eje-card' });
  el.append(h('div', { class: 'eje-card-cab' },
    h('b', {}, `EJE ${eje.eje} · ${horizontal ? 'HORIZONTAL (←→)' : 'VERTICAL (↓↑)'}`),
    h('span', { class: 'chip chip-vector', 'data-tip': 'Qué parte de la información total conserva este eje (varianza explicada)' }, `${pct(eje.varianza)} de la info`)));
  // tira con la media de cada documento
  const W = 420; const H = 128; const pad = 24; const y0 = 64;
  const [mn, mx] = eje.rango;
  const X = (val) => pad + ((val - mn) / ((mx - mn) || 1)) * (W - 2 * pad);
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'eje-svg', role: 'img', 'aria-label': `Posición media de cada documento en el eje ${eje.eje}` });
  svg.append(h('svg:line', { x1: pad, y1: y0, x2: W - pad, y2: y0, stroke: COLORES.borde2, 'stroke-width': 2 }));
  svg.append(h('svg:line', { x1: X(0), y1: y0 - 8, x2: X(0), y2: y0 + 8, stroke: COLORES.texto3, 'stroke-width': 1.5 }));
  svg.append(h('svg:text', { x: X(0), y: H - 3, 'text-anchor': 'middle', 'font-size': 9.5, fill: COLORES.texto3 }, '0 = promedio'));
  svg.append(h('svg:text', { x: pad - 4, y: y0 + 4, 'text-anchor': 'end', 'font-size': 12, fill: COLORES.texto2 }, '−'));
  svg.append(h('svg:text', { x: W - pad + 4, y: y0 + 4, 'font-size': 12, fill: COLORES.texto2 }, '+'));
  // etiquetas en 4 carriles (arriba/abajo, cerca/lejos) sin que se pisen
  const carriles = [-20, 30, -38, 48];
  const ocupados = carriles.map(() => []);
  eje.por_fuente.forEach((f) => {
    const x = X(f.media);
    const texto = cortoFuente(f.fuente);
    const medio = (texto.length * 6.3) / 2 + 4;
    let c = carriles.findIndex((_, j) => ocupados[j].every(([a, b]) => x + medio < a || x - medio > b));
    if (c < 0) c = 0;
    ocupados[c].push([x - medio, x + medio]);
    const dy = carriles[c];
    svg.append(h('svg:line', { x1: x, y1: y0, x2: x, y2: y0 + dy + (dy < 0 ? 4 : -10), stroke: colorFuente(f.fuente_indice), 'stroke-width': 1 }));
    svg.append(h('svg:text', { x, y: y0 + dy, 'text-anchor': 'middle', 'font-size': 10.5, fill: COLORES.texto }, texto));
  });
  eje.por_fuente.forEach((f) => {
    svg.append(h('svg:circle', { cx: X(f.media), cy: y0, r: 5.5, fill: colorFuente(f.fuente_indice), stroke: '#0a0e17', 'stroke-width': 1.5 },
      h('svg:title', {}, `${f.fuente}: media ${formatear(f.media)} (${f.n} trozos)`)));
  });
  el.append(svg);
  el.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, `cada círculo = dónde cae, en promedio, cada documento${horizontal ? '' : ' (en el mapa: − abajo, + arriba)'}`));
  const chips = (ps) => h('div', { class: 'chips' }, ps.slice(0, 6).map((w) => h('span', { class: 'chip-palabra', 'data-tip': `aparece en ${w.trozos} trozos · coordenada media ${formatear(w.media)}` }, w.palabra)));
  el.append(h('div', { class: 'eje-palabras' },
    h('div', { class: 'lado' }, h('span', { class: 'etiqueta' }, `${horizontal ? '← izquierda' : '↓ abajo'} (−)`), chips(eje.palabras.negativo)),
    h('div', { class: 'lado der' }, h('span', { class: 'etiqueta' }, `(+) ${horizontal ? 'derecha →' : 'arriba ↑'}`), chips(eje.palabras.positivo))));
  const palabrasN = eje.palabras.negativo.slice(0, 3).map((w) => w.palabra).join(', ');
  const palabrasP = eje.palabras.positivo.slice(0, 3).map((w) => w.palabra).join(', ');
  el.append(h('p', { style: { fontSize: '13.5px', margin: 0 } }, conGlosario(
    `En este mapa, el eje ${eje.eje} va de **«${nombreFuente(neg)}»** (${palabrasN}) a **«${nombreFuente(pos)}»** (${palabrasP}). Nadie le puso ese nombre: lo deducimos mirando qué queda en cada punta. Con otros documentos, el eje significaría otra cosa.`)));
  const botonTrozo = (t) => h('button', {
    class: 'btn btn-chico btn-fantasma', type: 'button', style: { borderColor: alfa(colorFuente(t.fuente_indice), 0.6) },
    'data-tip': `${t.fuente} · coordenada ${formatear(t.valor)}\nclic = ver detalle`, onclick: () => mostrarDetalle(t.id, { desplazar: true }),
  }, recortar(t.seccion, 22));
  el.append(h('div', { class: 'pila', style: { gap: '4px' } },
    h('span', { class: 'etiqueta' }, 'trozos en las puntas'),
    h('div', { class: 'fila', style: { gap: '4px' } }, h('span', { class: 'secundario mono', style: { fontSize: '11px' } }, '−'), eje.trozos_negativos.map(botonTrozo)),
    h('div', { class: 'fila', style: { gap: '4px' } }, h('span', { class: 'secundario mono', style: { fontSize: '11px' } }, '+'), eje.trozos_positivos.map(botonTrozo))));
  return el;
}

function tarjetaCuadrantes() {
  const { ejes } = E;
  const el = h('div', { class: 'eje-card' });
  el.append(h('div', { class: 'eje-card-cab' }, h('b', {}, 'LOS 4 CUADRANTES'), h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'pasa el ratón: se marcan en el mapa')));
  const plano = h('div', { class: 'cuadrantes-plano' });
  const porNombre = Object.fromEntries(ejes.cuadrantes.map((c) => [c.cuadrante, c]));
  for (const nombre of ['II', 'I', 'III', 'IV']) {
    const c = porNombre[nombre];
    if (!c) continue;
    const apilada = h('div', { class: 'apilada' }, c.por_fuente.map((f) => h('div', {
      style: { width: `${(f.n / (c.n || 1)) * 100}%`, background: colorFuente(f.fuente_indice) },
      'data-tip': `${f.fuente}: ${f.n} trozos`,
    })));
    plano.append(h('div', {
      class: 'cuad-card',
      onmouseenter: () => E.mapa.resaltar(E.idsCuadrante[nombre], { color: COLORES.texto }),
      onmouseleave: () => restaurarResaltado(),
    },
    h('div', { class: 'nombre' }, nombre, h('span', {}, `${c.signos} · ${c.n} trozos`)),
    apilada,
    h('div', { class: 'frase' }, c.dominante ? `Sobre todo «${nombreFuente(c.dominante)}» (${pct(c.fraccion_dominante, 0)})` : 'Vacío')));
  }
  el.append(plano);
  el.append(h('p', { style: { fontSize: '13px', margin: 0 } }, conGlosario('Un [[cuadrantes|cuadrante]] es solo una cuarta parte del mapa, contada desde el centro (0, 0). No es una categoría que el modelo conozca: es una forma cómoda de decir «por esta zona hay trozos de tal tema». Los temas se agrupan solos porque sus [[embedding|embeddings]] se parecen.')));
  el.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'barra de colores = de qué documentos son los trozos de ese cuadrante'));
  return el;
}

// =============================================================================================
// 05 · LA SOMBRA (analogía de la PCA) + VARIANZA EXPLICADA
// =============================================================================================
function nubeSombra() {
  let s = 20240611;
  const azar = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
  const gauss = () => { const u = Math.max(1e-9, azar()); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * azar()); };
  const a0 = (-45 * Math.PI) / 180; // dirección larga de la nube: se ve horizontal en la vista 3D
  const e = [Math.cos(a0), 0, Math.sin(a0)];
  const pts = [];
  const desv = [0.32, -0.28, 0.12];
  for (let g = 0; g < 3; g++) {
    for (let i = 0; i < 16; i++) {
      const t = (g - 1) * 1.65;
      pts.push({ p: [t * e[0] + gauss() * 0.3, desv[g] + gauss() * 0.3, t * e[2] + gauss() * 0.3], g });
    }
  }
  const media = [0, 1, 2].map((d) => pts.reduce((m, q) => m + q.p[d], 0) / pts.length);
  pts.forEach((q) => { q.p = q.p.map((v, d) => v - media[d]); });
  return pts;
}

function varianzaSombra(pts, theta) {
  const u = [Math.cos(theta), 0, Math.sin(theta)];
  let vs = 0; let vy = 0; let vt = 0;
  for (const { p } of pts) {
    const sProj = p[0] * u[0] + p[2] * u[2];
    vs += sProj * sProj; vy += p[1] * p[1]; vt += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
  }
  return (vs + vy) / vt;
}

function panelSombra(rejilla) {
  const { ejes } = E;
  const p = panel({
    numero: 5, titulo: 'De 1024 dimensiones a 2: la sombra',
    queVes: 'Por qué el mapa es solo una aproximación. A la izquierda, una nube de puntos en 3D y su sombra en la pared: girar la linterna cambia lo que se ve. A la derecha, cuánta información real conserva nuestro mapa.',
    ayuda: 'La [[pca|PCA]] (análisis de componentes principales) hace con 1024 dimensiones lo mismo que la linterna con 3: elige la dirección desde la que la sombra queda **más extendida** (más [[varianza-explicada|varianza]]), porque ahí se distinguen mejor los puntos. Matemáticamente son los vectores propios de la matriz de covarianza (numpy los calcula con `np.linalg.svd`).',
  });
  rejilla.append(p);
  const grid = h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(380px, 100%), 1fr))', gap: '18px' } });
  p.cuerpo.append(grid);

  // --- izquierda: la sombra
  const izq = h('div', { class: 'pila' });
  grid.append(izq);
  const pts = nubeSombra();
  let mejor = 0; let mejorV = 0;
  for (let g = 0; g <= 180; g += 0.5) { const v = varianzaSombra(pts, (g * Math.PI) / 180); if (v > mejorV) { mejorV = v; mejor = g; } }
  let grados = 45;
  const lienzo = crearLienzo(izq, { alto: 270, dibujar: (g, w, alto) => dibujarSombra(g, w, alto, pts, (grados * Math.PI) / 180) });
  E.limpiezas.push(() => lienzo.destruir());
  const relleno = h('div', { class: 'relleno' });
  const valorPct = h('b', {});
  const medidorEl = h('div', { class: 'sombra-medidor' }, h('span', { class: 'etiqueta' }, 'la sombra conserva'), h('div', { class: 'pista' }, relleno), valorPct);
  const actualizarPct = () => {
    const v = varianzaSombra(pts, (grados * Math.PI) / 180);
    relleno.style.width = `${v * 100}%`;
    valorPct.textContent = pct(v, 0);
    valorPct.style.color = Math.abs(grados - mejor) < 4 ? COLORES.top : COLORES.texto;
  };
  const contDes = h('div');
  const des = deslizador(contDes, {
    etiqueta: 'gira la linterna', min: 0, max: 180, paso: 1, valor: grados, formato: (x) => `${x}°`,
    alCambiar: (x) => { cancelAnimationFrame(E.rafSombra); grados = x; lienzo.redibujar(); actualizarPct(); },
  });
  const irAMejor = () => new Promise((resolver) => {
    cancelAnimationFrame(E.rafSombra);
    const desde = grados; const t0 = performance.now(); const dur = movimientoReducido() ? 0 : 1100;
    let hecho = false;
    const paso = (t) => {
      if (hecho) return;
      if (!E) { hecho = true; return resolver(); }
      const k = dur ? Math.min(1, (t - t0) / dur) : 1;
      grados = desde + (mejor - desde) * suavizado.entradaSalida(k);
      des.poner(Math.round(grados)); lienzo.redibujar(); actualizarPct();
      if (k < 1) E.rafSombra = requestAnimationFrame(paso); else { hecho = true; resolver(); }
    };
    E.rafSombra = requestAnimationFrame(paso);
    // respaldo si requestAnimationFrame está frenado (pestaña en segundo plano)
    setTimeout(() => { if (!hecho) paso(t0 + dur); }, dur + 400);
  });
  const btnMejor = h('button', { class: 'btn btn-primario btn-chico', type: 'button', onclick: irAMejor }, '✦ ÁNGULO DE LA PCA');
  izq.append(medidorEl, h('div', { class: 'sombra-controles' }, contDes, btnMejor));
  izq.append(h('p', { class: 'lectura' }, 'sombra más extendida y con los 3 grupos separados = más información conservada · con la linterna mal puesta, los grupos se tapan'));
  prediccion(izq, {
    titulo: 'Antes de pulsar el botón: ¿qué crees?',
    pregunta: '¿Qué ángulo elige la PCA para la linterna?',
    opciones: ['El que deja la sombra más extendida (los grupos separados)', 'El que deja la sombra más pequeña y ordenada', 'Uno al azar: cualquiera sirve'],
    correcta: 0,
    alRevelar: () => irAMejor(),
    explicacion: () => conGlosario(`La PCA busca la dirección con más [[varianza-explicada|varianza]]: donde los puntos están más repartidos. Aquí es ${mejor}° y la sombra conserva el ${pct(mejorV, 0)} de la información. En nuestro mapa real pasa lo mismo, pero de 1024 a 2 dimensiones: por eso conserva mucho menos (${pct(ejes.varianza_mapa, 0)}).`),
  });
  actualizarPct();

  // --- derecha: varianza explicada real
  const der = h('div', { class: 'pila' });
  grid.append(der);
  der.append(h('div', { class: 'subtitulo-mini' }, conGlosario('¿Cuánta información conserva NUESTRO mapa? ([[varianza-explicada|varianza explicada]])')));
  const [v1, v2] = ejes.varianza_explicada;
  der.append(h('div', { class: 'var-apilada', role: 'img', 'aria-label': `Eje 1 ${pct(v1)}, eje 2 ${pct(v2)}, resto ${pct(ejes.varianza_resto)}` },
    h('div', { style: { width: `${v1 * 100}%`, background: COLORES.vector, color: '#04121a' }, 'data-tip': 'Eje 1 del mapa' }, `eje 1 · ${pct(v1)}`),
    h('div', { style: { width: `${v2 * 100}%`, background: alfa(COLORES.vector, 0.55), color: '#04121a' }, 'data-tip': 'Eje 2 del mapa' }, pct(v2, 0)),
    h('div', { style: { flex: 1, background: '#1a2438', color: COLORES.texto2 }, 'data-tip': 'Lo que la sombra NO muestra' }, `no se ve en el mapa · ${pct(ejes.varianza_resto)}`)));
  der.append(graficoVarianza(ejes.varianza_componentes));
  der.append(h('p', { class: 'lectura' }, 'barra más alta = esa dirección separa más los trozos · en cian, las 2 que usa el mapa'));
  der.append(h('div', { class: 'caja-info' }, conGlosario(
    `El mapa conserva el **${pct(ejes.varianza_mapa)}** de la información; el ${pct(ejes.varianza_resto)} restante está repartido en otras direcciones. Con ${ejes.n} trozos solo hay ${ejes.componentes_con_informacion} direcciones con información, y harían falta **${ejes.componentes_para_80}** para conservar el 80 %. Por eso la búsqueda **nunca** usa el mapa: compara los vectores completos de ${ejes.dimensiones} [[dimension|dimensiones]]. El mapa es solo para que tú lo veas.`)));
}

function graficoVarianza(vals) {
  const W = 440; const H = 170; const pl = 34; const pb = 26; const pt = 14;
  const max = Math.max(...vals) * 1.15;
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'var-svg', role: 'img', 'aria-label': 'Varianza explicada por cada componente de la PCA' });
  const ancho = (W - pl - 8) / vals.length;
  const Y = (v) => pt + (1 - v / max) * (H - pt - pb);
  for (const tick of [0, 0.05, 0.1]) {
    if (tick > max) continue;
    svg.append(h('svg:line', { x1: pl, x2: W - 4, y1: Y(tick), y2: Y(tick), stroke: COLORES.borde, 'stroke-width': 1 }));
    svg.append(h('svg:text', { x: pl - 4, y: Y(tick) + 3, 'text-anchor': 'end', 'font-size': 9.5, fill: COLORES.texto3 }, `${Math.round(tick * 100)}%`));
  }
  vals.forEach((v, i) => {
    const x = pl + i * ancho + 4;
    const enMapa = i < 2;
    svg.append(h('svg:rect', { x, y: Y(v), width: ancho - 8, height: Y(0) - Y(v), rx: 2, fill: enMapa ? COLORES.vector : COLORES.borde2 },
      h('svg:title', {}, `Componente ${i + 1}: ${pct(v)} de la información${enMapa ? ' (sale en el mapa)' : ''}`)));
    svg.append(h('svg:text', { x: x + (ancho - 8) / 2, y: Y(v) - 3, 'text-anchor': 'middle', 'font-size': 9, fill: enMapa ? COLORES.vector : COLORES.texto2 }, `${(v * 100).toFixed(1)}`));
    svg.append(h('svg:text', { x: x + (ancho - 8) / 2, y: H - pb + 13, 'text-anchor': 'middle', 'font-size': 10, fill: COLORES.texto2 }, String(i + 1)));
  });
  svg.append(h('svg:text', { x: pl, y: H - 2, 'font-size': 9.5, fill: COLORES.texto3 }, 'componente (dirección) de la PCA, de más a menos importante →'));
  return svg;
}

function dibujarSombra(g, w, alto, pts, theta) {
  const mono = '"Cascadia Mono", Consolas, monospace';
  g.fillStyle = '#080c15';
  g.fillRect(0, 0, w, alto);
  const wIzq = Math.round(w * 0.56);
  const S = Math.min(wIzq, alto) / 6.2;
  const cx = wIzq / 2 + 10; const cy = alto / 2 + 6;
  const P = (x, y, z) => [cx + (x - z) * 0.866 * S, cy - y * S + (x + z) * 0.5 * S];
  const u = [Math.cos(theta), 0, Math.sin(theta)];
  const n = [-Math.sin(theta), 0, Math.cos(theta)];
  // la pared: plano (u, y) desplazado hacia atrás
  const D = 2.6;
  const o = [-n[0] * D, 0, -n[2] * D];
  const esquina = (a, b) => P(o[0] + u[0] * a, o[1] + b, o[2] + u[2] * a);
  const c1 = esquina(-2.9, -1.7); const c2 = esquina(2.9, -1.7); const c3 = esquina(2.9, 1.7); const c4 = esquina(-2.9, 1.7);
  g.beginPath(); g.moveTo(...c1); g.lineTo(...c2); g.lineTo(...c3); g.lineTo(...c4); g.closePath();
  g.fillStyle = 'rgba(34,211,238,0.05)'; g.fill();
  g.strokeStyle = COLORES.borde2; g.lineWidth = 1; g.stroke();
  g.font = `10px ${mono}`; g.fillStyle = COLORES.texto2;
  g.fillText('pared', c4[0] + 4, c4[1] + 12);
  // ejes 3D tenues
  g.strokeStyle = 'rgba(86,98,122,0.45)';
  for (const [a, b] of [[[-2.2, 0, 0], [2.2, 0, 0]], [[0, -1.6, 0], [0, 1.6, 0]], [[0, 0, -2.2], [0, 0, 2.2]]]) {
    g.beginPath(); g.moveTo(...P(...a)); g.lineTo(...P(...b)); g.stroke();
  }
  // sombras sobre la pared
  for (const { p } of pts) {
    const sProj = p[0] * u[0] + p[2] * u[2];
    const [x, y] = P(o[0] + u[0] * sProj, p[1], o[2] + u[2] * sProj);
    g.fillStyle = 'rgba(125,138,163,0.55)';
    g.beginPath(); g.arc(x, y, 2.6, 0, Math.PI * 2); g.fill();
  }
  // la nube
  for (const { p, g: grupo } of pts) {
    const [x, y] = P(...p);
    g.fillStyle = PALETA_FUENTES[grupo];
    g.beginPath(); g.arc(x, y, 3.6, 0, Math.PI * 2); g.fill();
  }
  // linterna: flecha desde delante hacia la pared
  const desde = P(n[0] * 3.1, 1.2, n[2] * 3.1);
  const hasta = P(n[0] * 1.9, 0.9, n[2] * 1.9);
  g.strokeStyle = COLORES.texto; g.fillStyle = COLORES.texto; g.lineWidth = 2;
  g.beginPath(); g.moveTo(...desde); g.lineTo(...hasta); g.stroke();
  const ang = Math.atan2(hasta[1] - desde[1], hasta[0] - desde[0]);
  g.beginPath(); g.moveTo(...hasta);
  g.lineTo(hasta[0] - 8 * Math.cos(ang - 0.45), hasta[1] - 8 * Math.sin(ang - 0.45));
  g.lineTo(hasta[0] - 8 * Math.cos(ang + 0.45), hasta[1] - 8 * Math.sin(ang + 0.45));
  g.closePath(); g.fill();
  g.font = `10px ${mono}`;
  g.fillText('linterna', desde[0] - 20, desde[1] - 6);
  g.fillStyle = COLORES.texto2;
  g.fillText('EL OBJETO (3D)', 8, 14);

  // derecha: la pared vista de frente = el "mapa"
  const x0 = wIzq + 8; const ancho = w - x0 - 8;
  g.strokeStyle = COLORES.borde2; g.lineWidth = 1;
  g.strokeRect(x0, 22, ancho, alto - 34);
  g.fillStyle = COLORES.texto2;
  g.fillText('LA PARED = EL MAPA 2D', x0, 14);
  const mx = x0 + ancho / 2; const my = 22 + (alto - 34) / 2;
  const esc = Math.min(ancho / 6, (alto - 34) / 3.8);
  g.strokeStyle = 'rgba(43,58,85,0.7)';
  g.beginPath(); g.moveTo(x0, my); g.lineTo(x0 + ancho, my); g.moveTo(mx, 22); g.lineTo(mx, alto - 12); g.stroke();
  for (const { p, g: grupo } of pts) {
    const sProj = p[0] * u[0] + p[2] * u[2];
    g.fillStyle = alfa(PALETA_FUENTES[grupo], 0.9);
    g.beginPath(); g.arc(mx + sProj * esc, my - p[1] * esc, 3.4, 0, Math.PI * 2); g.fill();
  }
}

// =============================================================================================
// 06 · VECTORIAL vs BM25 vs HÍBRIDA
// =============================================================================================
function panelModos(rejilla) {
  const p = panel({
    numero: 6, titulo: 'Tres formas de buscar: vectorial · híbrida · BM25', acento: 'bm25',
    queVes: 'La misma pregunta buscada de tres maneras. Izquierda: por significado ([[busqueda-semantica|vectorial]]). Derecha: por palabras exactas ([[bm25|BM25]]). En medio: la mezcla de las dos ([[busqueda-hibrida|híbrida]], con [[rrf|RRF]]). Las líneas muestran a qué puesto llega cada trozo en la híbrida.',
    ayuda: '**Vectorial**: compara [[embedding|embeddings]] con el [[coseno]]; entiende sinónimos y frases distintas que significan lo mismo, pero puede confundir códigos o nombres raros. **BM25**: cuenta palabras idénticas (sin tildes ni mayúsculas) y da más peso a las palabras raras ([[tf-idf|IDF]]); es imbatible con códigos exactos, pero no sabe que «perrito» ≈ «perro». **Híbrida**: junta las dos listas con RRF (panel 07).',
  });
  rejilla.append(p);
  E.panelModos = p;
  const izq = h('div', { class: 'modos-izq' });
  const der = h('div', {});
  p.cuerpo.append(h('div', { class: 'modos-grid' }, izq, der));

  const contSeg = h('div');
  izq.append(contSeg);
  const contenidoCaso = h('div', { class: 'pila' });
  izq.append(contenidoCaso);
  E.palabrasCont = h('div', { class: 'pila', style: { gap: '6px' } });
  izq.append(E.palabrasCont);

  E.cmpCont = der;
  vaciar(der).append(h('div', { class: 'vacio' }, 'Elige un caso, responde la predicción y aquí verás los tres rankings lado a lado.'));
  E.cmpCuenta = null;

  const elegir = (id, preguntaLibre) => {
    vaciar(contenidoCaso);
    vaciar(E.palabrasCont);
    vaciar(der).append(h('div', { class: 'vacio' }, id === 'libre' ? 'Escribe tu pregunta y pulsa COMPARAR.' : 'Responde la predicción de la izquierda: entonces se hace la búsqueda real y verás los tres rankings.'));
    if (id === 'libre') {
      const input = h('input', { type: 'search', class: 'campo-consulta', placeholder: 'Tu pregunta…', value: preguntaLibre || '', 'aria-label': 'Pregunta para comparar' });
      const btn = h('button', { class: 'btn btn-consulta', type: 'button' }, 'COMPARAR ▶');
      const lanzar = async () => {
        const q = input.value.trim();
        if (!q) { input.focus(); return; }
        btn.disabled = true;
        try { await compararModos(q, null); } catch (e) { if (e.name !== 'AbortError') mostrarError(der, e); } finally { btn.disabled = false; }
      };
      btn.onclick = lanzar;
      input.addEventListener('keydown', (e) => { if (e.key === 'Enter') lanzar(); });
      contenidoCaso.append(h('div', { class: 'experimento-titulo' }, h('span', { class: 'si' }, 'MODO LIBRE'), ' · prueba tus propias preguntas'),
        h('div', { class: 'modos-libre' }, input, btn),
        h('div', { class: 'mapa-sugerencias' }, ['NB-2207', 'error E-58', '¿aceptan perritos?', '¿Cuánto cuesta el Café Aurora?', 'propinas'].map((s) =>
          h('button', { type: 'button', onclick: () => { input.value = s; lanzar(); } }, s))));
      if (preguntaLibre) lanzar();
      return;
    }
    const caso = CASOS.find((c) => c.id === id);
    contenidoCaso.append(h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, 'la pregunta'),
      h('div', { class: 'mono', style: { color: COLORES.consulta, fontSize: '15px' } }, `«${caso.pregunta}»`),
      h('div', { style: { marginTop: '6px', fontSize: '13.5px' } }, conGlosario(caso.contexto))));
    prediccion(contenidoCaso, {
      pregunta: caso.pregunta_pred,
      opciones: caso.opciones,
      correcta: caso.correcta,
      alRevelar: () => compararModos(caso.pregunta, caso.contiene),
      explicacion: (_eleccion, _acierto, res) => explicarCaso(caso, res),
    });
  };
  E.elegirCaso = elegir;
  E.segCaso = segmentado(contSeg, [
    ...CASOS.map((c) => ({ valor: c.id, texto: c.corto, tip: `«${c.pregunta}»` })),
    { valor: 'libre', texto: 'LIBRE', tip: 'Escribe tu propia pregunta' },
  ], { valor: 'codigo', alCambiar: (v) => elegir(v), etiqueta: 'Caso guiado' });
  E.segCaso.el.style.flexWrap = 'wrap';
  elegir('codigo');
  p.cuerpo.append(h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap' } },
    enlaceProfundizar(E.M, 14, 'Los mandos de BM25: k1 y b'), enlaceProfundizar(E.M, 15, 'Meter errores de tipeo')));
}

async function compararModos(pregunta, contiene) {
  E.panelModos.ponerEstado('vivo');
  try {
    const res = await post('/api/mapa/comparar', { pregunta, k: N_COMPARAR }, { senal: E.ctx.senal });
    if (!E) return res;
    E.cmp = res;
    const objetivo = contiene ? res.trozos.find((t) => t.texto.includes(contiene))?.id : null;
    pintarComparador(res, objetivo);
    pintarPalabras(res);
    pintarRrf(res, objetivo);
    E.panelModos.ponerEstado(`${Math.round(res.tiempos.ms_embed + res.tiempos.ms_vectorial + res.tiempos.ms_bm25 + res.tiempos.ms_hibrido)} ms`, 'ok');
    return res;
  } catch (e) {
    E?.panelModos.ponerEstado('ERROR', 'error');
    throw e;
  }
}

function explicarCaso(caso, res) {
  if (!res || res instanceof Error) return `No pude hacer la búsqueda real: ${res?.message || 'error desconocido'}.`;
  const obj = res.trozos.find((t) => t.texto.includes(caso.contiene));
  if (!obj) return 'No encontré el trozo correcto en la colección (¿cambiaron los documentos?).';
  const rv = obj.rango_vectorial; const rb = obj.rango_bm25; const rh = obj.rango_hibrido;
  const otros = res.trozos.filter((t) => t.id !== obj.id);
  const segundoV = Math.max(...otros.map((t) => t.score_vectorial));
  const segundoB = Math.max(...otros.map((t) => t.score_bm25));
  let texto = `**Resultado real:** el trozo correcto quedó **#${rv} en vectorial**, **#${rb} en BM25** y **#${rh} en la híbrida**. `;
  if (caso.id === 'codigo') {
    texto += rv > 1
      ? 'La vectorial ve «código» y lo asocia con «Códigos de error» (significado parecido), así que pone otros trozos delante. '
      : 'Esta vez la vectorial también acertó, pero con poco margen. ';
    texto += 'BM25 busca la palabra exacta «nb-2207»: es rara (solo está en 1 trozo), así que pesa muchísimo. Códigos, nombres propios y números son el punto fuerte de [[bm25|BM25]]. ';
  } else if (caso.id === 'perrito') {
    texto += `BM25 no encuentra «perritos», «permiten» ni «cafeteria» en ningún trozo; solo coincide en palabras de relleno («se», «en», «la»), así que su orden es casi azar${rb > 1 ? ' y pone otro trozo delante' : ''}. La vectorial entiende que perrito ≈ perro ≈ mascota: eso es la [[busqueda-semantica|búsqueda semántica]]. `;
  } else {
    texto += `Con la palabra exacta y el mismo significado, las dos aciertan. Pero mira los scores: BM25 le da **${formatear(obj.score_bm25, 2)}** al correcto y como mucho ${formatear(segundoB, 2)} a otro; la vectorial, **${formatear(obj.score_vectorial)}** contra ${formatear(segundoV)}. Con palabras exactas, BM25 está mucho más «seguro». `;
  }
  texto += `La híbrida suma los puestos de las dos con [[rrf|RRF]] y lo deja **#${rh}**: no necesitas adivinar qué método conviene en cada pregunta. La cuenta está en el panel 07.`;
  return conGlosario(texto);
}

function pintarPalabras(res) {
  vaciar(E.palabrasCont);
  E.palabrasCont.append(h('div', { class: 'etiqueta' }, 'Lo que ve BM25 de tu pregunta'));
  E.palabrasCont.append(h('div', { class: 'palabras-pregunta' }, res.palabras_pregunta.map((w) => h('span', {
    class: `palabra-bm25 ${w.en_trozos === 0 ? 'inutil' : ''}`,
    'data-tip': w.en_trozos === 0 ? `«${w.palabra}» no aparece en ningún trozo: BM25 no puede usarla` : `«${w.palabra}» aparece en ${w.en_trozos} de ${res.n} trozos · peso (IDF) ${formatear(w.idf, 2)}\nmás rara = más peso`,
  }, w.palabra, h('small', {}, w.en_trozos === 0 ? '0 trozos' : `${w.en_trozos} tr · ${formatear(w.idf, 1)}`)))));
  E.palabrasCont.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, conGlosario('BM25 parte la pregunta en palabras (minúsculas, sin tildes). Tachadas = no están en ningún trozo. El número de la derecha es su peso ([[tf-idf|IDF]]): las palabras raras pesan más que «la» o «en».')));
}

function pintarComparador(res, objetivoId) {
  const der = vaciar(E.cmpCont);
  const porId = new Map(res.trozos.map((t) => [t.id, t]));
  const cont = h('div', { class: 'comparador-rankings' });
  const svg = h('svg:svg', { class: 'cr-svg', 'aria-hidden': 'true' });
  cont.append(svg);
  const filas = { vectorial: new Map(), hibrido: new Map(), bm25: new Map() };
  let fijado = null;
  const cuenta = h('div', { class: 'cr-cuenta', 'aria-live': 'polite' }, 'Pasa el ratón por un trozo (o haz clic para fijarlo) y verás su cuenta RRF y sus líneas.');
  const columnas = [
    ['vectorial', 'Vectorial', 'por significado · coseno'],
    ['hibrido', 'Híbrida (RRF)', 'V/B = puesto en cada lista'],
    ['bm25', 'BM25', 'por palabras exactas · sin tope'],
  ];
  const activar = (id) => {
    const activo = id || fijado;
    cont.classList.toggle('con-activo', !!activo);
    cont.querySelectorAll('[data-id]').forEach((n) => n.classList.toggle('activo', n.dataset.id === activo));
    if (!activo) return;
    const t = porId.get(activo);
    const parte = (r, aporte, en) => (en ? `#${r} → 1/(60+${r}) = ${formatear(aporte, 6)}` : `#${r} → fuera del top-${res.candidatos}, aporta 0`);
    vaciar(cuenta).append(h('b', {}, `«${recortar(t.seccion, 34)}»`), ` · vectorial ${parte(t.rango_vectorial, t.aporte_vectorial, t.en_top_vectorial)}`,
      ` · BM25 ${parte(t.rango_bm25, t.aporte_bm25, t.en_top_bm25)}`, h('br'),
      '= ', h('b', { style: { color: COLORES.top } }, `RRF ${formatear(t.score_hibrido, 6)}`), ` → puesto #${t.rango_hibrido} en la híbrida`,
      t.en_top_bm25 && t.score_bm25 === 0 ? h('span', { style: { color: COLORES.consulta } }, ' · ⚠ BM25 le dio 0: su puesto en BM25 es al azar') : null);
  };
  for (const [modo, titulo, sub] of columnas) {
    const col = h('div', { class: 'cr-col' }, h('div', { class: `cr-cab ${modo}` }, titulo, h('small', {}, sub)));
    res.top[modo].forEach((id, i) => {
      const t = porId.get(id);
      const s = modo === 'vectorial' ? formatear(t.score_vectorial) : modo === 'bm25' ? formatear(t.score_bm25, 2) : `V${t.rango_vectorial}·B${t.rango_bm25}`;
      const tip = `${nombreFuente(t.fuente)} › ${t.seccion}\ncoseno ${formatear(t.score_vectorial)} (#${t.rango_vectorial}) · BM25 ${formatear(t.score_bm25, 2)} (#${t.rango_bm25}) · RRF ${formatear(t.score_hibrido, 6)} (#${t.rango_hibrido})${t.coincidencias.length ? `\npalabras en común: ${t.coincidencias.join(', ')}` : '\nninguna palabra en común con la pregunta'}`;
      const fila = h('div', {
        class: `cr-fila ${id === objetivoId ? 'objetivo' : ''}`, 'data-id': id, 'data-tip': tip,
        style: { animationDelay: movimientoReducido() ? '0ms' : `${i * 45}ms` },
        onmouseenter: () => activar(id), onmouseleave: () => activar(null),
        onclick: () => { fijado = fijado === id ? null : id; activar(fijado); },
      }, h('span', { class: 'p' }, `#${i + 1}`), h('span', { class: 'm', style: { background: colorFuente(t.fuente_indice) } }),
      h('span', { class: 'e' }, t.seccion), h('span', { class: 's' }, s));
      filas[modo].set(id, fila);
      col.append(fila);
    });
    cont.append(col);
  }
  der.append(cont, cuenta);
  der.append(h('div', { class: 'fila', style: { marginTop: '8px', gap: '14px' } },
    h('div', { class: 'leyenda' },
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra', style: { background: COLORES.top } }), '✔ el trozo correcto'),
      h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.texto2 } }), 'línea = mismo trozo en las dos listas (color = documento)'),
      h('span', { class: 'leyenda-item' }, h('span', { class: 'mono', style: { fontSize: '11px' } }, '→#12'), '= en la híbrida queda más abajo'))));
  der.append(h('p', { class: 'lectura' }, 'arriba = mejor puesto · sigue las líneas: un trozo que está arriba en las dos listas sube en la híbrida'));

  const dibujar = () => {
    if (!cont.isConnected) return;
    const base = cont.getBoundingClientRect();
    if (!base.width) return;
    vaciar(svg);
    svg.setAttribute('viewBox', `0 0 ${base.width} ${base.height}`);
    const medio = (el) => { const r = el.getBoundingClientRect(); return { l: r.left - base.left, r: r.right - base.left, y: r.top - base.top + r.height / 2 }; };
    const curva = (x1, y1, x2, y2, color, ancho, id) => {
      const dx = (x2 - x1) / 2;
      svg.append(h('svg:path', { d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`, stroke: color, 'stroke-width': ancho, 'data-id': id, opacity: 0.85 }));
    };
    const cabo = (x, y, dir, texto, id) => {
      svg.append(h('svg:path', { d: `M ${x} ${y} l ${dir * 14} 0`, stroke: COLORES.texto3, 'stroke-width': 1.2, 'stroke-dasharray': '3 2', 'data-id': id }));
      svg.append(h('svg:text', { x: x + dir * 17, y: y + 3.5, 'text-anchor': dir > 0 ? 'start' : 'end', 'font-size': 10, fill: COLORES.texto2, 'font-family': 'Cascadia Mono, Consolas, monospace', 'data-id': id }, texto));
    };
    for (const [id, fh] of filas.hibrido) {
      const mh = medio(fh);
      const t = porId.get(id);
      const color = id === objetivoId ? COLORES.top : colorFuente(t.fuente_indice);
      const ancho = id === objetivoId ? 2.6 : 1.6;
      const fv = filas.vectorial.get(id);
      if (fv) { const mv = medio(fv); curva(mv.r, mv.y, mh.l, mh.y, color, ancho, id); }
      const fb = filas.bm25.get(id);
      if (fb) { const mb = medio(fb); curva(mb.l, mb.y, mh.r, mh.y, color, ancho, id); }
    }
    for (const [modo, dir] of [['vectorial', 1], ['bm25', -1]]) {
      for (const [id, f] of filas[modo]) {
        if (filas.hibrido.has(id)) continue;
        const m = medio(f);
        cabo(dir > 0 ? m.r : m.l, m.y, dir, `→#${porId.get(id).rango_hibrido}`, id);
      }
    }
  };
  const ro = new ResizeObserver(() => dibujar());
  ro.observe(cont);
  E.roCmp?.disconnect();
  E.roCmp = ro;
  E.limpiezas.push(() => ro.disconnect());
  requestAnimationFrame(dibujar);
  setTimeout(dibujar, movimientoReducido() ? 0 : 700);
}

// =============================================================================================
// 07 · RRF CON LA CUENTA VISIBLE
// =============================================================================================
function panelRrf(rejilla) {
  const p = panel({
    numero: 7, titulo: 'RRF: así se mezclan dos rankings', acento: 'top',
    queVes: 'La cuenta exacta de la búsqueda [[busqueda-hibrida|híbrida]]. Cada trozo gana puntos según su **puesto** en cada lista. No se mezclan los scores (no se pueden comparar: el coseno va de −1 a 1 y BM25 no tiene tope), solo los puestos.',
    ayuda: '[[rrf|RRF]] = Reciprocal Rank Fusion («fusión por rango recíproco»). La constante 60 viene del artículo original (Cormack y otros, 2009). Es la misma cuenta que `comun.fusion_rrf` del curso: solo entran los 20 primeros de cada método (`comun.buscar_hibrido`, candidatos=20).',
  });
  rejilla.append(p);
  E.rrfCuerpo = h('div', {});
  p.cuerpo.append(h('div', { class: 'rrf-formula' },
    'RRF(trozo) = 1 / (60 + ', h('span', { class: 'v' }, 'puesto en vectorial'), ') + 1 / (60 + ', h('span', { class: 'b' }, 'puesto en BM25'), ')'));
  p.cuerpo.append(h('div', { class: 'rrf-grid', style: { marginTop: '12px' } }, E.rrfCuerpo, h('div', { class: 'pila' },
    h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, '¿Por qué combina lo mejor?'),
      h('ul', { style: { margin: 0, paddingLeft: '18px', fontSize: '13.5px' } },
        h('li', {}, 'Si un trozo sale arriba en las dos listas, suma dos veces: sube.'),
        h('li', {}, 'Si sale muy arriba en una sola (un código exacto en BM25, un sinónimo en vectorial), también puede ganar.'),
        h('li', {}, 'Como solo mira puestos, no importa que los scores tengan escalas distintas.'))),
    h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, '¿Por qué el 60?'),
      h('div', { style: { fontSize: '13.5px' } }, `Suaviza: 1/(60+1) = ${formatear(1 / 61, 6)} y 1/(60+2) = ${formatear(1 / 62, 6)} son casi iguales, así que ningún método «manda» solo por poner un trozo 1.º. Con 1/(0+puesto) el 1.º valdría el doble que el 2.º.`)))));
  vaciar(E.rrfCuerpo).append(h('div', { class: 'vacio' }, 'Haz una comparación en el panel 06 y aquí verás la cuenta de cada trozo.'));
  p.cuerpo.append(enlaceProfundizar(E.M, 16, 'Otra forma de mezclar: fusión ponderada α'));
}

function pintarRrf(res, objetivoId) {
  const c = vaciar(E.rrfCuerpo);
  const porId = new Map(res.trozos.map((t) => [t.id, t]));
  const filas = res.top.hibrido.map((id) => porId.get(id));
  const t1 = filas[0];
  const termino = (r, en) => (en ? `1/(60+${r})` : '0');
  c.append(h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, `Ejemplo resuelto · el #1 de «${recortar(res.pregunta, 40)}»`));
  c.append(h('div', { class: 'rrf-ejemplo' },
    `«${recortar(t1.seccion, 30)}»: ${termino(t1.rango_vectorial, t1.en_top_vectorial)} + ${termino(t1.rango_bm25, t1.en_top_bm25)} = ${formatear(t1.aporte_vectorial, 6)} + ${formatear(t1.aporte_bm25, 6)} = `,
    h('b', { style: { color: COLORES.top } }, formatear(t1.aporte_vectorial + t1.aporte_bm25, 6))));
  const fmtPos = (r, en) => h('span', { class: en ? '' : 'secundario' }, en ? `#${r}` : `#${r} (fuera del top-${res.candidatos})`);
  const fmtAporte = (v, en) => h('span', { class: en ? 'mono' : 'mono secundario' }, en ? formatear(v, 6) : '0');
  tabla(c, [
    { clave: 'rango_hibrido', titulo: '#', clase: 'num', formato: (v) => `#${v}` },
    { clave: 'seccion', titulo: 'trozo', formato: (v, f) => h('span', { style: { color: f.id === objetivoId ? COLORES.top : '' } },
      h('span', { class: 'leyenda-muestra circulo', style: { background: colorFuente(f.fuente_indice), width: '9px', height: '9px', marginRight: '6px' } }), `${f.id === objetivoId ? '✔ ' : ''}${recortar(v, 30)}`) },
    { clave: 'rango_vectorial', titulo: 'vectorial', formato: (v, f) => fmtPos(v, f.en_top_vectorial) },
    { clave: 'aporte_vectorial', titulo: '1/(60+#)', clase: 'num', formato: (v, f) => fmtAporte(v, f.en_top_vectorial) },
    { clave: 'rango_bm25', titulo: 'BM25', formato: (v, f) => h('span', {}, fmtPos(v, f.en_top_bm25), f.en_top_bm25 && f.score_bm25 === 0 ? h('span', { style: { color: COLORES.consulta }, 'data-tip': 'BM25 le dio 0 (ninguna palabra útil en común): su puesto entre los que tienen 0 es arbitrario, pero RRF igual le da puntos' }, ' ⚠') : null) },
    { clave: 'aporte_bm25', titulo: '1/(60+#)', clase: 'num', formato: (v, f) => fmtAporte(v, f.en_top_bm25) },
    { clave: 'score_hibrido', titulo: '= RRF', clase: 'num', formato: (v) => h('b', { style: { color: COLORES.top } }, formatear(v, 6)) },
  ], filas);
  const conCeros = filas.filter((f) => f.en_top_bm25 && f.score_bm25 === 0).length;
  c.append(h('p', { class: 'lectura' }, 'suma de las dos columnas 1/(60+#) = score RRF · la tabla está ordenada por ese score'));
  if (conCeros) {
    c.append(h('div', { class: 'caja-aviso', style: { marginTop: '8px' } }, conGlosario(
      `⚠ ${conCeros} de estos trozos entraron en el top-20 de BM25 **con score 0** (ninguna palabra útil en común). Entre los que tienen 0 el orden es arbitrario, pero RRF igual les da puntos por su puesto. Es una limitación real de esta receta: una mejora habitual es quitar de la lista de BM25 los trozos con score 0.`)));
  }
}

// =============================================================================================
// 08 · FUERA DE DOMINIO Y UMBRAL
// =============================================================================================
function panelUmbral(rejilla) {
  const p = panel({
    numero: 8, titulo: 'Pregunta fuera de dominio y el umbral', acento: 'consulta',
    queVes: '¿Qué pasa si preguntas algo que NO está en los documentos? La búsqueda vectorial siempre devuelve k resultados, los «menos malos». Un [[umbral-de-score|umbral]] descarta los que no se parecen lo suficiente.',
    ayuda: 'Una pregunta [[fuera-de-dominio|fuera de dominio]] es la que tus documentos no pueden responder. Sin umbral, el LLM recibiría 5 trozos irrelevantes y podría inventar una respuesta ([[alucinacion|alucinación]]). Con umbral, si no pasa ninguno, el sistema puede decir «No lo encuentro en los documentos».',
  });
  rejilla.append(p);
  const izq = h('div', {});
  const der = h('div', { class: 'umbral-der' });
  p.cuerpo.append(h('div', { class: 'umbral-grid' }, izq, der));
  E.umbralDer = der;
  der.append(h('div', { class: 'vacio' }, 'Primero responde la predicción de la izquierda. Después aparecerá aquí el deslizador del umbral.'));
  const FUERA = '¿Cuál es la capital de Francia?';
  const DENTRO = '¿Cuánto cuesta el Café Aurora?';
  experimento(izq, {
    siHaces: `Buscas **«${FUERA}»** en los documentos de Nébula Café, con k = 5.`,
    opciones: ['No devuelve nada: no hay nada sobre Francia', 'Devuelve 5 resultados igual, con scores más bajos', 'Da un error'],
    correcta: 1,
    ejecutar: async (resEl) => {
      p.ponerEstado('vivo');
      const [fuera, dentro] = await Promise.all([
        post('/api/buscar', { pregunta: FUERA, k: 5, modo: 'vectorial' }, { senal: E.ctx.senal }),
        post('/api/buscar', { pregunta: DENTRO, k: 5, modo: 'vectorial' }, { senal: E.ctx.senal }),
      ]);
      if (!E) return null;
      p.ponerEstado(null);
      resEl.append(h('div', { class: 'etiqueta', style: { margin: '6px 0' } }, 'el mejor score de cada pregunta'));
      barras(resEl, [
        { etiqueta: `«${recortar(DENTRO, 26)}»`, valor: dentro.top[0].score, color: COLORES.top, detalle: `${dentro.top[0].seccion} (${dentro.top[0].fuente})` },
        { etiqueta: `«${recortar(FUERA, 26)}»`, valor: fuera.top[0].score, color: COLORES.texto2, detalle: `${fuera.top[0].seccion} (${fuera.top[0].fuente})` },
      ], { max: 1, lectura: 'barra más larga = el mejor trozo se parece más a la pregunta (coseno)' });
      resEl.append(h('div', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '6px' } },
        `Francia devolvió ${fuera.top.length} resultados igual: el mejor es «${fuera.top[0].seccion}» (${fuera.top[0].fuente}). No tiene nada que ver.`));
      montarUmbral([{ etiqueta: DENTRO, r: dentro }, { etiqueta: FUERA, r: fuera }]);
      return { fuera, dentro };
    },
    explicacion: (_e, _a, res) => {
      if (!res || res instanceof Error) return `No pude hacer la búsqueda: ${res?.message || ''}`;
      const f1 = res.fuera.top[0].score; const d1 = res.dentro.top[0].score;
      return conGlosario(`La búsqueda vectorial **siempre** devuelve los k más parecidos, aunque ninguno se parezca de verdad: no sabe decir «no hay». El mejor trozo para Francia tiene coseno **${formatear(f1)}**; para una pregunta real sobre Nébula Café, **${formatear(d1)}**. Esa diferencia es la pista: un [[umbral-de-score|umbral]] puede cortar en medio. Prueba el deslizador →`);
    },
  });
}

function montarUmbral(filasIniciales) {
  const der = vaciar(E.umbralDer);
  const U = { valor: 0.45, filas: filasIniciales };
  E.umbral = U;
  const contDes = h('div');
  der.append(contDes);
  const des = deslizador(contDes, {
    etiqueta: 'umbral de score (coseno mínimo para aceptar un trozo)', min: 0, max: 0.9, paso: 0.01, valor: U.valor,
    formato: (v) => formatear(v, 2), alCambiar: (v) => { U.valor = v; actualizar(); },
  });
  const consejo = h('div', { class: 'caja-info', 'aria-live': 'polite' });
  const lienzo = crearLienzo(der, { alto: () => 34 + U.filas.length * 52, dibujar: (g, w, alto) => dibujarTira(g, w, alto, U) });
  E.limpiezas.push(() => lienzo.destruir());
  const fijar = (e) => {
    const r = lienzo.canvas.getBoundingClientRect();
    const v = Math.max(0, Math.min(0.9, (e.clientX - r.left - 14) / (r.width - 28)));
    U.valor = Math.round(v * 100) / 100;
    des.poner(U.valor);
    actualizar();
  };
  let arrastrando = false;
  lienzo.canvas.style.cursor = 'ew-resize';
  lienzo.canvas.addEventListener('pointerdown', (e) => { arrastrando = true; lienzo.canvas.setPointerCapture(e.pointerId); fijar(e); });
  lienzo.canvas.addEventListener('pointermove', (e) => { if (arrastrando) fijar(e); });
  lienzo.canvas.addEventListener('pointerup', () => { arrastrando = false; });
  der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'cada punto = un trozo, según su coseno con la pregunta · grandes = los 5 devueltos · verde = pasa el umbral · arrastra sobre el gráfico para mover la línea'));
  const filasEl = h('div', { class: 'umbral-filas' });
  der.append(consejo, filasEl);
  const input = h('input', { type: 'search', class: 'campo-consulta', placeholder: 'Prueba otra pregunta (dentro o fuera del dominio)…', 'aria-label': 'Otra pregunta para el umbral' });
  const btn = h('button', { class: 'btn btn-consulta', type: 'button' }, 'AÑADIR ▶');
  const anadir = async () => {
    const q = input.value.trim();
    if (!q) { input.focus(); return; }
    btn.disabled = true;
    try {
      const r = await post('/api/buscar', { pregunta: q, k: 5, modo: 'vectorial' }, { senal: E.ctx.senal });
      if (!E) return;
      U.filas = [...filasIniciales, { etiqueta: q, r, tuya: true }];
      lienzo.redibujar();
      actualizar();
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(filasEl, e, { vaciarAntes: false });
    } finally { btn.disabled = false; }
  };
  btn.onclick = anadir;
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') anadir(); });
  der.append(h('div', { class: 'umbral-otra' }, input, btn));
  der.append(h('p', { class: 'secundario', style: { fontSize: '12.5px', margin: 0 } }, conGlosario('Ojo: el valor ideal depende del modelo de [[embedding|embeddings]] y de tus datos. Se elige probando con un conjunto de preguntas de evaluación (nivel 5), no a ojo.')));

  function actualizar() {
    lienzo.redibujar();
    vaciar(filasEl);
    for (const f of U.filas) {
      const pasan = f.r.top.filter((t) => t.score >= U.valor).length;
      filasEl.append(h('div', { class: 'umbral-fila' },
        h('div', { class: 'cab' }, h('b', {}, `«${recortar(f.etiqueta, 60)}»${f.tuya ? ' (tuya)' : ''}`),
          h('span', { class: `veredicto ${pasan ? 'ok' : 'vacio'}` }, pasan ? `pasan ${pasan} de ${f.r.top.length}` : '0 pasan → «No lo encuentro en los documentos»')),
        h('ul', { class: 'lista-umbral' }, f.r.top.map((t, i) => h('li', { class: t.score >= U.valor ? '' : 'bajo', 'data-tip': `${t.fuente} › ${t.seccion}\ncoseno ${formatear(t.score, 4)}${t.score >= U.valor ? '' : '\noculto por el umbral'}` },
          h('span', { class: 'p' }, `#${i + 1}`), h('span', { class: 'm', style: { background: colorFuente(t.fuente_indice) } }),
          h('span', { class: 'e' }, t.seccion), h('span', { class: 's' }, formatear(t.score)))))));
    }
    const [dentro, fuera] = U.filas;
    const d1 = dentro.r.top[0].score; const f1 = fuera.r.top[0].score;
    vaciar(consejo);
    if (U.valor > d1) consejo.append(h('b', { style: { color: COLORES.consulta } }, 'Umbral demasiado alto: '), `también descartas la respuesta buena de «${recortar(dentro.etiqueta, 40)}» (su mejor coseno es ${formatear(d1)}).`);
    else if (U.valor <= f1) consejo.append(h('b', { style: { color: COLORES.consulta } }, 'Umbral demasiado bajo: '), `la pregunta de Francia todavía pasa (su mejor coseno es ${formatear(f1)}) y el LLM recibiría trozos que no sirven.`);
    else consejo.append(h('b', { style: { color: COLORES.top } }, '✔ Buen umbral: '), `separa la pregunta de Nébula Café (mejor ${formatear(d1)}) de la de fuera (mejor ${formatear(f1)}).`);
  }
  actualizar();
}

function dibujarTira(g, w, alto, U) {
  const mono = '"Cascadia Mono", Consolas, monospace';
  const pl = 14; const pr = 14;
  const X = (v) => pl + (v / 0.9) * (w - pl - pr);
  g.fillStyle = '#080c15';
  g.fillRect(0, 0, w, alto);
  g.font = `10px ${mono}`;
  // eje de valores
  for (const v of [0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]) {
    g.strokeStyle = 'rgba(31,42,61,0.8)';
    g.beginPath(); g.moveTo(X(v) + 0.5, 4); g.lineTo(X(v) + 0.5, alto - 18); g.stroke();
    g.fillStyle = COLORES.texto3;
    g.textAlign = v === 0 ? 'left' : v === 0.9 ? 'right' : 'center';
    g.fillText(formatear(v, 2), X(v), alto - 5);
  }
  g.textAlign = 'left';
  U.filas.forEach((f, j) => {
    const y = 26 + j * 52;
    g.fillStyle = COLORES.texto2;
    g.fillText(`«${recortar(f.etiqueta, 48)}»`, pl, y - 10);
    g.strokeStyle = COLORES.borde2;
    g.beginPath(); g.moveTo(pl, y + 8); g.lineTo(w - pr, y + 8); g.stroke();
    const topIds = new Set(f.r.top.map((t) => t.id));
    for (const pj of f.r.puntajes) {
      if (topIds.has(pj.id)) continue;
      g.fillStyle = 'rgba(125,138,163,0.35)';
      g.beginPath(); g.arc(X(Math.max(0, Math.min(0.9, pj.score))), y + 8, 3, 0, Math.PI * 2); g.fill();
    }
    for (const t of f.r.top) {
      const pasa = t.score >= U.valor;
      g.fillStyle = pasa ? COLORES.top : 'rgba(125,138,163,0.7)';
      g.beginPath(); g.arc(X(Math.max(0, Math.min(0.9, t.score))), y + 8, 5.5, 0, Math.PI * 2); g.fill();
      g.strokeStyle = '#0a0e17'; g.lineWidth = 1.2; g.stroke(); g.lineWidth = 1;
    }
  });
  // línea del umbral
  const xu = X(U.valor);
  g.strokeStyle = COLORES.texto;
  g.setLineDash([5, 4]);
  g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(xu, 2); g.lineTo(xu, alto - 18); g.stroke();
  g.setLineDash([]);
  g.lineWidth = 1;
  g.fillStyle = COLORES.texto;
  g.textAlign = xu > w - 90 ? 'right' : 'left';
  g.fillText(`umbral ${formatear(U.valor, 2)}`, xu + (xu > w - 90 ? -5 : 5), 12);
  g.textAlign = 'left';
}
