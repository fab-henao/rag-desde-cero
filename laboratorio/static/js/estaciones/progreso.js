/**
 * Estación #progreso — MI PROGRESO Y PRÁCTICA.
 *
 * Vistas (parámetro del hash ?vista=…):
 *   panel       tarjetas por nivel con desbloqueos, historial, diagnóstico antes/después, temas, repaso y calculadora de nota
 *   practica    quiz · examen · diagnóstico · repaso en el navegador        (progreso/practica.js)
 *   ejercicios  lista por nivel, «Corregir» con las pruebas reales y pistas   (progreso/trabajo.js)
 *   casos       enunciado del caso práctico y cómo entregarlo                 (progreso/trabajo.js)
 *
 * Todo se guarda en el MISMO progreso.json que usa `uv run curso` (endpoints en laboratorio/api/progreso.py).
 * Estilos propios: css/estaciones/progreso.css (se carga al montar y se quita al desmontar).
 */
import { get } from '../api.js';
import {
  COLORES, antesMedioDespues, cargando, chip, conGlosario, deslizador, h, lectura, mostrarError, panel, prediccion, vaciar,
} from '../componentes.js';
import { barraNota, barrasDiagnostico, etiquetasNota, legible, lineasHistorial, pct, radarTemas } from './progreso/graficos.js';
import { hayPracticaEnCurso, lineaPlana, montarPractica } from './progreso/practica.js';
import { montarCaso, montarEjercicios } from './progreso/trabajo.js';

const VISTAS = [
  { valor: 'panel', texto: '◔ PANEL', tip: 'Tus notas, desbloqueos y evolución' },
  { valor: 'practica', texto: '✎ PRÁCTICA', tip: 'Quiz, examen, diagnóstico y repaso en el navegador' },
  { valor: 'ejercicios', texto: '⌨ EJERCICIOS', tip: 'Corrige tus ejercicios de código y pide pistas' },
  { valor: 'casos', texto: '▤ CASOS PRÁCTICOS', tip: 'El enunciado del caso de cada nivel y cómo entregarlo' },
];
const RUTA_CSS = 'css/estaciones/progreso.css';

let st = null;      // { ctx, datos, vista, cuerpo, pestanas, ambito, extra }
let linkCss = null;

// ------------------------------------------------------------------ ámbito por vista (timers que se limpian al cambiar de vista)
function nuevoAmbito() {
  const limpiezas = [];
  return {
    intervalo(fn, ms) { const t = setInterval(fn, ms); limpiezas.push(() => clearInterval(t)); return t; },
    temporizador(fn, ms) { const t = setTimeout(fn, ms); limpiezas.push(() => clearTimeout(t)); return t; },
    alLimpiar(fn) { limpiezas.push(fn); },
    limpiar() { for (const fn of limpiezas.splice(0)) { try { fn(); } catch (e) { console.error(e); } } },
  };
}

function cargarCss() {
  if (linkCss?.isConnected) return Promise.resolve();
  linkCss = h('link', { rel: 'stylesheet', href: RUTA_CSS, 'data-estacion': 'progreso' });
  return new Promise((resolver) => {
    const fin = () => resolver();
    linkCss.addEventListener('load', fin, { once: true });
    linkCss.addEventListener('error', fin, { once: true });
    setTimeout(fin, 1500);
    document.head.append(linkCss);
  });
}

/** Objeto que reciben los submódulos. */
function app() {
  return {
    ctx: st.ctx,
    datos: () => st.datos,
    recargar,
    irA,
    ambito: st.ambito,
  };
}

async function recargar() {
  try {
    st.datos = await get('/api/progreso', { senal: st.ctx.senal, silencioso: true });
    marcarPestanas();
  } catch (e) {
    if (e.name !== 'AbortError') console.warn('No pude refrescar el progreso', e);
  }
  return st.datos;
}

/**
 * Cambia de vista (actualiza el hash para que «atrás» funcione).
 * @param {string} vista
 * @param {object} [params]  van al hash (nivel, tipo)
 * @param {object} [extra]   NO van al hash (p. ej. {iniciar:true}), se consumen al pintar
 */
function irA(vista, params = {}, extra = null) {
  st.extra = extra;
  const limpio = Object.fromEntries(Object.entries({ vista, ...params }).filter(([, v]) => v !== undefined && v !== null && v !== ''));
  const antes = location.hash;
  st.ctx.navegar('progreso', limpio);
  if (location.hash === antes) pintarVista(limpio);   // mismo hash: no habrá hashchange
}

function marcarPestanas() {
  if (!st?.pestanas) return;
  [...st.pestanas.children].forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.vista === st.vista));
    b.classList.toggle('pg-en-curso', b.dataset.vista === 'practica' && hayPracticaEnCurso());
  });
}

function pintarVista(params) {
  const vista = VISTAS.some((v) => v.valor === params.vista) ? params.vista : 'panel';
  st.vista = vista;
  st.ambito.limpiar();
  marcarPestanas();
  const cuerpo = st.cuerpo;
  vaciar(cuerpo);
  const extra = st.extra || {};
  st.extra = null;
  const nivelPorDefecto = st.datos?.siguiente?.nivel ?? st.datos?.niveles?.[0]?.nivel ?? 0;
  const nivel = params.nivel !== undefined && params.nivel !== '' ? +params.nivel : nivelPorDefecto;
  if (!st.datos) {
    mostrarError(cuerpo, new Error('No pude leer tu progreso.'), { reintentar: async () => { await recargar(); pintarVista(params); } });
    return;
  }
  if (vista === 'panel') pintarPanel(cuerpo);
  else if (vista === 'practica') montarPractica(cuerpo, app(), { tipo: params.tipo, nivel: params.nivel, iniciar: extra.iniciar ? '1' : undefined });
  else if (vista === 'ejercicios') montarEjercicios(cuerpo, app(), nivel);
  else montarCaso(cuerpo, app(), nivel);
  marcarPestanas();
}

// ------------------------------------------------------------------ PANEL
function pintarPanel(cuerpo) {
  const d = st.datos;
  const rejilla = h('div', { class: 'rejilla' });
  cuerpo.append(rejilla);
  rejilla.append(panelSituacion(d), panelNiveles(d), panelHistorial(d), panelDiagnostico(d), panelTemas(d), panelRepaso(d), panelCalculadora(d));
}

function accionSiguiente(sig) {
  const n = sig.nivel;
  switch (sig.accion) {
    case 'diagnostico': return { texto: '◎ Ir al diagnóstico', fn: () => irA('practica', { tipo: 'diagnostico' }) };
    case 'quiz': return { texto: `✎ Hacer el quiz del nivel ${n}`, fn: () => irA('practica', { tipo: 'quiz', nivel: n }) };
    case 'ejercicios': return { texto: `⌨ Ver ejercicios del nivel ${n}`, fn: () => irA('ejercicios', { nivel: n }) };
    case 'caso': return { texto: `▤ Ver el caso del nivel ${n}`, fn: () => irA('casos', { nivel: n }) };
    default: return { texto: `⧗ Preparar el examen del nivel ${n}`, fn: () => irA('practica', { tipo: 'examen', nivel: n }) };
  }
}

function panelSituacion(d) {
  const p = panel({
    numero: 1, titulo: 'Tu situación', clase: 'col-4', acento: 'top',
    queVes: 'Tus cifras clave y lo que te toca hacer ahora.',
    ayuda: `Se lee de **${d.archivo}**, el mismo archivo que usa \`uv run curso\`. Si haces algo en la terminal, pulsa ↻ y lo verás aquí.`,
  });
  const total = d.niveles.length;
  const abiertos = d.niveles.filter((n) => n.desbloqueado).length;
  const enRepaso = d.repaso.filter((r) => r.existe).length;
  const di = d.diagnostico;
  const kpi = (etq, valor, sub, color, tip) => h('div', { class: 'pg-kpi', 'data-tip': tip || null },
    h('div', { class: 'pg-kpi-etq' }, etq), h('div', { class: 'pg-kpi-valor mono', style: { color } }, valor), h('div', { class: 'pg-kpi-sub' }, sub));
  p.cuerpo.append(h('div', { class: 'pg-kpis' },
    kpi('Niveles completos', `${d.completos}/${total}`, 'con insignia 🏅', d.completos ? COLORES.top : COLORES.texto,
      'Completo = examen aprobado (≥ 90 %) + ejercicios obligatorios + caso práctico entregado.'),
    kpi('Niveles abiertos', `${abiertos}/${total}`, '🔓 desbloqueados', COLORES.vector, 'Un nivel se abre al aprobar el examen del anterior con 90 % o más.'),
    kpi('En repaso', String(enRepaso), 'preguntas falladas', enRepaso ? COLORES.consulta : COLORES.top, 'Preguntas que fallaste. Salen de la cola al acertarlas 2 veces seguidas.'),
    kpi('Diagnóstico', di.inicial ? (di.ultimo ? `${pct(di.inicial.puntaje)}→${pct(di.ultimo.puntaje)}` : pct(di.inicial.puntaje)) : '—',
      di.inicial ? (di.ultimo ? 'inicial → último' : 'tu punto de partida') : 'sin hacer', COLORES.bm25,
      'El test diagnóstico mide cuánto sabes de todos los niveles. Hazlo al empezar y al terminar.')));

  const sig = d.siguiente;
  const acc = accionSiguiente(sig);
  p.cuerpo.append(h('div', { class: 'pg-siguiente' },
    h('div', { class: 'etiqueta', style: { color: COLORES.top } }, '➜ Siguiente paso'),
    h('div', { class: 'pg-siguiente-texto' }, sig.texto),
    h('div', { class: 'fila' }, h('button', { class: 'btn btn-primario', onclick: acc.fn }, acc.texto)),
    h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '6px' } }, 'En la terminal: ', h('code', {}, sig.comando))));
  p.cuerpo.append(h('div', { class: 'fila-entre', style: { marginTop: '10px' } },
    h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'Sincronizado con progreso.json'),
    h('button', { class: 'btn btn-chico btn-fantasma', onclick: async () => { p.ponerEstado('vivo'); await recargar(); pintarVista({ vista: 'panel' }); } }, '↻ Actualizar')));
  return p;
}

function panelNiveles(d) {
  const p = panel({
    numero: 2, titulo: 'Niveles y desbloqueos', clase: 'col-8',
    queVes: 'Un renglón por nivel: candado, tu nota repartida en 4 tramos y los botones para practicar. Entre renglones, la condición que abre el siguiente.',
    ayuda: 'La nota de un nivel es una [[media-ponderada|media ponderada]]: **quiz 15 % · ejercicios 35 % · caso 20 % · examen 30 %**. Cuentan tu MEJOR quiz y tu MEJOR examen. Para abrir el nivel siguiente solo importa una cosa: **aprobar el examen con 90 % o más**. Para la insignia 🏅 además necesitas los ejercicios obligatorios y entregar el caso.',
  });
  const lista = h('div', { class: 'pg-niveles' });
  lista.append(h('div', { class: 'pg-nivel pg-nivel-cab' },
    h('span'), h('span', { class: 'etiqueta' }, 'Nivel'),
    h('div', { class: 'pg-nivel-barra' }, etiquetasNota(d.pesos), h('div', { class: 'pg-nivel-nota etiqueta' }, 'Nota')),
    h('span', { class: 'etiqueta pg-nivel-acciones' }, 'Practicar')));
  d.niveles.forEach((nv, i) => {
    const r = nv.resumen;
    const icono = r.completo ? '🏅' : nv.desbloqueado ? '🔓' : '🔒';
    const estadoTxt = r.completo ? `Completo · insignia «${nv.insignia}»` : nv.desbloqueado ? 'Abierto' : 'Bloqueado: aprueba el examen del nivel anterior con 90 %';
    const exTxt = r.aprobado_examen ? `✔ ${pct(r.examen)}` : nv.examen.length ? `${pct(r.examen)} · necesita 90 %` : 'sin intentos';
    const fila = h('div', { class: `pg-nivel ${nv.desbloqueado ? '' : 'bloqueado'} ${r.completo ? 'completo' : ''}` },
      h('div', { class: 'pg-nivel-icono', 'data-tip': estadoTxt }, icono),
      h('div', { class: 'pg-nivel-info' },
        h('div', { class: 'pg-nivel-titulo' }, h('span', { class: 'mono pg-nivel-n' }, `N${nv.nivel}`), nv.titulo),
        h('div', { class: 'pg-nivel-chips' },
          h('span', { 'data-tip': `Mejor quiz: ${pct(r.quiz)} (${nv.quiz.length} intento/s)` }, chip(`quiz ${pct(r.quiz)}`)),
          h('span', { 'data-tip': nv.ejercicios.map((e) => `${e.aprobado ? '✔' : '·'} ${e.id} ${e.titulo}${e.obligatorio ? '' : ' (opcional)'}`).join('\n') || 'Sin ejercicios' },
            chip(`ejercicios ${r.ejercicios_hechos}/${r.ejercicios_total}`, r.ejercicios_total && r.ejercicios_hechos === r.ejercicios_total ? 'top' : '')),
          nv.caso.tiene ? h('span', { 'data-tip': r.caso_hecho ? `Caso entregado: ${pct(r.caso)}` : 'Caso práctico sin entregar' }, chip(r.caso_hecho ? `caso ✔ ${pct(r.caso)}` : 'caso ·', r.caso_hecho ? 'top' : '')) : null,
          h('span', { 'data-tip': `Mejor examen: ${pct(r.examen)} · ${nv.examen.length} intento(s) · aprobar = 90 %` }, chip(`examen ${exTxt}`, r.aprobado_examen ? 'top' : nv.examen.length ? 'error' : '')))),
      h('div', { class: 'pg-nivel-barra' },
        barraNota(r, d.pesos, d.umbral, { tieneCaso: nv.caso.tiene, etiquetas: false }),
        h('div', { class: 'pg-nivel-nota mono', style: { color: r.completo ? COLORES.top : COLORES.texto }, 'data-tip': 'Nota del nivel (0–100 %)' }, pct(r.nota))),
      h('div', { class: 'pg-nivel-acciones' },
        h('button', { class: 'btn btn-chico', onclick: () => irA('practica', { tipo: 'quiz', nivel: nv.nivel }), 'data-tip': `${nv.n_preguntas.quiz} preguntas de quiz en el banco` }, 'Quiz'),
        h('button', {
          class: 'btn btn-chico', disabled: !nv.desbloqueado, onclick: () => irA('practica', { tipo: 'examen', nivel: nv.nivel }),
          'data-tip': nv.desbloqueado ? `${nv.examen_cfg.num_preguntas} preguntas · ${nv.examen_cfg.minutos} min sugeridos` : 'Bloqueado: aprueba antes el examen del nivel anterior',
        }, 'Examen'),
        h('button', { class: 'btn btn-chico btn-fantasma', onclick: () => irA('ejercicios', { nivel: nv.nivel }) }, 'Ejercicios')));
    lista.append(fila);
    const siguiente = d.niveles[i + 1];
    if (siguiente) {
      lista.append(h('div', { class: `pg-eslabon ${siguiente.desbloqueado ? 'abierto' : ''}` },
        h('span', { class: 'pg-eslabon-linea' }),
        h('span', { class: 'mono' }, siguiente.desbloqueado
          ? `✔ examen N${nv.nivel} ≥ 90 % → N${siguiente.nivel} abierto`
          : `🔒 examen N${nv.nivel} ≥ 90 % → abre N${siguiente.nivel}`)));
    }
  });
  p.cuerpo.append(lista,
    lectura('cada barra tiene 4 tramos de distinto ancho (lo que pesa cada parte). Verde = lo que ya llevas. La raya del tramo «Examen» marca el 90 %. Pasa el ratón para ver la cuenta.'));
  return p;
}

function panelHistorial(d) {
  const p = panel({
    numero: 3, titulo: 'Historial de quizzes y exámenes', clase: 'col-8',
    queVes: 'Cada intento que hiciste, en orden de fecha, con la línea del 90 % que pide el examen.',
  });
  const titulos = Object.fromEntries(d.niveles.map((n) => [n.nivel, n.titulo]));
  const nivelesConDatos = [...new Set(d.historial.map((x) => x.nivel))].sort((a, b) => a - b);
  let filtro = 'todos';
  const zona = h('div', {});
  const botones = h('div', { class: 'segmentado', role: 'group', 'aria-label': 'Filtrar por nivel' });
  const opciones = [['todos', 'TODOS'], ...nivelesConDatos.map((n) => [String(n), `N${n}`])];
  for (const [v, t] of opciones) {
    botones.append(h('button', { type: 'button', 'aria-pressed': String(v === filtro), onclick: (e) => {
      filtro = v;
      [...botones.children].forEach((b) => b.setAttribute('aria-pressed', String(b === e.currentTarget)));
      pintar();
    } }, t));
  }
  function pintar() {
    vaciar(zona);
    const datos = filtro === 'todos' ? d.historial : d.historial.filter((x) => String(x.nivel) === filtro);
    lineasHistorial(zona, datos, { umbral: d.umbral, titulos });
  }
  p.cuerpo.append(nivelesConDatos.length > 1 ? h('div', { class: 'fila', style: { marginBottom: '8px' } }, h('span', { class: 'etiqueta' }, 'Nivel'), botones) : '', zona);
  pintar();
  return p;
}

function panelDiagnostico(d) {
  const p = panel({
    numero: 4, titulo: 'Diagnóstico: antes vs después', clase: 'col-4', acento: 'bm25',
    queVes: 'Cuánto dominabas cada nivel en tu primer diagnóstico (gris) frente al último (azul).',
    ayuda: 'El diagnóstico tiene **siempre las mismas preguntas** (unas pocas de cada nivel). Por eso se puede comparar: si la barra azul sube, aprendiste de verdad, no tuviste suerte con otras preguntas.',
  });
  const di = d.diagnostico;
  if (!di.inicial) {
    p.cuerpo.append(h('div', { class: 'vacio' },
      h('div', { style: { fontSize: '30px', color: COLORES.bm25 } }, '◎'),
      h('p', {}, `Aún no hiciste el diagnóstico (${di.n_preguntas} preguntas, sin reloj).`),
      h('p', { class: 'secundario' }, 'Al principio es normal fallar casi todo: sirve como foto de partida.'),
      h('button', { class: 'btn btn-primario', onclick: () => irA('practica', { tipo: 'diagnostico' }) }, '◎ Hacer el diagnóstico')));
    return p;
  }
  barrasDiagnostico(p.cuerpo, d.niveles, di.inicial, di.ultimo);
  p.cuerpo.append(h('div', { class: 'fila', style: { marginTop: '8px' } },
    h('button', { class: 'btn btn-chico', onclick: () => irA('practica', { tipo: 'diagnostico' }) }, di.ultimo ? '◎ Repetir diagnóstico' : '◎ Repetirlo para comparar'),
    h('span', { class: 'secundario', style: { fontSize: '12px' } }, `${di.intentos.length} intento(s)`)));
  return p;
}

function panelTemas(d) {
  const p = panel({
    numero: 5, titulo: 'Aciertos por tema', clase: 'col-6',
    queVes: 'Qué temas dominas y cuáles flojean, según lo que respondiste en la práctica del navegador.',
    ayuda: 'Cada pregunta del curso tiene un **tema** (por ejemplo «vectores» o «normalizacion»). Aquí se suman tus aciertos por tema en quizzes, exámenes, diagnósticos y repasos hechos en el laboratorio. El CLI no guarda este detalle, así que lo que practiques en la terminal no aparece aquí (pero sí en tu nota).',
  });
  const temas = d.temas;
  if (!temas.length) {
    p.cuerpo.append(h('div', { class: 'vacio' },
      h('p', {}, 'Todavía no hay datos por tema.'),
      h('p', { class: 'secundario' }, 'Haz un quiz aquí en el navegador y verás qué temas dominas.'),
      h('button', { class: 'btn btn-primario', onclick: () => irA('practica', { tipo: 'quiz', nivel: d.siguiente?.nivel ?? 0 }) }, '✎ Hacer un quiz')));
    return p;
  }
  const niveles = [...new Set(temas.map((t) => t.nivel))].sort((a, b) => a - b);
  let nivel = niveles.includes(d.siguiente?.nivel) ? d.siguiente.nivel : niveles.reduce((a, b) => (
    temas.filter((t) => t.nivel === b).reduce((s, t) => s + t.total, 0) > temas.filter((t) => t.nivel === a).reduce((s, t) => s + t.total, 0) ? b : a), niveles[0]);
  const zona = h('div', {});
  const botones = h('div', { class: 'segmentado', role: 'group', 'aria-label': 'Nivel' });
  niveles.forEach((n) => botones.append(h('button', { type: 'button', 'aria-pressed': String(n === nivel), onclick: (e) => {
    nivel = n;
    [...botones.children].forEach((b) => b.setAttribute('aria-pressed', String(b === e.currentTarget)));
    pintar();
  } }, `N${n}`)));
  function pintar() {
    vaciar(zona);
    const lista = temas.filter((t) => t.nivel === nivel).map((t) => ({ tema: t.tema, aciertos: t.aciertos, total: t.total }));
    radarTemas(zona, lista, { umbral: d.umbral });
    const peor = [...lista].sort((a, b) => a.aciertos / a.total - b.aciertos / b.total)[0];
    if (peor && peor.aciertos / peor.total < d.umbral) {
      zona.append(h('div', { class: 'caja-aviso', style: { marginTop: '8px' } }, 'Tu tema más flojo en este nivel: ', h('strong', {}, legible(peor.tema)),
        ` (${peor.aciertos}/${peor.total}). Repasa esa parte de la teoría antes del examen.`));
    }
  }
  p.cuerpo.append(h('div', { class: 'fila', style: { marginBottom: '6px' } }, h('span', { class: 'etiqueta' }, 'Nivel'), botones), zona);
  pintar();
  return p;
}

function panelRepaso(d) {
  const p = panel({
    numero: 6, titulo: 'Cola de repaso', clase: 'col-6', acento: 'consulta',
    queVes: 'Las preguntas que fallaste, primero las que más veces. Cada una sale al acertarla 2 veces seguidas.',
    ayuda: 'Es un [[repeticion-espaciada|repaso espaciado]] sencillo: lo que fallas vuelve hasta que lo dominas. Cada fallo suma 1; cada acierto en el repaso suma 1 a «seguidas» y al llegar a 2 la pregunta sale de la cola. Un fallo pone «seguidas» a 0.',
  });
  const lista = d.repaso.filter((r) => r.existe);
  if (!lista.length) {
    p.cuerpo.append(h('div', { class: 'vacio' }, h('div', { style: { fontSize: '28px', color: COLORES.top } }, '✔'), h('p', {}, 'No tienes preguntas pendientes de repaso. 👌'),
      h('p', { class: 'secundario' }, 'Las que falles en quizzes y exámenes aparecerán aquí.')));
    return p;
  }
  p.ponerEstado(`${lista.length} PENDIENTES`);
  const max = 8;
  const filas = h('div', { class: 'pg-repaso' });
  for (const r of lista.slice(0, max)) {
    filas.append(h('div', { class: 'pg-repaso-fila', 'data-tip': lineaPlana(r.pregunta, 400) },
      h('span', { class: 'mono pg-repaso-nivel' }, `N${r.nivel}`),
      h('span', { class: 'pg-repaso-texto' }, h('span', { class: 'pg-repaso-tema' }, legible(r.tema)), lineaPlana(r.pregunta, 90)),
      h('span', { class: 'pg-pips', 'aria-label': `${r.fallos} fallos` },
        Array.from({ length: Math.min(r.fallos, 5) }, () => h('i', { class: 'mal' })), r.fallos > 5 ? h('b', {}, `+${r.fallos - 5}`) : null),
      h('span', { class: 'pg-pips', 'aria-label': `${r.aciertos_seguidos} de 2 aciertos seguidos` },
        [0, 1].map((k) => h('i', { class: k < r.aciertos_seguidos ? 'ok' : '' })))));
  }
  p.cuerpo.append(
    h('div', { class: 'pg-repaso-cab mono' }, h('span', {}, 'nivel'), h('span', {}, 'pregunta'), h('span', {}, 'fallos'), h('span', {}, 'seguidas')),
    filas,
    lista.length > max ? h('div', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '6px' } }, `… y ${lista.length - max} más.`) : '',
    h('div', { class: 'fila', style: { marginTop: '10px' } },
      h('button', { class: 'btn btn-consulta', onclick: () => irA('practica', { tipo: 'repaso' }, { iniciar: true }) }, `↻ Repasar ahora (${Math.min(10, lista.length)})`),
      h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'o ', h('code', {}, 'uv run curso repaso'))),
    lectura('puntos rojos = veces que la fallaste · puntos verdes = aciertos seguidos (con 2, sale de la cola).'));
  return p;
}

// ------------------------------------------------------------------ calculadora de nota (si haces esto → pasa esto)
function panelCalculadora(d) {
  const p = panel({
    numero: 7, titulo: 'Cómo se calcula tu nota', clase: 'col-12', acento: 'consulta',
    queVes: 'Mueve los deslizadores (lo que sacas en cada parte) y mira cómo cambia la nota y si se abre el nivel siguiente.',
    ayuda: 'Es la misma cuenta que hace `curso/niveles.py` (función `resumen`). Fíjate en que **nota alta no es lo mismo que aprobar**: el desbloqueo solo mira el examen.',
  });
  const nvs = d.niveles;
  let nivelSel = d.siguiente?.nivel ?? nvs[0]?.nivel ?? 0;
  const valores = { quiz: 0, ejercicios: 0, caso: 0, examen: 0 };
  const sliders = {};
  const fila = h('div', { class: 'fila', style: { marginBottom: '10px' } }, h('span', { class: 'etiqueta' }, 'Empezar con mis datos del nivel'));
  const selector = h('div', { class: 'segmentado', role: 'group' });
  nvs.forEach((nv) => selector.append(h('button', { type: 'button', 'aria-pressed': String(nv.nivel === nivelSel), onclick: (e) => {
    nivelSel = nv.nivel;
    [...selector.children].forEach((b) => b.setAttribute('aria-pressed', String(b === e.currentTarget)));
    cargarNivel();
  } }, `N${nv.nivel}`)));
  fila.append(selector);
  p.cuerpo.append(fila);

  const fases = antesMedioDespues(p.cuerpo, { etiquetas: ['ANTES · lo que sacas', 'LO DEL MEDIO · la cuenta', 'DESPUÉS · el resultado'] });
  const nombres = { quiz: 'Mejor quiz', ejercicios: 'Ejercicios aprobados (por puntos)', caso: 'Caso práctico', examen: 'Mejor examen' };
  for (const clave of Object.keys(valores)) {
    sliders[clave] = deslizador(fases.antes, {
      etiqueta: nombres[clave], min: 0, max: 100, paso: 5, valor: 0, formato: (v) => `${v} %`,
      alCambiar: (v) => { valores[clave] = v / 100; recalcular(); },
    });
    sliders[clave].el.style.marginBottom = '8px';
  }
  const cuenta = h('div', { class: 'pg-cuenta mono' });
  fases.medio.append(cuenta);
  const resultado = h('div', {});
  fases.despues.append(resultado);

  function cargarNivel() {
    const nv = nvs.find((x) => x.nivel === nivelSel);
    if (!nv) return;
    for (const clave of Object.keys(valores)) {
      const v = clave === 'caso' && !nv.caso.tiene ? 1 : nv.resumen[clave];
      valores[clave] = Math.round(v * 20) / 20;
      sliders[clave].poner(Math.round(valores[clave] * 100));
    }
    recalcular();
  }

  function recalcular() {
    const P = d.pesos;
    const partes = Object.keys(valores).map((k) => ({ k, v: valores[k], peso: P[k], aporte: valores[k] * P[k] }));
    const nota = partes.reduce((s, x) => s + x.aporte, 0);
    vaciar(cuenta);
    for (const x of partes) {
      cuenta.append(h('div', { class: 'pg-cuenta-fila' },
        h('span', { class: 'pg-cuenta-n' }, x.k),
        h('span', {}, `${Math.round(x.v * 100)} %`),
        h('span', { class: 'secundario' }, '×'),
        h('span', { style: { color: COLORES.consulta } }, `${Math.round(x.peso * 100)} %`),
        h('span', { class: 'secundario' }, '='),
        h('span', { class: 'pg-cuenta-aporte' }, `${(x.aporte * 100).toFixed(1)}`)));
    }
    cuenta.append(h('div', { class: 'pg-cuenta-fila total' },
      h('span', { class: 'pg-cuenta-n' }, 'nota'), h('span', {}), h('span', {}), h('span', {}), h('span', { class: 'secundario' }, '='),
      h('span', { class: 'pg-cuenta-aporte', style: { color: COLORES.top } }, `${(nota * 100).toFixed(1)}`)));
    const abre = valores.examen >= d.umbral;
    const ejOk = valores.ejercicios >= 1;
    const casoOk = valores.caso > 0;
    const check = (ok, txt) => h('div', { class: `pg-check-fila ${ok ? 'ok' : 'mal'}` }, h('span', { class: 'mono' }, ok ? '✔' : '✖'), h('span', {}, txt));
    vaciar(resultado).append(
      h('div', { class: 'pg-nota-grande' }, h('span', { class: 'mono' }, pct(nota, 1)), h('span', { class: 'secundario' }, 'nota del nivel')),
      barraNota({ ...valores, nota }, d.pesos, d.umbral, { etiquetas: true }),
      h('div', { style: { height: '8px' } }),
      check(abre, abre ? 'Examen ≥ 90 % → se abre el nivel siguiente' : `Examen ${Math.round(valores.examen * 100)} % < 90 % → el siguiente sigue cerrado`),
      check(ejOk, 'Ejercicios obligatorios aprobados'),
      check(casoOk, 'Caso práctico entregado'),
      h('div', { class: `pg-veredicto ${abre && ejOk && casoOk ? 'ok' : ''}`, style: { marginTop: '8px' } },
        abre && ejOk && casoOk ? '🏅 Nivel completo: ganas la insignia.' : abre ? 'Abres el siguiente nivel, pero aún no tienes la insignia.' : 'Aunque la nota sea alta, sin 90 % en el examen no avanzas.'));
  }
  cargarNivel();

  const zonaPred = h('div', { class: 'pg-calc-pred' });
  p.cuerpo.append(zonaPred);
  prediccion(zonaPred, {
    titulo: 'Si haces esto → pasa esto · ¿qué crees que pasará?',
    pregunta: 'Sacas 100 % en el quiz, en los ejercicios y en el caso, pero 85 % en el examen. ¿Se abre el nivel siguiente?',
    opciones: [
      'Sí: tu nota total es altísima (95,5 %)',
      'No: el desbloqueo solo mira el examen y pide 90 %',
      'Sí, porque la media de las cuatro partes supera el 90 %',
    ],
    correcta: 1,
    alRevelar: () => {
      const v = { quiz: 100, ejercicios: 100, caso: 100, examen: 85 };
      for (const [k, x] of Object.entries(v)) { valores[k] = x / 100; sliders[k].poner(x); }
      recalcular();
      fases.despues.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
    },
    explicacion: 'La nota sale **95,5 %** (15 + 35 + 20 + 0,85 × 30 = 95,5), pero el nivel siguiente **no se abre**: la regla de desbloqueo es solo «examen ≥ 90 %». Es exigente a propósito: el examen mide lo que sabes sin ayudas, y el nivel siguiente se apoya en eso. Mira arriba: los deslizadores se pusieron en esos valores.',
  });
  return p;
}

// ------------------------------------------------------------------ estación
export default {
  id: 'progreso',
  titulo: 'Mi progreso y práctica',
  icono: '◔',

  async montar(contenedor, ctx) {
    st = { ctx, datos: null, vista: 'panel', cuerpo: null, pestanas: null, ambito: nuevoAmbito(), extra: null };
    ctx.alSalir(() => st?.ambito.limpiar());
    await cargarCss();

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '◔'), 'Mi progreso y práctica'),
        h('p', { class: 'subtitulo' }, conGlosario('Tus notas, tus desbloqueos y tu evolución; y la práctica del curso (quiz, examen, diagnóstico, repaso, ejercicios y casos) en el navegador. Todo se guarda en el mismo **progreso.json** que usa `uv run curso`: lo que hagas aquí aparece en la terminal y al revés.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Niveles 0–6 · sincronizado con la terminal')));

    const pestanas = h('div', { class: 'segmentado pg-pestanas', role: 'tablist', 'aria-label': 'Secciones de la estación' },
      VISTAS.map((v) => h('button', {
        type: 'button', role: 'tab', 'data-vista': v.valor, 'data-tip': v.tip, 'aria-pressed': 'false',
        onclick: () => irA(v.valor, v.valor === 'ejercicios' || v.valor === 'casos' ? { nivel: ctx.params.nivel } : {}),
      }, v.texto)));
    const cuerpo = h('div', { class: 'pg-vista' });
    contenedor.append(pestanas, cuerpo);
    st.pestanas = pestanas;
    st.cuerpo = cuerpo;

    cargando(cuerpo, 'Leyendo tu progreso…');
    try {
      st.datos = await get('/api/progreso', { senal: ctx.senal, silencioso: true });
    } catch (e) {
      if (e.name === 'AbortError') return;
      mostrarError(cuerpo, e, { reintentar: () => ctx.navegar('progreso', ctx.params) });
      return;
    }
    if (!st.datos.niveles.length) {
      vaciar(cuerpo).append(h('div', { class: 'panel' }, h('div', { class: 'vacio' },
        h('p', {}, 'Todavía no hay niveles en la carpeta niveles/.'), h('p', { class: 'secundario' }, 'Cuando existan sus nivel.json, aparecerán aquí.'))));
      return;
    }
    pintarVista(ctx.params);
  },

  alCambiarParams(params) {
    if (!st?.datos) return;
    pintarVista(params);
    window.scrollTo({ top: 0 });
  },

  desmontar() {
    st?.ambito.limpiar();
    linkCss?.remove();
    linkCss = null;
    st = null;
  },
};
