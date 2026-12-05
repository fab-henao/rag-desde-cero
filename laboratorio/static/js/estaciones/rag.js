/**
 * Estación #rag — RAG EN VIVO.
 *
 * Camino principal (paneles 01–07):
 * 01 ANTES · tu pregunta, dato esperado, sugeridas, controles (k, modo, temperatura) y 🔎 opciones avanzadas
 *    (modelo, seed, top_p, transformar la pregunta, router, reranking)
 * 02 Pipeline animado (tuberia) alimentado por el stream, con métricas en cada nodo (load_duration → ❄ frío),
 *    pasos opcionales (router, transformar, reranking), reproductor ⏯ ⟲ + velocidad, "¿dónde se fue el tiempo?"
 *    y "❄ descargar modelos y repetir" (antes/después)
 * 03 LO DEL MEDIO · trozos + prompt COMPLETO, con num_ctx y la barra de la ventana, "ver cómo lo lee el modelo"
 *    y selector de plantilla
 * 04 DESPUÉS · respuesta token a token con citas, diagnóstico del dato esperado, costo en una API y fidelidad por frase
 * 05 ANTES/DESPUÉS · sin RAG vs con RAG
 * 06 Fuera de dominio · 07 Temperatura (softmax interactivo, seed y top_p)
 * 🔎 Profundizar (paneles 08–21): ver rag/index.js
 *
 * Endpoints: POST /api/rag_extra/rag (streaming; superconjunto de /api/rag, al que vuelve si falta el router extra),
 * /api/rag_extra/* (api/rag_extra.py) y /api/trocear_rag/preguntas|verificar (api/trocear_rag.py).
 */
import { get, post, streamSSE } from '../api.js';
import {
  COLORES, alfa, antesDespues, barras, chip, colorFuente, conGlosario, deslizador, esperar, h, lectura, leyenda,
  mostrarError, movimientoReducido, panel, prediccion, segmentado, toast, tuberia, vaciar,
} from '../componentes.js';
import { renderRouter } from './rag/avanzado.js';
import { renderRerank, renderTransformacion } from './rag/buscador.js';
import { diagnosticoDato, montarFidelidad } from './rag/calidad.js';
import { montarProfundizar } from './rag/index.js';
import { lineaCosto } from './rag/rendimiento.js';
import { montarSemilla, montarSoftmax } from './rag/temperatura.js';
import {
  RUTA_RAG, RUTA_RAG_BASICA, cargarCssExtra, casilla, chipCarga, construirMensajes, contiene, correrRag, enlaceProfundizar,
  fmtMs, nota, ponerVar, prediccionViva, renderTexto, selector,
} from './rag/util.js';
import { montarControlesPrompt } from './rag/ventana.js';

let quitarCss = null;
let quitarCssExtra = null;
let repActual = null;
let ejecActual = null;
let alParams = null;

const VELOCIDADES = {
  real: { etapa: 0, token: 0, entra: 70, nombre: 'TIEMPO REAL' },
  lento: { etapa: 800, token: 40, entra: 260, nombre: 'LENTO' },
  muy_lento: { etapa: 1600, token: 110, entra: 520, nombre: 'MUY LENTO' },
};

const PASOS = {
  pregunta: { id: 'pregunta', titulo: 'Pregunta', icono: '?', color: COLORES.consulta,
    detalle: 'Tu pregunta, tal cual la escribiste. Todavía es solo texto: la base de datos no sabe qué hacer con él.' },
  router: { id: 'router', titulo: 'Router', icono: '⑂', color: COLORES.consulta,
    detalle: 'Paso opcional: compara el [[vector]] de tu mensaje con frases de saludo y frases del dominio ([[coseno]]). Si gana el saludo, responde directo sin buscar. Más en el panel 21.' },
  transformar: { id: 'transformar', titulo: 'Transformar', icono: '✎', color: COLORES.llm,
    detalle: 'Paso opcional: el [[llm|LLM]] reescribe la pregunta ([[reescritura-de-consultas|reescritura]]), genera varias versiones (multi-query) o inventa un documento hipotético ([[hyde|HyDE]]) para buscar mejor. Cuesta una llamada extra al LLM. Más en el panel 16.' },
  embed: { id: 'embed', titulo: 'Embedding', icono: '⌬', color: COLORES.vector,
    detalle: '[[bge-m3]] convierte la pregunta en un [[vector]] de 1024 números. Es el MISMO modelo que se usó con los trozos; si no, los vectores no se podrían comparar. Si el modelo no estaba en memoria, Ollama tiene que cargarlo antes (load_duration → ❄ frío).' },
  busqueda: { id: 'busqueda', titulo: 'Búsqueda en Qdrant', icono: '⊹', color: COLORES.top,
    detalle: '[[qdrant|Qdrant]] compara el vector de la pregunta con los trozos de `lab_nebula` (con el [[coseno]], o con [[busqueda-hibrida|búsqueda híbrida]]) y devuelve los k más parecidos: el [[top-k]]. Es la R de RAG: [[recuperacion|recuperación]].' },
  rerank: { id: 'rerank', titulo: 'Reranking (juez)', icono: '⚖', color: COLORES.llm,
    detalle: 'Paso opcional: un [[llm-como-juez|LLM juez]] lee cada candidato con la pregunta y le pone una nota de 0 a 10; se reordenan y entran los k mejores ([[reranking]]). Más en el panel 17.' },
  prompt: { id: 'prompt', titulo: 'Construir el prompt', icono: '✎', color: COLORES.texto,
    detalle: 'Se arma el [[prompt]]: unas reglas fijas ([[system-prompt]]) + los trozos numerados [1] [2]… + tu pregunta. Es la A de RAG: [[aumentar]] la pregunta con contexto.' },
  llm: { id: 'llm', titulo: 'LLM · gemma3', icono: '◆', color: COLORES.llm,
    detalle: 'El [[llm|LLM]] ([[gemma3]]) lee el prompt completo y escribe la respuesta [[token]] a token ([[streaming]]). Es la G de RAG: [[generacion|generación]].' },
  respuesta: { id: 'respuesta', titulo: 'Respuesta con citas', icono: '❝', color: COLORES.llm,
    detalle: 'La respuesta, con citas [n] que señalan de qué trozo sacó cada dato. Pasa el ratón por una cita para ver su trozo.' },
};

function pasosPara(op) {
  return [
    PASOS.pregunta,
    op.router ? PASOS.router : null,
    op.transformar && op.transformar !== 'ninguna' ? PASOS.transformar : null,
    PASOS.embed, PASOS.busqueda,
    op.rerank ? PASOS.rerank : null,
    PASOS.prompt, { ...PASOS.llm, titulo: `LLM · ${(op.modelo || 'gemma3:4b').split(':')[0]}` }, PASOS.respuesta,
  ].filter(Boolean);
}

function cargarCss() {
  const href = new URL('../../css/estaciones/rag.css', import.meta.url).href;
  let l = document.querySelector('link[data-estacion-css="rag"]');
  if (!l) {
    l = h('link', { rel: 'stylesheet', href, 'data-estacion-css': 'rag' });
    document.head.append(l);
  }
  return () => l.remove();
}

function explicarTemperatura(t) {
  if (t === 0) return '0 → siempre elige la palabra más probable: la misma pregunta da la misma respuesta. Ideal para RAG.';
  if (t <= 0.4) return 'Baja → respuestas estables y pegadas al contexto. Es lo recomendado para RAG.';
  if (t <= 0.9) return 'Media → algo de variedad al redactar; casi siempre sigue fiel al contexto.';
  return 'Alta → más "creatividad": elige palabras menos probables. Sube el riesgo de [[alucinacion|inventar]] y de desobedecer las reglas.';
}

/** Cola de eventos con pausa: el stream llega a su ritmo y se dibuja al ritmo elegido. */
function crearReproductor(procesar) {
  const cola = [];
  const control = new AbortController();
  let fin = false;
  let cancelado = false;
  let pausado = false;
  let despertar = null;
  const dormir = () => new Promise((r) => { despertar = r; });
  const avisar = () => { const d = despertar; despertar = null; d?.(); };
  const hecho = (async () => {
    while (!cancelado) {
      if (pausado || !cola.length) {
        if (fin && !cola.length) break;
        await dormir();
        continue;
      }
      try {
        await procesar(cola.shift(), control.signal);
      } catch (e) {
        if (e?.name === 'AbortError') break;
        console.error(e);
      }
    }
  })();
  return {
    hecho,
    empujar(ev) { cola.push(ev); avisar(); },
    terminar() { fin = true; avisar(); },
    cancelar() { cancelado = true; control.abort(); avisar(); },
    pausar() { pausado = true; },
    reanudar() { pausado = false; avisar(); },
    pausado: () => pausado,
    terminado: () => fin && !cola.length,
  };
}

// ------------------------------------------------------------------ estación
export default {
  id: 'rag',
  titulo: 'RAG en vivo',
  icono: '⇶',

  async montar(contenedor, ctx) {
    quitarCss = cargarCss();
    quitarCssExtra = cargarCssExtra();
    ctx.alSalir(() => { quitarCss?.(); quitarCss = null; quitarCssExtra?.(); quitarCssExtra = null; });

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⇶'), 'RAG en vivo'),
        h('p', { class: 'subtitulo' }, conGlosario('Aquí ves la tubería completa de [[rag|RAG]] mientras ocurre: tu pregunta se convierte en [[vector]], se buscan los trozos más parecidos, se meten en el [[prompt]] y el [[llm|LLM]] responde citando de dónde sacó cada dato.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Niveles 4 y 5 · RAG')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    const opciones = {
      k: 4, modo: 'vectorial', temperatura: 0.2, velocidad: 'lento',
      // 🔎 opciones avanzadas (null = lo que use Ollama por defecto)
      modelo: null, seed: null, top_p: null, num_ctx: null, plantilla: 'numerada', transformar: 'ninguna', router: false, rerank: false,
    };

    // Estado compartido con los experimentos de rag/*.js
    const oyentesUltima = new Set();
    let ultima = null;
    let promesaPreguntas = null;
    const R = {
      ctx, opciones, input: null, dato: () => '', ultima: () => ultima, paneles: new Map(),
      alUltima: (fn) => { oyentesUltima.add(fn); return () => oyentesUltima.delete(fn); },
      preguntas: () => {
        promesaPreguntas = promesaPreguntas || get('/api/trocear_rag/preguntas', { senal: ctx.senal, silencioso: true }).then((r) => r.preguntas);
        return promesaPreguntas;
      },
      ejecutar: (q) => { if (q) input.value = q; return ejecutar(); },
    };

    // ---------------------------------------------------------- 01 ANTES · pregunta
    const p1 = panel({
      numero: 1, titulo: 'Antes · tu pregunta', acento: 'consulta',
      queVes: 'Escribe una pregunta sobre Nébula Café (o elige una sugerida) y pulsa ▶. Debajo están las perillas que cambian cómo busca y cómo responde.',
      ayuda: 'Las preguntas sugeridas vienen de `datos/evaluacion.json` (las mismas con las que se evalúa el sistema en el curso). Las de borde punteado son [[fuera-de-dominio|fuera de dominio]]: su respuesta NO está en los documentos. El **dato esperado** es un fragmento que DEBE aparecer en una respuesta correcta: al elegir una sugerida se rellena solo, y sirve para saber si un fallo fue de la búsqueda o del LLM.',
    });
    rejilla.append(p1);
    const input = h('input', { type: 'text', class: 'campo-consulta', placeholder: 'Ej.: La máquina muestra el código E-47, ¿qué significa?', 'aria-label': 'Tu pregunta', maxlength: 500 });
    R.input = input;
    const btnPreguntar = h('button', { class: 'btn btn-consulta' }, '▶ Preguntar con RAG');
    const btnComparar = h('button', { class: 'btn btn-fantasma', 'data-tip': 'La misma pregunta al LLM SIN darle los documentos, al lado de la respuesta CON RAG' }, '⇄ Comparar sin RAG');
    p1.cuerpo.append(h('div', { class: 'rag-entrada' }, input, btnPreguntar, btnComparar));
    const inDato = h('input', { type: 'text', placeholder: 'opcional · ej.: caudalímetro', 'aria-label': 'Dato esperado en la respuesta', maxlength: 120, style: { width: '220px' } });
    R.dato = () => inDato.value.trim();
    p1.cuerpo.append(h('label', { class: 'rx-dato fila', 'data-tip': 'Si lo escribes, se marca en los trozos recuperados si llegó (★) y al final se clasifica el fallo: de recuperación o de generación.' },
      h('span', { class: 'etiqueta' }, '★ dato esperado'), inDato, h('span', { class: 'secundario', style: { fontSize: '12px' } }, conGlosario('lo que debería decir una respuesta correcta (se rellena con las sugeridas)'))));
    const sugeridas = h('div', { class: 'rag-sugeridas', style: { marginTop: '10px' } });
    p1.cuerpo.append(h('div', { class: 'etiqueta', style: { marginTop: '12px' } }, 'Preguntas sugeridas'), sugeridas);

    const controles = h('div', { class: 'rag-controles', style: { marginTop: '14px' } });
    p1.cuerpo.append(controles);
    const cK = h('div');
    deslizador(cK, { etiqueta: 'k · cuántos trozos se recuperan', min: 1, max: 8, valor: opciones.k, formato: (v) => `${v} trozo${v === 1 ? '' : 's'}`, alCambiar: (v) => { opciones.k = v; } });
    cK.append(h('div', { class: 'rag-temp-explica' }, conGlosario('Más trozos = más contexto, pero un [[prompt]] más largo y más ruido. Ver [[top-k]].')));
    const cModo = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Modo de búsqueda'));
    segmentado(cModo, [
      { valor: 'vectorial', texto: 'VECTORIAL', tip: 'Solo por significado (coseno entre vectores)' },
      { valor: 'hibrido', texto: 'HÍBRIDA', tip: 'Significado + palabras clave (BM25), fusionados con RRF' },
    ], { valor: opciones.modo, alCambiar: (v) => { opciones.modo = v; } });
    cModo.append(h('div', { class: 'rag-temp-explica' }, conGlosario('[[busqueda-semantica|Vectorial]] o [[busqueda-hibrida|híbrida]] ([[bm25]] + vectores, unidos con [[rrf]]).')));
    const cTemp = h('div');
    const tempExpl = h('div', { class: 'rag-temp-explica' });
    const pintarTemp = () => vaciar(tempExpl).append(conGlosario(explicarTemperatura(opciones.temperatura)));
    deslizador(cTemp, { etiqueta: 'Temperatura del LLM', min: 0, max: 1.5, paso: 0.1, valor: opciones.temperatura, formato: (v) => v.toFixed(1), alCambiar: (v) => { opciones.temperatura = Math.round(v * 10) / 10; pintarTemp(); } });
    cTemp.append(tempExpl, h('div', { class: 'rag-temp-explica', style: { minHeight: 0 } }, conGlosario('¿Qué es? Ver [[temperatura]].')));
    pintarTemp();
    controles.append(cK, cModo, cTemp);

    // 🔎 opciones avanzadas
    const inSeed = h('input', { type: 'number', min: 0, step: 1, placeholder: 'sin seed', style: { width: '110px' }, 'aria-label': 'seed' });
    inSeed.addEventListener('change', () => { opciones.seed = inSeed.value === '' ? null : Math.max(0, Math.round(+inSeed.value)); });
    const transBloque = h('div');
    const avanzadas = h('details', { class: 'rx-prof rx-avanzadas' },
      h('summary', {}, '🔎 Profundizar · opciones avanzadas de la tubería'),
      h('div', { class: 'rx-controles' },
        selector('modelo LLM', [{ valor: '', texto: 'gemma3:4b (por defecto)' }, { valor: 'llama3.1:8b', texto: 'llama3.1:8b (8 B, más lento)' }], '', (v) => { opciones.modelo = v || null; }),
        h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, conGlosario('seed (semilla)')), inSeed),
        selector('top_p', [{ valor: '', texto: 'por defecto (0,95)' }, { valor: '0.9', texto: '0.9' }, { valor: '0.5', texto: '0.5' }], '', (v) => { opciones.top_p = v ? +v : null; }),
        selector('transformar la pregunta', [{ valor: 'ninguna', texto: 'ninguna' }, { valor: 'reescritura', texto: 'reescritura' }, { valor: 'multi', texto: 'multi-query' }, { valor: 'hyde', texto: 'HyDE' }], 'ninguna', (v) => { opciones.transformar = v; }),
        casilla('⑂ router antes de buscar', false, (v) => { opciones.router = v; }, 'Paso previo: ¿saludo o pregunta del dominio?'),
        casilla('⚖ reranking con LLM juez', false, (v) => { opciones.rerank = v; }, 'Trae 8 candidatos, el LLM puntúa cada uno de 0 a 10 y entran los k mejores')),
      h('div', { class: 'secundario', style: { fontSize: '12px' } }, conGlosario('num_ctx ([[ventana-de-contexto]]) y la plantilla del prompt se cambian en el panel 03. Cada opción tiene su experimento en la zona 🔎 Profundizar.')));
    p1.cuerpo.append(avanzadas, transBloque);

    // ---------------------------------------------------------- 02 pipeline
    const p2 = panel({
      numero: 2, titulo: 'La tubería RAG en vivo',
      queVes: 'Los pasos de una consulta. El paso que se ilumina es el que está trabajando ahora; debajo de cada uno, sus números reales (ms, trozos, tokens). ❄ FRÍO = Ollama tuvo que cargar el modelo en memoria antes de trabajar. Haz clic en un paso para ver qué hace y sus métricas.',
      ayuda: 'Los datos llegan del servidor en tiempo real ([[streaming]]). Con **LENTO** o **MUY LENTO** el dibujo se frena para que puedas seguirlo, pero los números (ms, [[tokens-por-segundo|tokens/s]]) son siempre los reales. ⏯ pausa el dibujo y ⟲ repite la última consulta sin volver a preguntar. **load_duration** es el tiempo de carga del modelo que informa [[ollama|Ollama]]: si supera ~0,5 s el modelo estaba "frío". ❄ Descargar y repetir lo saca de la memoria (keep_alive = 0) para que veas el antes y el después.',
    });
    rejilla.append(p2);
    const btnPlay = h('button', { class: 'btn btn-icono', title: 'Pausar / continuar el dibujo', 'aria-label': 'Pausar o continuar' }, '⏯');
    const btnRepetir = h('button', { class: 'btn btn-icono', title: 'Repetir la última consulta (sin volver a preguntar)', 'aria-label': 'Repetir animación' }, '⟲');
    const btnFrio = h('button', { class: 'btn btn-chico btn-fantasma', 'data-tip': 'Saca bge-m3 y el LLM de la memoria (keep_alive = 0) y repite la consulta: verás la carga en frío' }, '❄ descargar modelos y repetir');
    const estadoRepro = h('span', { class: 'estado' }, 'ESPERANDO TU PREGUNTA');
    const filaRepro = h('div', { class: 'rag-repro' }, btnPlay, btnRepetir, h('span', { class: 'etiqueta', style: { marginLeft: '8px' } }, 'velocidad'));
    segmentado(filaRepro, Object.entries(VELOCIDADES).map(([valor, v]) => ({ valor, texto: v.nombre })), { valor: opciones.velocidad, alCambiar: (v) => { opciones.velocidad = v; } });
    filaRepro.append(btnFrio, estadoRepro);
    p2.cuerpo.append(filaRepro);
    const tubCont = h('div');
    p2.cuerpo.append(tubCont);
    let tub = null;
    let pasosActuales = [];
    function montarTuberia(pasos) {
      const firma = pasos.map((x) => x.id + x.titulo).join('|');
      if (tub && firma === pasosActuales.map((x) => x.id + x.titulo).join('|')) { tub.reiniciar(); return; }
      vaciar(tubCont);
      tub = tuberia(tubCont, pasos);
      pasosActuales = pasos;
    }
    montarTuberia(pasosPara(opciones));
    const resumenNodo = (id) => {
      const i = pasosActuales.findIndex((x) => x.id === id);
      return i >= 0 ? tub.el.querySelectorAll('.tub-nodo')[i]?.querySelector('.tub-resumen') : null;
    };
    const tiemposEl = h('div', { style: { marginTop: '12px' } });
    const frioEl = h('div');
    p2.cuerpo.append(tiemposEl, frioEl);
    leyenda(p2.cuerpo, [
      { color: COLORES.consulta, etiqueta: 'tu pregunta' }, { color: COLORES.vector, etiqueta: 'vectores / embeddings' },
      { color: COLORES.top, etiqueta: 'trozos recuperados (top-k)' }, { color: COLORES.llm, etiqueta: 'LLM / generación' },
    ]).style.marginTop = '10px';
    p2.cuerpo.append(h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap', marginTop: '8px' } },
      enlaceProfundizar(R, 8, 'Frío vs caliente y GPU vs CPU'), enlaceProfundizar(R, 10, 'Si alargas el prompt'), enlaceProfundizar(R, 17, 'Reranking'), enlaceProfundizar(R, 21, 'Router')));

    // ---------------------------------------------------------- 03 LO DEL MEDIO · prompt
    const p3 = panel({
      numero: 3, titulo: 'Lo del medio · el prompt completo', clase: 'col-7', acento: 'top',
      queVes: 'Arriba, cuánto ocupa el prompt en la [[ventana-de-contexto]] (num_ctx) y los trozos que encontró la búsqueda. Abajo, el texto EXACTO que recibe el LLM: las reglas, los trozos numerados [1] [2]… (entran deslizándose a su hueco) y tu pregunta.',
      ayuda: 'El LLM no "consulta" la base de datos: solo lee este texto. Todo lo que sabe de Nébula Café en esta respuesta está aquí dentro. Por eso es tan importante recuperar buenos trozos. Todo tiene que caber en la [[ventana-de-contexto]] del modelo: si no cabe, Ollama recorta sin avisar (la barra lo marca en rojo). "👁 ver cómo lo lee el modelo" muestra el prompt envuelto en la plantilla de chat de gemma3, con sus tokens especiales.',
    });
    rejilla.append(p3);
    const ctrlPromptEl = h('div');
    const trozosEl = h('div', { class: 'rag-trozos' });
    const promptEl = h('div', { class: 'rag-prompt' });
    const notaPlantilla = h('div');
    p3.cuerpo.append(ctrlPromptEl, h('div', { class: 'etiqueta', style: { margin: '12px 0 6px' } }, conGlosario('Trozos recuperados ([[top-k]])')), trozosEl,
      h('div', { class: 'etiqueta', style: { margin: '14px 0 6px' } }, 'El prompt que recibe el LLM'), notaPlantilla, promptEl);

    // ---------------------------------------------------------- 04 DESPUÉS · respuesta
    const p4 = panel({
      numero: 4, titulo: 'Después · respuesta con citas', clase: 'col-5', acento: 'llm',
      queVes: 'La respuesta aparece [[token]] a token. Cada cita [n] tiene el color del documento de su trozo: pasa el ratón por encima y se ilumina el trozo de origen a la izquierda.',
      ayuda: 'Debajo: si escribiste un **dato esperado**, el diagnóstico (¿falló la búsqueda o el LLM?); lo que costaría la consulta en una API de pago; y "🎨 Comprobar cada frase", que colorea cada frase según se parezca al trozo que cita ([[fidelidad]]).',
    });
    rejilla.append(p4);
    const respEl = h('div', { class: 'rag-respuesta vacia' }, 'Aquí aparecerá la respuesta.');
    const notaResp = h('div');
    const diagEl = h('div');
    const metricasEl = h('div', { class: 'rag-metricas', style: { marginTop: '12px' } });
    const costoEl = h('div');
    const fidEl = h('div');
    p4.cuerpo.append(respEl, notaResp, diagEl, metricasEl, costoEl, fidEl);
    let quitarCosto = null;
    ctx.alSalir(() => quitarCosto?.());

    // resaltar trozo al pasar por una cita (solo las de la respuesta principal)
    contenedor.addEventListener('mouseover', (e) => {
      const c = e.target.closest?.('.rag-cita[data-grupo="principal"]');
      contenedor.querySelectorAll('.iluminado').forEach((x) => x.classList.remove('iluminado'));
      if (!c) return;
      contenedor.querySelectorAll(`.rag-trozo[data-trozo="${c.dataset.n}"], .rag-ctx[data-trozo="${c.dataset.n}"]`).forEach((x) => x.classList.add('iluminado'));
    });

    let stActual = null;
    const ctrlPrompt = montarControlesPrompt(ctrlPromptEl, R, {
      obtener: () => ({ prompt: stActual?.prompt, top: stActual?.top, fin: stActual?.fin }),
      alCambiarPlantilla: (plantilla) => {
        if (!stActual?.top?.length || !stActual.prompt?.usar_contexto) return;
        const mensajes = construirMensajes(stActual.pregunta, stActual.top, plantilla);
        vaciar(notaPlantilla).append(nota(`Vista previa con la plantilla **${plantilla}**: se usará en la próxima consulta (pulsa ▶). Para ver las respuestas lado a lado, abre el panel 13.`, 'caja-aviso'));
        pintarPrompt({ mensajes, usar_contexto: true }, stActual.top, VELOCIDADES.real, null);
      },
    });

    function vistaInicial() {
      montarTuberia(pasosPara(opciones));
      vaciar(trozosEl).append(h('p', { class: 'secundario', style: { fontSize: '13px' } }, 'Todavía no hay búsqueda. Pulsa ▶ Preguntar con RAG.'));
      vaciar(notaPlantilla);
      vaciar(promptEl).append(h('div', { class: 'rag-bloque sistema' }, h('span', { class: 'rol' }, 'SYSTEM · las reglas'), h('span', { class: 'secundario' }, 'Aquí aparecerán las instrucciones fijas del asistente…')),
        h('div', { class: 'rag-bloque usuario' }, h('span', { class: 'rol' }, 'USER · contexto + pregunta'),
          h('span', { class: 'rag-etq-prompt' }, 'CONTEXTO:'), '\n',
          [1, 2, 3].map((n) => h('div', { class: 'rag-ctx hueco' }, `[${n}] ← aquí entrará el trozo nº ${n}`)),
          h('span', { class: 'rag-etq-prompt' }, '\nPREGUNTA: '), h('span', { class: 'rag-pregunta-prompt' }, '…')));
      respEl.className = 'rag-respuesta vacia';
      vaciar(respEl).append('Aquí aparecerá la respuesta.');
      [notaResp, diagEl, metricasEl, costoEl, fidEl, tiemposEl].forEach(vaciar);
    }
    vistaInicial();

    // ---------------------------------------------------------- dibujo de cada evento
    function pintarTrozos(top, v, { titulo } = {}) {
      vaciar(trozosEl);
      if (titulo) trozosEl.append(h('div', { class: 'secundario', style: { fontSize: '12px' } }, titulo));
      if (!top.length) { trozosEl.append(h('p', { class: 'secundario' }, 'Sin búsqueda: el LLM responde de memoria.')); return; }
      const vect = opciones.modo === 'vectorial' && opciones.transformar !== 'multi';
      const max = vect ? 1 : Math.max(...top.map((t) => t.score), 1e-9);
      const dato = R.dato();
      top.forEach((t, i) => {
        const tiene = dato && contiene(t.texto, dato);
        const card = h('div', {
          class: `rag-trozo rag-entra ${tiene ? 'rx-con-dato' : ''}`, 'data-trozo': i + 1,
          style: { animationDelay: movimientoReducido() ? '0ms' : `${i * v.entra}ms` },
          title: 'Clic para ver el trozo entero',
          onclick: () => card.classList.toggle('abierto'),
        },
        h('div', { class: 'cab' }, h('span', { class: 'n' }, `[${i + 1}]`), h('span', {}, `${t.fuente} › ${t.seccion || '—'}`),
          tiene ? h('span', { class: 'rx-estrella', 'data-tip': `Este trozo contiene el dato esperado «${dato}»` }, '★ dato') : null,
          t.puntaje !== undefined ? h('span', { class: 'chip chip-llm', 'data-tip': 'nota del LLM juez (reranking)' }, `juez ${t.puntaje}/10`) : null,
          h('span', { class: 'sc', 'data-tip': vect ? 'Score = coseno entre la pregunta y el trozo (1 = idénticos)' : 'Score RRF = suma de 1/(60 + puesto) en cada ranking' }, `${vect ? 'coseno' : 'RRF'} ${t.score.toFixed(3)}`)),
        h('div', { class: 'pista' }, h('div', { style: { width: `${Math.max(2, (t.score / max) * 100)}%` } })),
        h('div', { class: 'txt' }, t.texto));
        ponerVar(card, '--c-doc', colorFuente(t.fuente_indice));
        trozosEl.append(card);
      });
    }

    async function pintarPrompt(ev, top, v, senal) {
      vaciar(promptEl);
      if (!ev.mensajes?.length) {
        promptEl.append(h('div', { class: 'rag-bloque' }, ev.cortado_por_umbral ? 'Ningún trozo superó el umbral: no se construyó prompt ni se llamó al LLM.' : '—'));
        return;
      }
      const [sis, usu] = ev.mensajes;
      promptEl.append(h('div', { class: 'rag-bloque sistema' }, h('span', { class: 'rol' }, ev.usar_contexto ? 'SYSTEM · las reglas (siempre iguales)' : 'SYSTEM · sin reglas de RAG'), sis.content));
      const bloqueU = h('div', { class: 'rag-bloque usuario' }, h('span', { class: 'rol' }, ev.usar_contexto ? 'USER · contexto + tu pregunta' : 'USER · solo tu pregunta'));
      promptEl.append(bloqueU);
      const c = usu.content;
      const iPreg = c.lastIndexOf('PREGUNTA: ');
      if (!ev.usar_contexto) { bloqueU.append(h('span', { class: 'rag-pregunta-prompt' }, c)); return; }
      if (!top.length || iPreg < 0 || !c.startsWith('CONTEXTO:') || !c.includes('[1] (fuente: ')) {
        // otras plantillas (texto plano, etiquetas, pregunta repetida): el texto tal cual, con la pregunta resaltada
        const partes = c.split(/(PREGUNTA(?: \(repetida\))?: [^\n]*)/);
        bloqueU.append(...partes.map((x) => (/^PREGUNTA/.test(x) ? h('span', { class: 'rag-pregunta-prompt' }, x) : x)));
        return;
      }
      const inicios = [];
      let desde = 0;
      for (let n = 1; n <= top.length; n++) {
        const i = c.indexOf(`[${n}] (fuente: `, desde);
        if (i < 0) break;
        inicios.push(i);
        desde = i + 1;
      }
      bloqueU.append(h('span', { class: 'rag-etq-prompt' }, 'CONTEXTO:'), '\n');
      const huecos = inicios.map((ini, j) => {
        const fin = j + 1 < inicios.length ? inicios[j + 1] : iPreg;
        const texto = c.slice(ini, fin).replace(/\n+$/, '');
        const salto = texto.indexOf('\n');
        const hueco = h('div', { class: 'rag-ctx hueco', 'data-trozo': j + 1 }, `[${j + 1}] ← aquí entra el trozo nº ${j + 1}`);
        ponerVar(hueco, '--c-doc', colorFuente(top[j]?.fuente_indice ?? 0));
        hueco._llenar = () => {
          hueco.className = `rag-ctx ${movimientoReducido() ? '' : 'rag-entra'}`;
          vaciar(hueco).append(h('span', { class: 'cab-ctx' }, salto >= 0 ? texto.slice(0, salto) : texto), salto >= 0 ? texto.slice(salto) : '');
        };
        bloqueU.append(hueco);
        return hueco;
      });
      bloqueU.append(h('span', { class: 'rag-etq-prompt' }, '\nPREGUNTA: '), h('span', { class: 'rag-pregunta-prompt' }, c.slice(iPreg + 'PREGUNTA: '.length)));
      for (const hueco of huecos) {
        if (v.entra > 100 && senal) await esperar(v.entra * 1.4, senal);
        hueco._llenar();
      }
    }

    function pintarRespuesta(st, escribiendo) {
      respEl.className = 'rag-respuesta';
      vaciar(respEl).append(renderTexto(st.respuesta, { top: st.top }));
      if (escribiendo) respEl.append(h('span', { class: 'rag-cursor' }));
    }

    function metrica(valor, etq, tip, color) {
      return h('div', { class: 'rag-metrica', 'data-tip': tip || null }, h('div', { class: 'v', style: color ? { color } : null }, valor), h('div', { class: 'e' }, etq));
    }

    function pintarTiempos(st, fin) {
      const cargaEmb = st.embedLoad || 0;
      const embed = Math.max(0, (st.msEmbed || 0) - cargaEmb);
      const busq = st.msBusqueda || 0;
      const extra = st.msExtra || 0;
      const cargaLlm = fin.load_ms || 0;
      const leer = Math.max(0, (fin.ms_primer_token || 0) - cargaLlm);
      const escribir = Math.max(0, (fin.ms_generacion || 0) - (fin.ms_primer_token || 0));
      const resto = Math.max(0, (fin.ms_total || 0) - (st.msEmbed || 0) - busq - extra - (fin.ms_generacion || 0));
      const partes = [
        { v: cargaEmb, c: alfa(COLORES.vector, 0.35), t: 'cargar bge-m3' },
        { v: embed, c: COLORES.vector, t: 'embedding' },
        { v: busq, c: COLORES.top, t: 'búsqueda' },
        { v: extra, c: alfa(COLORES.consulta, 0.7), t: 'router / transformar / juez' },
        { v: resto, c: COLORES.texto3, t: 'prompt y otros' },
        { v: cargaLlm, c: alfa(COLORES.llm, 0.3), t: 'cargar el LLM' },
        { v: leer, c: alfa(COLORES.llm, 0.55), t: 'LLM lee el prompt' },
        { v: escribir, c: COLORES.llm, t: 'LLM escribe' },
      ].filter((p) => p.v > 0.5);
      const total = partes.reduce((a, p) => a + p.v, 0) || 1;
      vaciar(tiemposEl).append(
        h('div', { class: 'fila-entre', style: { marginBottom: '6px' } }, h('span', { class: 'etiqueta' }, '¿Dónde se fue el tiempo?'), h('span', { class: 'mono secundario', style: { fontSize: '12px' } }, `total ${fmtMs(fin.ms_total)}`)),
        h('div', { class: 'rag-tiempos' }, partes.map((p) => h('div', { style: { flexGrow: String(p.v), background: p.c }, 'data-tip': `${p.t}: ${fmtMs(p.v)} (${Math.round((p.v / total) * 100)} %)` }, p.v / total > 0.12 ? `${p.t} ${fmtMs(p.v)}` : ''))));
      leyenda(tiemposEl, partes.map((p) => ({ color: p.c, etiqueta: `${p.t} · ${fmtMs(p.v)}` }))).style.marginTop = '6px';
      tiemposEl.append(lectura(cargaEmb + cargaLlm > 500 ? 'barra más ancha = paso más lento · esta vez ganó CARGAR los modelos (arranque en frío)' : 'barra más ancha = paso más lento · casi siempre gana el LLM escribiendo'));
    }

    let pendienteFrio = null;
    function pintarComparacionFrio(antes, despues) {
      const fila = (etq, a, b, fmt = fmtMs) => h('tr', {}, h('td', {}, etq), h('td', { class: 'num mono' }, fmt(a)), h('td', { class: 'num mono' }, fmt(b)));
      vaciar(frioEl).append(h('div', { class: 'rx-frio-cmp' },
        h('div', { class: 'etiqueta' }, '❄ Antes (caliente) → después de descargar los modelos (frío)'),
        h('table', { class: 'tabla' }, h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', { class: 'num' }, 'ANTES'), h('th', { class: 'num' }, 'DESPUÉS · frío'))),
          h('tbody', {},
            fila('carga de bge-m3 (load_duration)', antes.embed_load_ms, despues.embed_load_ms),
            fila('carga del LLM (load_duration)', antes.load_ms, despues.load_ms),
            fila('hasta el 1er token', antes.ms_primer_token, despues.ms_primer_token),
            fila('tiempo total', antes.ms_total, despues.ms_total),
            fila('escribe (tokens/s)', antes.tokens_por_segundo, despues.tokens_por_segundo, (v) => (v ?? '—')))),
        h('div', { class: 'fila', style: { gap: '6px', marginTop: '6px' } }, chipCarga(despues.embed_load_ms), chipCarga(despues.load_ms)),
        lectura('la carga solo se paga la primera vez: vuelve a preguntar y verás que baja a unos milisegundos')));
    }

    function procesadorPara(st) {
      const completarPregunta = async (v, pausa) => {
        if (st.preguntaHecha) return;
        st.preguntaHecha = true;
        tub.activar('pregunta');
        await pausa(v.etapa * 0.6);
        tub.completar('pregunta', `${st.pregunta.length} caracteres`);
        tub.ponerDetalle('pregunta', h('div', { class: 'mono' }, `"${st.pregunta}"`));
      };
      return async (ev, senal) => {
        const v = VELOCIDADES[opciones.velocidad];
        const pausa = (ms) => (ms > 0 ? esperar(ms, senal) : null);
        const pasoDe = { router: 'router', transformar: 'transformar', embed: 'embed', busqueda: 'busqueda', rerank: 'rerank', prompt: 'prompt', token: 'llm', fin: 'respuesta' };
        if (pasoDe[ev.paso] && !(ev.omitido)) st.paso = pasoDe[ev.paso];
        if (['router', 'transformar', 'embed', 'busqueda'].includes(ev.paso)) await completarPregunta(v, pausa);
        switch (ev.paso) {
          case 'router': {
            tub.activar('router');
            await pausa(v.etapa);
            st.msExtra += ev.ms || 0;
            tub.completar('router', ev.decision === 'directo' ? '↪ responder directo' : '⊹ buscar');
            const d = h('div');
            renderRouter(d, ev);
            tub.ponerDetalle('router', d);
            break;
          }
          case 'transformar': {
            tub.activar('transformar');
            await pausa(v.etapa);
            st.msExtra += ev.ms || 0;
            st.trans = ev;
            tub.completar('transformar', `${ev.tipo} · +${fmtMs(ev.ms)}`);
            tub.ponerDetalle('transformar', h('div', {}, conGlosario(`**Medido:** ${fmtMs(ev.ms)} de LLM. Texto generado:`), h('ul', {}, ev.textos.map((t) => h('li', {}, t))), ev.tipo === 'hyde' ? h('div', { class: 'rx-nunca' }, '🔒 NUNCA SE MUESTRA AL USUARIO') : null));
            break;
          }
          case 'embed': {
            if (ev.omitido) { tub.omitir('embed', ev.router ? 'el router decidió no buscar' : 'sin RAG: no se usa'); break; }
            tub.activar('embed');
            await pausa(v.etapa);
            st.msEmbed = ev.ms;
            st.embedLoad = ev.load_ms || 0;
            tub.completar('embed', `${fmtMs(ev.ms)} · ${ev.dimensiones} números${ev.frio ? ' · ❄ FRÍO' : ''}`);
            tub.ponerDetalle('embed', h('div', {},
              conGlosario(`**Medido:** ${fmtMs(ev.ms)} para calcular ${ev.n_vectores > 1 ? `${ev.n_vectores} vectores` : 'el vector'} de ${ev.dimensiones} [[dimension|dimensiones]]${ev.tokens ? ` (${ev.tokens} tokens leídos por bge-m3)` : ''}. De eso, **load_duration = ${fmtMs(ev.load_ms)}** fue cargar el modelo. Su posición en el mapa 2D sería (${ev.xy?.map((x) => x.toFixed(2)).join(', ')}): míralo en la estación Mapa.`),
              h('div', { style: { marginTop: '6px' } }, chipCarga(ev.load_ms))));
            break;
          }
          case 'busqueda': {
            if (ev.omitido) { tub.omitir('busqueda', 'sin RAG: no se busca'); pintarTrozos([], v); break; }
            tub.activar('busqueda');
            st.top = ev.top || [];
            st.msBusqueda = ev.ms;
            pintarTrozos(st.top, v, { titulo: ev.candidatos_rerank ? `Candidatos para el juez (${st.top.length}); tras el reranking entran los ${opciones.k} mejores.` : null });
            await pausa(Math.max(v.etapa, st.top.length * v.entra));
            tub.completar('busqueda', `${fmtMs(ev.ms)} · ${st.top.length} ${ev.candidatos_rerank ? 'candidatos' : 'trozos'}`);
            tub.ponerDetalle('busqueda', h('div', {}, conGlosario(`**Medido:** ${fmtMs(ev.ms)} · modo ${ev.modo} · ${ev.candidatos_rerank ? `${st.top.length} candidatos para el juez` : `k = ${st.top.length}`}.${ev.coincide_con_qdrant === true ? ' Qdrant devolvió exactamente el mismo orden.' : ''}`),
              h('ol', { style: { margin: '6px 0 0', paddingLeft: '20px' } }, st.top.map((t) => h('li', {}, `${t.fuente} › ${t.seccion || '—'} · score ${t.score.toFixed(3)}`)))));
            if (st.trans) renderTransformacion(transBloque, { tipo: st.trans.tipo, textos: st.trans.textos, antes: (st.trans.top_original || []).slice(0, st.top.length), despues: st.top, ms_llm: st.trans.ms, tokens: (st.trans.tokens_prompt || 0) + (st.trans.tokens_generados || 0) });
            break;
          }
          case 'rerank': {
            tub.activar('rerank');
            st.msExtra += ev.ms || 0;
            st.top = (ev.reordenados || []).slice(0, ev.k);
            await pausa(v.etapa);
            pintarTrozos(st.top, v, { titulo: `Reordenados por el juez: entran los ${ev.k} mejores de ${ev.llamadas}.` });
            tub.completar('rerank', `${ev.llamadas} llamadas · +${fmtMs(ev.ms)}`);
            const d = h('div');
            renderRerank(d, ev, ev.k);
            tub.ponerDetalle('rerank', d);
            break;
          }
          case 'prompt': {
            tub.activar('prompt');
            st.prompt = ev;
            p3.ponerEstado(`≈ ${ev.tokens_aprox} TOKENS · ${ev.caracteres} CAR.`, 'ok');
            vaciar(notaPlantilla);
            await pintarPrompt(ev, st.top, v, senal);
            ctrlPrompt.actualizar();
            await pausa(v.etapa * 0.6);
            tub.completar('prompt', `≈ ${ev.tokens_aprox} tokens${ev.plantilla && ev.plantilla !== 'numerada' ? ` · ${ev.plantilla}` : ''}`);
            tub.ponerDetalle('prompt', conGlosario(`**Medido:** ${ev.caracteres} caracteres ≈ ${ev.tokens_aprox} [[token|tokens]] (contados con el [[tokenizador]] de bge-m3; gemma3 usa otro, por eso es aproximado). ${ev.usar_contexto ? `Lleva ${st.top.length} trozos dentro.` : 'Sin trozos: solo la pregunta.'}${ev.num_ctx ? ` num_ctx = ${ev.num_ctx}.` : ''}`));
            tub.activar('llm');
            p4.ponerEstado('vivo');
            break;
          }
          case 'token': {
            if (st.primerT === null) {
              st.primerT = ev._t;
              tub.activar('respuesta');
            }
            st.nTokens += 1;
            st.respuesta += ev.texto;
            pintarRespuesta(st, true);
            const seg = (ev._t - st.primerT) / 1000;
            if (st.nTokens % 3 === 0 || seg < 0.3) {
              const tps = seg > 0.25 ? `≈ ${Math.round((st.nTokens - 1) / seg)} tok/s` : 'empezando…';
              const nodo = resumenNodo('llm');
              if (nodo) nodo.textContent = `${tps} · ${st.nTokens} tokens`;
            }
            if (v.token) await esperar(v.token, senal);
            break;
          }
          case 'fin': {
            st.fin = ev;
            pintarRespuesta(st, false);
            tub.completar('llm', `${ev.tokens_por_segundo ?? '—'} tok/s · 1er token ${fmtMs(ev.ms_primer_token)}${ev.frio ? ' · ❄ FRÍO' : ''}`);
            const citas = [...new Set([...st.respuesta.matchAll(/\[(\d+)/g)].map((m) => m[1]))];
            tub.completar('respuesta', `${ev.tokens_generados ?? st.nTokens} tokens · ${citas.length} citas`);
            tub.ponerDetalle('llm', h('div', {},
              conGlosario(`**Medido por [[ollama|Ollama]]:** ${ev.load_ms !== undefined ? `cargar el modelo (load_duration) ${fmtMs(ev.load_ms)}; ` : ''}leyó ${ev.tokens_prompt ?? '—'} tokens de prompt (contados con el tokenizador de ${ev.modelo || 'gemma3'})${ev.prompt_eval_ms !== undefined ? ` en ${fmtMs(ev.prompt_eval_ms)}` : ''} y tardó ${fmtMs(ev.ms_primer_token)} en soltar el primer token. Luego escribió a ${ev.tokens_por_segundo ?? '—'} [[tokens-por-segundo|tokens por segundo]]. Temperatura ${opciones.temperatura}${ev.opciones?.seed !== undefined ? `, seed ${ev.opciones.seed}` : ''}${ev.opciones?.top_p !== undefined ? `, top_p ${ev.opciones.top_p}` : ''}.`),
              ev.load_ms !== undefined ? h('div', { style: { marginTop: '6px' } }, chipCarga(ev.load_ms)) : null));
            tub.ponerDetalle('respuesta', conGlosario(`${ev.tokens_generados ?? st.nTokens} tokens generados, ${citas.length ? `cita ${citas.map((c) => `[${c}]`).join(' ')}` : 'sin citas'}. Tiempo total de la consulta: ${fmtMs(ev.ms_total)}.`));
            vaciar(metricasEl).append(
              metrica(fmtMs(ev.ms_primer_token), 'primer token', 'Lo que tarda el LLM en leer el prompt antes de escribir la primera palabra (latencia). Incluye la carga del modelo si estaba frío.', COLORES.llm),
              metrica(`${ev.tokens_por_segundo ?? '—'}`, 'tokens / segundo', 'Velocidad de escritura del modelo en tu PC (medida por Ollama).', COLORES.llm),
              metrica(`${ev.tokens_prompt ?? '—'}`, 'tokens del prompt', 'Tokens que leyó el LLM, contados por Ollama (prompt_eval_count).'),
              metrica(`${ev.tokens_generados ?? '—'}`, 'tokens generados', 'Tokens que escribió el LLM (eval_count).'),
              metrica(fmtMs(ev.ms_total), 'tiempo total', 'Desde que el servidor recibió la pregunta hasta el último token.'),
              metrica(fmtMs((ev.load_ms || 0) + (ev.embed_load_ms || 0)), 'carga de modelos', 'load_duration de bge-m3 + del LLM. Más de 0,5 s = arranque en frío.', ((ev.load_ms || 0) + (ev.embed_load_ms || 0)) > 500 ? COLORES.vector : null));
            vaciar(notaResp);
            const normal = st.respuesta.toLowerCase();
            if (ev.cortado_por_umbral) {
              notaResp.append(h('div', { class: 'caja-info', style: { marginTop: '10px' } }, conGlosario('✔ Ningún trozo superó el [[umbral-de-score]]: se respondió "No lo encuentro" sin llamar al LLM.')));
            } else if (normal.includes('no lo encuentro')) {
              notaResp.append(h('div', { class: 'caja-info', style: { marginTop: '10px' } }, conGlosario('✔ El modelo dijo **"No lo encuentro en los documentos"**: los trozos recuperados no tenían la respuesta y obedeció la regla del [[system-prompt]] en vez de inventar. Pasa con preguntas [[fuera-de-dominio|fuera de dominio]].')));
            } else if (st.top.length && !citas.length) {
              notaResp.append(h('div', { class: 'caja-aviso', style: { marginTop: '10px' } }, conGlosario('⚠ Respondió sin citar ningún trozo. Los modelos pequeños a veces se saltan la regla de citar; no puedes comprobar de dónde sacó los datos (ver [[fidelidad]]).')));
            }
            if (st.top.length) diagnosticoDato(diagEl, { dato: R.dato(), top: st.top, respuesta: st.respuesta });
            quitarCosto?.();
            quitarCosto = lineaCosto(costoEl, ev);
            montarFidelidad(fidEl, R, { respuesta: st.respuesta, top: st.top });
            pintarTiempos(st, ev);
            ctrlPrompt.actualizar();
            p4.ponerEstado('LISTO', 'ok');
            if (pendienteFrio && st.esFrio) { pintarComparacionFrio(pendienteFrio, ev); pendienteFrio = null; }
            if (!st.repeticion) {
              ultima = { pregunta: st.pregunta, top: st.top, prompt: st.prompt, fin: { ...ev, respuesta: st.respuesta } };
              oyentesUltima.forEach((f) => { try { f(ultima); } catch (e) { console.error(e); } });
            }
            break;
          }
          case 'error': {
            tub.error(st.paso || 'pregunta', 'falló');
            p4.ponerEstado('ERROR', 'error');
            mostrarError(respEl, Object.assign(new Error(ev.error), { comoArreglar: ev.como_arreglar }), { reintentar: () => ejecutar() });
            if (/colecci[oó]n/i.test(ev.error || '')) respEl.append(h('div', { style: { marginTop: '8px' } }, h('a', { class: 'btn btn-chico', href: '#inicio' }, '⌂ Ir al panel de control')));
            break;
          }
          default:
        }
      };
    }

    function pintarEstadoRepro() {
      const r = repActual;
      if (!r) { estadoRepro.textContent = 'ESPERANDO TU PREGUNTA'; estadoRepro.className = 'estado'; return; }
      if (r.pausado()) { estadoRepro.textContent = '⏸ EN PAUSA (el servidor sigue enviando)'; estadoRepro.className = 'estado'; return; }
      estadoRepro.textContent = r.listo ? '✔ TERMINADO · ⟲ para repetir' : `● REPRODUCIENDO · ${VELOCIDADES[opciones.velocidad].nombre}`;
      estadoRepro.className = r.listo ? 'estado' : 'estado vivo';
    }

    function nuevoReproductor(pregunta, pasos, extra = {}) {
      repActual?.cancelar();
      vistaInicial();
      montarTuberia(pasos);
      const st = { pregunta, top: [], respuesta: '', primerT: null, nTokens: 0, msEmbed: 0, embedLoad: 0, msBusqueda: 0, msExtra: 0, fin: null, prompt: null, trans: null, preguntaHecha: false, ...extra };
      stActual = st;
      const rep = crearReproductor(procesadorPara(st));
      rep.listo = false;
      repActual = rep;
      p2.ponerEstado('vivo');
      pintarEstadoRepro();
      rep.hecho.then(() => {
        if (repActual !== rep) return;
        rep.listo = true;
        p2.ponerEstado(st.fin ? `${fmtMs(st.fin.ms_total)}` : null, st.fin ? 'ok' : '');
        pintarEstadoRepro();
      });
      return rep;
    }

    btnPlay.onclick = () => {
      if (!repActual || repActual.listo) { if (ejecActual?.eventos?.length) repetir(); return; }
      if (repActual.pausado()) repActual.reanudar(); else repActual.pausar();
      pintarEstadoRepro();
    };
    function repetir() {
      if (!ejecActual?.eventos?.length) { toast('Primero haz una pregunta.', { tipo: 'aviso' }); return; }
      if (!ejecActual.terminada) { toast('Espera a que termine la consulta actual.', { tipo: 'aviso' }); return; }
      const rep = nuevoReproductor(ejecActual.pregunta, ejecActual.pasos, { repeticion: true });
      ejecActual.eventos.forEach((ev) => rep.empujar(ev));
      rep.terminar();
    }
    btnRepetir.onclick = repetir;

    function cuerpoConsulta(pregunta) {
      const c = { pregunta, k: opciones.k, modo: opciones.modo, usar_contexto: true, temperatura: opciones.temperatura, plantilla: opciones.plantilla, transformar: opciones.transformar, router: opciones.router, rerank: opciones.rerank };
      for (const clave of ['modelo', 'seed', 'top_p', 'num_ctx']) if (opciones[clave] !== null && opciones[clave] !== undefined) c[clave] = opciones[clave];
      return c;
    }

    async function ejecutar({ esFrio = false } = {}) {
      const pregunta = input.value.trim();
      if (!pregunta) { toast('Escribe una pregunta primero.', { tipo: 'aviso' }); input.focus(); return; }
      ejecActual?.control.abort();
      const control = new AbortController();
      if (ctx.senal.aborted) return;
      ctx.senal.addEventListener('abort', () => control.abort(), { once: true });
      const pasos = pasosPara(opciones);
      const ejec = { control, eventos: [], pregunta, terminada: false, pasos };
      ejecActual = ejec;
      if (!esFrio) vaciar(frioEl);
      vaciar(transBloque);
      const rep = nuevoReproductor(pregunta, pasos, { esFrio });
      const t0 = performance.now();
      const cuerpo = cuerpoConsulta(pregunta);
      const leer = async (ruta, c) => {
        for await (const ev of streamSSE(ruta, c, { senal: control.signal })) {
          ev._t = performance.now() - t0;
          ejec.eventos.push(ev);
          rep.empujar(ev);
        }
      };
      try {
        try {
          await leer(RUTA_RAG, cuerpo);
        } catch (e) {
          if (e?.estado !== 404 || ejec.eventos.length) throw e;
          toast('El router extra de la estación no está cargado: uso /api/rag (sin opciones avanzadas).', { tipo: 'aviso' });
          await leer(RUTA_RAG_BASICA, { pregunta, k: opciones.k, modo: opciones.modo, usar_contexto: true, temperatura: opciones.temperatura });
        }
      } catch (e) {
        if (e.name !== 'AbortError') {
          const ev = { paso: 'error', error: e.message, como_arreglar: e.comoArreglar, _t: performance.now() - t0 };
          ejec.eventos.push(ev);
          rep.empujar(ev);
        }
      }
      ejec.terminada = true;
      rep.terminar();
    }
    btnPreguntar.onclick = () => ejecutar();
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') ejecutar(); });

    btnFrio.onclick = async () => {
      const antes = ultima?.fin;
      if (!antes || !ejecActual?.terminada) { toast('Primero haz una consulta (y espera a que termine): será el ANTES.', { tipo: 'aviso' }); return; }
      btnFrio.disabled = true;
      vaciar(frioEl).append(h('div', { class: 'cargando' }, h('span', { class: 'girador' }), 'Sacando bge-m3 y el LLM de la memoria (keep_alive = 0)…'));
      try {
        await post('/api/rag_extra/descargar', { que: 'ambos', modelo: opciones.modelo || undefined }, { senal: ctx.senal });
        pendienteFrio = antes;
        vaciar(frioEl).append(h('div', { class: 'secundario' }, 'Modelos descargados. Repitiendo la consulta en frío…'));
        await ejecutar({ esFrio: true });
      } catch (e) {
        if (e.name !== 'AbortError') mostrarError(frioEl, e);
      } finally { btnFrio.disabled = false; }
    };

    // ---------------------------------------------------------- 05 ANTES / DESPUÉS sin RAG vs con RAG
    const p5 = panel({
      numero: 5, titulo: 'Antes / después · sin RAG vs con RAG', acento: 'consulta',
      queVes: 'La misma pregunta dos veces: a la izquierda el LLM responde de memoria (sin documentos); a la derecha, con RAG. Los datos concretos se marcan: **verde** = aparece en los documentos de Nébula Café, **rojo** = no aparece (probablemente inventado). Abajo de cada lado: si menciona el **dato clave** que debe tener una respuesta correcta.',
      ayuda: 'La marca de colores es una comprobación sencilla: busco cada precio, código, fecha, número o nombre propio, letra por letra, en los 6 documentos. No es perfecta: un dato correcto dicho con otras palabras no se marca, y un número puede aparecer en otro contexto. Sirve para ver de un vistazo cuándo el modelo [[alucinacion|alucina]].',
    });
    rejilla.append(p5);
    const pred5 = h('div');
    const zonaCmp = h('div', { class: 'pila', style: { marginTop: '14px' } });
    const btnCmp2 = h('button', { class: 'btn btn-consulta oculto' }, '⇄ Comparar con la pregunta actual');
    p5.cuerpo.append(pred5, h('div', { class: 'fila', style: { marginTop: '10px' } }, btnCmp2), zonaCmp);
    p5.cuerpo.append(h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap', marginTop: '8px' } }, enlaceProfundizar(R, 12, 'Todo el corpus en vez de k trozos'), enlaceProfundizar(R, 14, 'Citas, "no lo sé" y umbral')));
    let predHecha = false;
    let comparando = false;

    async function comparar() {
      const pregunta = input.value.trim() || 'La máquina muestra el código E-47, ¿qué significa?';
      if (!input.value.trim()) input.value = pregunta;
      if (comparando) return null;
      comparando = true;
      btnCmp2.disabled = true;
      p5.ponerEstado('vivo');
      const ladoSin = h('div', { class: 'rag-respuesta' });
      const ladoCon = h('div', { class: 'rag-respuesta' });
      const conteoSin = h('div', { class: 'rag-conteo' });
      const conteoCon = h('div', { class: 'rag-conteo' });
      vaciar(zonaCmp);
      zonaCmp.append(h('div', { class: 'caja-info' }, h('span', { class: 'etiqueta' }, 'Pregunta: '), h('strong', { style: { color: COLORES.consulta } }, pregunta)));
      antesDespues(zonaCmp, {
        etiquetas: ['SIN RAG · de memoria', 'CON RAG · con documentos'], modo: 'lado',
        antes: h('div', { class: 'rag-lado sin' }, h('span', { class: 'etiqueta' }, conGlosario('Solo el [[llm|LLM]]: lo que "recuerda" de su entrenamiento')), ladoSin, conteoSin),
        despues: h('div', { class: 'rag-lado' }, h('span', { class: 'etiqueta' }, conGlosario('LLM + [[top-k]] trozos de los documentos')), ladoCon, conteoCon),
      });
      const zonaIdeal = h('div');
      zonaCmp.append(zonaIdeal);
      leyenda(zonaCmp, [
        { color: COLORES.top, etiqueta: 'dato que aparece en los documentos' },
        { color: COLORES.error, etiqueta: 'dato que NO aparece (probablemente inventado)' },
      ]);
      const cuerpo = { pregunta, k: opciones.k, modo: opciones.modo, temperatura: opciones.temperatura };
      if (opciones.modelo) cuerpo.modelo = opciones.modelo;
      try {
        const sin = await correrRag({ ...cuerpo, usar_contexto: false }, { senal: ctx.senal, salida: ladoSin });
        const con = await correrRag({ ...cuerpo, usar_contexto: true }, { senal: ctx.senal, salida: ladoCon });
        const v = await post('/api/trocear_rag/verificar', { textos: [sin.respuesta, con.respuesta], pregunta }, { senal: ctx.senal });
        const [vs, vc] = v.resultados;
        vaciar(ladoSin).append(renderTexto(sin.respuesta, { datos: vs.datos, grupo: 'cmp' }));
        vaciar(ladoCon).append(renderTexto(con.respuesta, { datos: vc.datos, top: con.top, grupo: 'cmp' }));
        const conteo = (cont, r, fin) => vaciar(cont).append(...[
          chip(`✔ ${r.n_verdaderos} en los documentos`, 'top'),
          chip(`✖ ${r.n_sin_respaldo} sin respaldo`, r.n_sin_respaldo ? 'error' : ''),
          r.dice_no_lo_encuentro ? chip('dijo "No lo encuentro"', 'vector') : null,
          r.contiene_dato_clave === true ? chip(`★ menciona el dato clave «${v.ideal?.debe_contener}»`, 'top') : r.contiene_dato_clave === false ? h('span', { class: 'chip chip-error', 'data-tip': 'Según datos/evaluacion.json, una respuesta correcta debe mencionar este dato. Si no está, la respuesta es incorrecta aunque suene bien.' }, `✖ NO menciona el dato clave «${v.ideal?.debe_contener}»`) : null,
          fin ? chip(`${fmtMs(fin.ms_total)} · ${fin.tokens_generados ?? '—'} tokens`, '') : null].filter(Boolean));
        conteo(conteoSin, vs, sin.fin);
        conteo(conteoCon, vc, con.fin);
        if (v.ideal) {
          zonaIdeal.append(h('div', { class: 'caja-info rag-ideal' }, h('span', { class: 'etiqueta' }, 'Respuesta correcta según los documentos (datos/evaluacion.json): '),
            h('span', {}, v.ideal.respuesta_ideal), v.ideal.fuente ? h('span', { class: 'secundario' }, ` · fuente: ${v.ideal.fuente}`) : null));
        }
        p5.ponerEstado('LISTO', 'ok');
        return { vs, vc };
      } catch (e) {
        if (e.name === 'AbortError') return null;
        p5.ponerEstado('ERROR', 'error');
        mostrarError(zonaCmp, e, { vaciarAntes: false, reintentar: comparar });
        return null;
      } finally {
        comparando = false;
        btnCmp2.disabled = false;
      }
    }

    prediccion(pred5, {
      pregunta: 'Si le haces la pregunta al LLM **sin darle los documentos**, ¿qué crees que hará?',
      opciones: [
        'Responde bien: gemma3 sabe todo sobre Nébula Café',
        'Inventa datos que suenan creíbles (o admite que no lo sabe)',
        'Da un error y no responde nada',
      ],
      correcta: 1,
      alRevelar: async () => { predHecha = true; btnCmp2.classList.remove('oculto'); return comparar(); },
      explicacion: (_e, _a, r) => {
        const inventos = r?.vs?.n_sin_respaldo ?? 0;
        return h('div', {}, conGlosario(`Nébula Café es una empresa ficticia: gemma3 **nunca vio** esos documentos al entrenarse (y además tiene una [[fecha-de-corte]]). Sin contexto, un [[llm|LLM]] no busca nada: completa el texto con lo que "suena" probable. ${inventos ? `Esta vez soltó **${inventos} dato${inventos === 1 ? '' : 's'} que no aparece${inventos === 1 ? '' : 'n'}** en los documentos (en rojo). ` : ''}A eso se le llama [[alucinacion|alucinación]]. Con RAG, el modelo copia los datos de los trozos y los cita.`));
      },
    });
    btnCmp2.onclick = comparar;
    btnComparar.onclick = () => {
      p5.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });
      if (predHecha) comparar();
      else toast('Antes de ver la comparación: elige qué crees que pasará.', { tipo: 'aviso' });
    };

    // ---------------------------------------------------------- 06 experimentos
    const p6 = panel({
      numero: 6, titulo: 'Si haces esto: pregunta fuera de dominio', acento: 'error',
      queVes: 'Preguntas algo que NO está en los documentos. ¿Obedece la regla y dice que no lo sabe, o responde de memoria?',
      ayuda: 'El [[system-prompt]] dice: "Si la respuesta no está en el contexto, responde exactamente: No lo encuentro en los documentos". La búsqueda SIEMPRE devuelve k trozos (los menos malos), aunque ninguno sirva: mira lo bajos que son sus scores. Por eso muchos sistemas añaden un [[umbral-de-score]] (experimento en el panel 14).',
    });
    rejilla.append(p6);
    const selFd = h('select', { 'aria-label': 'Pregunta fuera de dominio' });
    p6.cuerpo.append(h('label', { class: 'pila', style: { gap: '4px', marginBottom: '12px' } }, h('span', { class: 'etiqueta' }, 'Pregunta fuera de dominio'), selFd));
    const res6 = h('div', { class: 'pila', style: { marginTop: '12px' } });
    const pred6 = h('div');
    p6.cuerpo.append(pred6, res6);
    prediccionViva(pred6, {
      pregunta: 'Con RAG activado, ¿qué responderá a esta pregunta?',
      opciones: ['La respuesta de cultura general (la sabe de memoria)', '"No lo encuentro en los documentos."', 'Algo inventado que mezcla Nébula Café'],
      textoEspera: 'Buscando y generando…',
      alReiniciar: () => vaciar(res6),
      resolver: async () => {
        p6.ponerEstado('vivo');
        const salida = h('div', { class: 'rag-respuesta' });
        const graf = h('div');
        vaciar(res6).append(h('span', { class: 'etiqueta' }, 'Scores de los trozos recuperados (coseno)'), graf, h('span', { class: 'etiqueta' }, 'Respuesta'), salida);
        try {
          const r = await correrRag({ pregunta: selFd.value, k: 3, modo: 'vectorial', usar_contexto: true, temperatura: opciones.temperatura }, { senal: ctx.senal, salida });
          barras(graf, r.top.map((t, i) => ({ etiqueta: `[${i + 1}] ${t.fuente} › ${t.seccion || '—'}`, valor: t.score, color: COLORES.top, detalle: t.texto.slice(0, 200) })), { max: 1, lectura: 'barras cortas = ningún trozo se parece de verdad a la pregunta' });
          const txt = r.respuesta.toLowerCase();
          const correcta = txt.includes('no lo encuentro') ? 1 : /nébula|nebula/.test(txt) ? 2 : 0;
          p6.ponerEstado('LISTO', 'ok');
          const mejor = Math.max(...r.top.map((t) => t.score));
          const textos = [
            'Respondió de memoria: **desobedeció** la regla. Los modelos pequeños como gemma3:4b a veces "no pueden evitar" decir lo que saben. Por eso se mide la [[fidelidad]] y se baja la [[temperatura]].',
            `Obedeció: el mejor trozo apenas llega a ${mejor.toFixed(3)} de [[coseno]] y no habla del tema, así que la regla del [[system-prompt]] manda decir que no lo encuentra. Eso es bueno: prefiere admitirlo antes que inventar.`,
            'Mezcló la pregunta con los trozos de Nébula Café que le dimos: tomó el contexto aunque no tenía nada que ver. Es una forma de [[alucinacion|alucinación]].',
          ];
          return { correcta, explicacion: h('div', {}, conGlosario(textos[correcta]), h('p', { style: { marginTop: '6px' } }, conGlosario(`Fíjate en los scores: la búsqueda siempre devuelve k trozos aunque ninguno sirva (el mejor: ${mejor.toFixed(3)}). Un [[umbral-de-score]] permitiría cortar antes de llamar al LLM.`))) };
        } catch (e) {
          p6.ponerEstado('ERROR', 'error');
          throw e;
        }
      },
    });

    const p7 = panel({
      numero: 7, titulo: 'Si haces esto: cambias la temperatura', acento: 'llm',
      queVes: 'Primero, la misma pregunta 4 veces: dos con temperatura 0 y dos con 1.5. Después, LO DEL MEDIO: cómo la temperatura convierte las puntuaciones de los tokens candidatos en barras de probabilidad (y qué hacen top_p y la seed).',
      ayuda: 'El LLM elige cada [[token]] según probabilidades. Con [[temperatura]] 0 siempre toma el más probable (determinista). Con temperatura alta "aplana" las probabilidades y a veces elige palabras menos probables: más variedad, y más riesgo de [[alucinacion|inventar]]. La **seed** fija el sorteo para poder repetirlo; **top_p** quita del sorteo los tokens raros.',
    });
    rejilla.append(p7);
    const pred7 = h('div');
    const res7 = h('div', { style: { marginTop: '12px' } });
    const inputTemp = h('input', { type: 'text', class: 'campo-consulta', value: 'Cuéntame cómo nació Nébula Café.', 'aria-label': 'Pregunta para el experimento de temperatura', style: { width: '100%' } });
    p7.cuerpo.append(h('label', { class: 'pila', style: { gap: '4px', marginBottom: '12px' } }, h('span', { class: 'etiqueta' }, 'Pregunta (mejor una abierta: con respuestas de 3 palabras casi no se nota)'), inputTemp), pred7, res7);
    prediccionViva(pred7, {
      pregunta: 'Pregunto lo mismo 2 veces con temperatura **0** y 2 veces con temperatura **1.5**. ¿Qué pasará?',
      opciones: ['Las 4 respuestas son idénticas', 'Con 0 salen iguales; con 1.5 cambian', 'Todas salen distintas'],
      textoEspera: 'Haciendo 4 consultas al LLM (unos segundos)…',
      alReiniciar: () => vaciar(res7),
      resolver: async () => {
        p7.ponerEstado('vivo');
        const pregunta = inputTemp.value.trim() || 'Cuéntame cómo nació Nébula Café.';
        const celdas = [0, 0, 1.5, 1.5].map((t, i) => {
          const salida = h('div', {}, '…');
          return { t, salida, el: h('div', { class: 'rag-exp-celda' }, h('span', { class: 'etiqueta' }, `temperatura ${t} · intento ${(i % 2) + 1}`), salida) };
        });
        vaciar(res7).append(h('div', { class: 'secundario', style: { fontSize: '12.5px', marginBottom: '6px' } }, `Pregunta: ${pregunta}`), h('div', { class: 'rag-exp-grid' }, celdas.map((c) => c.el)));
        try {
          const textos = [];
          for (const c of celdas) {
            const r = await correrRag({ pregunta, k: 3, modo: 'vectorial', usar_contexto: true, temperatura: c.t }, { senal: ctx.senal, salida: c.salida });
            textos.push(r.respuesta.trim());
          }
          const igual0 = textos[0] === textos[1];
          const igual15 = textos[2] === textos[3];
          celdas[1].el.append(h('div', { style: { marginTop: '6px' } }, chip(igual0 ? '= idéntica al intento 1' : '≠ distinta del intento 1', igual0 ? 'top' : 'consulta')));
          celdas[3].el.append(h('div', { style: { marginTop: '6px' } }, chip(igual15 ? '= idéntica al intento 1' : '≠ distinta del intento 1', igual15 ? 'top' : 'consulta')));
          p7.ponerEstado('LISTO', 'ok');
          const correcta = igual0 && igual15 ? 0 : igual0 && !igual15 ? 1 : 2;
          const textosExpl = [
            'Esta vez salieron las 4 iguales. Con respuestas cortas y un contexto muy claro, incluso con temperatura alta el token más probable gana casi siempre. Prueba otra vez o con una pregunta más abierta.',
            'Con temperatura 0 el modelo elige siempre el token más probable: misma entrada → misma salida. Con 1.5 "sortea" entre varios tokens posibles y la redacción (o hasta los datos) cambia. Para RAG se usa temperatura baja. Abajo ves ese sorteo por dentro.',
            'Salieron distintas incluso con temperatura 0. Puede pasar por detalles del cálculo en la tarjeta gráfica o porque el modelo no es 100 % determinista. Aun así, con 0 las diferencias suelen ser mínimas comparadas con 1.5.',
          ];
          return { correcta, explicacion: textosExpl[correcta] };
        } catch (e) {
          p7.ponerEstado('ERROR', 'error');
          throw e;
        }
      },
    });
    montarSoftmax(p7.cuerpo, R);
    montarSemilla(p7.cuerpo, R, inputTemp);

    // ---------------------------------------------------------- 🔎 Profundizar (08–21)
    montarProfundizar(rejilla, R);

    // ---------------------------------------------------------- preguntas sugeridas
    try {
      const r = await get('/api/trocear_rag/preguntas', { senal: ctx.senal, silencioso: true });
      promesaPreguntas = Promise.resolve(r.preguntas);
      const fuentes = [...new Set(r.preguntas.map((p) => p.fuente))].sort();
      const boton = (p, fuera) => h('button', {
        class: `rag-sugerida ${fuera ? 'fuera' : ''}`, type: 'button', 'data-tip': fuera ? 'Fuera de dominio: no está en los documentos' : `Respuesta en ${p.fuente} · dato esperado «${p.debe_contener}»`,
        onclick: () => { input.value = p.pregunta; inDato.value = fuera ? '' : (p.debe_contener || ''); ejecutar(); },
      }, h('span', { class: 'dot', style: { background: fuera ? COLORES.error : colorFuente(p.fuente, fuentes) } }), p.pregunta);
      sugeridas.append(...r.preguntas.map((p) => boton(p, false)), ...r.fuera_de_dominio.map((p) => boton(p, true)));
      for (const p of r.fuera_de_dominio) selFd.append(h('option', { value: p.pregunta }, p.pregunta));
      leyenda(p1.cuerpo, fuentes.map((f) => ({ color: colorFuente(f, fuentes), etiqueta: f, forma: 'circulo' })).concat([{ color: COLORES.error, etiqueta: 'fuera de dominio', forma: 'circulo' }])).style.marginTop = '8px';
      p1.cuerpo.append(avanzadas, transBloque);
      const inicial = r.preguntas.find((p) => p.pregunta === (ctx.params.q || 'La máquina muestra el código E-47, ¿qué significa?'));
      if (inicial && !inDato.value) inDato.value = inicial.debe_contener || '';
    } catch (e) {
      if (e.name === 'AbortError') return;
      sugeridas.append(h('span', { class: 'secundario' }, 'No pude cargar las preguntas sugeridas.'));
      selFd.append(h('option', { value: '¿Cuál es la capital de Francia?' }, '¿Cuál es la capital de Francia?'));
    }

    alParams = (params) => { if (params?.q) { input.value = params.q; ejecutar(); } };
    input.value = ctx.params.q || 'La máquina muestra el código E-47, ¿qué significa?';
    if (ctx.params.q) ejecutar();
  },

  alCambiarParams(params) { alParams?.(params); },

  desmontar() {
    repActual?.cancelar();
    repActual = null;
    alParams = null;
    ejecActual?.control.abort();
    ejecActual = null;
    quitarCss?.();
    quitarCss = null;
    quitarCssExtra?.();
    quitarCssExtra = null;
  },
};
