/**
 * Estación #comparar-modelos — COMPARAR MODELOS Y DIMENSIONES.
 *
 * Responde a la pregunta del alumno: «¿qué diferencia hay entre un vector de 1024 y uno de 768?
 * ¿qué implica tener más o menos dimensiones?», con los 4 modelos reales de Ollama
 * (all-minilm 384 · nomic-embed-text 768 · bge-m3 1024 · qwen3-embedding:4b 2560) y los 2 LLM.
 *
 *  Parte 1 · Conocer los modelos      01 ficha lado a lado · 02 la misma frase en 4 modelos · 03 tokenizadores
 *  Parte 2 · ¿Se pueden mezclar?      04 mezclar vectores · 05 buscar con el vector equivocado (Qdrant) · 06 traducir espacios
 *  Parte 3 · Calidad                  07 ¿cuál busca mejor? · 08 prefijos · 09 idiomas · 10 umbral · 11 letra chica · 12 combinar y curiosidades
 *  Parte 4 · Lo que pagas             13 velocidad · 14 memoria · 15 búsqueda por fuerza bruta · 16 la frontera y escenarios
 *  Parte 5 · Vectores más baratos     17 recortar (Matryoshka) · 18 cuantización
 *  Parte 6 · Geometría                19 maldición de la dimensionalidad · 20 métricas · 21 varianza y dimensiones atípicas
 *  Parte 7 · ¿Y los LLM?              22 gemma3 vs llama3.1 · 23 latencia por etapa
 *
 * Endpoints: laboratorio/api/comparar_modelos.py (prefijo /api/comparar_modelos).
 * Submódulos: estaciones/comparar-modelos/*.js · Estilos: css/estaciones/comparar-modelos.css
 */
import { get, streamSSE } from '../api.js';
import { conGlosario, h, movimientoReducido, ocultarTooltip } from '../componentes.js';
import { panelFicha, panelMismaFrase, panelTokens } from './comparar-modelos/ficha.js';
import { panelMezclar, panelOtroEspacio, panelAlinear } from './comparar-modelos/mezclar.js';
import { panelCalidad, panelPrefijos, panelIdiomas, panelUmbral, panelLetraChica, panelCuriosidades } from './comparar-modelos/calidad.js';
import { panelVelocidad, panelMemoria, panelFuerzaBruta, panelFrontera } from './comparar-modelos/costos.js';
import { panelMatryoshka, panelCuantizacion } from './comparar-modelos/reducir.js';
import { panelMaldicion, panelMetricas, panelVarianza } from './comparar-modelos/geometria.js';
import { panelDueloLLM, panelEtapas } from './comparar-modelos/generadores.js';

const API = '/api/comparar_modelos';
let limpiezas = [];

/** Estado compartido entre paneles: ficha, evaluación de calidad y última medición de velocidad. */
function crearEstado(ctx) {
  const est = {
    ctx,
    API,
    evaluacion: null,
    velocidad: null,
    _fichaProm: null,
    _evalProm: null,
    _progreso: new Set(),
    _oyentesEval: new Set(),
    _oyentesVel: new Set(),
    ficha() {
      this._fichaProm ||= get(`${API}/modelos`, { senal: ctx.senal }).catch((e) => { this._fichaProm = null; throw e; });
      return this._fichaProm;
    },
    alEvaluacion(fn) { this._oyentesEval.add(fn); if (this.evaluacion) fn(this.evaluacion); },
    alVelocidad(fn) { this._oyentesVel.add(fn); if (this.velocidad) fn(this.velocidad); },
    ponerVelocidad(v) { this.velocidad = v; this._oyentesVel.forEach((f) => { try { f(v); } catch (e) { console.error(e); } }); },
    /** Lanza (una sola vez) la evaluación de calidad; `alProgreso(frac, texto)` recibe el avance. */
    evaluar(alProgreso) {
      if (alProgreso) this._progreso.add(alProgreso);
      if (this.evaluacion) return Promise.resolve(this.evaluacion);
      if (this._evalProm) return this._evalProm;
      const avisar = (f, t) => this._progreso.forEach((fn) => { try { fn(f, t); } catch { /* nada */ } });
      this._evalProm = (async () => {
        const ev = { preguntas: [], trozos: [], res: {}, faltan: [], orden: [] };
        let total = 1;
        let hechos = 0;
        for await (const e of streamSSE(`${API}/evaluar`, {}, { senal: ctx.senal })) {
          if (e.paso === 'inicio') {
            ev.preguntas = e.preguntas; ev.trozos = e.trozos; total = e.variantes.length; ev.orden = e.variantes;
            avisar(0, `0 de ${total} variantes`);
          } else if (e.paso === 'modelo') {
            avisar(hechos / total, `${e.nombre}: ${e.por_calcular ? `calculando ${e.por_calcular} embeddings…` : 'en caché ✔'}`);
          } else if (e.paso === 'progreso') {
            avisar((hechos + e.hechos / e.total) / total, `${e.variante}: ${e.hechos} de ${e.total} textos`);
          } else if (e.paso === 'resultado') {
            hechos++;
            ev.res[e.variante] = e;
            avisar(hechos / total, `${hechos} de ${total} variantes listas`);
          } else if (e.paso === 'falta') {
            hechos++;
            ev.faltan.push(e);
          } else if (e.paso === 'error') {
            throw Object.assign(new Error(e.error), { comoArreglar: e.como_arreglar });
          } else if (e.paso === 'fin') {
            ev.ms_total = e.ms_total;
          }
        }
        if (!Object.keys(ev.res).length) throw new Error('No se pudo evaluar ningún modelo.');
        this.evaluacion = ev;
        this._oyentesEval.forEach((f) => { try { f(ev); } catch (er) { console.error(er); } });
        return ev;
      })().catch((e) => { this._evalProm = null; throw e; }).finally(() => this._progreso.clear());
      return this._evalProm;
    },
  };
  return est;
}

function separador(n, titulo, texto) {
  return h('div', { class: 'cm-parte', id: `cm-parte-${n}` }, h('span', { class: 'n' }, `PARTE ${n}`), h('h2', {}, titulo), h('p', {}, conGlosario(texto)));
}

export default {
  id: 'comparar-modelos',
  titulo: 'Comparar modelos y dimensiones',
  icono: '⚖',

  async montar(contenedor, ctx) {
    const css = h('link', { rel: 'stylesheet', href: new URL('../../css/estaciones/comparar-modelos.css', import.meta.url).href, 'data-estacion': 'comparar-modelos' });
    document.head.append(css);
    limpiezas.push(() => css.remove());

    const est = crearEstado(ctx);
    const partes = [
      [1, 'Conocer los modelos', 'Qué trae cada modelo por dentro (leído de Ollama), cómo se ve la misma frase en 384, 768, 1024 y 2560 números y cómo la corta cada [[tokenizador]].'],
      [2, '¿Se pueden mezclar?', 'Qué pasa si comparas o buscas con vectores de dos modelos distintos. Spoiler: cambiar de modelo obliga a re-indexar todo.'],
      [3, 'Calidad: ¿cuál busca mejor?', 'Las preguntas de evaluación contra los 40 trozos de Nébula Café, modelo por modelo: [[hit-rate|hit@k]], [[mrr|MRR]], prefijos, idiomas y umbrales.'],
      [4, 'Lo que pagas', 'Tiempo medido por texto, memoria por vector y por millón de vectores, y la frontera entre calidad y costo.'],
      [5, 'Vectores más baratos', 'Recortar dimensiones (Matryoshka) y guardar cada número con menos bits ([[cuantizacion|cuantización]]).'],
      [6, 'Geometría de muchas dimensiones', 'Por qué en 1000 dimensiones todo parece estar a la misma distancia… y por qué los embeddings igual funcionan.'],
      [7, '¿Y los LLM?', 'El mismo duelo, ahora entre generadores: gemma3:4b contra llama3.1:8b, con y sin [[rag|RAG]].'],
    ];
    const seps = Object.fromEntries(partes.map(([n, t, x]) => [n, separador(n, t, x)]));
    const irA = (el) => el.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });

    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⚖'), 'Comparar modelos y dimensiones'),
        h('p', { class: 'subtitulo' }, conGlosario('«No veo la diferencia entre un vector de 1024 y uno de 768.» Aquí la ves, medida con los 4 modelos de [[embedding|embeddings]] que tienes en [[ollama|Ollama]]. Todo número de esta página sale de tu PC en vivo o de la ficha que Ollama guarda de cada modelo.')),
        h('div', { class: 'cm-resumen' },
          h('b', {}, 'La respuesta corta (el camino principal): '),
          conGlosario('más [[dimension|dimensiones]] = más números por texto → **más memoria y algo más de tiempo**. Pero **no garantiza buscar mejor**: lo que más pesa es cómo se entrenó el modelo (idiomas, datos, prefijos). Y los vectores de dos modelos **no se pueden mezclar**: si cambias de modelo, vuelves a calcular todos los vectores. Lo avanzado está en los bloques «🔎 Profundizar».')),
        h('div', { class: 'cm-indice' }, partes.map(([n, t]) => h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => irA(seps[n]) }, `${n} · ${t}`)))),
      h('span', { class: 'etiqueta-nivel' }, 'Niveles 0–6 · Modelos')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    let n = 1;
    const agregar = (fn) => {
      try { fn(rejilla, est, n++); } catch (e) { console.error(e); rejilla.append(h('div', { class: 'caja-error' }, `Error al montar un panel: ${e.message}`)); }
    };
    rejilla.append(seps[1]);
    agregar(panelFicha); agregar(panelMismaFrase); agregar(panelTokens);
    rejilla.append(seps[2]);
    agregar(panelMezclar); agregar(panelOtroEspacio); agregar(panelAlinear);
    rejilla.append(seps[3]);
    agregar(panelCalidad); agregar(panelPrefijos); agregar(panelIdiomas); agregar(panelUmbral); agregar(panelLetraChica); agregar(panelCuriosidades);
    rejilla.append(seps[4]);
    agregar(panelVelocidad); agregar(panelMemoria); agregar(panelFuerzaBruta); agregar(panelFrontera);
    rejilla.append(seps[5]);
    agregar(panelMatryoshka); agregar(panelCuantizacion);
    rejilla.append(seps[6]);
    agregar(panelMaldicion); agregar(panelMetricas); agregar(panelVarianza);
    rejilla.append(seps[7]);
    agregar(panelDueloLLM); agregar(panelEtapas);

    ctx.alSalir(() => { est._oyentesEval.clear(); est._oyentesVel.clear(); });
  },

  desmontar() {
    limpiezas.forEach((f) => { try { f(); } catch { /* nada */ } });
    limpiezas = [];
    ocultarTooltip();
  },
};
