/**
 * Mejorar y medir la búsqueda (nivel 5):
 *  · 15 · Medir el buscador: las 19 preguntas de evaluacion.json, posición del primer relevante, hit@k, recall@k,
 *         precision@k y MRR con un deslizador de k que recalcula en vivo (antes → después). Clic = detalle (N5.01).
 *  · 16 · Transformar la pregunta: reescritura / multi-query / HyDE (y renderTransformacion para el panel 01)
 *  · 17 · Reranking con un LLM juez (y renderRerank para el paso opcional de la tubería)
 */
import { post } from '../../api.js';
import {
  COLORES, chip, colorFuente, conGlosario, deslizador, h, lectura, leyenda, prediccion, segmentado, vaciar,
} from '../../componentes.js';
import {
  cifra, conEstado, contiene, fmtMs, fmtN, listaTrozos, nota, panelProfundizar, prediccionViva, recortar, selector,
} from './util.js';

// ------------------------------------------------------------------ métricas
export function metricas(filas, k) {
  let hit = 0; let rec = 0; let prec = 0; let mrr = 0;
  for (const f of filas) {
    const dentro = f.posiciones_relevantes.filter((p) => p <= k);
    if (dentro.length) hit += 1;
    rec += f.n_relevantes ? dentro.length / f.n_relevantes : 0;
    prec += dentro.length / k;
    const primero = f.posiciones_relevantes[0];
    mrr += primero && primero <= k ? 1 / primero : 0;
  }
  const n = filas.length || 1;
  return { hit: hit / n, recall: rec / n, precision: prec / n, mrr: mrr / n };
}

const NOMBRES_M = [
  ['hit', 'hit@k', '[[hit-rate|hit@k]]', '¿Salió AL MENOS un trozo relevante entre los k primeros? (media de sí=1 / no=0)'],
  ['recall', 'recall@k', '[[recall|recall@k]]', 'De TODOS los trozos relevantes que existen, ¿qué fracción entró en los k primeros?'],
  ['precision', 'precision@k', '[[precision-at-k|precision@k]]', 'De los k trozos devueltos, ¿qué fracción es relevante?'],
  ['mrr', 'MRR', '[[mrr|MRR]]', 'Media de 1/posición del primer relevante (1 si sale primero, 0,5 si sale segundo…; 0 si no entra en k)'],
];

export function panelMedir(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 15, titulo: 'Medir el buscador con 19 preguntas', acento: 'top', nivel: 'Nivel 5 · evaluación', amplia: 'panel 01',
    queVes: 'Cada fila es una pregunta de `datos/evaluacion.json`. La columna **1.er relevante** dice en qué puesto salió el primer trozo correcto (✔ si entra en el top-k, ✘ si no). Abajo, las 4 métricas para el k del deslizador; al moverlo (o cambiar el modo) ves el ANTES → DESPUÉS. Haz clic en una pregunta para ver sus trozos.',
    ayuda: '**Regla de relevancia**: un trozo es relevante si viene de la misma `fuente` que dice la pregunta Y contiene literalmente su `debe_contener` (sin tildes ni mayúsculas). Así no hace falta juzgar a mano. Las métricas se calculan aquí en el navegador con las posiciones que manda el servidor: hit@k, recall@k, precision@k y MRR@k (si el primer relevante queda fuera de k, cuenta 0).',
    resumen: 'Corre las 19 preguntas de evaluación, marca dónde sale el primer trozo relevante y calcula hit@k, recall@k, precision@k y MRR con un deslizador de k.',
    montar: (zona, p) => {
      const est = { modo: 'vectorial', k: 3, datos: {}, previo: null, sel: null };
      const ctrl = h('div', { class: 'rx-controles' });
      const cM = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'modo de búsqueda'));
      segmentado(cM, [{ valor: 'vectorial', texto: 'VECTORIAL' }, { valor: 'hibrido', texto: 'HÍBRIDA' }, { valor: 'bm25', texto: 'BM25' }], { valor: est.modo, alCambiar: (v) => { est.previo = { ...metricas(est.datos[est.modo]?.preguntas || [], est.k), etq: `${est.modo} · k=${est.k}` }; est.modo = v; cargar(); } });
      const cK = h('div', { style: { flex: '1 1 240px' } });
      let arrastrando = false;
      deslizador(cK, {
        etiqueta: 'k (cuántos trozos miramos)', min: 1, max: 10, valor: est.k, formato: (v) => `k = ${v}`,
        alCambiar: (v) => {
          // "antes" = las métricas con el k que había al EMPEZAR a mover el deslizador
          if (!arrastrando && est.datos[est.modo]) { est.previo = { ...metricas(est.datos[est.modo].preguntas, est.k), etq: `${est.modo} · k=${est.k}` }; arrastrando = true; }
          est.k = v; pintar();
        },
        alSoltar: () => { arrastrando = false; },
      });
      ctrl.append(cM, cK);
      const pred = h('div');
      const tablaEl = h('div', { class: 'rx-medir' });
      const metEl = h('div');
      const detEl = h('div');
      zona.append(pred, ctrl, h('div', { class: 'rx-medir-grid' }, h('div', {}, tablaEl), h('div', {}, metEl, detEl)));
      prediccion(pred, {
        pregunta: 'Si subes k de 1 a 5, ¿qué pasa con **precision@k** (qué parte de lo devuelto es relevante)?',
        opciones: ['Sube: más trozos, más aciertos', 'Baja: casi todas las preguntas tienen 1 solo trozo relevante, así que los demás "sobran"', 'No cambia'],
        correcta: 1,
        alRevelar: async () => { await cargar(); },
        explicacion: () => {
          const f = est.datos[est.modo]?.preguntas || [];
          const a = metricas(f, 1); const b = metricas(f, 5);
          return conGlosario(`Medido (${est.modo}): precision@1 = ${a.precision.toFixed(2)} → precision@5 = ${b.precision.toFixed(2)}, mientras hit@k pasa de ${a.hit.toFixed(2)} a ${b.hit.toFixed(2)}. Con k más grande es más fácil que el bueno entre (hit y recall suben), pero también entra más ruido (precision baja). En RAG ese ruido acaba en el [[prompt]]: por eso k es un equilibrio.`);
        },
      });
      async function cargar() {
        if (!est.datos[est.modo]) {
          await conEstado(p, null, tablaEl, async () => {
            vaciar(tablaEl).append(h('span', { class: 'secundario' }, 'Buscando las 19 preguntas…'));
            est.datos[est.modo] = await post('/api/rag_extra/medir_buscador', { modo: est.modo, k_max: 10 }, { senal: R.ctx.senal, silencioso: true });
          });
        }
        pintar();
      }
      function pintar() {
        const d = est.datos[est.modo];
        if (!d) return;
        vaciar(tablaEl);
        const t = h('table', { class: 'tabla rx-tabla-medir' }, h('thead', {}, h('tr', {}, h('th', {}, 'id'), h('th', {}, 'pregunta'), h('th', {}, 'fuente'), h('th', { class: 'num' }, '1.er relevante'), h('th', {}, `top-${est.k}`))));
        const tb = h('tbody');
        for (const f of d.preguntas) {
          const pos = f.posiciones_relevantes[0];
          const ok = pos && pos <= est.k;
          tb.append(h('tr', { class: est.sel === f.id ? 'sel' : '', style: { cursor: 'pointer' }, onclick: () => { est.sel = f.id; pintar(); } },
            h('td', { class: 'mono' }, f.id), h('td', { 'data-tip': f.pregunta }, recortar(f.pregunta, 42)),
            h('td', {}, h('span', { class: 'rx-mx', style: { background: colorFuente(fuenteIdx(f)) } }), f.fuente.replace(/\.md$/, '')),
            h('td', { class: 'num mono', style: { color: ok ? COLORES.top : COLORES.error } }, `${ok ? '✔' : '✘'} ${pos ?? '—'}`),
            h('td', {}, h('span', { class: 'rx-mini' }, f.top.slice(0, est.k).map((x) => h('span', { class: x.relevante ? 'r' : x.misma_fuente ? 'm' : '' }))))));
        }
        t.append(tb);
        tablaEl.append(t, leyenda(null, [{ color: COLORES.top, etiqueta: 'relevante (misma fuente + contiene el dato)' }, { color: COLORES.consulta, etiqueta: 'misma fuente, sin el dato' }, { color: COLORES.borde2 || '#2b3a55', etiqueta: 'otro documento' }]));
        const m = metricas(d.preguntas, est.k);
        vaciar(metEl).append(h('div', { class: 'etiqueta' }, `Métricas · ${est.modo} · k = ${est.k} · ${d.n} preguntas`),
          h('div', { class: 'rx-metricas' }, NOMBRES_M.map(([clave, , etq, tip]) => {
            const antes = est.previo ? est.previo[clave] : null;
            const delta = antes === null || antes === undefined ? null : m[clave] - antes;
            return h('div', { class: 'rx-metrica', 'data-tip': tip },
              h('div', { class: 'e' }, conGlosario(etq)),
              h('div', { class: 'v mono' }, m[clave].toFixed(2)),
              h('div', { class: 'barra' }, h('span', { style: { width: `${m[clave] * 100}%` } })),
              delta !== null && Math.abs(delta) > 1e-9 ? h('div', { class: 'd mono', style: { color: delta > 0 ? COLORES.top : COLORES.error } }, `antes ${antes.toFixed(2)} → ${delta > 0 ? '+' : ''}${delta.toFixed(2)}`) : null);
          })),
          est.previo ? h('div', { class: 'secundario', style: { fontSize: '11.5px' } }, `"antes" = ${est.previo.etq}`) : null,
          lectura('1,00 = perfecto · fíjate en que hit y recall suben con k, y precision baja'));
        pintarDetalle(d);
      }
      const fuenteIdx = (f) => f.top.find((t) => t.fuente === f.fuente)?.fuente_indice ?? 0;
      function pintarDetalle(d) {
        vaciar(detEl);
        const f = d.preguntas.find((x) => x.id === est.sel);
        if (!f) { detEl.append(nota('Haz clic en una pregunta para ver su fuente, su dato esperado y qué trozos del top-k cumplen la regla.')); return; }
        detEl.append(h('div', { class: 'rx-detalle' },
          h('div', { class: 'etiqueta' }, `${f.id} · ${f.pregunta}`),
          h('div', { class: 'rag-conteo' }, chip(`fuente: ${f.fuente}`, 'top'), chip(`debe_contener: «${f.debe_contener}»`, 'consulta'), chip(`${f.n_relevantes} trozo${f.n_relevantes === 1 ? '' : 's'} relevante${f.n_relevantes === 1 ? '' : 's'} en el corpus`, '')),
          listaTrozos(f.top.slice(0, est.k), {
            extra: (t) => h('span', { class: 'rx-reglas' },
              h('span', { class: t.misma_fuente ? 'ok' : 'no', 'data-tip': 'misma fuente' }, t.misma_fuente ? '✔ fuente' : '✘ fuente'),
              h('span', { class: t.contiene ? 'ok' : 'no', 'data-tip': 'contiene el dato' }, t.contiene ? '✔ dato' : '✘ dato')),
          }),
          f.posiciones_relevantes.some((x) => x > est.k) ? nota(`El relevante está en el puesto ${f.posiciones_relevantes.filter((x) => x > est.k).join(', ')}: fuera del top-${est.k}.`, 'caja-aviso') : null));
      }
    },
  });
}

// ------------------------------------------------------------------ transformar la pregunta
const TIPOS = [
  { valor: 'reescritura', texto: 'Reescritura', tip: 'El LLM reescribe la pregunta como una consulta clara con palabras clave' },
  { valor: 'multi', texto: 'Multi-query', tip: 'El LLM escribe 3 versiones; se busca con todas (y la original) y se fusiona con RRF' },
  { valor: 'hyde', texto: 'HyDE', tip: 'El LLM inventa un documento que respondería; se busca con su vector' },
];

/** Pinta el resultado de una transformación: texto generado + posiciones antes → después (+ latencia extra). */
export function renderTransformacion(cont, { tipo, textos, antes, despues, ms_llm: msLlm, tokens }) {
  vaciar(cont);
  const etiquetas = { reescritura: 'Pregunta reescrita', multi: 'Las 3 versiones (se busca con todas + la original)', hyde: 'Documento hipotético' };
  cont.append(h('div', { class: `rx-trans ${tipo}` },
    h('div', { class: 'etiqueta' }, etiquetas[tipo] || tipo),
    tipo === 'hyde' ? h('div', { class: 'rx-nunca' }, '🔒 NUNCA SE MUESTRA AL USUARIO · puede contener datos inventados: solo se usa su vector para buscar') : null,
    h('div', { class: 'rx-trans-txt' }, textos.map((t) => h('div', {}, `“${t}”`))),
    h('div', { class: 'rag-conteo' }, chip(`+${fmtMs(msLlm)} de LLM`, 'llm'), tokens ? chip(`+${fmtN(tokens)} tokens`, '') : null)));
  const idxAntes = new Map(antes.map((t, i) => [t.id, i + 1]));
  const fila = (t, i) => {
    const a = t.rango_antes ?? idxAntes.get(t.id);
    const flecha = a === undefined ? h('span', { class: 'rx-nuevo' }, 'nuevo') : a === i + 1 ? h('span', { class: 'secundario' }, '＝') : h('span', { style: { color: a > i + 1 ? COLORES.top : COLORES.error } }, `${a} → ${i + 1}`);
    return flecha;
  };
  cont.append(h('div', { class: 'rx-antes-despues', style: { marginTop: '8px' } },
    h('div', {}, h('div', { class: 'rx-ad-etq antes' }, 'ANTES · pregunta tal cual'), listaTrozos(antes)),
    h('div', { class: 'rx-ad-medio' }, '→'),
    h('div', {}, h('div', { class: 'rx-ad-etq despues' }, 'DESPUÉS · con la transformación'), listaTrozos(despues, { extra: fila }))));
}

export function panelTransformar(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 16, titulo: 'Si haces esto: transformas la pregunta antes de buscar', acento: 'consulta', nivel: 'Nivel 5 · consultas', amplia: 'panel 01',
    queVes: 'Una pregunta mal escrita o muy corta, transformada por el LLM de tres maneras. Verás el texto generado y el [[top-k]] ANTES (pregunta tal cual) y DESPUÉS, con flechas de posición. En verde, los trozos que tienen el dato (si la pregunta está en evaluacion.json).',
    ayuda: '[[reescritura-de-consultas|Reescritura]]: arregla la pregunta y añade palabras clave. **Multi-query**: varias versiones y se fusionan con [[rrf]] (más cobertura). [[hyde|HyDE]]: busca con un documento inventado, porque un documento se parece más a otro documento que a una pregunta. Todas cuestan una llamada extra al LLM (latencia). También puedes activarlas para la tubería principal en el panel 01 → 🔎 opciones avanzadas.',
    resumen: 'Reescritura, multi-query o HyDE: el texto que genera el LLM y cómo cambian las posiciones del top-k, con la latencia extra.',
    montar: (zona, p) => {
      const est = { tipo: 'reescritura' };
      const inP = h('input', { type: 'text', class: 'campo-consulta', value: 'cuanto me cobran x la leche d avena', 'aria-label': 'Pregunta a transformar', style: { width: '100%' } });
      const cT = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'transformación'));
      segmentado(cT, TIPOS, { valor: est.tipo, alCambiar: (v) => { est.tipo = v; } });
      const inDato = h('input', { type: 'text', value: '$400', 'aria-label': 'Dato que debe traer el trozo correcto', style: { width: '140px' } });
      zona.append(h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta (escríbela mal a propósito o muy corta)'), inP), h('div', { class: 'rx-controles' }, cT, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, '★ dato que tiene el trozo correcto'), inDato)));
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      prediccionViva(pred, {
        pregunta: 'Si el LLM transforma la pregunta antes de buscar, ¿qué pasa con el trozo correcto?',
        opciones: ['Sube o se queda arriba, a cambio de tardar más (una llamada extra al LLM)', 'Siempre empeora: el LLM cambia el sentido', 'Nada cambia y tampoco tarda más'],
        textoEspera: 'El LLM transforma la pregunta y se busca de nuevo…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const r = await post('/api/rag_extra/transformar', { pregunta: inP.value.trim() || 'cuanto me cobran x la leche d avena', tipo: est.tipo, k: 5, modelo: R.opciones.modelo || undefined }, { senal: R.ctx.senal, silencioso: true });
          const dato = inDato.value.trim();
          if (dato) { for (const t of [...r.antes, ...r.despues]) t.relevante = !!contiene(t.texto, dato); }
          const posDato = (lista) => { const i = lista.findIndex((t) => t.relevante); return i >= 0 ? i + 1 : null; };
          if (!r.eval && dato) { r.primer_relevante_antes = posDato(r.antes); r.primer_relevante_despues = posDato(r.despues); }
          renderTransformacion(res, { tipo: r.tipo, textos: r.textos, antes: r.antes, despues: r.despues, ms_llm: r.ms_llm, tokens: r.tokens_llm });
          res.append(h('div', { class: 'rx-cifras', style: { marginTop: '8px' } },
            cifra('búsqueda tal cual', fmtMs(r.ms_antes), { color: COLORES.vector }),
            cifra('con transformación', fmtMs(r.ms_despues), { color: COLORES.llm, sub: `× ${fmtN(r.ms_despues / Math.max(1, r.ms_antes), 0)} más lenta` }),
            r.eval || dato ? cifra('1.er relevante', `${r.primer_relevante_antes ?? '—'} → ${r.primer_relevante_despues ?? '—'}`, { color: COLORES.top, sub: `dato «${r.eval?.debe_contener || dato}» · — = fuera del top-5` }) : null));
          p.ponerEstado('LISTO', 'ok');
          const a = r.primer_relevante_antes; const b = r.primer_relevante_despues;
          const correcta = a && b ? (b <= a ? 0 : 1) : (r.ms_despues > r.ms_antes ? 0 : 2);
          return {
            correcta,
            explicacion: a && b
              ? `El trozo con el dato estaba en el puesto ${a} y quedó en el ${b}. La transformación costó ${fmtMs(r.ms_llm)} de LLM (la búsqueda sola, ${fmtMs(r.ms_antes)}). Ayuda sobre todo con preguntas mal escritas, muy cortas o con palabras distintas a las del documento; con preguntas ya buenas, a veces no mejora nada (¡o empeora!). Por eso se mide con un set de evaluación (panel 15).`
              : `La transformación costó ${fmtMs(r.ms_llm)} extra. El trozo con el dato ${a ? `estaba en el puesto ${a}` : 'no estaba en el top-5'} antes y ${b ? `quedó en el ${b}` : 'no está en el top-5'} después. Si no escribiste el ★ dato, compara tú las dos listas.`,
          };
        },
      });
    },
  });
}

// ------------------------------------------------------------------ reranking con LLM juez
/** Tabla de candidatos con puntaje 0–10, flechas antes → después y empates. */
export function renderRerank(cont, r, k) {
  vaciar(cont);
  const filas = r.reordenados || r.candidatos;
  const lista = h('div', { class: 'rx-rerank' });
  filas.forEach((c, i) => {
    const sube = c.pos_antes - c.pos_despues;
    lista.append(h('div', { class: `rx-rr ${i < k ? 'dentro' : 'fuera'} ${c.relevante ? 'relevante' : ''}`, 'data-tip': `${c.fuente} › ${c.seccion}\n\n${recortar(c.texto, 300)}` },
      h('span', { class: 'pos mono' }, `${c.pos_antes} → ${c.pos_despues}`),
      h('span', { class: 'fl', style: { color: sube > 0 ? COLORES.top : sube < 0 ? COLORES.error : COLORES.texto3 } }, sube > 0 ? `▲${sube}` : sube < 0 ? `▼${-sube}` : '＝'),
      h('span', { class: 'rx-mx', style: { background: colorFuente(c.fuente_indice) } }),
      h('span', { class: 'e' }, `${c.fuente.replace(/\.md$/, '')} › ${c.seccion || '—'}`),
      h('span', { class: 'cos mono secundario', 'data-tip': 'score de la búsqueda (antes)' }, Number(c.score).toFixed(3)),
      h('span', { class: 'pj' }, h('span', { class: 'b', style: { width: `${c.puntaje * 10}%` } }), h('b', { class: 'mono' }, `${c.puntaje}/10`)),
      c.empatado ? h('span', { class: 'chip chip-consulta', 'data-tip': 'mismo puntaje que otro candidato: se respeta el orden de la búsqueda' }, 'empate') : null));
    if (i === k - 1 && filas.length > k) lista.append(h('div', { class: 'rx-corte-k' }, `── corte: entran los ${k} primeros ──`));
  });
  cont.append(lista, h('div', { class: 'rx-cifras', style: { marginTop: '8px' } },
    cifra('llamadas al juez', fmtN(r.llamadas), { color: COLORES.llm }),
    cifra('tiempo extra', fmtMs(r.ms), { color: COLORES.llm }),
    cifra('tokens extra', fmtN((r.tokens_prompt || 0) + (r.tokens_generados || 0)), { sub: `${fmtN(r.tokens_prompt)} leídos + ${fmtN(r.tokens_generados)} escritos` }),
    cifra('empates', r.empates?.length ? r.empates.map((e) => `${e}/10`).join(', ') : 'ninguno')));
}

export function panelRerank(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 17, titulo: 'Si haces esto: reordenas con un LLM juez (reranking)', acento: 'llm', nivel: 'Nivel 5 · reranking', amplia: 'panel 02',
    queVes: 'La búsqueda trae N candidatos; luego el [[llm-como-juez|LLM juez]] lee cada uno con la pregunta y le pone una nota de 0 a 10. Las flechas muestran el puesto ANTES (por coseno) → DESPUÉS (por nota). La línea marca qué k entran al prompt.',
    ayuda: 'El [[reranking]] es la segunda pasada de un buscador: la primera (vectores) es rápida pero gruesa; la segunda lee de verdad pregunta + trozo. Aquí lo hace gemma3 con una llamada por candidato (temperatura 0, salida JSON). Los sistemas reales suelen usar un [[cross-encoder]], más rápido. Los empates se resuelven dejando el orden de la búsqueda. También puedes activarlo como paso de la tubería en el panel 01 → 🔎 opciones avanzadas.',
    resumen: 'El LLM puntúa de 0 a 10 cada candidato: flechas de posición antes → después, empates, y el tiempo y los tokens que cuesta.',
    montar: (zona, p) => {
      const est = { n: 8, k: 3 };
      const inP = h('input', { type: 'text', class: 'campo-consulta', value: R.input.value.trim() || '¿Me cobran más si pido leche de avena?', 'aria-label': 'Pregunta', style: { width: '100%' } });
      const ctrl = h('div', { class: 'rx-controles' },
        selector('candidatos', [{ valor: '6', texto: '6' }, { valor: '8', texto: '8' }, { valor: '12', texto: '12' }], String(est.n), (v) => { est.n = +v; }),
        selector('k final', [{ valor: '1', texto: '1' }, { valor: '3', texto: '3' }, { valor: '4', texto: '4' }], String(est.k), (v) => { est.k = +v; }));
      zona.append(h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta'), inP), ctrl);
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      prediccion(pred, {
        pregunta: 'El juez lee los candidatos uno por uno. ¿Qué cuesta eso?',
        opciones: ['Nada: es parte de la búsqueda', 'Una llamada al LLM POR CANDIDATO: con 8 candidatos, 8 llamadas y segundos extra', 'Una sola llamada para todos, casi gratis'],
        correcta: 1,
        alRevelar: async () => conEstado(p, null, res, async () => {
          const r = await post('/api/rag_extra/rerank', { pregunta: inP.value.trim(), candidatos: est.n, k: est.k, modelo: R.opciones.modelo || undefined }, { senal: R.ctx.senal, silencioso: true });
          renderRerank(res, r, est.k);
          leyenda(res, [{ color: COLORES.top, etiqueta: 'sube de puesto / relevante (si la pregunta está en evaluacion.json)' }, { color: COLORES.error, etiqueta: 'baja de puesto' }, { color: COLORES.llm, etiqueta: 'nota del juez' }]);
          return r;
        }),
        explicacion: (_e, _a, r) => (r ? conGlosario(`Medido: **${r.llamadas} llamadas** en ${fmtMs(r.ms)} (la búsqueda sola tardó ${fmtMs(r.ms_busqueda)}) y ${fmtN((r.tokens_prompt || 0) + (r.tokens_generados || 0))} tokens. A cambio, el juez entiende la pregunta: un trozo que "se parece" pero no responde baja, y el que responde sube. Por eso se reordena solo un puñado de candidatos (N pequeño), no toda la colección.`) : 'No se pudo medir.'),
      });
    },
  });
}
