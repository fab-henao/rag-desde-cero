/**
 * Panel 06 · tercera opción: RECUPERACIÓN CONTEXTUAL (concepto N5.37).
 *
 * Antes de embeber cada trozo, gemma3:4b escribe 1-2 frases que lo sitúan en su documento y se anteponen.
 * Se compara con el trozo crudo y con el encabezado fijo «Título — Sección»:
 *   ANTES (el trozo ambiguo) → LO DEL MEDIO (el texto que se antepone en cada opción) → DESPUÉS (su puesto).
 * Endpoint (streaming SSE): POST /api/trocear_extra/contexto_llm
 */
import { streamSSE } from '../../api.js';
import { COLORES, chip, conGlosario, h, lectura, vaciar } from '../../componentes.js';
import { f3, prediccionViva, profundizar, selectorPregunta, tresFases } from './util.js';

const VARIANTES = [
  { id: 'crudo', nombre: 'Sin nada (crudo)', color: COLORES.texto3 },
  { id: 'encabezado', nombre: 'Encabezado fijo', color: COLORES.consulta },
  { id: 'llm', nombre: 'Contexto de gemma3:4b', color: COLORES.llm },
];

export function bloqueContextoLLM(cont, ctx, { panel, preguntas }) {
  cont.append(
    h('h3', { class: 'tr-subtitulo' }, conGlosario('Tercera opción: que el [[llm|LLM]] escriba el contexto ([[recuperacion-contextual|recuperación contextual]])')),
    h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario('El encabezado fijo es igual para TODOS los trozos de una sección. Si la sección tiene cuatro precios, los cuatro trozos «Precio: $…» quedan iguales y el [[embedding]] no los distingue. La alternativa: antes de embeber, [[gemma3|gemma3:4b]] lee el documento entero y escribe 1-2 frases que **sitúan** cada trozo («Este precio corresponde al Café Aurora…»). Es más rico, pero cuesta **una llamada al LLM por trozo** durante la ingesta.')));
  const usables = preguntas.filter((p) => p.fuente);
  const sel = selectorPregunta(usables, usables.some((p) => p.id === 'e01') ? 'e01' : usables[0]?.id);
  cont.append(h('div', { class: 'tr-fila-ctrl tr-fila-ctrl-1' },
    h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta (cada FRASE de su documento es un trozo; compiten entre ellas)'), sel)));
  const pred = h('div', { style: { marginTop: '12px' } });
  const progreso = h('div', { class: 'pila oculto', style: { marginTop: '10px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '12px' } });
  cont.append(pred, progreso, res);

  prediccionViva(pred, {
    titulo: '¿Qué crees que pasará? · contexto generado',
    pregunta: 'Con la pregunta por defecto, el trozo con la respuesta es **«Precio: $3.900.»**: no dice de qué bebida es. ¿Qué opción lo sube al **puesto 1** entre las frases de la carta?',
    opciones: ['Solo el contexto escrito por gemma3:4b', 'Ya basta el encabezado fijo «Título — Sección»', 'Ninguna de las dos lo sube al puesto 1'],
    textoEspera: 'gemma3:4b está leyendo el documento y escribiendo el contexto de cada frase…',
    alReiniciar: () => { vaciar(res); progreso.classList.add('oculto'); },
    resolver: async () => {
      const q = usables.find((p) => p.id === sel.value) || usables[0];
      panel.ponerEstado('vivo');
      progreso.classList.remove('oculto');
      vaciar(progreso);
      const barra = h('div', { class: 'progreso' }, h('div', { class: 'progreso-relleno' }));
      const linea = h('div', { class: 'mono secundario', style: { fontSize: '12px' } }, 'Abriendo el documento…');
      const vivo = h('div', { class: 'tr-ctx-vivo' });
      progreso.append(linea, barra, vivo);
      const t0 = performance.now();
      let fin = null;
      let n = 0;
      let hechas = 0;
      for await (const ev of streamSSE('/api/trocear_extra/contexto_llm', { fuente: q.fuente, pregunta: q.pregunta, debe_contener: q.debe_contener }, { senal: ctx.senal })) {
        if (ev.paso === 'inicio') {
          n = ev.n;
          linea.textContent = `${n} frases en ${ev.fuente} · ${ev.en_cache} ya generadas antes (caché)`;
        } else if (ev.paso === 'contexto') {
          hechas += 1;
          barra.firstChild.style.width = `${(hechas / Math.max(1, n)) * 100}%`;
          linea.textContent = `Frase ${hechas}/${n} · ${ev.cache ? 'de la caché' : `${(ev.ms / 1000).toFixed(1)} s · ${ev.tokens_prompt} tokens leídos + ${ev.tokens_generados} escritos`} · ${((performance.now() - t0) / 1000).toFixed(0)} s en total`;
          vivo.prepend(h('div', { class: 'tr-ctx-item' }, h('span', { class: 'frase' }, ev.frase), h('span', { class: 'flecha' }, ' ⟵ '), h('span', { class: 'ctx' }, ev.contexto)));
          while (vivo.children.length > 3) vivo.lastChild.remove();
        } else if (ev.paso === 'error') {
          const err = new Error(ev.error);
          err.comoArreglar = ev.como_arreglar;
          throw err;
        } else if (ev.paso === 'fin') fin = ev;
      }
      if (!fin) return null;
      progreso.classList.add('oculto');
      pintarResultado(res, fin, q);
      panel.ponerEstado(`${fin.n} FRASES · ${fin.costo.segundos_llm} s DE LLM`, 'ok');
      if (fin.objetivo == null) {
        return { correcta: [], explicacion: `Ninguna frase contiene literalmente «${q.debe_contener}», así que no hay un trozo objetivo que seguir. Mira las métricas: igual comparan las tres opciones.` };
      }
      const [rc, re, rl] = ['crudo', 'encabezado', 'llm'].map((k) => fin.variantes[k].rango_objetivo);
      const correcta = re === 1 ? 1 : rl === 1 ? 0 : 2;
      const expl = `Puesto de «${fin.frase_objetivo}»: crudo **${rc ?? '—'}** → encabezado fijo **${re ?? '—'}** → contexto de gemma3:4b **${rl ?? '—'}** (de ${fin.n}). `
        + (correcta === 0 ? 'El encabezado fijo dice la sección, pero NO la bebida: los cuatro «Precio: $…» de «Bebidas de autor» quedan casi iguales. El contexto generado nombra al producto, y la pregunta también: por eso sube.'
          : correcta === 1 ? 'Aquí ya bastó con el encabezado: la sección sola desambiguaba el trozo.'
            : 'Ni el encabezado ni el contexto lo llevaron al primer puesto: el LLM pudo situarlo mal o la pregunta usa otras palabras. Abre «🔎 Profundizar» para leer qué escribió.')
        + ` A cambio, la ingesta costó **${fin.costo.llamadas} llamadas** al LLM (${fin.costo.segundos_llm} s, ${fin.costo.tokens_prompt.toLocaleString('es')} tokens leídos).`;
      return { correcta, explicacion: expl };
    },
  });
}

function pintarResultado(res, fin, q) {
  vaciar(res);
  const f = tresFases(res, ['el trozo tal como sale del troceo', 'lo que se le antepone en cada opción', `su puesto para «${q.pregunta}»`]);
  // ANTES
  if (fin.frase_objetivo) {
    f.antes.append(h('div', { class: 'tr-detalle-texto', style: { borderLeft: `3px solid ${COLORES.top}` } }, fin.frase_objetivo),
      h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario(`Sección: «${fin.seccion_objetivo}». Contiene la respuesta («${q.debe_contener}»), pero no dice de qué habla.`)));
  } else f.antes.append(h('p', { class: 'secundario' }, `Ninguna frase contiene «${q.debe_contener}».`));
  // MEDIO
  const medio = h('div', { class: 'tr-ctx-cols' });
  for (const v of VARIANTES) {
    const r = fin.variantes[v.id];
    const texto = r.texto_objetivo || '';
    const [antepuesto, ...resto] = v.id === 'crudo' ? ['', texto] : texto.split('\n');
    medio.append(h('div', { class: 'tr-ctx-col', style: { borderTopColor: v.color } },
      h('div', { class: 'etiqueta', style: { color: v.color } }, v.nombre),
      h('div', { class: 'tr-detalle-texto' },
        antepuesto ? h('span', { class: `tr-antepuesto ${v.id}` }, antepuesto) : h('span', { class: 'secundario' }, '(no se antepone nada)\n'),
        v.id === 'crudo' ? texto : resto.join('\n'))));
  }
  f.medio.append(medio);
  // DESPUÉS
  const cols = h('div', { class: 'tr-ctx-cols' });
  for (const v of VARIANTES) {
    const r = fin.variantes[v.id];
    cols.append(h('div', { class: `tr-ctx-col ${r.rango_objetivo === 1 ? 'ganador' : ''}`, style: { borderTopColor: v.color } },
      h('div', { class: 'etiqueta', style: { color: v.color } }, v.nombre),
      h('div', { class: 'tr-puesto' }, r.rango_objetivo ? `#${r.rango_objetivo}` : '—', h('small', {}, ` de ${fin.n}`)),
      h('div', { class: 'secundario', style: { fontSize: '12px' } }, `coseno ${f3(r.score_objetivo)}`),
      h('div', { class: 'tr-top' }, r.top.map((t, i) => h('div', { class: 'tr-top-fila', 'data-tip': t.texto },
        h('span', { class: 'rango' }, `${i + 1}.`),
        h('span', { class: 'info', style: { color: t.relevante ? COLORES.top : null } }, `${t.relevante ? '★ ' : ''}${t.texto.split('\n').pop()}`),
        h('span', { class: 'sc' }, t.score.toFixed(3)))))));
  }
  f.despues.append(cols, lectura('★ verde = el trozo con la respuesta · puesto #1 = lo primero que leería el LLM'));
  // métricas del documento + costo
  const filas = VARIANTES.map((v) => {
    const r = fin.variantes[v.id];
    return h('tr', {}, h('td', { style: { color: v.color } }, v.nombre), h('td', { class: 'mono' }, `${Math.round(r.hit5 * 100)} %`), h('td', { class: 'mono' }, f3(r.mrr)),
      h('td', { class: 'mono' }, r.preguntas.map((p) => `${p.id}:${p.rango ?? '—'}`).join(' · ')),
      h('td', { class: 'mono' }, v.id === 'llm' ? `${fin.costo.segundos_llm} s · ${fin.costo.llamadas} llamadas · ${(fin.costo.tokens_prompt + fin.costo.tokens_generados).toLocaleString('es')} tokens` : '0 s · 0 llamadas'));
  });
  res.append(h('div', { class: 'caja-info' },
    h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, conGlosario(`Las ${fin.n_preguntas_doc} preguntas de evaluacion.json sobre este documento · [[hit-rate|hit@5]] y [[mrr|MRR]] (compiten las ${fin.n} frases)`)),
    h('div', { class: 'tabla-envoltura' }, h('table', { class: 'tabla' },
      h('thead', {}, h('tr', {}, h('th', {}, 'opción'), h('th', {}, 'hit@5'), h('th', {}, 'MRR'), h('th', {}, 'puesto de cada pregunta'), h('th', {}, 'costo extra de ingesta'))),
      h('tbody', {}, filas))),
    h('p', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '6px' } }, conGlosario(`Costo medido: ${fin.costo.llamadas} llamadas a gemma3:4b (${fin.costo.desde_cache} venían de la caché de esta sesión), ${fin.costo.segundos_llm} s de LLM, ${fin.costo.tokens_prompt.toLocaleString('es')} tokens leídos (cada llamada relee el documento entero) y ${fin.costo.tokens_generados.toLocaleString('es')} escritos. Embeber las 3 versiones: ${fin.costo.ms_embed_3_variantes} ms. Con pocas preguntas, cada pregunta mueve mucho el porcentaje: es un indicio, no una prueba.`))));
  // profundizar
  const prof = profundizar('el prompt, todos los contextos y por qué marcar el trozo', (cuerpo) => {
    cuerpo.append(
      h('p', {}, conGlosario('A gemma3:4b le paso el documento entero con el trozo **marcado** entre `<<<` y `>>>`, y le pido 1-2 frases. Sin la marca, si el trozo se repite casi igual (cuatro «Precio: $…»), el modelo no sabe cuál es y puede **inventar** a qué producto pertenece ([[alucinacion]]): en una prueba durante la construcción de este panel, sin marcas, atribuyó «Precio: $3.600.» al Café Aurora (era del Eclipse). Con la marca acertó los cuatro.')),
      h('pre', { class: 'tr-prompt' }, '<documento>\n…el documento con <<<el trozo>>> marcado…\n</documento>\nEl fragmento marcado entre <<< y >>> es este:\n<fragmento>\n…\n</fragmento>\nEscribe una o dos frases breves, en español, que sitúen este fragmento\ndentro del documento (de qué producto, sección o tema habla, según el\ntexto que lo rodea) para mejorar su búsqueda. Responde solo con esas frases.'),
      h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario(`El contexto generado de «${fin.frase_objetivo ?? '—'}» fue: «${fin.contexto_objetivo ?? '—'}». Esta técnica la popularizó Anthropic en 2024 con el nombre *Contextual Retrieval*; también antepone el contexto al texto que indexa [[bm25|BM25]]. Para no pagar el documento entero en cada llamada se usa caché de prompt; aquí no hace falta porque el documento es corto.`)));
    const top = fin.variantes.llm.top.map((t) => h('div', { class: 'tr-ctx-item' }, h('span', { class: 'ctx' }, t.texto)));
    cuerpo.append(h('div', { class: 'etiqueta', style: { margin: '8px 0 4px' } }, 'Los 5 primeros trozos con contexto (texto completo que se embebe)'), h('div', { class: 'tr-ctx-vivo' }, top));
  });
  res.append(prof);
}
