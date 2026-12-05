/**
 * Panel 11 · DE PEQUEÑO A GRANDE (concepto N5.36, comparación «Granularidad»).
 *
 * Se indexan FRASES (precisas) en una colección temporal lab_trocear_frases_* con payload parent_id;
 * se busca la frase y al LLM se le entrega su SECCIÓN PADRE (con contexto). Se compara con trozos de 600
 * y con frases sueltas: hit@5, MRR y tokens enviados.
 * Endpoints: POST /api/trocear_extra/pequeno_a_grande · /responder
 */
import { post } from '../../api.js';
import { COLORES, barras, cargando, chip, conGlosario, h, lectura, mostrarError, panel, vaciar } from '../../componentes.js';
import { f3, pct, prediccionViva, profundizar, selectorPregunta, tresFases } from './util.js';

const MODOS = [
  { id: 'trozos600', nombre: 'Trozos de 600', color: COLORES.texto2 },
  { id: 'frases', nombre: 'Frases sueltas', color: COLORES.consulta },
  { id: 'padres', nombre: 'Frase → sección padre', color: COLORES.top },
];

export function panelPequenoGrande(rejilla, ctx, { numero, preguntas }) {
  const p = panel({
    numero, titulo: 'De pequeño a grande: buscar la frase, entregar su sección', acento: 'top',
    queVes: 'En Qdrant guardo **frases sueltas** (cada una con un [[payload]] `parent_id` que dice a qué sección pertenece). Busco la frase más parecida, pero al [[llm|LLM]] le envío su **sección padre** entera, con la frase resaltada. Lo comparo con los trozos de 600 de siempre y con enviar solo las frases.',
    ayuda: 'Resuelve el dilema del panel 5: lo que se **busca** no tiene por qué ser lo que se **envía**. Una frase es precisa para buscar (su vector habla de una sola cosa, sin [[dilucion|dilución]]), pero sola le falta contexto para responder. Su sección padre tiene el contexto. Se llama [[pequeno-a-grande|de pequeño a grande]] (en inglés *small-to-big* o *parent document retrieval*).',
  });
  rejilla.append(p);
  const usables = preguntas.filter((q) => q.fuente);
  const sel = selectorPregunta(usables, usables.some((q) => q.id === 'e01') ? 'e01' : usables[0]?.id);
  p.cuerpo.append(h('div', { class: 'tr-fila-ctrl tr-fila-ctrl-1' }, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta que se muestra en detalle (las métricas usan las 19)'), sel)));
  const pred = h('div', { style: { marginTop: '14px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '14px' } });
  p.cuerpo.append(pred, res);

  prediccionViva(pred, {
    pregunta: 'Con las 19 preguntas y k = 5: **buscar frases y entregar su sección**, comparado con los **trozos de 600**…',
    opciones: ['Acierta igual o más y envía MENOS tokens', 'Acierta más, pero envía MÁS tokens', 'Acierta igual, pero envía MÁS tokens', 'Acierta menos'],
    textoEspera: 'Creando la colección temporal de frases, buscando 20 preguntas y borrándola…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      const q = usables.find((x) => x.id === sel.value) || usables[0];
      p.ponerEstado('vivo');
      const r = await post('/api/trocear_extra/pequeno_a_grande', { pregunta: q.pregunta, fuente: q.fuente, debe_contener: q.debe_contener, k: 5 }, { senal: ctx.senal });
      pintar(res, r, q, ctx);
      p.ponerEstado(`${r.n_frases} FRASES INDEXADAS Y BORRADAS`, 'ok');
      const R = Object.fromEntries(r.resumen.map((x) => [x.modo, x]));
      const a = R.trozos600;
      const b = R.padres;
      const correcta = b.aciertos < a.aciertos ? 3 : b.tokens_medios < a.tokens_medios ? 0 : b.aciertos > a.aciertos ? 1 : 2;
      const expl = `hit@5: trozos de 600 **${a.aciertos}/${r.n_preguntas}** · frases sueltas **${R.frases.aciertos}/${r.n_preguntas}** · frase → padre **${b.aciertos}/${r.n_preguntas}**. `
        + `Tokens enviados de media: **${Math.round(a.tokens_medios)}** · **${Math.round(R.frases.tokens_medios)}** · **${Math.round(b.tokens_medios)}**. `
        + `Las frases sueltas envían poquísimo, pero a veces la frase encontrada no trae el dato (está en la frase de al lado). Al subir a la sección padre, ese dato vuelve. `
        + `El [[mrr|MRR]] (${f3(a.mrr)} · ${f3(R.frases.mrr)} · ${f3(b.mrr)}) muestra el precio: buscar frases ordena peor que buscar trozos con su encabezado.`;
      return { correcta, explicacion: expl };
    },
  });
}

function pintar(cont, r, q, ctx) {
  vaciar(cont);
  const f = tresFases(cont, ['qué se guarda en Qdrant', `qué encuentra y qué se envía para «${q.pregunta}»`, 'las 19 preguntas: aciertos y tokens']);
  // ANTES
  f.antes.append(h('div', { class: 'fila', style: { gap: '6px' } },
    chip(`${r.n_frases} frases = ${r.n_frases} puntos`, 'vector'), chip(`${r.n_padres} secciones padre (no se embeben)`, ''), chip(`comparación: ${r.n_trozos600} trozos de 600`, ''),
    h('span', { class: 'chip', 'data-tip': `Colección ${r.coleccion}\nindexar ${r.tiempos.ms_indexar} ms · buscar 20 preguntas ${r.tiempos.ms_buscar} ms · borrar ${r.tiempos.ms_borrar} ms` }, r.coleccion_borrada ? '✔ colección temporal creada y borrada' : '✖ no se pudo borrar')),
  h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, 'Así es el payload de un punto (la frase y a quién pertenece)'),
  h('pre', { class: 'tr-prompt' }, JSON.stringify(r.ejemplo_payload, null, 2)));
  // MEDIO: frases encontradas → secciones padre con la frase resaltada
  const actual = r.actual;
  const izq = h('div', { class: 'pila' }, h('div', { class: 'etiqueta' }, `Top-${r.k} FRASES encontradas (lo que se busca)`),
    ...actual.frases.map((x, i) => h('div', { class: 'tr-frase-hit', style: { borderLeftColor: x.relevante ? COLORES.top : COLORES.borde2 } },
      h('div', { class: 'fila-entre' }, h('span', { class: 'mono secundario' }, `${i + 1}. ${x.score.toFixed(3)}`), x.relevante ? chip('✔ trae el dato', 'top') : null),
      h('div', {}, x.texto), h('div', { class: 'mono secundario', style: { fontSize: '11px' } }, `parent_id → ${x.parent_id}`))));
  const der = h('div', { class: 'pila' }, h('div', { class: 'etiqueta' }, `SECCIONES PADRE enviadas al LLM (${actual.padres.length}, sin repetir)`),
    ...actual.padres.map((pa) => {
      const caja = h('div', { class: 'tr-padre', style: { borderLeftColor: pa.relevante ? COLORES.top : COLORES.borde2 } });
      caja.append(h('div', { class: 'fila-entre' }, h('span', { class: 'mono secundario', style: { fontSize: '11px' } }, pa.parent_id), pa.relevante ? chip(`✔ contiene «${q.debe_contener}»`, 'top') : null));
      caja.append(textoConMarcas(pa.texto, pa.marcas, q.debe_contener));
      return caja;
    }));
  f.medio.append(h('div', { class: 'tr-pg-cols' }, izq, h('div', { class: 'tr-pg-flecha', 'aria-hidden': 'true' }, 'parent_id\n→'), der),
    lectura('fondo verde = la frase que encontró la búsqueda · subrayado = el dato que responde la pregunta'),
    h('div', { class: 'fila', style: { gap: '6px' } }, ...MODOS.map((m) => h('span', { class: 'chip', style: { borderColor: m.color } }, `${m.nombre}: ${r.tokens_actual[m.id]} tokens · ${actual[m.id].some((x) => x.relevante) ? '✔ trae el dato' : '✖ sin el dato'}`))));
  // DESPUÉS
  const g = h('div', { class: 'tr-balanza' });
  const z1 = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'hit@5 y MRR (más = mejor)'));
  barras(z1, r.resumen.flatMap((x) => [
    { etiqueta: `hit@5 · ${x.nombre}`, valor: x.hit, color: COLORES.top, detalle: `${x.aciertos}/${r.n_preguntas}` },
    { etiqueta: `MRR · ${x.nombre}`, valor: x.mrr, color: alfaTop },
  ]), { max: 1, lectura: 'hit = el dato llegó al LLM · MRR = en qué puesto, de media' });
  const z2 = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Tokens enviados al LLM por pregunta (media)'));
  barras(z2, r.resumen.map((x) => ({ etiqueta: x.nombre, valor: x.tokens_medios, color: COLORES.llm })), { formato: (v) => `${Math.round(v)}`, lectura: 'barra más corta = prompt más barato y rápido' });
  g.append(z1, z2);
  const filas = r.preguntas.map((x) => h('tr', { 'data-tip': `Debe contener: «${x.debe_contener}»` },
    h('td', { class: 'mono' }, x.id), h('td', {}, x.pregunta),
    ...MODOS.map((m) => h('td', { class: `mono ${x[m.id].hit ? 'ok' : 'mal'}` }, `${x[m.id].hit ? '✔' : '✖'} ${x[m.id].tokens}`))));
  f.despues.append(g, h('div', { class: 'tabla-envoltura', style: { maxHeight: '320px', overflowY: 'auto' } }, h('table', { class: 'tabla tr-tabla-ab' },
    h('thead', {}, h('tr', {}, h('th', {}, 'id'), h('th', {}, 'pregunta'), ...MODOS.map((m) => h('th', {}, `${m.nombre} (tokens)`)))),
    h('tbody', {}, filas))), lectura('✔ = el dato llegó al LLM en el top-5 · el número = tokens enviados para esa pregunta'));
  // profundizar: ¿responde bien el LLM con cada contexto?
  cont.append(profundizar('¿y la respuesta? gemma3:4b con cada contexto', (cuerpo) => {
    cuerpo.append(h('p', { class: 'secundario' }, conGlosario(`Envío a [[gemma3|gemma3:4b]] la misma pregunta («${q.pregunta}») con los tres contextos de arriba (mismo [[system-prompt|prompt de sistema]] que la estación RAG). Aquí se ve el ejemplo típico: la **frase** encontrada es la correcta para buscar, pero sola no basta para responder.`)));
    const zona = h('div');
    const boton = h('button', { class: 'btn btn-llm btn-chico', onclick: correr }, '▶ Preguntar a gemma3:4b (3 respuestas)');
    cuerpo.append(boton, zona);
    async function correr() {
      boton.disabled = true;
      cargando(zona, 'gemma3:4b está respondiendo 3 veces…');
      try {
        const contextos = {
          [MODOS[0].nombre]: actual.trozos600.map((x) => ({ fuente: x.fuente, seccion: x.seccion, texto: x.texto })),
          [MODOS[1].nombre]: actual.frases.map((x) => ({ fuente: x.fuente, seccion: x.seccion, texto: x.texto })),
          [MODOS[2].nombre]: actual.padres.map((x) => ({ fuente: x.fuente, seccion: x.seccion, texto: x.texto })),
        };
        const a = await post('/api/trocear_extra/responder', { pregunta: q.pregunta, contextos }, { senal: ctx.senal });
        vaciar(zona).append(h('div', { class: 'tr-ctx-cols' }, Object.entries(a.respuestas).map(([nombre, x]) => {
          const bien = q.debe_contener ? x.respuesta.toLowerCase().includes(q.debe_contener.toLowerCase()) : null;
          return h('div', { class: 'tr-ctx-col', style: { borderTopColor: COLORES.llm } },
            h('div', { class: 'etiqueta' }, nombre), h('div', { class: 'tr-detalle-texto' }, x.respuesta),
            h('div', { class: 'fila', style: { gap: '6px' } }, bien == null ? null : chip(bien ? `✔ menciona «${q.debe_contener}»` : `✖ no menciona «${q.debe_contener}»`, bien ? 'top' : 'error'),
              chip(`${x.tokens_prompt} tokens de prompt · ${(x.ms / 1000).toFixed(1)} s`, '')));
        })), lectura('comprobación literal: busca el fragmento esperado dentro de la respuesta (una respuesta correcta dicha con otras palabras saldría ✖)'));
      } catch (e) {
        if (e.name !== 'AbortError') mostrarError(zona, e, { reintentar: correr });
      } finally {
        boton.disabled = false;
      }
    }
  }));
  cont.append(h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario(`Resumen: ${r.resumen.map((x) => `${x.nombre}: hit@5 ${pct(x.hit)}, ${Math.round(x.tokens_medios)} tokens`).join(' · ')}. Variantes de la misma idea: devolver la frase con sus vecinas (ventana de frases) o guardar varios vectores por sección (multivector).`)));
}

const alfaTop = 'rgba(61, 220, 132, 0.55)';

/** Texto de la sección con las frases encontradas resaltadas y el dato subrayado. */
function textoConMarcas(texto, marcas, dato) {
  const caja = h('div', { class: 'tr-detalle-texto' });
  const cortes = [...marcas].sort((a, b) => a.inicio - b.inicio);
  let pos = 0;
  const conDato = (s) => {
    if (!dato) return [s];
    const i = s.indexOf(dato);
    if (i < 0) return [s];
    return [s.slice(0, i), h('u', { class: 'tr-dato' }, dato), s.slice(i + dato.length)];
  };
  for (const m of cortes) {
    if (m.inicio < pos) continue;
    caja.append(...conDato(texto.slice(pos, m.inicio)), h('mark', { class: 'tr-encontrada', 'data-tip': `frase encontrada · coseno ${m.score.toFixed(3)}` }, ...conDato(texto.slice(m.inicio, m.fin))));
    pos = m.fin;
  }
  caja.append(...conDato(texto.slice(pos)));
  return caja;
}
