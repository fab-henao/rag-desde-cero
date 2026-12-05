/**
 * Parte 7 · ¿Y los LLM?: 22 gemma3:4b vs llama3.1:8b (con y sin RAG) · 23 latencia por etapa.
 */
import { streamSSE } from '../../api.js';
import { COLORES, alfa, chip, conGlosario, h, mostrarError, panel, prediccion, vaciar } from '../../componentes.js';
import { barraProgreso, barrasAgrupadas, boton, chipModelo, colorDe, enSimple, fmtBytes, fmtMs, nombreDe, num, p, profundizar, siHaces, tablaSimple } from './util.js';

const LLMS = ['gemma3:4b', 'llama3.1:8b'];

/** Respuesta con los datos concretos marcados: verde = aparece en los documentos, rojo = no aparece. */
function respuestaMarcada(texto, datos) {
  const el = h('div', { class: 'cm-resp' });
  let i = 0;
  for (const d of [...(datos || [])].sort((a, b) => a.inicio - b.inicio)) {
    if (d.inicio < i) continue;
    el.append(texto.slice(i, d.inicio));
    el.append(h('mark', { class: d.en_documentos ? 'cm-dato-ok' : 'cm-dato-mal', 'data-tip': d.en_documentos ? `✔ "${d.texto}" (${d.tipo}) aparece en los documentos` : `✖ "${d.texto}" (${d.tipo}) NO aparece en ningún documento: probablemente inventado` }, texto.slice(d.inicio, d.fin)));
    i = d.fin;
  }
  el.append(texto.slice(i));
  return el;
}

// =====================================================================================
// 22 · Duelo de generadores
// =====================================================================================
export function panelDueloLLM(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'Duelo de generadores: gemma3:4b vs llama3.1:8b', acento: 'llm',
    queVes: 'Las mismas 6 preguntas (5 con respuesta en los documentos y 1 [[fuera-de-dominio|fuera de dominio]]) a los dos [[llm|LLM]], **sin RAG** (de memoria) y **con RAG** (con los 4 mejores trozos de bge-m3). [[temperatura|Temperatura]] 0. Datos concretos en **verde** = aparecen en los documentos; en **rojo** = no aparecen (probablemente [[alucinacion|inventados]]).',
    ayuda: 'La marca verde/roja es la misma comprobación literal de la estación RAG en vivo: extrae precios, códigos, fechas, cantidades y nombres de la respuesta y los busca en los documentos. No es un juez perfecto: un dato bien dicho con otras palabras puede salir rojo. «Cita válida» = [n] apunta a un trozo que existe; «cita correcta» = el trozo citado contiene el dato clave.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const prog = barraProgreso();
  prog.el.style.display = 'none';
  const res = h('div', { class: 'pila' });
  const datos = { preguntas: [], resp: {}, mem: {} };
  async function correr(recalcular = false) {
    prog.el.style.display = '';
    prog.indeterminado('Preguntando…');
    pn.ponerEstado('vivo');
    let hechas = 0;
    let total = 1;
    try {
      for await (const e of streamSSE(`${est.API}/llm_duelo`, { recalcular }, { senal: ctx.senal })) {
        if (e.paso === 'inicio') { datos.preguntas = e.preguntas; total = e.total; }
        else if (e.paso === 'respuesta') { hechas++; datos.resp[`${e.modelo}|${e.modo}|${e.id}`] = e; prog.poner(hechas / total, `${hechas} de ${total} respuestas · ${nombreDe(e.modelo)} ${e.modo === 'con_rag' ? 'con RAG' : 'sin RAG'}${e.cache ? ' (guardada)' : ` · ${num(e.tokens_por_s, 1)} tokens/s`}`); }
        else if (e.paso === 'memoria') datos.mem[e.modelo] = e;
        else if (e.paso === 'falta') res.append(h('div', { class: 'caja-aviso' }, `Falta ${e.modelo}: `, h('code', {}, e.como_arreglar)));
        else if (e.paso === 'error') throw Object.assign(new Error(e.error), { comoArreglar: e.como_arreglar });
      }
      prog.poner(1, 'Listo');
      pn.ponerEstado('MEDIDO', 'ok');
      pintar();
      return datos;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, boton('▶ Comparar (1–3 min la primera vez)', () => correr(false), 'btn btn-llm'),
    boton('↻ Volver a generar', () => correr(true), 'btn btn-chico btn-fantasma')), prog.el, res);
  prediccion(zonaPred, {
    pregunta: 'llama3.1:8b tiene el doble de parámetros que gemma3:4b. Sin RAG, ¿evita inventar datos de Nébula Café?',
    opciones: ['Sí: un modelo más grande sabe más', 'No: ninguno vio esos documentos; sin RAG, inventan o dicen que no saben'],
    correcta: 1,
    alRevelar: () => correr(false),
    explicacion: (_, __, d) => {
      if (!d) return 'Nébula Café es ficticia: ningún LLM la conoce, sea del tamaño que sea.';
      const fueraIds = new Set(d.preguntas.filter((q) => q.fuera_de_dominio).map((q) => q.id));
      const inv = (m, modo) => Object.values(d.resp).filter((r) => r.modelo === m && r.modo === modo && !fueraIds.has(r.id)).reduce((a, r) => a + r.verificacion.n_inventos, 0);
      return `Datos sin respaldo (en rojo) sumando las ${d.preguntas.length - fueraIds.size} preguntas sobre Nébula Café: ${LLMS.map((m) => `${nombreDe(m)} sin RAG **${inv(m, 'sin_rag')}**, con RAG **${inv(m, 'con_rag')}**`).join(' · ')}. Más parámetros = más cultura general y mejor redacción, pero Nébula Café no está en ningún entrenamiento: solo el contexto del RAG le da los datos.`;
    },
  });

  function pintar() {
    vaciar(res);
    const filas = [];
    for (const m of LLMS) {
      for (const modo of ['sin_rag', 'con_rag']) {
        const rs = datos.preguntas.map((q) => datos.resp[`${m}|${modo}|${q.id}`]).filter(Boolean);
        if (!rs.length) continue;
        const dentro = rs.filter((r) => !datos.preguntas.find((q) => q.id === r.id).fuera_de_dominio);
        const fuera = rs.filter((r) => datos.preguntas.find((q) => q.id === r.id).fuera_de_dominio);
        const media = (k) => rs.reduce((a, r) => a + (r[k] || 0), 0) / rs.length;
        filas.push([chipModelo(m), modo === 'con_rag' ? chip('con RAG', 'top') : chip('sin RAG', 'error'),
          `${dentro.filter((r) => r.verificacion.dato_clave).length} de ${dentro.length}`,
          String(dentro.reduce((a, r) => a + r.verificacion.n_inventos, 0)),
          modo === 'con_rag' ? `${rs.reduce((a, r) => a + r.verificacion.citas_validas, 0)} válidas · ${rs.reduce((a, r) => a + r.verificacion.citas_invalidas, 0)} inválidas` : '—',
          `${fuera.filter((r) => r.verificacion.dice_no_lo_se).length} de ${fuera.length} · ${dentro.filter((r) => r.verificacion.dice_no_lo_se).length} de más`,
          `${num(media('tokens_por_s'), 1)}`, fmtMs(media('ms_primer_token')),
          datos.mem[m]?.vram_bytes ? fmtBytes(datos.mem[m].vram_bytes) : '—']);
      }
    }
    tablaSimple(res, ['modelo', 'modo', 'dato clave correcto', 'datos sin respaldo (rojo, solo preguntas de Nébula)', 'citas', '"no lo encuentro" (fuera de dominio · de más)', 'tokens/s', 'primer token', 'VRAM'], filas);
    res.append(h('p', { class: 'lectura' }, 'tokens/s y "primer token" son promedios de las 6 respuestas; VRAM según /api/ps tras responder. "De más" = dijo "no lo encuentro" a una pregunta que sí tenía respuesta.'));
    for (const q of datos.preguntas) {
      const caja = h('div', { class: 'cm-duelo-q' }, h('div', { class: 'cm-duelo-preg' }, h('b', {}, q.pregunta), q.fuera_de_dominio ? chip('fuera de dominio', 'consulta') : h('span', { class: 'secundario' }, ` dato clave: «${q.debe_contener}»`)));
      const grid = h('div', { class: 'cm-duelo-grid' });
      for (const m of LLMS) {
        for (const modo of ['sin_rag', 'con_rag']) {
          const r = datos.resp[`${m}|${modo}|${q.id}`];
          if (!r) continue;
          const v = r.verificacion;
          grid.append(h('div', { class: 'cm-duelo-celda', style: { borderColor: alfa(colorDe(m), 0.5) } },
            h('div', { class: 'cm-duelo-cab' }, chipModelo(m), modo === 'con_rag' ? chip('con RAG', 'top') : chip('sin RAG', 'error')),
            respuestaMarcada(r.respuesta, v.datos),
            h('div', { class: 'cm-duelo-pie' },
              v.dato_clave === true ? chip('✔ dato clave', 'top') : v.dato_clave === false ? chip('✖ sin dato clave', 'error') : null,
              q.fuera_de_dominio ? (v.dice_no_lo_se ? chip('✔ dijo que no lo encuentra', 'top') : chip('✖ respondió igual', 'error')) : (v.dice_no_lo_se ? chip('dijo "no lo encuentro"', 'consulta') : null),
              v.n_inventos ? (q.fuera_de_dominio ? chip('datos de cultura general (no están en los documentos)', 'consulta') : chip(`${v.n_inventos} sin respaldo`, 'error')) : null,
              modo === 'con_rag' && v.citas.length ? chip(`citas ${v.citas.map((n) => `[${n}]`).join('')}${v.cita_trozo_correcto ? ' ✔' : ''}`, v.citas_invalidas ? 'error' : 'llm') : null,
              h('span', { class: 'secundario' }, `${num(r.tokens_por_s, 1)} tok/s · 1.er token ${fmtMs(r.ms_primer_token)}`))));
        }
      }
      caja.append(grid);
      res.append(caja);
    }
    res.append(enSimple('Sin RAG los dos inventan con seguridad (o, como mucho, dicen que no saben). Con RAG los dos copian los datos de los trozos y los citan. El modelo grande escribe mejor y a veces razona mejor, pero es **más lento** (menos tokens/s) y ocupa **más VRAM**. Para un RAG sencillo como este, el chico suele bastar.'));
    res.append(siHaces('cambias gemma3:4b por llama3.1:8b', 'pagas más memoria y más tiempo por respuesta; la exactitud la sigue poniendo la búsqueda (los trozos que le llegan), no el tamaño del generador.'));
  }
}

// =====================================================================================
// 23 · Latencia por etapa
// =====================================================================================
export function panelEtapas(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'Latencia por etapa: ¿dónde se va el tiempo?', acento: 'llm',
    queVes: 'Una pregunta completa de RAG cronometrada por etapas, para tres combinaciones embedder + LLM y con k = 3 o k = 12 trozos en el prompt: **embedding** de la pregunta, **búsqueda**, **lectura del prompt** por el LLM (prefill) y **generación** (80 tokens).',
    ayuda: 'Embedding y búsqueda se repiten 3 veces (p50 = mediana, p95 = el peor caso habitual). El LLM se mide una vez por combinación (máximo 80 tokens). «Con recarga» descarga el LLM antes de cada llamada (keep_alive=0) para ver cuánto cuesta cargarlo desde el disco; afecta a otros programas que lo estén usando.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const chkRecarga = h('input', { type: 'checkbox' });
  const prog = barraProgreso();
  prog.el.style.display = 'none';
  const res = h('div', { class: 'pila' });
  async function correr() {
    prog.el.style.display = '';
    prog.indeterminado('Cronometrando…');
    pn.ponerEstado('vivo');
    const filas = [];
    try {
      let total = 1;
      for await (const e of streamSSE(`${est.API}/latencia_etapas`, { recarga: chkRecarga.checked }, { senal: ctx.senal })) {
        if (e.paso === 'inicio') total = e.total;
        else if (e.paso === 'resultado') { filas.push(e); prog.poner(filas.length / total, `${nombreDe(e.embedder)} + ${nombreDe(e.llm)} · k=${e.k}`); }
        else if (e.paso === 'falta') res.append(h('div', { class: 'caja-aviso' }, `Falta ${e.modelo}: ${e.como_arreglar}`));
        else if (e.paso === 'error') throw Object.assign(new Error(e.error), { comoArreglar: e.como_arreglar });
      }
      prog.poner(1, 'Listo');
      pn.ponerEstado('MEDIDO', 'ok');
      pintar(filas);
      return filas;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, boton('▶ Cronometrar', correr, 'btn btn-llm'),
    h('label', { class: 'fila', 'data-tip': 'Descarga el LLM antes de cada llamada (keep_alive=0) y mide la carga' }, chkRecarga, 'con recarga del LLM (lento)')), prog.el, res);
  prediccion(zonaPred, {
    pregunta: 'En un RAG local, ¿qué etapa crees que se lleva casi todo el tiempo?',
    opciones: ['Calcular el embedding de la pregunta', 'Buscar en los vectores', 'El LLM (leer el prompt y escribir)'],
    correcta: 2,
    alRevelar: () => correr(),
    explicacion: (_, __, f) => {
      const x = f?.[0];
      return x ? `Primera combinación medida (${nombreDe(x.embedder)} + ${nombreDe(x.llm)}, k=${x.k}): embedding **${fmtMs(x.embed_p50)}**, búsqueda **${fmtMs(x.busqueda_p50)}**, LLM **${fmtMs(x.total_llm)}**. Cambiar de embedder de 768 a 1024 dimensiones ahorra o cuesta milisegundos; el generador cuesta segundos.` : 'El LLM escribe token a token: es por lejos lo más lento.';
    },
  });
  function pintar(filas) {
    vaciar(res);
    const grupos = filas.map((f) => `${nombreDe(f.embedder)}+${nombreDe(f.llm)} k=${f.k}`);
    const etapas = [
      ['embedding', 'embed_p50', COLORES.vector], ['búsqueda', 'busqueda_p50', COLORES.top], ['carga del LLM', 'carga', COLORES.texto2],
      ['lectura del prompt', 'prompt', COLORES.consulta], ['generación', 'generacion', COLORES.llm],
    ];
    // barras apiladas horizontales hechas a mano (ms)
    const max = Math.max(...filas.map((f) => etapas.reduce((a, [, k]) => a + (f[k] || 0), 0)));
    const caja = h('div', { class: 'cm-apiladas' });
    filas.forEach((f, i) => {
      const barra = h('div', { class: 'cm-apilada-barra' });
      for (const [nombre, k, color] of etapas) {
        const v = f[k] || 0;
        if (v <= 0) continue;
        barra.append(h('span', { style: { width: `${(v / max) * 100}%`, background: color }, 'data-tip': `${nombre}: ${fmtMs(v)}` }));
      }
      caja.append(h('div', { class: 'cm-apilada-fila' }, h('span', { class: 'cm-apilada-etq' }, grupos[i]), barra, h('span', { class: 'mono secundario' }, fmtMs(etapas.reduce((a, [, k]) => a + (f[k] || 0), 0)))));
    });
    res.append(caja, h('div', { class: 'leyenda' }, etapas.map(([n, , c]) => h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra', style: { background: c } }), n))));
    tablaSimple(res, ['combinación', 'embedding p50 · p95', 'búsqueda p50 · p95', 'tokens del prompt', 'lectura del prompt', 'primer token', 'generación', 'tokens/s', 'carga', 'VRAM del LLM'], filas.map((f, i) => [
      grupos[i], `${fmtMs(f.embed_p50)} · ${fmtMs(f.embed_p95)}`, `${fmtMs(f.busqueda_p50)} · ${fmtMs(f.busqueda_p95)}`, String(f.tokens_prompt ?? '—'), fmtMs(f.prompt), fmtMs(f.primer_token),
      fmtMs(f.generacion), num(f.tokens_por_s, 1), fmtMs(f.carga), fmtBytes(f.vram_llm)]));
    const k3 = filas.find((f) => f.k === 3);
    const k12 = filas.find((f) => f.k === 12 && f.embedder === k3?.embedder && f.llm === k3?.llm);
    if (k3 && k12) res.append(enSimple(`Con k = 12 el prompt pasa de ${k3.tokens_prompt} a ${k12.tokens_prompt} tokens y la lectura del prompt de ${fmtMs(k3.prompt)} a ${fmtMs(k12.prompt)}: más contexto = más espera antes del primer token. La diferencia entre embedders (768 vs 1024) se mide en milisegundos; la del LLM, en segundos.`));
    res.append(profundizar('memoria: ¿caben los dos modelos a la vez?', (c) => {
      c.append(p('El embedder y el LLM tienen que estar cargados a la vez para que no haya recargas. Mira la VRAM de cada uno (ficha del panel 01 y esta tabla): si la suma no cabe en tu GPU, Ollama descarga uno para cargar el otro y cada pregunta paga segundos de carga (marca «con recarga» para ver cuánto).'));
    }));
  }
}

export { barrasAgrupadas, conGlosario };
