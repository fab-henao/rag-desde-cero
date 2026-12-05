/**
 * Evaluación con TODAS las preguntas de datos/evaluacion.json (estación #trocear).
 *   bloqueAB (panel 05, N5.09): pequeños vs grandes cambiando SOLO el tamaño → hit@3, MRR y qué preguntas cambiaron de lado.
 *   panelMapaCalor (09, N5.38): tamaño (200-1500) × solapamiento (0/50/150) → hit@5, nº de trozos, tokens de contexto (k=4).
 *   panelEstrategias (10, N4.09/N4.10): fijo / párrafos / párrafos+solape / markdown / semántico.
 * Endpoints: POST /api/trocear_extra/evaluar · /estrategias
 * Relevancia (regla del nivel 5): el trozo viene de la misma fuente y contiene literalmente `debe_contener`.
 */
import { post } from '../../api.js';
import {
  COLORES, barras, chip, conGlosario, deslizador, h, lectura, leyenda, panel, segmentado, vaciar,
} from '../../componentes.js';
import { colorCantidad, colorMetrica, f3, pct, prediccionViva, profundizar, tresFases } from './util.js';

const marcaRango = (r, k) => (r == null ? '✖ no está' : r <= k ? `✔ #${r}` : `#${r}`);

// =====================================================================================
// 05 · A/B con las 19 preguntas
// =====================================================================================
export function bloqueAB(cont, ctx, { cfg, solapamiento }) {
  const K = 3;
  cont.append(
    h('h3', { class: 'tr-subtitulo' }, conGlosario('Ahora con TODAS las preguntas: un [[experimento-ab|experimento A/B]]')),
    h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario(`Una sola pregunta puede engañar (justo esa sale mejor con un tamaño por casualidad). Para decidir de verdad: las **19 preguntas** de \`datos/evaluacion.json\`, los mismos dos tamaños de arriba, y **todo lo demás fijo** (estrategia párrafos, ${solapamiento} de solapamiento, [[bge-m3]], k = ${K}). Mido [[hit-rate|hit@${K}]] (¿el trozo correcto está entre los ${K} primeros?) y [[mrr|MRR]] (¿en qué puesto, de media?).`)));
  const pred = h('div', { style: { marginTop: '10px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '12px' } });
  cont.append(pred, res);
  prediccionViva(pred, {
    titulo: '¿Qué crees que pasará? · 19 preguntas',
    pregunta: `Con las 19 preguntas, ¿qué tamaño consigue **más aciertos en el top-${K}** (hit@${K})?`,
    opciones: ['Los trozos pequeños', 'Los trozos grandes', 'Empate en hit@3'],
    textoEspera: 'Troceando con los dos tamaños, embebiendo y buscando 19 preguntas en cada uno…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      const A = { tamano: cfg.peq, solapamiento: Math.min(solapamiento, cfg.peq - 10) };
      const B = { tamano: cfg.gran, solapamiento };
      const r = await post('/api/trocear_extra/evaluar', { configs: [A, B], k: K, k_contexto: K }, { senal: ctx.senal });
      const [a, b] = r.celdas;
      pintarAB(res, r, a, b, K);
      const correcta = a.aciertos === b.aciertos ? 2 : a.aciertos > b.aciertos ? 0 : 1;
      const cambios = a.preguntas.filter((q, i) => q.hit !== b.preguntas[i].hit);
      const mrrGana = a.mrr === b.mrr ? 'empatan en MRR' : a.mrr > b.mrr ? `en MRR ganan los pequeños (${f3(a.mrr)} vs ${f3(b.mrr)})` : `en MRR ganan los grandes (${f3(b.mrr)} vs ${f3(a.mrr)})`;
      const expl = `hit@${K}: pequeños **${a.aciertos}/${r.n_preguntas}** · grandes **${b.aciertos}/${r.n_preguntas}**; ${mrrGana}. ${cambios.length ? `**${cambios.length} pregunta(s) cambiaron de lado** (míralas en la tabla, en ámbar).` : 'Ninguna pregunta cambió de lado: el tamaño casi no importa en este rango.'} Los grandes envían de media **${Math.round(b.tokens_contexto)}** tokens al LLM; los pequeños, **${Math.round(a.tokens_contexto)}**. Como solo cambió el tamaño, cualquier diferencia se debe al tamaño. Aun así, 19 preguntas son pocas: una pregunta = ${Math.round(100 / r.n_preguntas)} puntos de porcentaje.`;
      return { correcta, explicacion: expl };
    },
  });
}

function pintarAB(cont, r, a, b, K) {
  vaciar(cont);
  const f = tresFases(cont, ['qué cambia y qué queda fijo', `las ${r.n_preguntas} preguntas, una por una`, 'el resultado']);
  f.antes.append(h('div', { class: 'tr-ab-fijo' },
    h('div', { class: 'tr-ab-var' }, h('span', { class: 'etiqueta' }, 'A · cambia'), h('b', {}, `${a.tamano} caracteres`)),
    h('div', { class: 'tr-ab-var' }, h('span', { class: 'etiqueta' }, 'B · cambia'), h('b', {}, `${b.tamano} caracteres`)),
    h('div', { class: 'tr-ab-var fijo' }, h('span', { class: 'etiqueta' }, 'fijo'), h('span', {}, `párrafos · solape ${a.solapamiento}${a.solapamiento !== b.solapamiento ? `/${b.solapamiento}` : ''} · ${r.modelo} · k=${K} · búsqueda exacta`))));
  // MEDIO: tabla pregunta por pregunta
  const filas = a.preguntas.map((qa, i) => {
    const qb = b.preguntas[i];
    const cambio = qa.hit !== qb.hit;
    const clase = cambio ? (qa.hit ? 'gana-a' : 'gana-b') : '';
    return h('tr', { class: clase, 'data-tip': `Debe contener: «${qa.debe_contener}»\nTop-1 con ${a.tamano}: ${qa.top1}\nTop-1 con ${b.tamano}: ${qb.top1}` },
      h('td', { class: 'mono' }, qa.id), h('td', {}, qa.pregunta),
      h('td', { class: `mono ${qa.hit ? 'ok' : 'mal'}` }, marcaRango(qa.rango, K)),
      h('td', { class: `mono ${qb.hit ? 'ok' : 'mal'}` }, marcaRango(qb.rango, K)),
      h('td', {}, cambio ? chip(qa.hit ? `solo acierta A (${a.tamano})` : `solo acierta B (${b.tamano})`, 'consulta') : ''));
  });
  f.medio.append(h('div', { class: 'tabla-envoltura', style: { maxHeight: '360px', overflowY: 'auto' } }, h('table', { class: 'tabla tr-tabla-ab' },
    h('thead', {}, h('tr', {}, h('th', {}, 'id'), h('th', {}, 'pregunta'), h('th', {}, `A · ${a.tamano}`), h('th', {}, `B · ${b.tamano}`), h('th', {}, 'cambió de lado'))),
    h('tbody', {}, filas))), lectura(`#n = puesto del primer trozo correcto · ✔ = dentro del top-${K} · ámbar = la pregunta cambió de lado`));
  // DESPUÉS
  const g = h('div', { class: 'tr-balanza' });
  const z1 = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, `hit@${K} y MRR (más = mejor)`));
  barras(z1, [
    { etiqueta: `hit@${K} · A ${a.tamano}`, valor: a.hit, color: COLORES.top, detalle: `${a.aciertos}/${r.n_preguntas}` },
    { etiqueta: `hit@${K} · B ${b.tamano}`, valor: b.hit, color: COLORES.top, detalle: `${b.aciertos}/${r.n_preguntas}` },
    { etiqueta: `MRR · A ${a.tamano}`, valor: a.mrr, color: COLORES.top },
    { etiqueta: `MRR · B ${b.tamano}`, valor: b.mrr, color: COLORES.top },
  ], { max: 1, lectura: 'barra más larga = el trozo correcto aparece más (hit) y más arriba (MRR)' });
  const z2 = h('div', {}, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Costo: vectores guardados y tokens al LLM'));
  barras(z2, [
    { etiqueta: `trozos · A ${a.tamano}`, valor: a.n_trozos, color: COLORES.vector },
    { etiqueta: `trozos · B ${b.tamano}`, valor: b.n_trozos, color: COLORES.vector },
    { etiqueta: `tokens top-${K} · A`, valor: a.tokens_contexto, color: COLORES.llm },
    { etiqueta: `tokens top-${K} · B`, valor: b.tokens_contexto, color: COLORES.llm },
  ], { formato: (v) => `${Math.round(v)}`, lectura: 'cian = vectores en Qdrant · magenta = tokens que leería el LLM por pregunta' });
  g.append(z1, z2);
  f.despues.append(g);
  if (a.sin_trozo_relevante.length || b.sin_trozo_relevante.length) {
    f.despues.append(h('div', { class: 'caja-aviso' }, conGlosario(`Ojo: ${[...a.sin_trozo_relevante.map((x) => `${x} (A)`), ...b.sin_trozo_relevante.map((x) => `${x} (B)`)].join(', ')} no tiene **ningún** trozo que contenga el fragmento completo: el corte lo partió en dos. Esa pregunta es imposible de acertar con ese tamaño, pase lo que pase en la búsqueda.`)));
  }
  cont.append(profundizar('cómo se calculan hit@k y MRR (con estos datos)', (cuerpo) => {
    const ej = a.preguntas.find((q) => q.rango && q.rango > 1) || a.preguntas[0];
    cuerpo.append(h('p', {}, conGlosario(`Para cada pregunta busco todos los trozos ordenados por [[coseno]] y miro el **puesto** del primero que es relevante (misma fuente y contiene «debe_contener»). Ejemplo real: ${ej.id} con ${a.tamano} caracteres → puesto **${ej.rango ?? 'ninguno'}**.`)),
      h('ul', {}, h('li', {}, conGlosario(`**hit@${K}** de una pregunta = 1 si el puesto ≤ ${K}, si no 0. Promedio de las ${r.n_preguntas} = ${f3(a.hit)} (A).`)),
        h('li', {}, conGlosario(`**Rango recíproco** = 1 / puesto (puesto 1 → 1; puesto 2 → 0.5; puesto 3 → 0.333; fuera del top-10 → 0). ${ej.id}: 1/${ej.rango ?? '∞'} = ${f3(ej.rr)}. **MRR** = promedio = ${f3(a.mrr)} (A).`))),
      h('p', { class: 'secundario' }, conGlosario('La regla de oro del [[experimento-ab|A/B]]: cambia **una** variable. Si cambias tamaño y solapamiento a la vez y mejora, no sabes cuál de las dos ayudó. Por eso aquí el solapamiento es el mismo en A y en B. La búsqueda es exacta (matriz × consulta con numpy, [[busqueda-exacta]]): con tan pocos trozos da el mismo top-k que Qdrant.')));
  }));
}

// =====================================================================================
// 09 · Mapa de calor tamaño × solapamiento
// =====================================================================================
const TAMANOS = [200, 400, 600, 1000, 1500];
const SOLAPES = [0, 50, 150];

export function panelMapaCalor(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Mapa de calor: tamaño × solapamiento', acento: 'consulta',
    queVes: `Las 19 preguntas buscadas con **15 configuraciones** (5 tamaños × 3 solapamientos). Cada casilla es una configuración: su color dice cuántas preguntas encontraron el trozo correcto en el top-5 ([[hit-rate|hit@5]]), cuántos trozos (vectores) salen y cuántos [[token|tokens]] recibiría el LLM con k = 4. Es un [[mapa-de-calor|mapa de calor]].`,
    ayuda: 'El tamaño y el solapamiento cambian a la vez **tres cosas**: la recuperación (hit@5, [[mrr|MRR]]), cuántos vectores guardas en Qdrant (memoria) y cuánto texto lee el [[llm|LLM]] (tokens = tiempo y dinero). No hay un valor universal: lo que gana con [[bge-m3]] puede no ganar con otro modelo. Cambia el modelo y compáralo.',
  });
  rejilla.append(p);
  const op = { modelo: 'bge-m3', estrategia: 'parrafos' };
  const ctrl = h('div', { class: 'tr-fila-ctrl tr-fila-ctrl-2' });
  const segM = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Modelo de embeddings'));
  const segE = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Estrategia'));
  ctrl.append(segM, segE);
  segmentado(segM, ['bge-m3', 'nomic-embed-text', 'all-minilm', 'qwen3-embedding:4b'].map((m) => ({ valor: m, texto: m.toUpperCase(), tip: m })), { valor: op.modelo, etiqueta: 'Modelo', alCambiar: (v) => { op.modelo = v; } });
  segmentado(segE, [{ valor: 'parrafos', texto: 'PÁRRAFOS', tip: 'Sin encabezado: el tamaño manda' }, { valor: 'markdown', texto: 'MARKDOWN', tip: 'Por secciones + encabezado (lab_nebula)' }], { valor: op.estrategia, etiqueta: 'Estrategia', alCambiar: (v) => { op.estrategia = v; } });
  p.cuerpo.append(ctrl);
  const pred = h('div', { style: { marginTop: '14px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '14px' } });
  p.cuerpo.append(pred, res);
  const GRUPOS = [[200], [400, 600], [1000, 1500]];

  prediccionViva(pred, {
    pregunta: '¿En qué tamaños estará el **mejor hit@5**?',
    opciones: ['En los más pequeños (200)', 'En los medianos (400-600)', 'En los más grandes (1000-1500)', 'Da casi igual: todas las casillas a menos de 6 puntos'],
    textoEspera: '15 configuraciones × 19 preguntas = 285 búsquedas (la primera vez hay que embeber ~400 trozos)…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      p.ponerEstado('vivo');
      const configs = TAMANOS.flatMap((t) => SOLAPES.map((s) => ({ tamano: t, solapamiento: s })));
      const r = await post('/api/trocear_extra/evaluar', { configs, k: 5, k_contexto: 4, modelo: op.modelo, estrategia: op.estrategia }, { senal: ctx.senal });
      const mejor = elegirMejor(r.celdas);
      pintarMapa(res, r, mejor);
      p.ponerEstado(`${r.celdas.length} CONFIGURACIONES · ${(r.ms_total / 1000).toFixed(1)} s`, 'ok');
      const maxHit = Math.max(...r.celdas.map((c) => c.hit));
      const minHit = Math.min(...r.celdas.map((c) => c.hit));
      const correcta = GRUPOS.map((g, i) => (r.celdas.some((c) => c.hit === maxHit && g.includes(c.tamano)) ? i : -1)).filter((i) => i >= 0);
      if (maxHit - minHit < 0.06) correcta.push(3);
      const c200 = r.celdas.filter((c) => c.tamano === 200);
      const partidas = [...new Set(c200.flatMap((c) => c.sin_trozo_relevante))];
      const expl = `El mejor hit@5 es **${pct(maxHit)}** y lo consiguen ${r.celdas.filter((c) => c.hit === maxHit).length} de las 15 casillas; el peor, **${pct(minHit)}**. `
        + `Mira los otros dos mapas: con 200 caracteres salen **${c200[0].n_trozos}-${c200[c200.length - 1].n_trozos} trozos** y con 1500 solo **${r.celdas.find((c) => c.tamano === 1500).n_trozos}**, pero cada pregunta enviaría ~${Math.round(r.celdas.find((c) => c.tamano === 1500 && c.solapamiento === 0).tokens_contexto)} tokens al LLM en vez de ~${Math.round(c200[0].tokens_contexto)}. `
        + (partidas.length ? `Con 200 y sin solapamiento hay preguntas imposibles (${partidas.join(', ')}): el corte partió la respuesta, y el **solapamiento** las rescata. ` : '')
        + `La casilla marcada ★ (${mejor.tamano}/${mejor.solapamiento}) es la que elijo: mejor hit@5, desempate por MRR y luego por menos tokens.`;
      return { correcta, explicacion: expl };
    },
  });
}

function elegirMejor(celdas) {
  return [...celdas].sort((x, y) => (y.hit - x.hit) || (y.mrr - x.mrr) || (x.tokens_contexto - y.tokens_contexto))[0];
}

function pintarMapa(cont, r, mejor) {
  vaciar(cont);
  const f = tresFases(cont, ['la grilla de configuraciones', 'por cada casilla: trocear → embeber → buscar 19 preguntas', 'tres mapas: recuperación, vectores y tokens']);
  f.antes.append(h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario(`${TAMANOS.length} tamaños (${TAMANOS.join(', ')}) × ${SOLAPES.length} solapamientos (${SOLAPES.join(', ')}) = ${r.celdas.length} configuraciones. Modelo: **${r.modelo}** · estrategia: **${r.estrategia === 'parrafos' ? 'párrafos sin encabezado' : 'markdown con encabezado'}** · ${r.n_preguntas} preguntas · ${r.busqueda}.`)));
  const det = h('div', { class: 'pila' });
  f.medio.append(h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, 'Haz clic en una casilla de cualquier mapa para ver sus 19 preguntas.'), det);
  const pintarDetalle = (c) => {
    vaciar(det).append(h('div', { class: 'fila', style: { gap: '6px' } }, chip(`${c.tamano} car. · solape ${c.solapamiento}`, 'consulta'), chip(`${c.n_trozos} trozos`, 'vector'), chip(`hit@5 ${pct(c.hit)}`, 'top'), chip(`MRR ${f3(c.mrr)}`, 'top'), chip(`${Math.round(c.tokens_contexto)} tokens (k=4)`, 'llm')),
      h('div', { class: 'tr-puntos-q' }, c.preguntas.map((q) => h('span', {
        class: `tr-punto-q ${q.rango === 1 ? 'r1' : q.hit ? 'r5' : 'mal'}`,
        'data-tip': `${q.id} · ${q.pregunta}\npuesto del trozo correcto: ${q.rango ?? 'ninguno'}${q.existe_trozo_relevante ? '' : '\n✂ ningún trozo contiene la respuesta completa'}`,
      }, q.id.replace('e', '')))));
  };
  pintarDetalle(mejor);
  const hits = r.celdas.map((c) => c.hit);
  const ns = r.celdas.map((c) => c.n_trozos);
  const toks = r.celdas.map((c) => c.tokens_contexto);
  const mapas = h('div', { class: 'tr-mapas' });
  const mapa = (titulo, valor, color, fmt, nota) => {
    const tabla = h('table', { class: 'tr-mapa' });
    tabla.append(h('tr', {}, h('th', {}, 'tamaño ↓ · solape →'), ...SOLAPES.map((s) => h('th', {}, String(s)))));
    for (const t of TAMANOS) {
      tabla.append(h('tr', {}, h('th', {}, String(t)), ...SOLAPES.map((s) => {
        const c = r.celdas.find((x) => x.tamano === t && x.solapamiento === s);
        const td = h('td', {
          style: { background: color(c) }, class: c === mejor ? 'mejor' : '',
          'data-tip': `${t} car. · solape ${s}\nhit@5 ${pct(c.hit)} (${c.aciertos}/${r.n_preguntas}) · MRR ${f3(c.mrr)}\n${c.n_trozos} trozos · ${Math.round(c.tokens_contexto)} tokens de contexto (k=4)${c.sin_trozo_relevante.length ? `\n✂ respuesta partida en: ${c.sin_trozo_relevante.join(', ')}` : ''}`,
        }, `${c === mejor ? '★ ' : ''}${fmt(valor(c))}`);
        td.addEventListener('click', () => pintarDetalle(c));
        return td;
      })));
    }
    return h('div', { class: 'tr-mapa-caja' }, h('div', { class: 'etiqueta' }, titulo), tabla, h('div', { class: 'secundario', style: { fontSize: '11.5px' } }, nota));
  };
  mapas.append(
    mapa('hit@5 (más verde = mejor)', (c) => c.hit, (c) => colorMetrica(c.hit, { min: Math.min(...hits) - 0.05, max: 1 }), (v) => pct(v), 'preguntas con el trozo correcto en el top-5'),
    mapa('nº de trozos (más cian = más vectores)', (c) => c.n_trozos, (c) => colorCantidad(c.n_trozos, Math.min(...ns), Math.max(...ns)), (v) => String(v), 'puntos que guardarías en Qdrant'),
    mapa('tokens de contexto, k=4 (más cian = más)', (c) => c.tokens_contexto, (c) => colorCantidad(c.tokens_contexto, Math.min(...toks), Math.max(...toks)), (v) => String(Math.round(v)), 'tokens medios que leería el LLM por pregunta'));
  f.despues.append(mapas);
  leyenda(f.despues, [{ color: COLORES.top, etiqueta: 'mejor recuperación' }, { color: COLORES.vector, etiqueta: 'más vectores / más tokens (más costo)' }, { color: '#fff', etiqueta: '★ configuración elegida' }]);
  f.despues.append(lectura('busca la casilla verde con poco cian en los otros dos mapas: buena recuperación sin pagar de más'));
  cont.append(profundizar('¿y con otro modelo? ¿y con markdown?', (cuerpo) => {
    cuerpo.append(h('p', {}, conGlosario('Cambia arriba el **modelo** y vuelve a intentarlo: cada modelo tiene su [[tokenizador]], su [[ventana-de-contexto]] y su forma de diluir. all-minilm, por ejemplo, solo lee 256 tokens: los trozos de 1500 caracteres se le recortan (mira el panel 7). nomic-embed-text espera prefijos «search_query: / search_document: » que aquí no ponemos, igual que en el resto del laboratorio.')),
      h('p', {}, conGlosario('Con **MARKDOWN** (por secciones + [[encabezado-contextual|encabezado]]) los tamaños grandes dan casi lo mismo: las secciones de estos documentos miden menos de 600 caracteres, así que a partir de ahí ya no se juntan más. Por eso el mapa queda "plano" en las filas de abajo.')));
  }));
}

// =====================================================================================
// 10 · Torneo de estrategias
// =====================================================================================
export function panelEstrategias(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Torneo de estrategias de troceado', acento: 'consulta',
    queVes: 'Las cinco estrategias del panel 1 con los 6 documentos y las 19 preguntas: cuántos trozos salen, [[hit-rate|hit@3]], [[mrr|MRR]], palabras partidas y cuánto tarda la **ingesta** (trocear + calcular los [[embedding|embeddings]]).',
    ayuda: 'Fijo, párrafos, párrafos con [[solapamiento]], markdown (con [[encabezado-contextual|encabezado]]) y [[chunking-semantico|semántico]]. El tiempo de ingesta se mide **sin caché** (se vuelven a calcular los embeddings cada vez). El semántico tiene que embeber dos veces: primero cada frase (para decidir dónde cortar) y luego cada trozo.',
  });
  rejilla.append(p);
  const op = { tamano: 600, solapamiento: 100, percentil: 25 };
  const ctrl = h('div', { class: 'tr-fila-ctrl' });
  deslizador(ctrl, { etiqueta: 'Tamaño', min: 200, max: 1500, paso: 50, valor: op.tamano, formato: (v) => `${v} car.`, alCambiar: (v) => { op.tamano = v; } });
  deslizador(ctrl, { etiqueta: 'Solapamiento (solo «+ solape» y markdown)', min: 0, max: 300, paso: 10, valor: op.solapamiento, formato: (v) => `${v} car.`, alCambiar: (v) => { op.solapamiento = v; } });
  deslizador(ctrl, { etiqueta: 'Percentil (solo semántico)', min: 5, max: 95, paso: 5, valor: op.percentil, formato: (v) => `p${v}`, alCambiar: (v) => { op.percentil = v; } });
  p.cuerpo.append(ctrl);
  const pred = h('div', { style: { marginTop: '14px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '14px' } });
  p.cuerpo.append(pred, res);
  const NOMBRES = ['Fijo', 'Párrafos', 'Párrafos + solape', 'Markdown', 'Semántico'];
  const CLAVES = ['fijo', 'parrafos', 'solape', 'markdown', 'semantico'];

  prediccionViva(pred, {
    pregunta: '¿Qué estrategia acierta **más preguntas en el top-3** (hit@3)?',
    opciones: NOMBRES,
    textoEspera: 'Troceando con 5 estrategias, embebiendo sin caché y buscando 19 preguntas en cada una…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      if (op.solapamiento >= op.tamano) op.solapamiento = op.tamano - 50;
      p.ponerEstado('vivo');
      const r = await post('/api/trocear_extra/estrategias', { tamano: op.tamano, solapamiento: op.solapamiento, percentil: op.percentil, k: 3 }, { senal: ctx.senal });
      pintarTorneo(res, r);
      p.ponerEstado('5 ESTRATEGIAS MEDIDAS', 'ok');
      const max = Math.max(...r.estrategias.map((e) => e.aciertos));
      const correcta = r.estrategias.map((e, i) => (e.aciertos === max ? CLAVES.indexOf(e.clave) : -1)).filter((i) => i >= 0);
      const lenta = [...r.estrategias].sort((a, b) => b.ms_ingesta - a.ms_ingesta)[0];
      const rapida = [...r.estrategias].sort((a, b) => a.ms_ingesta - b.ms_ingesta)[0];
      const fijo = r.estrategias.find((e) => e.clave === 'fijo');
      const expl = `Máximo: **${max}/${r.n_preguntas}** aciertos (${r.estrategias.filter((e) => e.aciertos === max).map((e) => e.nombre).join(', ')}). `
        + `El MRR desempata: ${r.estrategias.map((e) => `${e.nombre} ${f3(e.mrr)}`).join(' · ')}. `
        + `FIJO partió **${fijo.palabras_partidas}** palabras; las demás no parten ninguna. `
        + `La ingesta más lenta fue **${lenta.nombre}** (${Math.round(lenta.ms_ingesta)} ms) y la más rápida **${rapida.nombre}** (${Math.round(rapida.ms_ingesta)} ms). `
        + 'Con documentos tan cortos y bien escritos todas aciertan casi todo: las diferencias se ven en el MRR, en el costo y en los cortes feos. Con documentos largos y desordenados, las diferencias crecen.';
      return { correcta, explicacion: expl };
    },
  });
}

function pintarTorneo(cont, r) {
  vaciar(cont);
  const f = tresFases(cont, ['los mismos 6 documentos y 19 preguntas', 'cada estrategia: trocear → embeber (sin caché) → buscar', 'la tabla del torneo']);
  f.antes.append(h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario(`Todas compiten con lo mismo: los 6 documentos de Nébula Café, las ${r.n_preguntas} preguntas de evaluacion.json, [[bge-m3]] y k = ${r.k}. Solo cambia **cómo se corta**.`)));
  const maxMs = Math.max(...r.estrategias.map((e) => e.ms_ingesta));
  barras(f.medio, r.estrategias.map((e) => ({
    etiqueta: e.nombre, valor: e.ms_ingesta, color: COLORES.vector,
    detalle: e.ms_frases ? `incluye ${Math.round(e.ms_frases)} ms de embeber frases` : `${e.n_trozos} trozos`,
  })), { max: maxMs, formato: (v) => `${Math.round(v)} ms`, lectura: 'barra más larga = ingesta más cara (trocear + embeddings, sin caché)' });
  const filas = r.estrategias.map((e) => h('tr', { 'data-tip': e.explica },
    h('td', {}, e.nombre), h('td', { class: 'num' }, String(e.n_trozos)), h('td', { class: 'num' }, String(Math.round(e.longitud_media))),
    h('td', { class: 'num', style: { color: COLORES.top } }, `${e.aciertos}/${r.n_preguntas}`), h('td', { class: 'num' }, f3(e.mrr)),
    h('td', { class: 'num', style: { color: e.palabras_partidas ? COLORES.error : null } }, String(e.palabras_partidas)),
    h('td', { class: 'num' }, `${Math.round(e.tokens_contexto)}`), h('td', { class: 'num' }, `${Math.round(e.ms_ingesta)} ms`)));
  f.despues.append(h('div', { class: 'tabla-envoltura' }, h('table', { class: 'tabla' },
    h('thead', {}, h('tr', {}, ...['estrategia', 'trozos', 'media car.', `hit@${r.k}`, 'MRR', 'palabras partidas', 'tokens (k=4)', 'ingesta'].map((t) => h('th', {}, t)))),
    h('tbody', {}, filas))));
  // matriz pregunta × estrategia
  const matriz = h('table', { class: 'tr-matriz' });
  matriz.append(h('tr', {}, h('th', {}, ''), ...r.estrategias.map((e) => h('th', { 'data-tip': e.nombre }, e.clave.slice(0, 4).toUpperCase()))));
  r.preguntas.forEach((q, i) => {
    matriz.append(h('tr', {}, h('th', { 'data-tip': q.pregunta }, q.id), ...r.estrategias.map((e) => {
      const x = e.preguntas[i];
      return h('td', { class: x.rango === 1 ? 'r1' : x.hit ? 'r5' : 'mal', 'data-tip': `${q.id} · ${e.nombre}: puesto ${x.rango ?? 'ninguno'}\n${q.pregunta}` }, x.rango ?? '✖');
    })));
  });
  f.despues.append(h('div', { class: 'etiqueta', style: { marginTop: '10px' } }, 'Puesto del trozo correcto, pregunta por pregunta'), h('div', { class: 'tr-matriz-caja' }, matriz),
    lectura(`verde fuerte = puesto 1 · verde suave = dentro del top-${r.k} · rojo = fuera`));
}
