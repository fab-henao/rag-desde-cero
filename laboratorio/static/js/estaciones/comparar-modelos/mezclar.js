/**
 * Parte 2 · ¿Se pueden mezclar?: 04 mezclar vectores · 05 buscar con el vector equivocado · 06 traducir un espacio a otro.
 */
import { get, post } from '../../api.js';
import { COLORES, cargando, chip, conGlosario, deslizador, h, mostrarError, panel, prediccion, vaciar } from '../../componentes.js';
import {
  antesDespues2, barrasAgrupadas, boton, chipModelo, colorDe, enSimple, fmtMs, fmtSeg, mapaCalor, miles, nombreDe, num, p, pct, profundizar,
  siHaces, tablaSimple,
} from './util.js';

// =====================================================================================
// 04 · ¿Se pueden mezclar?
// =====================================================================================
export function panelMezclar(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: '¿Se pueden mezclar vectores de dos modelos?', acento: 'error',
    queVes: 'Tres intentos de comparar la palabra A de un modelo con la de otro: (1) tal cual, (2) recortando o rellenando con ceros para igualar el largo, (3) dos modelos del **mismo** largo. Al lado, el control: el mismo modelo.',
    ayuda: 'El [[coseno]] solo tiene sentido entre flechas del mismo [[espacio-vectorial]]. Dos modelos son dos espacios distintos aunque tengan el mismo número de dimensiones.',
  });
  rejilla.append(pn);
  const a = h('input', { value: 'perro', 'aria-label': 'Palabra A' });
  const b = h('input', { value: 'gato', 'aria-label': 'Palabra B' });
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  async function calcular() {
    cargando(res, 'Calculando en los 4 modelos…');
    try {
      const r = await post(`${est.API}/mezclar`, { palabra_a: a.value || 'perro', palabra_b: b.value || 'gato' }, { senal: ctx.senal });
      pintar(r);
      return r;
    } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, h('label', { class: 'fila' }, 'A ', a), h('label', { class: 'fila' }, 'B ', b), boton('▶ Probar', calcular, 'btn btn-primario')), res);
  prediccion(zonaPred, {
    pregunta: 'Tienes "perro" con nomic (768 números) y "perro" con bge-m3 (1024). ¿Qué pasa si calculas su coseno?',
    opciones: ['Da ≈ 1: es la misma palabra', 'Da error: los largos no coinciden', 'Da un número cualquiera'],
    correcta: 1,
    alRevelar: () => calcular(),
    explicacion: 'El coseno multiplica posición a posición: con 768 contra 1024 sobran 256 números y la cuenta ni siquiera se puede hacer. Pero lo peligroso viene después: si "arreglas" el largo, la cuenta sale… y el número no significa nada.',
  });

  function pintar(r) {
    vaciar(res);
    const A = r.palabra_a;
    const B = r.palabra_b;
    const pasos = h('div', { class: 'cm-pasos' });
    res.append(pasos);
    if (r.error_dimensiones) {
      pasos.append(h('div', { class: 'cm-paso' }, h('div', { class: 'cm-paso-n' }, '1 · TAL CUAL'),
        h('div', {}, `coseno( nomic("${A}") ${JSON.stringify(r.error_dimensiones.forma_a)} , bge-m3("${A}") ${JSON.stringify(r.error_dimensiones.forma_b)} )`),
        h('div', { class: 'cm-err mono' }, `✖ ${r.error_dimensiones.error || 'sin error'}`),
        h('div', { class: 'secundario' }, 'Es el error que da comun.similitud_coseno (numpy): no se puede multiplicar 768 contra 1024.')));
    }
    if (r.recortar_rellenar) {
      const x = r.recortar_rellenar;
      pasos.append(h('div', { class: 'cm-paso' }, h('div', { class: 'cm-paso-n' }, '2 · "ARREGLAR" EL LARGO'),
        h('div', { class: 'cm-num-grande' },
          h('div', {}, h('b', {}, num(x.recortar_bge_a_768)), h('span', {}, `recortar bge-m3 a 768 y comparar "${A}" con "${A}"`)),
          h('div', {}, h('b', {}, num(x.rellenar_nomic_a_1024)), h('span', {}, `rellenar nomic con 256 ceros y comparar "${A}" con "${A}"`))),
        h('div', { class: 'secundario' }, `Control (mismo modelo): nomic "${A}"·"${B}" = ${num(x.nomic_a_vs_b)} · bge-m3 "${A}"·"${B}" = ${num(x.bge_a_vs_b)}.`)));
    }
    if (r.misma_dimension) {
      const x = r.misma_dimension;
      pasos.append(h('div', { class: 'cm-paso' }, h('div', { class: 'cm-paso-n' }, '3 · MISMO LARGO, OTRO MODELO'),
        h('div', { class: 'cm-num-grande' },
          h('div', {}, h('b', {}, num(x.a_qwen_vs_a_bge)), h('span', {}, `qwen3 recortado a 1024 vs bge-m3 (1024): "${A}" con "${A}"`)),
          h('div', {}, h('b', { style: { color: COLORES.top } }, num(x.a_bge_vs_b_bge)), h('span', {}, `control: bge-m3 "${A}" con bge-m3 "${B}"`))),
        h('div', { class: 'secundario' }, `Mismo largo (1024 y 1024) → no hay error. Pero "${A}" contra "${A}" da ${num(x.a_qwen_vs_a_bge)}, mucho menos que "${A}" contra "${B}" dentro de un mismo modelo (${num(x.a_bge_vs_b_bge)}).`)));
    }
    res.append(antesDespues2(
      `Mismo modelo: "${A}" vs "${A}" = **${num(r.control.a_con_a)}**, "${A}" vs "${B}" = **${num(r.control.a_con_b)}**. Los números tienen sentido.`,
      `Modelos distintos: o hay **error**, o sale un número cerca de 0 que **parece** un resultado y no lo es.`,
      ['DENTRO DE UN MODELO', 'ENTRE MODELOS']));
    res.append(h('div', { class: 'cm-moraleja' }, h('b', {}, 'Moraleja: '), conGlosario('cambiar de modelo = **re-indexar todo**. La pregunta y los trozos tienen que pasar por el MISMO modelo (y con los mismos prefijos). No existe una fórmula exacta para convertir vectores de 768 a 1024.')));
    res.append(enSimple('Cada modelo inventó su propio mapa. Es como comparar coordenadas de un mapa de Santiago con las de un mapa de Lima: los dos tienen "x" e "y", pero el punto (3, 5) no es el mismo lugar.'));
    res.append(profundizar('mapas de calor 20 × 20: dentro de un modelo vs entre modelos', (c) => mapas(c, est)));
  }
}

async function mapas(c, est) {
  c.append(p('20 frases de 5 temas. Cada celda es el coseno entre la frase de la fila y la de la columna. Dentro de un modelo se ven **bloques** de 4×4 (mismo tema) y la diagonal brilla. Entre modelos, la diagonal ("la misma frase") no se distingue.'));
  const zona = h('div');
  c.append(zona);
  cargando(zona, 'Calculando 4 matrices…');
  try {
    const r = await get(`${est.API}/mapas_mezcla`, { senal: est.ctx.senal });
    vaciar(zona);
    const etq = { dentro_bge: 'dentro de bge-m3', dentro_nomic: 'dentro de nomic', entre_nomic_bge768: 'nomic vs bge-m3 recortado a 768', entre_nomic0_bge: 'nomic + 256 ceros vs bge-m3' };
    const rej = h('div', { class: 'cm-rejilla-mapas' });
    zona.append(rej);
    for (const [k, M] of Object.entries(r.matrices)) {
      const caja = h('div');
      rej.append(caja);
      mapaCalor(caja, { matriz: M, filas: r.frases, columnas: r.frases, min: -0.1, max: 1, tam: 220, titulo: etq[k], marcarDiagonal: true });
      const s = r.resumen[k];
      caja.append(h('div', { class: 'secundario cm-mini' }, `diagonal media ${num(s.diagonal_media)} · resto ${num(s.fuera_media)} · aciertos ${s.aciertos}/${s.n}`));
    }
    zona.append(enSimple(`"Aciertos" = cuántas frases encuentran a su gemela como la más parecida. Dentro de un modelo: ${r.resumen.dentro_bge.aciertos}/20. Entre modelos: ${r.resumen.entre_nomic_bge768.aciertos}/20 (al azar se esperaría 1 de 20).`));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

// =====================================================================================
// 05 · Buscar con el vector equivocado (Qdrant real) + vectores con nombre
// =====================================================================================
export function panelOtroEspacio(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'Buscar en Qdrant con el vector equivocado', acento: 'error',
    queVes: 'La colección real **lab_nebula** se indexó con [[bge-m3]] (1024). Aquí buscamos en ella con la pregunta convertida por **cada** modelo. Unos dan error de dimensión; otro no da error… y trae basura (el fallo silencioso).',
    ayuda: '[[qdrant|Qdrant]] solo comprueba el **largo** del vector, no de qué modelo viene. Si el largo coincide, busca igual. Por eso un cambio de modelo mal hecho no "explota": simplemente empieza a responder peor.',
  });
  rejilla.append(pn);
  const entrada = h('input', { class: 'campo-consulta', value: '¿Puedo entrar con mi perro al local de Barrio Italia?', 'aria-label': 'Pregunta' });
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  async function calcular() {
    cargando(res, 'Buscando en lab_nebula con cada modelo…');
    pn.ponerEstado('vivo');
    try {
      const r = await post(`${est.API}/otro_espacio`, { pregunta: entrada.value }, { senal: ctx.senal });
      pintar(r);
      pn.ponerEstado(null);
      return r;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, entrada, boton('▶ Buscar', calcular, 'btn btn-consulta')), res);
  prediccion(zonaPred, {
    pregunta: 'Buscas en lab_nebula (bge-m3, 1024) con el vector de qwen3 recortado a 1024 números. ¿Qué pasa?',
    opciones: ['Error de dimensiones', 'Funciona igual de bien', 'No da error, pero los resultados son malos'],
    correcta: 2,
    alRevelar: () => calcular(),
    explicacion: (_, __, r) => {
      const q = r?.resumen?.['qwen3[:1024] en índice bge-m3'];
      const b = r?.resumen?.['bge-m3 en índice bge-m3'];
      return `Qdrant solo mira el largo: 1024 = 1024, así que busca sin quejarse. Pero el vector viene de otro espacio.${q && b ? ` En las ${b.n} preguntas de evaluación: con bge-m3 el trozo correcto está en el top-5 el **${pct(b.hit5)}** de las veces; con qwen3 recortado, el **${pct(q.hit5)}** (al azar: ${pct(r.azar_hit5)}).` : ''} Es el peor tipo de error: **silencioso**.`;
    },
  });

  function pintar(r) {
    vaciar(res);
    const filas = r.intentos.map((t) => [
      chipModelo(t.modelo, t.etiqueta.includes('[:1024]') ? '[:1024]' : ''),
      `${t.dimensiones} vs ${t.dims_coleccion}`,
      t.error ? h('span', { class: 'cm-err' }, `✖ ${t.error}`)
        : h('ol', { class: 'cm-top' }, t.top.map((x) => h('li', { class: x.correcto ? 'ok' : x.correcto === false ? 'mal' : '' },
          h('b', {}, num(x.score)), ` ${x.fuente} › ${x.seccion}`, x.correcto ? ' ✔' : ''))),
      fmtMs(t.ms),
    ]);
    tablaSimple(res, ['vector de la pregunta', 'largo', 'top-5 que devuelve Qdrant (o el error)', 'tiempo'], filas);
    res.append(h('p', { class: 'lectura' }, conGlosario('✔ verde = el trozo correcto para esta pregunta (si es una de las preguntas de evaluación).')));
    const R = r.resumen;
    tablaSimple(res, ['caso', 'hit@1', 'hit@3', 'hit@5', 'MRR'], Object.entries(R).map(([k, v]) => [k, pct(v.hit1), pct(v.hit3), pct(v.hit5), num(v.mrr)]));
    res.append(siHaces('cambias el modelo de la pregunta y te olvidas de re-indexar (o te olvidas del prefijo `search_query:`)', `no hay ningún error en pantalla, pero el hit@5 cae (mira la tabla: al azar sería ${pct(r.azar_hit5)}). Solo una evaluación como la del panel 07 lo detecta.`));
    res.append(profundizar('la forma correcta de tener dos modelos: vectores con nombre en Qdrant', (c) => named(c, est)));
    res.append(profundizar('¿cuánto tarda re-indexar al cambiar de modelo?', (c) => reindexar(c, est)));
  }
}

async function named(c, est) {
  c.append(p('Qdrant permite guardar **varios vectores por punto**, cada uno con su nombre y su largo: `{"bge": 1024, "nomic": 768}`. Al buscar dices cuál usar (`using="bge"`). Así puedes migrar de modelo sin borrar nada, o comparar los dos.'));
  const zona = h('div');
  const btn = boton('▶ Crear lab_comparar_named y buscar las preguntas de la FAQ', async () => {
    btn.disabled = true;
    cargando(zona, 'Creando la colección y buscando…');
    try {
      const r = await post(`${est.API}/named_vectors`, {}, { senal: est.ctx.senal });
      vaciar(zona);
      zona.append(h('div', { class: 'secundario' }, r.pasos.map((x) => `${x.paso}: ${x.detalle} (${fmtMs(x.ms)})`).join(' · ')));
      tablaSimple(zona, ['pregunta', 'top-3 con "bge"', 'top-3 con "nomic"', 'en común'], r.filas.map((f) => [
        f.pregunta,
        h('ol', { class: 'cm-top' }, f.bge.map((x) => h('li', { class: f.relevantes.includes(x.id) ? 'ok' : '' }, `${num(x.score)} ${x.seccion}`))),
        h('ol', { class: 'cm-top' }, f.nomic.map((x) => h('li', { class: f.relevantes.includes(x.id) ? 'ok' : '' }, `${num(x.score)} ${x.seccion}`))),
        `${f.interseccion.length} de 3`,
      ]));
      zona.append(h('div', { class: 'cm-paso' }, h('div', { class: 'cm-paso-n' }, 'Y si meto un vector de 768 en "bge"…'), h('div', { class: 'cm-err mono' }, `✖ ${r.error_insertar_768_en_bge || 'sin error'}`)));
      zona.append(enSimple('Cada nombre tiene su largo fijo y Qdrant lo vigila. Fíjate en los scores: los de nomic son más altos en general aunque el orden sea parecido; **los puntajes de dos modelos no se comparan entre sí** (lo ves con umbrales en el panel 10).'));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); } finally { btn.disabled = false; }
  }, 'btn btn-chico');
  c.append(btn, zona);
}

function reindexar(c, est) {
  c.append(p('Re-indexar = volver a pasar **todos** los trozos por el modelo nuevo. Usa la velocidad medida en el panel 13 (lotes de 32). Si aún no la mediste, ve al panel 13 y pulsa «Medir».'));
  const zona = h('div');
  c.append(zona);
  est.alVelocidad((v) => {
    vaciar(zona);
    const filas = v.filter((m) => m.lotes?.length).map((m) => {
      const l = m.lotes.find((x) => x.lote === 32) || m.lotes.at(-1);
      const tps = l.textos_por_s;
      return [chipModelo(m.modelo), `${num(tps, 1)} trozos/s`, ...[1e4, 1e5, 1e6].map((n) => fmtSeg(n / tps))];
    });
    tablaSimple(zona, ['modelo', 'velocidad medida', '10.000 trozos', '100.000 trozos', '1.000.000 trozos'], filas);
    zona.append(enSimple('Con un millón de trozos, cambiar de modelo puede ser horas de cálculo. Por eso conviene elegir bien el modelo **antes** y guardar el texto original de cada trozo (sin él, no podrías re-indexar).'));
  });
}

// =====================================================================================
// 06 · ¿Y si "traduzco" un espacio al otro? (mapeo lineal W)
// =====================================================================================
export function panelAlinear(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: '¿Y si traduzco un espacio al otro?',
    queVes: 'Un intento de "convertir" vectores de nomic (768) en vectores de bge-m3 (1024) con una matriz W aprendida de **N frases** que tenemos en los dos modelos. Luego las preguntas (que W nunca vio) se buscan en el índice de bge-m3.',
    ayuda: 'W tiene 768 × 1024 = 786.432 números. Se ajusta con mínimos cuadrados (con un poquito de regularización «ridge» para que no explote con pocos ejemplos): busca la W que mejor lleva nomic(frase) a bge-m3(frase).',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  const control = h('div', { class: 'fila' });
  const desl = deslizador(control, { etiqueta: 'Número de pares para aprender W', min: 10, max: 250, paso: 10, valor: 200, formato: (v) => `${v} frases` });
  desl.el.style.minWidth = '280px';
  async function calcular() {
    cargando(res, 'Aprendiendo W…');
    try {
      const r = await post(`${est.API}/alinear`, { n_pares: desl.valor() }, { senal: ctx.senal });
      pintar(r);
      return r;
    } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  control.append(boton('▶ Aprender W y buscar', calcular, 'btn btn-primario'));
  pn.cuerpo.append(zonaPred, control, res);
  prediccion(zonaPred, {
    pregunta: 'Con 200 frases de ejemplo, ¿la W aprendida deja buscar en el índice de bge-m3 igual de bien que con bge-m3?',
    opciones: ['Sí, igual de bien', 'Mejor que nada, pero peor que re-indexar', 'No sirve para nada'],
    correcta: 1,
    alRevelar: () => calcular(),
    explicacion: (_, __, r) => r?.resultados
      ? `Medido con ${r.n_pares} pares: hit@5 sin mapear (rellenar con ceros) = **${pct(r.resultados.sin_mapear_relleno.hit5)}**, con W = **${pct(r.resultados.con_W.hit5)}**, con bge-m3 de verdad = **${pct(r.resultados.mismo_modelo_bge.hit5)}**. W recupera parte de la relación, pero el coseno entre W·nomic(pregunta) y bge-m3(pregunta) es solo ${num(r.coseno_mapeado_vs_real.media)} en promedio: la traducción es aproximada.`
      : 'Una traducción lineal aprendida con pocos ejemplos recupera algo, nunca todo.',
  });
  function pintar(r) {
    vaciar(res);
    barrasAgrupadas(res, {
      grupos: ['hit@1', 'hit@3', 'hit@5', 'MRR'],
      series: [
        { nombre: 'sin mapear (nomic + ceros)', color: COLORES.error, valores: ['hit1', 'hit3', 'hit5', 'mrr'].map((k) => r.resultados.sin_mapear_relleno[k]) },
        { nombre: `con W (${r.n_pares} pares)`, color: COLORES.consulta, valores: ['hit1', 'hit3', 'hit5', 'mrr'].map((k) => r.resultados.con_W[k]) },
        { nombre: 'bge-m3 de verdad', color: COLORES.top, valores: ['hit1', 'hit3', 'hit5', 'mrr'].map((k) => r.resultados.mismo_modelo_bge[k]) },
      ],
      y: { titulo: 'acierto', max: 1, formato: (v) => `${Math.round(v * 100)}%` }, alto: 240,
    });
    res.append(h('p', { class: 'lectura' }, `W: ${miles(r.parametros_W)} números ajustados en ${fmtMs(r.ms_ajuste)} · coseno W·nomic vs bge-m3 real en las preguntas: media ${num(r.coseno_mapeado_vs_real.media)} (mín ${num(r.coseno_mapeado_vs_real.min)}, máx ${num(r.coseno_mapeado_vs_real.max)}) · al azar hit@5 = ${pct(r.azar_hit5)}`));
    res.append(enSimple('Mueve el deslizador: con pocas frases W apenas aprende; con más, mejora, pero no llega al modelo de verdad. **No existe conversión de 768 a 1024 que conserve el significado exacto**: en la práctica, se re-indexa.'));
    res.append(profundizar('por qué la conversión nunca es perfecta', (c) => {
      c.append(p('Los dos modelos se entrenaron con datos, tokenizadores y objetivos distintos. Lo que uno distingue (por ejemplo, tildes: bge-m3 sí, nomic no) el otro ya lo perdió: ninguna W puede **recuperar** información que nomic nunca guardó. Además W es lineal, y la relación entre los dos espacios no tiene por qué serlo.'));
      c.append(p('Con N < 768 pares hay más incógnitas que ecuaciones (cada par aporta 1024 ecuaciones pero W tiene 786.432 números): sin regularización, W se aprendería de memoria los ejemplos. Por eso se usa *ridge* (λ = 0,01).'));
    }));
  }
}

export { chip, colorDe, nombreDe };
