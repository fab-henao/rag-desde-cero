/**
 * Parte 1 · Conocer los modelos: 01 ficha lado a lado · 02 la misma frase en 4 modelos · 03 tokenizadores.
 */
import { get, post } from '../../api.js';
import { COLORES, alfa, cargando, chip, conGlosario, dispersion, h, mostrarError, panel, prediccion, vaciar } from '../../componentes.js';
import {
  barcodesAlineados, boton, chipModelo, colorDe, enSimple, fmtBytes, fmtMs, mapaCalor, miles, nombreDe, num, p, profundizar,
  siHaces, tablaSimple,
} from './util.js';

const ORIGEN = {
  ollama: () => h('span', { class: 'cm-origen ollama', 'data-tip': 'Leído en vivo de Ollama (/api/show, /api/tags o /api/ps)' }, '⚙ Ollama'),
  autor: () => h('span', { class: 'cm-origen autor', 'data-tip': 'No está en el archivo del modelo: viene de la ficha publicada por su autor. En esta estación lo comprobamos midiendo.' }, '📄 autor'),
  medido: () => h('span', { class: 'cm-origen medido', 'data-tip': 'Medido ahora con una llamada real' }, '⏱ medido'),
};

// =====================================================================================
// 01 · Ficha lado a lado
// =====================================================================================
export function panelFicha(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'Ficha de cada modelo, lado a lado',
    queVes: 'Los 4 modelos de [[embedding|embeddings]] en columnas. Cada fila dice de dónde sale: **⚙ Ollama** (leído del archivo del modelo), **⏱ medido** (una llamada real) o **📄 autor** (lo que publica quien lo entrenó).',
    ayuda: 'Ollama guarda en cada modelo un bloque de metadatos (formato GGUF). `/api/show` lo devuelve: `embedding_length` = largo del vector, `context_length` = máximo de [[token|tokens]] que puede leer, `parameter_count` = [[parametros|parámetros]], `quantization_level` = con cuántos bits se guardan los pesos ([[cuantizacion|cuantización]]), `pooling_type` = cómo se juntan los vectores de cada token en uno solo.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const zona = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, zona);
  let ficha = null;

  prediccion(zonaPred, {
    pregunta: 'bge-m3 entrega vectores de 1024 números y nomic de 768 (1,33 veces más). ¿Cuántas veces más grande crees que es el ARCHIVO del modelo bge-m3?',
    opciones: ['1,33 veces, lo mismo que sus vectores', 'Unas 4 veces: el archivo depende de los parámetros, no del largo del vector', 'Son iguales'],
    correcta: 1,
    alRevelar: async () => { ficha = await est.ficha(); pintar(); return ficha; },
    explicacion: (_, __, f) => {
      const b = f?.embedders?.find((x) => x.id === 'bge-m3');
      const n = f?.embedders?.find((x) => x.id === 'nomic-embed-text');
      if (!b?.instalado || !n?.instalado) return 'El tamaño del archivo depende de cuántos parámetros (pesos) tiene la red y con cuántos bits se guarda cada uno, no del largo del vector que entrega.';
      return `Medido: bge-m3 pesa **${fmtBytes(b.disco_bytes)}** y nomic **${fmtBytes(n.disco_bytes)}** → **${(b.disco_bytes / n.disco_bytes).toFixed(1)} veces**. bge-m3 tiene ${miles(b.parametros)} [[parametros|parámetros]] y nomic ${miles(n.parametros)}. El largo del vector es solo el tamaño de la **última capa**: un modelo enorme puede dar vectores cortos y al revés.`;
    },
  });
  const btn = boton('▶ Ver la ficha sin predecir', async () => { ficha = await est.ficha().catch((e) => { mostrarError(zona, e); return null; }); if (ficha) pintar(); }, 'btn btn-chico btn-fantasma');
  zona.append(btn);

  function pintar() {
    vaciar(zona);
    const E = ficha.embedders;
    const filas = [
      ['Largo del vector (dimensiones)', ORIGEN.ollama(), (m) => m.dimensiones ? h('b', { style: { color: colorDe(m.id) } }, String(m.dimensiones)) : '—'],
      ['Bytes por vector (float32 = d × 4)', ORIGEN.ollama(), (m) => m.dimensiones ? `${miles(m.dimensiones * 4)} B` : '—'],
      ['Tamaño del archivo en disco', ORIGEN.ollama(), (m) => fmtBytes(m.disco_bytes)],
      ['Parámetros (pesos de la red)', ORIGEN.ollama(), (m) => m.parametros ? `${miles(m.parametros)} (${m.parametros_txt})` : m.parametros_txt || '—'],
      ['Cuantización de los pesos', ORIGEN.ollama(), (m) => m.cuantizacion || '—'],
      ['Contexto máximo del modelo (tokens)', ORIGEN.ollama(), (m) => m.contexto_modelo ? miles(m.contexto_modelo) : '—'],
      ['num_ctx configurado por Ollama', ORIGEN.ollama(), (m) => m.num_ctx ? miles(m.num_ctx) : 'por defecto'],
      ['Capas · cabezas de atención', ORIGEN.ollama(), (m) => `${m.capas ?? '—'} · ${m.cabezas_atencion ?? '—'}`],
      ['Cómo junta los tokens (pooling)', ORIGEN.ollama(), (m) => m.pooling || '—'],
      ['Tokenizador · vocabulario', ORIGEN.ollama(), (m) => `${m.tokenizador || '—'} · ${m.vocabulario ? miles(m.vocabulario) : '—'} piezas`],
      ['Licencia', ORIGEN.ollama(), (m) => m.licencia || '—'],
      ['Cargado ahora en memoria', ORIGEN.ollama(), (m) => m.memoria_cargado_bytes ? `${fmtBytes(m.memoria_cargado_bytes)} (VRAM ${fmtBytes(m.vram_cargado_bytes)})` : 'no cargado'],
      ['Idiomas', ORIGEN.autor(), (m) => m.idiomas],
      ['¿Se puede recortar (Matryoshka)?', ORIGEN.autor(), (m) => m.matryoshka],
      ['¿Necesita prefijos?', ORIGEN.autor(), (m) => m.prefijos],
      ['Mayúsculas y tildes', ORIGEN.autor(), (m) => m.mayusculas],
      ['De dónde viene', ORIGEN.autor(), (m) => m.origen],
    ];
    const tabla = h('table', { class: 'tabla cm-tabla cm-ficha' },
      h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', {}, 'origen'), E.map((m) => h('th', { style: { color: colorDe(m.id) } }, nombreDe(m.id))))),
      h('tbody', {},
        filas.map(([t, o, f]) => h('tr', {}, h('td', { class: 'cm-ficha-etq' }, t), h('td', {}, o),
          E.map((m) => h('td', {}, m.instalado ? f(m) : (t.startsWith('Largo') ? h('span', { class: 'cm-falta' }, `No instalado → ${m.como_arreglar}`) : '—'))))),
        h('tr', { class: 'cm-fila-medida' }, h('td', { class: 'cm-ficha-etq' }, 'Largo REAL del vector (embed de «hola»)'), h('td', {}, ORIGEN.medido()),
          E.map((m) => h('td', { 'data-medido': m.id }, m.instalado ? '—' : '')))));
    const btnEmbed = boton('▶ Hacer un embed real con cada modelo', async () => {
      btnEmbed.disabled = true;
      pn.ponerEstado('vivo');
      try {
        const r = await post(`${est.API}/embed_todos`, { texto: 'hola' }, { senal: ctx.senal });
        for (const m of r.modelos) {
          const td = tabla.querySelector(`[data-medido="${CSS.escape(m.modelo)}"]`);
          if (td) { vaciar(td).append(h('b', { style: { color: colorDe(m.modelo) } }, `${m.dimensiones} números`), h('br'), h('span', { class: 'secundario' }, `${fmtMs(m.ms)} · ${m.tokens} tokens · norma ${num(m.norma, 4)}`)); }
        }
        pn.ponerEstado('MEDIDO', 'ok');
      } catch (e) { if (e.name !== 'AbortError') pn.ponerEstado('ERROR', 'error'); } finally { btnEmbed.disabled = false; }
    }, 'btn btn-primario');
    zona.append(h('div', { class: 'tabla-envoltura' }, tabla), h('div', { class: 'fila' }, btnEmbed,
      h('span', { class: 'secundario' }, `RAM de tu PC: ${fmtBytes(ficha.ram_pc?.total_bytes)} · ficha leída en ${fmtMs(ficha.ms)}`)));
    for (const f of ficha.faltan || []) zona.append(h('div', { class: 'caja-aviso' }, `Falta ${f.modelo}. Descárgalo en una terminal con: `, h('code', {}, f.como_arreglar), ' — mientras tanto, la estación sigue con los demás.'));
    zona.append(enSimple('El **largo del vector** (384, 768, 1024, 2560) es una decisión de diseño de cada modelo: es el ancho de su última capa. No se puede cambiar después sin [[fine-tuning|reentrenar]]. El **tamaño del archivo** depende de los [[parametros|parámetros]] y de la [[cuantizacion|cuantización]] de los pesos: qwen3-embedding tiene 4.000 millones de parámetros guardados con ~4,5 bits (Q4_K_M); bge-m3, 567 millones en 16 bits (F16).'));
    zona.append(siHaces('eliges un modelo con vectores más largos', 'cada trozo ocupa más memoria en la base vectorial (d × 4 bytes en float32) y cada comparación hace más multiplicaciones; la calidad depende del entrenamiento, no del largo (lo mides en la parte 3).'));
    zona.append(profundizar('¿De dónde sale cada fila? y los dos LLM', (c) => {
      c.append(p('**⚙ Ollama**: `/api/show` devuelve `model_info` (metadatos GGUF). Las claves usadas: `<arquitectura>.embedding_length`, `.context_length`, `.block_count` (capas), `.attention.head_count`, `.pooling_type` (1 = media de todos los tokens, 2 = token [CLS], 3 = último token), `general.parameter_count`, `general.license`, y `tokenizer.ggml.tokens` (el vocabulario completo, del que contamos las piezas). El tamaño en disco viene de `/api/tags` y la memoria cargada de `/api/ps`.'));
      c.append(p('**Contexto**: `context_length` es lo que el modelo aguanta por diseño; `num_ctx` es lo que Ollama le reserva al cargarlo. Si un texto tiene más tokens, Ollama lo **corta** sin avisar (lo ves en el panel 11 · textos largos).'));
      c.append(p('**📄 autor**: los idiomas de entrenamiento, si se entrenó con Matryoshka o qué prefijos espera no están en el archivo: hay que leer la ficha del autor (Hugging Face). Por eso esta estación los **pone a prueba**: idiomas en el panel 09, prefijos en el 08, Matryoshka en el 17.'));
      c.append(p('**Cuantización de los pesos (no de los vectores)**: Q4_K_M guarda cada peso con ~4,5 bits; F16 con 16. Comparar el MISMO modelo en Q4/Q8/F16 requiere descargar esas variantes (otras etiquetas del modelo en la librería de Ollama); aquí solo puedes comparar los que ya tienes. Los vectores de salida siempre llegan en float32, se cuantice como se cuantice el modelo.'));
      const L = ficha.llms.filter((m) => m.instalado);
      if (L.length) {
        c.append(h('div', { class: 'etiqueta' }, 'Los dos LLM (generadores) del curso'));
        tablaSimple(c, ['', ...L.map((m) => nombreDe(m.id))], [
          ['Dimensión interna (embedding_length)', ...L.map((m) => String(m.dimensiones))],
          ['Parámetros', ...L.map((m) => `${miles(m.parametros)} (${m.parametros_txt})`)],
          ['Cuantización', ...L.map((m) => m.cuantizacion)],
          ['Disco', ...L.map((m) => fmtBytes(m.disco_bytes))],
          ['Contexto máximo', ...L.map((m) => miles(m.contexto_modelo))],
          ['Vocabulario', ...L.map((m) => `${miles(m.vocabulario)} (${m.tokenizador})`)],
          ['Capacidades', ...L.map((m) => (m.capacidades || []).join(', '))],
          ['Cargado ahora', ...L.map((m) => (m.memoria_cargado_bytes ? `${fmtBytes(m.memoria_cargado_bytes)} (VRAM ${fmtBytes(m.vram_cargado_bytes)})` : 'no'))],
        ]);
        c.append(p('Un LLM también tiene "vectores" internos (2560 en gemma3, 4096 en llama3.1), pero no está entrenado para que el [[coseno]] mida parecido de significado. En el panel 02 puedes probar a pedirle un embedding.'));
      }
    }));
  }
}

// =====================================================================================
// 02 · La misma frase en 4 modelos
// =====================================================================================
export function panelMismaFrase(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'La misma frase en 4 modelos',
    queVes: 'La misma frase convertida en [[vector|vectores]] por cada modelo, dibujados con **la misma escala**: cada rayita es una [[dimension|dimensión]] y ocupa el mismo ancho en todos. Por eso el de 384 es corto y el de 2560 llena la fila.',
    ayuda: 'Rayita hacia arriba (cian) = número positivo; hacia abajo (naranja) = negativo. La altura usa la misma escala vertical en las 4 filas. Pasa el ratón para ver dimensión y valor.',
  });
  rejilla.append(pn);
  const entrada = h('input', { class: 'campo-consulta', value: 'El perro ladra en el parque.', 'aria-label': 'Frase a convertir' });
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  let ultimo = null;
  async function calcular() {
    cargando(res, 'Convirtiendo la frase con cada modelo…');
    pn.ponerEstado('vivo');
    try {
      const r = await post(`${est.API}/embed_todos`, { texto: entrada.value || 'hola' }, { senal: ctx.senal });
      ultimo = r;
      pintar(r);
      pn.ponerEstado(null);
      return r;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, entrada, boton('▶ Convertir', calcular, 'btn btn-primario')), res);
  prediccion(zonaPred, {
    pregunta: 'Para la MISMA frase, ¿la dimensión 0 de bge-m3 y la dimensión 0 de nomic tendrán valores parecidos?',
    opciones: ['Sí, es la misma frase', 'No: cada modelo usa la posición 0 para algo distinto', 'Las dos valdrán 0'],
    correcta: 1,
    alRevelar: () => calcular(),
    explicacion: (_, __, r) => {
      const b = r?.modelos?.find((m) => m.modelo === 'bge-m3');
      const n = r?.modelos?.find((m) => m.modelo === 'nomic-embed-text');
      const dato = b && n ? ` Mira: dimensión 0 → bge-m3 = **${num(b.primeros10[0], 4)}**, nomic = **${num(n.primeros10[0], 4)}**.` : '';
      return `Cada modelo aprendió su propio "idioma" de números al entrenarse. Nadie le dijo qué significa cada posición: la dimensión 0 de uno no tiene relación con la dimensión 0 del otro (ni siquiera tienen el mismo largo).${dato} Comparar posición a posición entre modelos es como comparar la letra 3 de una palabra en español con la letra 3 de su traducción al japonés.`;
    },
  });

  function pintar(r) {
    vaciar(res);
    barcodesAlineados(res, r.modelos.map((m) => ({ nombre: nombreDe(m.modelo), color: colorDe(m.modelo), vector: m.vector })), { altoFila: 50 });
    res.append(h('p', { class: 'lectura' }, conGlosario('misma escala horizontal (1 rayita = 1 dimensión) y vertical. Más largo = más números que guardar y comparar; **no** "más significado".')));
    tablaSimple(res, ['modelo', 'forma (shape)', 'bytes (nbytes float32)', 'norma', 'mín · máx', '10 primeros números', 'tiempo', 'tokens'], r.modelos.map((m) => [
      chipModelo(m.modelo), h('code', {}, m.forma), miles(m.nbytes_float32), num(m.norma, 4), `${num(m.min)} · ${num(m.max)}`,
      h('span', { class: 'mono cm-diez' }, m.primeros10.map((x) => x.toFixed(3)).join('  ')), fmtMs(m.ms), String(m.tokens ?? '—'),
    ]));
    for (const f of r.faltan || []) res.append(h('div', { class: 'caja-aviso' }, `Falta ${f.modelo}: `, h('code', {}, f.como_arreglar)));
    res.append(enSimple('Todos tienen **norma 1** (Ollama los entrega [[normalizar|normalizados]]): son flechas del mismo largo apuntando en direcciones distintas, cada una en su propio espacio. Por eso con más dimensiones los números individuales son **más chicos** (la "energía" 1 se reparte entre más posiciones).'));
    res.append(profundizar('una dimensión suelta no significa nada (bge-m3 vs nomic)', (c) => dimensionSuelta(c, est)));
    res.append(profundizar('¿y si uso un LLM como embedder? (gemma3, llama3.1)', (c) => llmEmbedder(c, est)));
  }
}

async function dimensionSuelta(c, est) {
  c.append(p('20 frases de 5 temas. A la izquierda, cada frase como un punto usando **solo 2** de sus dimensiones (la 0 y la 37). A la derecha, la matriz de [[coseno|cosenos]] usando **todas**. Si una dimensión suelta "significara" un tema, los colores se agruparían en el plano.'));
  const zona = h('div');
  c.append(zona);
  cargando(zona, 'Calculando…');
  try {
    const r = await get(`${est.API}/dimension_suelta?d1=0&d2=37`, { senal: est.ctx.senal });
    vaciar(zona);
    const temas = [...new Set(r.temas)];
    const coloresTema = ['#5b8def', '#ff8a4c', '#b5e04a', '#ff7eb6', '#3cc9a8'];
    for (const [m, d] of Object.entries(r.modelos)) {
      const fila = h('div', { class: 'cm-dos-col' });
      zona.append(h('div', { class: 'etiqueta' }, `${nombreDe(m)} · ${r.frases.length} frases`), fila);
      const izq = h('div');
      const der = h('div');
      fila.append(izq, der);
      dispersion(izq, d.puntos.map((pt, i) => ({ id: String(i), x: pt[0], y: pt[1], color: coloresTema[temas.indexOf(r.temas[i])], etiqueta: r.frases[i] })), {
        alto: 260, ejes: { x: `dimensión ${d.d1}`, y: `dimensión ${d.d2}` }, cuadrantes: false, alPasar: (pt) => pt.etiqueta,
      });
      izq.append(h('p', { class: 'lectura' }, `vecino más cercano del mismo tema usando 2 dimensiones: ${Math.round(d.vecino_mismo_tema_2d * 100)} % (al azar ≈ ${Math.round(r.azar * 100)} %)`));
      mapaCalor(der, { matriz: d.matriz, filas: r.frases, columnas: r.frases, tam: 260, titulo: 'coseno con TODAS las dimensiones' });
      der.append(h('p', { class: 'lectura' }, `vecino más cercano del mismo tema con todo el vector: ${Math.round(d.vecino_mismo_tema_completo * 100)} %`));
    }
    zona.append(h('div', { class: 'leyenda' }, temas.map((t, i) => h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra circulo', style: { background: coloresTema[i] } }), t))));
    zona.append(enSimple('El significado está **repartido** entre todas las dimensiones a la vez (como un color mezclado con muchos pigmentos). Por eso el coseno usa el vector completo y por eso no puedes "leer" una dimensión.'));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

async function llmEmbedder(c, est) {
  c.append(p('Un [[llm|LLM]] también convierte el texto en vectores internos (2560 números en gemma3:4b, 4096 en llama3.1:8b). ¿Sirven para buscar? Primero: ¿Ollama siquiera te los da?'));
  const zona = h('div');
  const btn = boton('▶ Pedir un embedding a gemma3:4b y llama3.1:8b', async () => {
    btn.disabled = true;
    cargando(zona, 'Preguntando a Ollama…');
    try {
      const r = await post(`${est.API}/embed_todos`, { texto: 'El perro ladra en el parque.', incluir_llm: true }, { senal: est.ctx.senal });
      vaciar(zona);
      tablaSimple(zona, ['modelo', 'resultado', 'tiempo'], r.llm_como_embedder.map((x) => [chipModelo(x.modelo),
        x.error ? h('span', { class: 'cm-err' }, `✖ ${x.error}`) : `✔ ${x.dimensiones} dimensiones, norma ${num(x.norma)}`, fmtMs(x.ms)]));
      zona.append(enSimple(r.llm_como_embedder.some((x) => x.error)
        ? 'Tu Ollama **rechaza** pedirle embeddings a un modelo de chat: solo los modelos con la capacidad «embedding» (mírala en la ficha) pueden hacerlo. Y aunque se pudiera, un LLM se entrena para **predecir la siguiente palabra**, no para que dos frases parecidas den flechas parecidas: sus cosenos suelen salir todos altos y parecidos, y buscan peor que un embedder dedicado de 300 MB.'
        : 'Ollama devolvió un vector, pero un LLM se entrena para predecir la siguiente palabra, no para que el coseno mida parecido: compáralo en el panel 07 antes de usarlo.'));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); } finally { btn.disabled = false; }
  }, 'btn btn-chico');
  c.append(btn, zona);
}

// =====================================================================================
// 03 · Tokenizadores lado a lado
// =====================================================================================
export function panelTokens(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'La misma frase, cortada por cada tokenizador',
    queVes: 'Antes de calcular el vector, cada modelo corta el texto en [[token|tokens]] con su propio [[tokenizador]]. Cada ficha de color es una pieza. A la derecha: cuántas piezas contamos nosotros y cuántas dice Ollama que procesó (`prompt_eval_count`, incluye las marcas de inicio/fin).',
    ayuda: 'Los tokenizadores se reconstruyen con el vocabulario que trae el propio archivo del modelo (bge-m3 usa su tokenizer.json real). «✔ coincide» compara nuestro conteo + marcas especiales con el número que da Ollama.',
  });
  rejilla.append(pn);
  const entrada = h('input', { class: 'campo-consulta', value: 'La máquina muestra el código E-47, ¿qué significa? El Café Aurora cuesta $3.900.', 'aria-label': 'Frase a tokenizar' });
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  async function calcular() {
    cargando(res, 'Tokenizando con 6 modelos (la primera vez se carga cada vocabulario)…');
    pn.ponerEstado('vivo');
    try {
      const r = await post(`${est.API}/tokens`, { texto: entrada.value || 'hola' }, { senal: ctx.senal });
      pintar(r);
      pn.ponerEstado(null);
      return r;
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred, h('div', { class: 'fila' }, entrada, boton('▶ Tokenizar', calcular, 'btn btn-primario')), res);
  prediccion(zonaPred, {
    pregunta: '¿Todos los modelos cortan la misma frase en la misma cantidad de tokens?',
    opciones: ['Sí, un token es una palabra', 'No: cada uno tiene su vocabulario y corta distinto', 'Solo cambia entre embedders y LLM'],
    correcta: 1,
    alRevelar: () => calcular(),
    explicacion: (_, __, r) => {
      if (!r?.modelos?.length) return 'Cada modelo trae su propio vocabulario de piezas.';
      const orden = [...r.modelos].sort((a, b) => a.n_piezas - b.n_piezas);
      return `Con esta frase: **${nombreDe(orden[0].modelo)}** usa ${orden[0].n_piezas} piezas y **${nombreDe(orden.at(-1).modelo)}** ${orden.at(-1).n_piezas}. Un vocabulario grande y multilingüe (bge-m3: 250.002 piezas) tiene palabras enteras en español; uno chico pensado para inglés (nomic, all-minilm: 30.522) parte "máquina" en trocitos y además le **quita la tilde**.`;
    },
  });

  function pintar(r) {
    vaciar(res);
    const paleta = ['#1d3b5c', '#4a2a1a', '#2f4416', '#4a1f36', '#163f37', '#40381b'];
    for (const m of r.modelos) {
      const piezas = h('div', { class: 'cm-piezas' }, m.piezas.map((pz, i) => h('span', {
        class: 'cm-pieza', style: { background: paleta[i % paleta.length] },
        'data-tip': `pieza ${i + 1}: «${pz.crudo}» · id ${pz.id ?? '—'}`,
      }, pz.texto.replace(/ /g, '␣') || pz.crudo)));
      res.append(h('div', { class: 'cm-tok-fila' },
        h('div', { class: 'cm-tok-cab' }, chipModelo(m.modelo), h('span', { class: 'chip' }, m.tipo === 'llm' ? 'LLM' : 'embedder'),
          h('span', { class: 'secundario' }, `${m.vocabulario ? miles(m.vocabulario) : '—'} piezas en el vocabulario · ${m.metodo}`)),
        piezas,
        h('div', { class: 'cm-tok-num' },
          h('span', {}, h('b', {}, String(m.n_piezas)), ' piezas'),
          h('span', {}, `Ollama: ${m.n_ollama ?? '—'} (con ${m.especiales.join(' ') || 'sin especiales'})`),
          m.coincide ? chip('✔ coincide', 'top') : chip('≈ no coincide', 'consulta'),
          h('span', {}, `${num(m.car_por_token, 2)} caracteres/token`))));
      if (m.aviso) res.append(h('div', { class: 'caja-aviso' }, m.aviso));
    }
    res.append(enSimple('Más tokens = el texto "pesa" más: se llena antes la [[ventana-de-contexto]] (y se corta) y tarda más. Pocos caracteres por token = el modelo no conoce bien ese idioma y lo arma con trocitos.'));
    res.append(siHaces('escribes "Café" en nomic o all-minilm', 'su tokenizador lo pasa a "cafe" (minúsculas y sin tilde) antes de calcular: para ellos "café", "Cafe" y "CAFÉ" son **exactamente** el mismo texto (lo compruebas en el panel 11).'));
    res.append(profundizar('caracteres por token en cada documento', (c) => tokDocs(c, est)));
    res.append(profundizar('WordPiece, SentencePiece y BPE: tres formas de cortar', (c) => {
      c.append(p('**WordPiece** (all-minilm, nomic; vocabulario de 30.522): parte primero en palabras y luego busca la pieza más larga del vocabulario; las continuaciones llevan `##` (en el archivo GGUF se guardan al revés: el inicio de palabra lleva `▁`). Es *uncased*: pasa todo a minúsculas y quita tildes.'));
      c.append(p('**SentencePiece Unigram** (bge-m3, 250.002 piezas): trata el espacio como un carácter más (`▁`) y elige la partición más probable. Entrenado en 100+ idiomas: tiene "máquina" o "significa" enteras.'));
      c.append(p('**BPE de bytes** (qwen3, llama3.1) y **SentencePiece BPE** (gemma3): empiezan desde bytes o letras y fusionan los pares más frecuentes (`merges`). Nunca hay "palabra desconocida": lo raro se arma con bytes. Por eso "Nébula" sale en 3–4 trocitos.'));
      c.append(p('El tokenizador **no se puede cambiar** sin reentrenar: es parte del modelo, igual que el largo del vector.'));
    }));
  }
}

async function tokDocs(c, est) {
  const zona = h('div');
  c.append(p('Contado párrafo a párrafo con Ollama (prompt_eval_count menos las marcas especiales), para que ningún párrafo pase de los 256 tokens que aguanta all-minilm.'), zona);
  cargando(zona, 'Contando…');
  try {
    const r = await get(`${est.API}/tokens_documentos`, { senal: est.ctx.senal });
    vaciar(zona);
    const ms = Object.keys(r.documentos[0]?.modelos || {});
    tablaSimple(zona, ['documento', 'caracteres', ...ms.map((m) => `${nombreDe(m)} (tokens · car/token)`)], r.documentos.map((d) => [
      d.fuente, miles(d.caracteres), ...ms.map((m) => `${miles(d.modelos[m].tokens)} · ${num(d.modelos[m].car_por_token, 2)}`),
    ]));
    zona.append(enSimple('Con el mismo texto, el modelo con menos caracteres por token "gasta" más tokens: su límite de contexto se alcanza antes y cada texto tarda más en procesarse.'));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

export { ORIGEN, alfa, COLORES };
