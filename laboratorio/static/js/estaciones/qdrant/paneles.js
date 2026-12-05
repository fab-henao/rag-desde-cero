/**
 * qdrant/paneles.js — paneles nuevos de la estación #qdrant (submódulo; no es una estación).
 *
 *   07  Si cambias la métrica → pasa esto (Cosine / Dot / Euclid / Manhattan, y vectores escalados)   N3.19 · comp. "Métricas" y "Qué guarda Qdrant"
 *   08  Exacta vs aproximada cuando N crece (1k / 10k / 100k; 1024 vs 768; hnsw_ef)                  N3.10 · comp. "Exacta vs aproximada"
 *   🔎 PROFUNDIZAR
 *   09  Un trozo por documento: group_by                                                            N5.35 · comp. "Diversidad"
 *   10  Buscar por ejemplos: recomendación (positivo / negativo; average_vector vs best_score)         N5.48 · comp. "Recomendación"
 *   11  Actualizar un documento sin dejar basura (3 estrategias)                                     N6.05 · comp. "Actualizar documentos"
 *
 * Endpoints: /api/qdrant_extra/{metricas, metricas/tres_cuatro, escala, grupos, recomendar, actualizar}.
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, antesMedioDespues, cargando, conGlosario, experimento, formatear, h, lectura, leyenda,
  mostrarError, panel, segmentado, vaciar,
} from '../../componentes.js';
import { registroRest } from '../_rest-vista.js';
import {
  API, bloque, codigo, etiquetaColor, f3, lineas, miles, pct, profundizar, tablaTop, verRegistros,
} from './util.js';

const campo = (valor, etiqueta) => h('input', { type: 'text', class: 'campo-consulta qx-campo', value: valor, maxlength: 300, 'aria-label': etiqueta });

async function pedir(p, destino, ruta, cuerpo, ctx, texto) {
  if (destino) cargando(destino, texto || 'Midiendo en vivo…');
  p.ponerEstado('vivo');
  try {
    const r = await post(ruta, cuerpo, { senal: ctx.senal });
    p.ponerEstado(null);
    if (destino) vaciar(destino);
    return r;
  } catch (e) {
    if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); if (destino) mostrarError(destino, e); }
    return null;
  }
}

export function panelesNuevos(rejilla, ctx) {
  panelMetricas(rejilla, ctx);
  panelEscala(rejilla, ctx);
  rejilla.append(h('div', { class: 'qx-zona' },
    h('div', { class: 'qx-zona-titulo' }, '🔎 PROFUNDIZAR · experimentos opcionales (niveles 5 y 6)'),
    h('p', {}, conGlosario('No los necesitas para seguir el curso: el camino principal son los paneles 01–08. Aquí verás cómo pedirle a [[qdrant|Qdrant]] resultados de documentos distintos, cómo buscar "por ejemplos" y cómo actualizar un documento sin dejar trozos viejos.'))));
  panelGrupos(rejilla, ctx);
  panelRecomendar(rejilla, ctx);
  panelActualizar(rejilla, ctx);
}

// ================================================================== 07 · métricas
const FORMULA = {
  cos: 'a·b / (|a|·|b|)  → ángulo',
  dot: 'a·b = Σ aᵢ·bᵢ  → ángulo y largo',
  euc: '√Σ (aᵢ − bᵢ)²  → distancia en línea recta',
  man: 'Σ |aᵢ − bᵢ|  → distancia "por calles"',
};

function columnaMetrica(m, datos, { comparar, escalado } = {}) {
  const arriba = m.sentido === 'mayor';
  const ids = comparar ? comparar.top.map((x) => x.id) : null;
  return h('div', { class: 'qx-metrica' },
    h('div', { class: 'qx-metrica-cab' }, h('b', {}, conGlosario(`[[${m.glosario}|${m.nombre}]]`)), h('span', { class: 'mono secundario' }, m.distancia)),
    h('div', { class: `qx-sentido ${arriba ? 'arriba' : 'abajo'}` }, arriba ? '↑ mayor = más parecido' : '↓ menor = más parecido'),
    h('div', { class: 'mono secundario qx-formula' }, FORMULA[m.clave]),
    h('ol', { class: 'qx-lista-top' }, datos.top.map((x, i) => {
      const cambio = ids && ids[i] !== x.id;
      return h('li', { class: cambio ? 'cambio' : '', 'data-tip': x.texto },
        h('span', { class: 'qx-li-txt' }, x.seccion),
        escalado ? h('span', { class: 'mono secundario qx-factor' }, `×${formatear(x.factor, 2)}`) : null,
        h('span', { class: 'mono qx-li-score' }, formatear(x.score, 3)));
    })),
    h('div', { class: 'secundario qx-verif' }, datos.coincide_numpy ? '✔ numpy da el mismo orden y los mismos scores' : '≈ numpy ordena distinto (empate)'));
}

function panelMetricas(rejilla, ctx) {
  const p = panel({
    numero: 7, titulo: 'Si cambias la métrica → pasa esto', acento: 'consulta', clase: 'col-12',
    queVes: 'Los **mismos 40 vectores** de [[bge-m3]] guardados en 4 [[coleccion|colecciones]] que solo se diferencian en la métrica con la que Qdrant mide el parecido. La misma pregunta, el top-5 de cada una con sus **scores crudos**, y si "más alto" o "más bajo" es mejor.',
    ayuda: 'La métrica se elige al **crear** la colección (`"distance": "Cosine"`) y no se puede cambiar después. Debe coincidir con la del modelo: bge-m3 y nomic se entrenaron con [[coseno]]. Con **Cosine**, Qdrant normaliza cada vector al guardarlo ([[norma]] 1), así que el vector que lees no es el que enviaste. Con vectores de norma 1: Dot = Cosine y Euclid = √(2 − 2·coseno), por eso ordenan igual. Manhattan no depende solo del ángulo y puede cambiar algún puesto.',
  });
  rejilla.append(p);
  const pregunta = campo('¿Tienen leche de avena?', 'Pregunta');
  p.cuerpo.append(h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'pregunta'), pregunta));
  leyenda(p.cuerpo, [
    { color: COLORES.vector, etiqueta: 'los mismos 40 vectores de bge-m3 en las 4 colecciones' },
    { color: COLORES.error, etiqueta: 'puesto que cambió al escalar (07·B)' },
  ]);

  async function normal(res) {
    const r = await pedir(p, res, `${API}/metricas`, { pregunta: pregunta.value.trim() || '¿Tienen leche de avena?', escalar: false }, ctx,
      'Preparando 4 colecciones (la primera vez ~15 s) y buscando…');
    if (!r) return null;
    const amd = antesMedioDespues(res, { etiquetas: ['ANTES · tu pregunta', 'LO DEL MEDIO · 4 colecciones, 4 fórmulas', 'DESPUÉS · 4 top-5'] });
    amd.antes.append(h('p', { class: 'qx-p' }, conGlosario(`"${r.pregunta}" → bge-m3 → un [[vector]] de 1024 números (${r.ms_embed} ms).`)));
    amd.medio.append(h('ul', { class: 'qx-ul' }, r.metricas.map((m) => h('li', {}, h('span', { class: 'mono' }, m.normal.coleccion), ` · ${m.distancia}`))),
      h('p', { class: 'qx-p' }, conGlosario('Mismos vectores, mismos ids. Solo cambia `distance` al crear cada colección.')));
    amd.despues.append(h('div', { class: 'secundario' }, '↓ abajo, a lo ancho'));
    res.append(h('div', { class: 'qx-cuatro' }, r.metricas.map((m) => columnaMetrica(m, m.normal))), verRegistros([r.registro], 'Ver la petición a la colección Euclid'));
    return r;
  }

  experimento(p.cuerpo, {
    siHaces: 'Buscas la pregunta en las 4 colecciones. Los vectores de bge-m3 tienen todos **norma 1** (largo 1).',
    pregunta: '¿Cómo salen los top-5?',
    opciones: ['Cada métrica da un top-5 totalmente distinto', 'Cosine, Dot y Euclid dan el mismo orden; Manhattan puede cambiar algún puesto. Los scores son distintos y en Euclid/Manhattan gana el más bajo', 'Todas dan los mismos números'],
    correcta: 1,
    ejecutar: normal,
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo (mira el error).';
      const ord = (k) => r.metricas.find((m) => m.clave === k).normal.top.map((x) => x.id).join();
      const igual3 = ord('cos') === ord('dot') && ord('cos') === ord('euc');
      const manIgual = ord('cos') === ord('man');
      const c1 = r.metricas[0].normal.top[0].score;
      const e1 = r.metricas[2].normal.top[0].score;
      return `Real: Cosine/Dot/Euclid ${igual3 ? '**ordenan igual**' : 'no ordenan igual'}; Manhattan ${manIgual ? 'también coincide esta vez' : '**cambia algún puesto**'}. Con norma 1, Dot = Cosine (mira: ${f3(c1)} en los dos) y Euclid = √(2 − 2·${f3(c1)}) = ${f3(Math.sqrt(2 - 2 * c1))} (Qdrant dio ${f3(e1)}). Ojo con el **sentido**: en Euclid y Manhattan el primero es el de score **más bajo**. Si mezclas scores de colecciones con métricas distintas, comparas peras con manzanas.`;
    },
  });

  // escalados
  const bEsc = bloque(p.cuerpo, {
    codigo: '07·B', titulo: 'Interruptor: vectores escalados al azar', acento: 'error',
    queVes: 'Copias de las 4 colecciones donde cada vector se multiplicó por un número al azar entre **0,3 y 3** (misma dirección, distinto largo: el factor ×N sale junto a cada resultado). En rojo, los puestos que cambiaron respecto a los vectores originales.',
  });
  let modo = 'normal';
  const zonaEsc = h('div');
  const filaEsc = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'vectores'));
  const segEsc = segmentado(filaEsc, [{ valor: 'normal', texto: 'originales (norma 1)' }, { valor: 'escalado', texto: 'escalados al azar ×0,3–3' }], {
    valor: modo, alCambiar: (v) => { modo = v; if (zonaEsc.dataset.r) pintarEsc(JSON.parse(zonaEsc.dataset.r)); },
  });
  function pintarEsc(r) {
    vaciar(zonaEsc);
    zonaEsc.dataset.r = JSON.stringify(r);
    zonaEsc.append(h('div', { class: 'qx-cuatro' }, r.metricas.map((m) => columnaMetrica(m, m[modo], { comparar: modo === 'escalado' ? m.normal : null, escalado: modo === 'escalado' }))),
      h('div', { class: 'qx-resumen-esc' }, r.metricas.map((m) => h('span', {}, etiquetaColor(`${m.nombre}: ${m.cambia_orden ? `cambia (${m.comunes}/5 en común)` : 'igual'}`, m.cambia_orden ? COLORES.error : COLORES.top)))),
      lectura('cambia el interruptor para ver el antes y el después de cada métrica'));
  }
  async function escalado(res) {
    const r = await pedir(p, res, `${API}/metricas`, { pregunta: pregunta.value.trim() || '¿Tienen leche de avena?', escalar: true }, ctx,
      'Preparando las copias escaladas (la primera vez ~15 s)…');
    if (!r) return null;
    modo = 'escalado';
    segEsc.poner('escalado');
    res.append(h('div', { class: 'secundario' }, '↓ Resultado abajo, con el interruptor.'));
    pintarEsc(r);
    return r;
  }
  experimento(bEsc.cuerpo, {
    siHaces: 'Multiplicas **cada vector** por un número al azar (cambia su largo, no hacia dónde apunta) y repites la búsqueda en las 4 métricas.',
    pregunta: '¿Qué colecciones cambian el orden del top-5?',
    opciones: ['Ninguna: el significado no cambió', 'Solo Cosine queda igual (Qdrant normaliza al guardar); Dot, Euclid y Manhattan cambian', 'Todas cambian'],
    correcta: 1,
    ejecutar: escalado,
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo (mira el error).';
      const dot = r.metricas.find((m) => m.clave === 'dot');
      return `Real: ${r.metricas.map((m) => `${m.nombre} ${m.cambia_orden ? 'cambia' : 'igual'}`).join(' · ')}. Cosine solo mira el **ángulo**: al guardar, Qdrant divide cada vector por su [[norma]], así que el factor desaparece. El [[producto-punto|producto punto]] premia a los vectores largos: el nuevo primero de Dot tiene factor ×${formatear(dot.escalado.top[0].factor, 2)}. Euclid y Manhattan castigan a los que se alejaron. Por eso con un modelo que da vectores sin normalizar hay que normalizar o usar Cosine.`;
    },
  });
  bEsc.cuerpo.append(filaEsc, zonaEsc);

  profundizar(p.cuerpo, '¿Qué guarda Qdrant? El vector `[3, 4]` en una colección Cosine y en una Dot', (c) => {
    const z = h('div');
    const btn = h('button', { class: 'btn btn-primario btn-chico' }, '▶ Insertar [3, 4] y leerlo de vuelta');
    btn.onclick = async () => {
      const r = await pedir(p, z, `${API}/metricas/tres_cuatro`, {}, ctx, 'Creando lab_qdrant_34_cos y lab_qdrant_34_dot…');
      if (!r) return;
      const amd = antesMedioDespues(z, { etiquetas: ['ANTES · lo que envías', 'LO DEL MEDIO · cómo lo guarda', 'DESPUÉS · lo que lees (with_vector)'] });
      amd.antes.append(codigo('PUT …/points\n{"id": 1, "vector": [3, 4]}'), h('p', { class: 'qx-p' }, conGlosario('Largo ([[norma]]) = √(3² + 4²) = **5**.')));
      amd.medio.append(h('p', { class: 'qx-p' }, conGlosario('**Cosine**: lo divide por 5 antes de guardarlo (así luego basta un producto punto). **Dot**: lo guarda tal cual.')));
      amd.despues.append(...r.colecciones.map((c) => h('div', { class: 'qx-cifra' }, h('span', { class: 'mono' }, c.distancia), ' → ', h('b', { class: 'mono' }, JSON.stringify(c.leido)))),
        lectura('Cosine devolvió [0.6, 0.8] = [3/5, 4/5]'));
      z.append(verRegistros(r.colecciones.flatMap((c) => c.registros)));
    };
    c.append(h('div', { class: 'fila' }, btn), z);
  });
}

// ================================================================== 08 · exacta vs HNSW según N
function panelEscala(rejilla, ctx) {
  const p = panel({
    numero: 8, titulo: 'Exacta vs aproximada cuando N crece', acento: 'consulta', clase: 'col-12',
    queVes: 'Colecciones **sintéticas** de 1.000, 10.000 y 100.000 vectores agrupados (como embeddings: hay "temas"), con el grafo [[hnsw|HNSW]] construido. Se lanzan **100 consultas** dos veces: con `exact: true` ([[busqueda-exacta]], compara con todos) y con HNSW ([[ann|aproximada]]). Se mide la [[latencia]] y el [[recall]]@10: cuántos de los 10 verdaderos más cercanos encontró HNSW.',
    ayuda: 'Para que haya grafo incluso con 1.000 vectores, estas colecciones se crean con `indexing_threshold: 1` (por defecto Qdrant no lo construiría por debajo de ~10 MB de vectores por segmento: mira el 🔎 del panel 05). La latencia "dentro de Qdrant" es el campo `time` de cada respuesta; la "total" incluye el viaje HTTP desde el servidor del laboratorio. `hnsw_ef` = cuántos candidatos vigila la búsqueda (por defecto, el mismo valor que `ef_construct` = 100; Qdrant usa al menos k = 10). La de 100.000 × 1024 ocupa ~410 MB de vectores y tarda ~15 s en crearse la primera vez.',
  });
  rejilla.append(p);
  let dims = 1024;
  let ef = null;
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'dimensiones'));
  segmentado(fila, [{ valor: '1024', texto: '1024 (bge-m3)' }, { valor: '768', texto: '768 (nomic)' }], { valor: '1024', alCambiar: (v) => { dims = +v; } });
  fila.append(h('span', { class: 'etiqueta' }, 'hnsw_ef'));
  segmentado(fila, [{ valor: '', texto: 'por defecto' }, { valor: '64', texto: '64' }, { valor: '16', texto: '16' }, { valor: '4', texto: '4' }], { valor: '', alCambiar: (v) => { ef = v ? +v : null; } });
  const btn = h('button', { class: 'btn btn-consulta btn-chico' }, '▶ Medir 1k → 10k → 100k');
  fila.append(btn);
  const zona = h('div');
  const series = {};

  function clave(d, e) { return `${d}·ef ${e ?? 'def'}`; }

  function pintar() {
    vaciar(zona);
    const claves = Object.keys(series);
    if (!claves.length) return;
    const tonos = [1, 0.6, 0.4, 0.25];
    const lat = [];
    const rec = [];
    claves.forEach((k, i) => {
      const s = series[k];
      lat.push({ nombre: `exacta · ${k}`, color: alfa(COLORES.error, tonos[i % 4]), puntos: s.map((r) => ({ x: r.n, y: r.exacta.ms_servidor_media })) });
      lat.push({ nombre: `HNSW · ${k}`, color: alfa(COLORES.top, tonos[i % 4]), puntos: s.map((r) => ({ x: r.n, y: r.hnsw.ms_servidor_media })), discontinua: false });
      rec.push({ nombre: `HNSW · ${k}`, color: alfa(COLORES.top, tonos[i % 4]), puntos: s.map((r) => ({ x: r.n, y: r.recall10 * 100 })) });
    });
    const grid = h('div', { class: 'qx-dos' });
    zona.append(grid);
    const g1 = h('div');
    const g2 = h('div');
    grid.append(g1, g2);
    lineas(g1, { series: lat, ejeX: 'vectores en la colección (escala log)', ejeY: 'ms por consulta (dentro de Qdrant)', logX: true, marcasX: [1000, 10000, 100000], formatoX: (v) => (v >= 1000 ? `${v / 1000}k` : String(v)), formatoY: (v) => v.toFixed(1), lectura: 'más abajo = más rápido · rojo = exacta, verde = HNSW' });
    lineas(g2, { series: rec, ejeX: 'vectores en la colección (escala log)', ejeY: 'recall@10 (%)', logX: true, minY: 0, maxY: 100, marcasX: [1000, 10000, 100000], formatoX: (v) => (v >= 1000 ? `${v / 1000}k` : String(v)), formatoY: (v) => `${v.toFixed(0)}`, lectura: 'la exacta siempre es 100 %; HNSW se queda cerca (o cae si bajas hnsw_ef)' });
    const todas = claves.flatMap((k) => series[k].map((r) => ({ k, ...r })));
    zona.append(h('table', { class: 'tabla qx-mini' },
      h('thead', {}, h('tr', {}, ...['serie', 'N', 'MB de vectores', 'exacta ms (Qdrant / total)', 'HNSW ms (Qdrant / total)', 'recall@10', 'peor consulta'].map((t) => h('th', { class: 'num' }, t)))),
      h('tbody', {}, todas.map((r) => h('tr', {}, h('td', { class: 'num' }, r.k), h('td', { class: 'num' }, miles(r.n)), h('td', { class: 'num' }, String(r.mb_vectores)),
        h('td', { class: 'num' }, `${r.exacta.ms_servidor_media.toFixed(2)} / ${r.exacta.ms_media.toFixed(2)}`),
        h('td', { class: 'num' }, `${r.hnsw.ms_servidor_media.toFixed(2)} / ${r.hnsw.ms_media.toFixed(2)}`),
        h('td', { class: 'num' }, pct(r.recall10, 1)), h('td', { class: 'num' }, pct(r.recall_min)))))));
    const u = todas[todas.length - 1];
    if (u?.registros) zona.append(verRegistros(u.registros, 'Ver una consulta exacta y una HNSW (la última medición)'));
  }

  async function medir(destino) {
    btn.disabled = true;
    const k = clave(dims, ef);
    series[k] = [];
    const resultados = [];
    try {
      for (const n of [1000, 10000, 100000]) {
        cargando(destino, n === 100000 ? 'N = 100.000: si es la primera vez, subo 410 MB y espero al grafo (~15 s)…' : `N = ${miles(n)}: construyendo y midiendo 100 consultas…`);
        p.ponerEstado('vivo');
        const r = await post(`${API}/escala`, { n, dims, hnsw_ef: ef }, { senal: ctx.senal });
        series[k].push(r);
        resultados.push(r);
        pintar();
      }
      p.ponerEstado(null);
      vaciar(destino);
      return resultados;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(destino, e); }
      return resultados.length ? resultados : null;
    } finally { btn.disabled = false; }
  }
  const progreso = h('div');
  btn.onclick = () => medir(progreso);

  experimento(p.cuerpo, {
    siHaces: 'Comparas `exact: true` contra HNSW con **1.000** y con **100.000** vectores de 1024 dimensiones (100 consultas cada vez).',
    pregunta: '¿Qué ves?',
    opciones: ['HNSW siempre es muchísimo más rápido', 'Con 1.000 da casi igual; con 100.000 la exacta tarda varias veces más y HNSW casi no sube (con recall cercano al 100 %)', 'La exacta siempre es más rápida porque no usa el grafo'],
    correcta: 1,
    ejecutar: (res) => { res.append(h('div', { class: 'secundario' }, '↓ Las gráficas de abajo se van llenando.')); return medir(progreso); },
    explicacion: (_e, _a, rs) => {
      if (!rs?.length) return 'No pude medirlo (mira el error).';
      const a = rs[0];
      const c = rs[rs.length - 1];
      return `Real (dentro de Qdrant): con ${miles(a.n)} vectores, exacta ${a.exacta.ms_servidor_media.toFixed(2)} ms vs HNSW ${a.hnsw.ms_servidor_media.toFixed(2)} ms; con ${miles(c.n)}, exacta **${c.exacta.ms_servidor_media.toFixed(2)} ms** vs HNSW **${c.hnsw.ms_servidor_media.toFixed(2)} ms** (×${(c.exacta.ms_servidor_media / c.hnsw.ms_servidor_media).toFixed(1)}), con recall@10 = ${pct(c.recall10, 1)}. La exacta crece con N (compara con todos); HNSW crece muy despacio (salta por el grafo). Con pocos vectores no compensa: por eso Qdrant ni construye el grafo por debajo del umbral. Baja \`hnsw_ef\` a 16 o 4 y repite: va un poco más rápido y el recall cae.`;
    },
  });
  p.cuerpo.append(fila, progreso, zona);
}

// ================================================================== 09 · group_by
function panelGrupos(rejilla, ctx) {
  const p = panel({
    numero: 9, titulo: 'Un trozo por documento: group_by', clase: 'col-6',
    queVes: 'Una pregunta amplia sobre **lab_nebula**. A la izquierda, el [[top-k|top-5]] normal; a la derecha, la petición `query/groups` con `group_by: "fuente"` y `group_size: 1`: el mejor trozo de **cada** documento. Se cuentan las fuentes distintas.',
  });
  rejilla.append(p);
  const pregunta = campo('¿Qué puedo tomar si no quiero lácteos?', 'Pregunta');
  p.cuerpo.append(h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'pregunta'), pregunta));
  async function correr(res) {
    const r = await pedir(p, res, `${API}/grupos`, { pregunta: pregunta.value.trim() || '¿Qué puedo tomar si no quiero lácteos?' }, ctx);
    if (!r) return null;
    const amd = antesMedioDespues(res, { etiquetas: ['ANTES · top-5 normal', 'LO DEL MEDIO · la petición', 'DESPUÉS · un trozo por fuente'] });
    amd.antes.append(tablaTop(r.normal), lectura(`${r.fuentes_normal} fuente(s) distinta(s)`));
    amd.medio.append(codigo('POST …/points/query/groups\n{"query": [...1024],\n "group_by": "fuente",\n "group_size": 1,\n "limit": 5}'));
    amd.despues.append(tablaTop(r.grupos, { marcar: () => 'top' }), lectura(`${r.fuentes_grupos} fuente(s) distinta(s)`));
    res.append(verRegistros(r.registros), h('button', { class: 'btn btn-chico btn-consulta', style: { marginTop: '8px' }, onclick: () => correr(res) }, '↻ Repetir con la pregunta de arriba'));
    return r;
  }
  experimento(p.cuerpo, {
    siHaces: 'Haces una pregunta amplia y comparas el top-5 normal con `group_by: "fuente"`.',
    pregunta: '¿Cuántos documentos distintos aparecen en cada uno?',
    opciones: ['Los mismos en los dos', 'El top-5 normal puede venir casi entero de un documento; con group_by sale uno por fuente', 'group_by devuelve menos resultados'],
    correcta: 1,
    ejecutar: correr,
    explicacion: (_e, _a, r) => (r
      ? `Real: top-5 normal con **${r.fuentes_normal}** fuente(s); con group_by, **${r.fuentes_grupos}**. Los trozos de un mismo documento se parecen entre sí, así que suelen ocupar todo el top. group_by da **diversidad**: útil para preguntas amplias, aunque puede meter trozos poco relevantes (mira sus scores bajos).`
      : 'No pude medirlo.'),
  });
}

// ================================================================== 10 · recomendación
function panelRecomendar(rejilla, ctx) {
  const p = panel({
    numero: 10, titulo: 'Buscar por ejemplos: recomendación', clase: 'col-6',
    queVes: 'En vez de una pregunta, das **ejemplos**: uno positivo ("quiero algo como esto") y uno negativo ("pero no como esto"). Qdrant los combina con `recommend` ([[recomendacion]]). Se compara con buscar solo el positivo y con las dos estrategias: `average_vector` y `best_score`.',
  });
  rejilla.append(p);
  const pos = campo('latte de avena', 'Ejemplo positivo');
  const neg = campo('café negro', 'Ejemplo negativo');
  p.cuerpo.append(h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta', style: { color: COLORES.top } }, '＋ como'), pos, h('span', { class: 'etiqueta', style: { color: COLORES.error } }, '－ no como'), neg));
  async function correr(res) {
    const r = await pedir(p, res, `${API}/recomendar`, { positivo: pos.value.trim() || 'latte de avena', negativo: neg.value.trim() || 'café negro' }, ctx);
    if (!r) return null;
    const base = r.solo_positivo.map((x) => x.id);
    const marcar = (x) => (base.includes(x.id) ? null : 'consulta');
    const amd = antesMedioDespues(res, { etiquetas: ['ANTES · solo el positivo', 'LO DEL MEDIO · combinar ejemplos', 'DESPUÉS · con el negativo'] });
    amd.antes.append(tablaTop(r.solo_positivo));
    amd.medio.append(codigo(`{"query": {"recommend": {\n  "positive": [v("${r.positivo}")],\n  "negative": [v("${r.negativo}")],\n  "strategy": "average_vector"}}}`),
      h('p', { class: 'qx-p' }, conGlosario(`**average_vector** busca con un solo vector: 2·positivo − negativo. ${r.average_igual_a_manual ? '✔ Comprobado: buscar con 2·pos − neg da exactamente el mismo top-5 y scores.' : '≈ (la comprobación manual no coincidió del todo)'} **best_score** puntúa a cada candidato por su mejor parecido con un positivo y lo castiga si se parece más a un negativo.`)));
    const dos = h('div', { class: 'qx-dos' },
      h('div', {}, h('div', { class: 'etiqueta' }, 'AVERAGE_VECTOR'), tablaTop(r.average_vector, { marcar })),
      h('div', {}, h('div', { class: 'etiqueta' }, 'BEST_SCORE'), tablaTop(r.best_score, { marcar })));
    amd.despues.append(dos, lectura('en ámbar, los que no estaban en el top-5 de solo el positivo'));
    res.append(verRegistros(r.registros));
    return r;
  }
  experimento(p.cuerpo, {
    siHaces: 'Pides "como **latte de avena**" pero "no como **café negro**".',
    pregunta: '¿Qué cambia respecto a buscar solo "latte de avena"?',
    opciones: ['Nada: el negativo se ignora', 'Se van del top los trozos de café clásico y suben otros; los scores ya no son cosenos de 0 a 1 comparables', 'Solo devuelve trozos que no mencionan café'],
    correcta: 1,
    ejecutar: correr,
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo.';
      const fuera = r.solo_positivo.filter((x) => !r.average_vector.some((y) => y.id === x.id)).map((x) => x.seccion);
      return `Real: con el negativo salieron del top ${fuera.length ? fuera.map((s) => `"${s}"`).join(', ') : 'ningún trozo'}. Es aritmética de [[vector|vectores]]: average_vector = 2·(latte de avena) − (café negro), que empuja la búsqueda lejos de "café negro". Los scores bajan (${f3(r.average_vector[0].score)} frente a ${f3(r.solo_positivo[0].score)}) porque el vector combinado ya no se parece tanto a ningún texto real.`;
    },
  });
}

// ================================================================== 11 · actualizar documentos
function columnaEstrategia(r) {
  const d = r.despues;
  return h('div', { class: 'qx-estrategia' },
    h('div', { class: 'qx-metrica-cab' }, h('b', {}, r.titulo)),
    h('div', { class: 'qx-cifra' }, 'puntos: ', h('b', {}, `${r.antes.puntos} → ${d.puntos}`)),
    h('div', { class: 'qx-cifra' }, 'trozos de la versión vieja: ', h('b', { style: { color: d.version1.length ? COLORES.error : COLORES.top } }, String(d.version1.length)),
      d.version1.length ? h('div', { class: 'secundario qx-seccion' }, d.version1.join(' · ')) : null),
    h('div', { class: 'qx-cifra' }, etiquetaColor(d.precio_viejo_en_top5 ? '✖ $3.900 (viejo) en el top-5' : '✔ el precio viejo no sale', d.precio_viejo_en_top5 ? COLORES.error : COLORES.top)),
    tablaTop(d.top, {
      marcar: (x) => (x.precio_viejo ? 'error' : x.precio_nuevo ? 'top' : null),
      extra: [{ titulo: 'v', valor: (x) => String(x.version) }],
    }));
}

function panelActualizar(rejilla, ctx) {
  const p = panel({
    numero: 11, titulo: 'Actualizar un documento sin dejar basura', acento: 'error', clase: 'col-12',
    queVes: 'La carta (**menu.md**) cambia: el Café Aurora sube de **$3.900 a $4.200** y se eliminan las secciones "Comida" y "Alérgenos" (8 → 6 [[chunk|trozos]]). Se indexa la versión 1 y se aplica la versión 2 con tres estrategias, cada una en su colección `lab_qdrant_actualizar_*`. Luego se pregunta "¿Cuánto cuesta el Café Aurora?".',
    ayuda: 'Con [[id-estable|ids estables]] (uuid5 de `fuente::sección::n`, como `comun.indexar`) un upsert sobrescribe los trozos que siguen existiendo, pero los de secciones que desaparecieron se quedan como **[[trozo-huerfano|huérfanos]]**. Con ids al azar (uuid4) cada reindexado duplica todo. El patrón correcto: borrar por [[filtro]] `fuente = menu.md` y luego hacer upsert de la versión nueva. (Si un archivo se elimina del todo, basta el borrado por filtro.)',
  });
  rejilla.append(p);
  const zona = h('div', { class: 'qx-tres' });
  async function correr(res) {
    cargando(res, 'Probando las 3 estrategias…');
    p.ponerEstado('vivo');
    const rs = [];
    try {
      for (const estrategia of ['solo_anadir', 'upsert_sin_borrar', 'borrar_y_upsert']) {
        rs.push(await post(`${API}/actualizar`, { estrategia }, { senal: ctx.senal }));
      }
      p.ponerEstado(null);
      vaciar(res);
      const r0 = rs[0];
      const amd = antesMedioDespues(res, { etiquetas: ['ANTES · versión 1 indexada', 'LO DEL MEDIO · el cambio', 'DESPUÉS · tres estrategias'] });
      amd.antes.append(h('div', { class: 'qx-cifra' }, h('b', {}, `${r0.trozos_v1} trozos`), ' de menu.md · versión 1'),
        tablaTop(r0.antes.top, { marcar: (x) => (x.precio_viejo ? 'consulta' : null) }), lectura('top-5 de "¿Cuánto cuesta el Café Aurora?" antes del cambio'));
      amd.medio.append(h('ul', { class: 'qx-ul' }, h('li', {}, r0.cambio), h('li', {}, `secciones eliminadas: ${r0.secciones_quitadas.join(', ')}`), h('li', {}, `${r0.trozos_v1} → ${r0.trozos_v2} trozos`)),
        h('details', { class: 'qd-detalles' }, h('summary', {}, 'Ver el borrado por filtro (estrategia 3)'), registroRest(rs[2].registros[0], { compacto: true })));
      amd.despues.append(h('div', { class: 'secundario' }, '↓ abajo, las tres lado a lado'));
      vaciar(zona).append(...rs.map(columnaEstrategia));
      res.append(zona, leyenda(h('div'), [{ color: COLORES.error, etiqueta: 'trozo con el precio viejo ($3.900)' }, { color: COLORES.top, etiqueta: 'trozo con el precio nuevo ($4.200)' }]));
      return rs;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(res, e); }
      return null;
    }
  }
  experimento(p.cuerpo, {
    siHaces: 'Aplicas la versión 2 de la carta de tres formas: (1) solo añadir los trozos nuevos, (2) upsert con ids estables sin borrar nada, (3) borrar todo lo de `fuente = menu.md` y hacer upsert.',
    pregunta: '¿Qué estrategia deja la colección limpia?',
    opciones: ['Las tres: Qdrant reemplaza lo viejo solo', 'Solo la 3: la 1 duplica (y el precio viejo sigue saliendo) y la 2 deja huérfanos los trozos de las secciones eliminadas', 'La 2 ya basta: el upsert con id estable lo arregla todo'],
    correcta: 1,
    ejecutar: correr,
    explicacion: (_e, _a, rs) => {
      if (!rs) return 'No pude medirlo.';
      const [a, b2, c] = rs;
      return `Real: (1) ${a.antes.puntos} → **${a.despues.puntos}** puntos, ${a.despues.version1.length} trozos viejos y el precio viejo ${a.despues.precio_viejo_en_top5 ? '**sale en el top-5**' : 'no sale'}. (2) ${b2.antes.puntos} → **${b2.despues.puntos}** puntos (¡no bajó!): ${b2.despues.version1.length} [[trozo-huerfano|huérfanos]] (${b2.despues.version1.join(', ')}) contados con \`scroll\` filtrando \`version = 1\`. (3) ${c.antes.puntos} → **${c.despues.puntos}**, 0 viejos. Borrar por fuente y luego hacer upsert es el único camino limpio.`;
    },
  });
}
