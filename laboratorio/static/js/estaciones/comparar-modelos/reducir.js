/**
 * Parte 5 · Vectores más baratos: 17 recortar dimensiones (Matryoshka) · 18 cuantización.
 */
import { get } from '../../api.js';
import { COLORES, cargando, chip, conGlosario, h, mostrarError, panel, prediccion, segmentado, vaciar } from '../../componentes.js';
import {
  antesDespues2, barcodesAlineados, boton, chipModelo, colorDe, dispersionSimple, enSimple, fmtBytes, graficoLineas, miles, nombreDe, num, p, pct,
  profundizar, siHaces, tablaSimple,
} from './util.js';

const MET = [
  { valor: 'mrr', texto: 'MRR' }, { valor: 'hit1', texto: 'hit@1' }, { valor: 'hit3', texto: 'hit@3' },
  { valor: 'recall10', texto: 'recall@10', tip: '¿Cuántos de los 10 primeros del vector completo siguen en el top-10?' },
];

// =====================================================================================
// 17 · Recortar dimensiones (Matryoshka)
// =====================================================================================
export function panelMatryoshka(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Recortar dimensiones (Matryoshka)',
    queVes: 'Nos quedamos solo con los **primeros k números** de cada vector (2560 → 2048 → … → 32) y volvemos a buscar. La curva muestra cuánto empeora cada modelo. A la derecha del gráfico está el vector completo.',
    ayuda: '**Matryoshka** (muñecas rusas, Kusupati et al., 2022): una forma de entrenar para que los primeros 64, 128, 256… números formen por sí solos un buen embedding, como muñecas una dentro de otra. **Renormalizar** = volver a dejar el vector recortado con largo 1. Con [[coseno]] da igual (el coseno ya divide por los largos); con [[producto-punto]] sin renormalizar, los trozos con más "energía" en las primeras posiciones ganan injustamente.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  let datos = null;
  async function cargar() {
    if (datos) { pintar(); return datos; }
    cargando(res, 'Recortando y evaluando…');
    try { datos = await get(`${est.API}/matryoshka`, { senal: est.ctx.senal }); pintar(); return datos; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, boton('▶ Ver sin predecir', cargar, 'btn btn-chico btn-fantasma'), res);
  prediccion(zonaPred, {
    pregunta: 'Si recortas bge-m3 de 1024 a 256 números (la cuarta parte), ¿qué pasa con su MRR?',
    opciones: ['Cae a la cuarta parte', 'Cae un poco', 'No cambia nada'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: (_, __, d) => {
      const c = d?.modelos?.['bge-m3']?.curva;
      const f = (k) => c?.find((x) => x.dims === k)?.renorm;
      const q = d?.modelos?.['qwen3-embedding:4b']?.curva;
      const g = (k) => q?.find((x) => x.dims === k)?.renorm;
      return c ? `bge-m3: MRR **${num(f(1024).mrr)}** con 1024 → **${num(f(256).mrr)}** con 256 → **${num(f(64).mrr)}** con 64. ${g(256) ? `qwen3 (entrenado con Matryoshka): ${num(g(2560).mrr)} con 2560 → ${num(g(256).mrr)} con 256 → ${num(g(64).mrr)} con 64.` : ''} El significado está repartido en todo el vector, así que recortar quita información… pero no en proporción: con ¼ de los números se conserva bastante.` : '';
    },
  });
  let met = 'mrr';
  let modo = 'renorm';
  function pintar() {
    vaciar(res);
    const ctrl = h('div', { class: 'fila' });
    const zg = h('div', { class: 'pila' });
    res.append(ctrl, zg);
    segmentado(ctrl, MET, { valor: met, alCambiar: (v) => { met = v; dib(); } });
    segmentado(ctrl, [{ valor: 'renorm', texto: 'RENORMALIZADO (= coseno)' }, { valor: 'sin_renorm', texto: 'SIN RENORMALIZAR (producto punto)' }], { valor: modo, alCambiar: (v) => { modo = v; dib(); } });
    function dib() {
      vaciar(zg);
      const ms = Object.keys(datos.modelos);
      graficoLineas(zg, {
        series: ms.map((m) => ({ nombre: `${nombreDe(m)}${datos.modelos[m].matryoshka_documentado.startsWith('Sí') ? ' (Matryoshka)' : ''}`, color: colorDe(m),
          puntos: datos.modelos[m].curva.map((c) => ({ x: c.dims, y: c[modo][met] })) })),
        x: { titulo: 'dimensiones que conservas (escala log)', log: true, ticks: [32, 64, 128, 256, 512, 1024, 2560], formato: (v) => String(v) },
        y: { titulo: MET.find((x) => x.valor === met).texto, min: 0, max: 1, formato: (v) => (met === 'mrr' ? v.toFixed(2) : `${Math.round(v * 100)}%`) }, alto: 280,
      });
      graficoLineas(zg, {
        series: [{ nombre: 'MB por millón de vectores (float32)', color: COLORES.consulta, puntos: [32, 64, 128, 256, 512, 768, 1024, 2560].map((k) => ({ x: k, y: k * 4 })) }],
        x: { titulo: 'dimensiones', log: true, ticks: [32, 64, 128, 256, 512, 1024, 2560] }, y: { titulo: 'MB por millón', formato: (v) => `${v}` }, alto: 160,
      });
      zg.append(h('p', { class: 'lectura' }, 'Cada dimensión menos = 4 MB menos por millón de vectores. Recortar de 1024 a 256 ahorra 3 GB por millón.'));
    }
    dib();
    const b = datos.modelos['bge-m3'];
    const q = datos.modelos['qwen3-embedding:4b'];
    if (b) {
      res.append(h('div', { class: 'etiqueta' }, 'La norma (largo) de un trozo recortado, antes de renormalizar'));
      const dimsTabla = b.normas_ejemplo.map((x) => x.dims);
      tablaSimple(res, ['dimensiones', ...dimsTabla.map(String)], [
        ['bge-m3', ...b.normas_ejemplo.map((x) => num(x.norma))],
        ...(q ? [['qwen3', ...dimsTabla.map((d) => num(q.normas_ejemplo.find((x) => x.dims === d)?.norma))]] : []),
        ['√(k / d) si la energía estuviera repartida pareja (bge-m3)', ...dimsTabla.map((d) => num(Math.sqrt(d / b.dims)))],
      ]);
      res.append(antesDespues2(`Recortado a 256: norma **${num(b.normas_ejemplo.find((x) => x.dims === 256)?.norma)}** (ya no mide 1). Con producto punto, un trozo con más "energía" al principio gana sin merecerlo.`,
        'Renormalizado: se divide por esa norma → largo 1 otra vez. Con coseno es automático. Es lo que hace Ollama con `dimensions: 256`.', ['RECORTADO', 'RENORMALIZADO']));
    }
    const chk = Object.entries(datos.modelos).map(([m, d]) => [chipModelo(m), d.ollama_dimensions?.error || `${d.ollama_dimensions.dims_devueltas} números, norma ${num(d.ollama_dimensions.norma)}, diferencia con recortar+renormalizar a mano: ${Number(d.ollama_dimensions.dif_max_vs_recortar_y_renormalizar).toExponential(1)}`, d.matryoshka_documentado]);
    tablaSimple(res, ['modelo', 'Ollama con `dimensions: 256`', 'Matryoshka según el autor'], chk);
    res.append(enSimple('Recortar SIEMPRE se puede (Ollama lo hace con `dimensions`), pero solo los modelos **entrenados con Matryoshka** (qwen3, nomic v1.5) están pensados para eso: en ellos las primeras posiciones forman un embedding útil por sí solas. En bge-m3 (no entrenado así) también funciona hasta cierto punto, porque el significado está repartido, pero cae antes. Compara las curvas de 128 y 64.'));
    res.append(siHaces('recortas sin renormalizar y usas producto punto (Qdrant `Dot`)', 'el ranking empeora más que con coseno: cambia el botón a SIN RENORMALIZAR y mira la curva. Con distancia coseno en Qdrant no pasa (normaliza solo).'));
    res.append(profundizar('¿las primeras dimensiones tienen "más energía" en un modelo Matryoshka?', (c) => {
      c.append(p('Uno pensaría que sí. Mira la tabla de normas: en qwen3 la norma de los primeros k números es casi √(k/2560), lo mismo que si la energía estuviera **repartida pareja**. Matryoshka no amontona los números grandes al principio: entrena con una pérdida que exige que el prefijo recortado (y renormalizado) **ordene bien** por sí solo. Lo importante es la dirección del prefijo, no su tamaño.'));
      c.append(p('Por eso en un modelo no entrenado así el recorte también "funciona": cualquier subconjunto de dimensiones es una proyección del vector (como mirar la sombra de un objeto 3D en 2D). Pierde detalle, pero no se vuelve aleatorio.'));
    }));
    res.append(profundizar('recortar vs PCA vs proyección aleatoria (bge-m3)', (c) => reducirTabla(c, est)));
  }
}

async function reducirTabla(c, est) {
  c.append(p('Tres maneras de pasar de 1024 a menos números: **recortar** (quedarse con los primeros), **PCA** (las direcciones donde más varían NUESTROS textos; hay que "ajustarla" con datos) y **proyección aleatoria** (multiplicar por una matriz al azar, que conserva distancias en promedio).'));
  const zona = h('div');
  c.append(zona);
  cargando(zona, 'Calculando…');
  try {
    const r = await get(`${est.API}/reducir`, { senal: est.ctx.senal });
    vaciar(zona);
    const fila = (x) => (x.error ? x.error : `MRR ${num(x.mrr)} · hit@3 ${pct(x.hit3)} · recall@10 ${pct(x.recall10)}`);
    tablaSimple(zona, ['dims', 'bytes', 'recortar', 'PCA ajustada', 'proyección aleatoria', 'nomic recortado (referencia)'], r.filas.map((f) => [String(f.dims), String(f.bytes), fila(f.truncar),
      f.pca.error ? f.pca.error : `${fila(f.pca)} · conserva ${pct(f.pca.varianza_conservada)} de la varianza`, fila(f.aleatoria),
      f.nomic_truncado ? `MRR ${num(f.nomic_truncado.mrr)} · hit@3 ${pct(f.nomic_truncado.hit3)}` : '—']));
    zona.append(p(`Completo (1024): MRR ${num(r.completo.mrr)}. PCA ajustada con ${r.textos_pca} textos del corpus (frases y trozos de los documentos, no las preguntas).`));
    zona.append(enSimple('PCA gana porque se adapta a TUS textos: busca las direcciones donde realmente hay diferencias. El costo: hay que ajustarla con datos y aplicarla a cada pregunta; si cambian mucho los documentos, hay que reajustar. Con pocos textos no puede sacar más componentes que textos.'));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

// =====================================================================================
// 18 · Cuantización de los vectores
// =====================================================================================
export function panelCuantizacion(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Cuantización: guardar cada número con menos bits',
    queVes: 'El mismo vector guardado con distinta precisión: float64 (8 bytes por número), float32 (4, lo normal), float16 (2), int8 (1) y **binario** (1 bit: solo el signo). Medimos cuánta memoria ahorra, cuánto cambian los cosenos y si la búsqueda empeora.',
    ayuda: '**int8 escalar**: se mira el rango de valores (cuantiles 0,5 % y 99,5 %) y se reparte en 256 escalones. **Binario**: 1 si el número es positivo, 0 si no; se compara contando bits distintos (distancia de Hamming). **Rescore**: se buscan más candidatos con la versión barata (×2, ×4 = oversampling) y se reordenan con los vectores originales guardados en disco. **PQ** (Product Quantization): parte el vector en M trozos y guarda solo el número del "centroide" más cercano de cada trozo. Es lo que hace Qdrant, aquí simulado con numpy.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  let datos = null;
  async function cargar() {
    if (datos) { pintar(); return datos; }
    cargando(res, 'Cuantizando los 4 modelos (la primera vez entrena PQ: ~30 s)…');
    try { datos = await get(`${est.API}/cuantizacion?detalle=bge-m3`, { senal: est.ctx.senal }); pintar(); return datos; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, boton('▶ Ver sin predecir', cargar, 'btn btn-chico btn-fantasma'), res);
  prediccion(zonaPred, {
    pregunta: 'Si guardas cada número de bge-m3 con UN solo bit (solo su signo: 32 veces menos memoria), ¿qué pasa con la búsqueda?',
    opciones: ['Se rompe por completo', 'Empeora un poco, y con rescore vuelve casi a lo mismo', 'Queda exactamente igual'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: (_, __, d) => {
      const f = d?.modelos?.['bge-m3']?.filas;
      const g = (n) => f?.find((x) => x.nombre.startsWith(n));
      return f ? `bge-m3: float32 MRR **${num(g('float32').mrr)}** (4.096 B) → binario **${num(g('binaria (signo').mrr)}** (128 B) → binario + rescore ×2 **${num(g('binaria + rescore ×2').mrr)}**. Con 1024 bits, el patrón de signos ya "dibuja" bastante bien la dirección de la flecha; el rescore arregla el orden fino.` : '';
    },
  });
  let sel = 'bge-m3';
  function pintar() {
    vaciar(res);
    const ctrl = h('div', { class: 'fila' });
    const zt = h('div', { class: 'pila' });
    res.append(ctrl, zt);
    segmentado(ctrl, Object.keys(datos.modelos).map((m) => ({ valor: m, texto: `${nombreDe(m)} (${datos.modelos[m].dims})` })), { valor: sel, alCambiar: (v) => { sel = v; tabla(); } });
    function tabla() {
      vaciar(zt);
      const d = datos.modelos[sel];
      const base = d.filas.find((x) => x.nombre.startsWith('float32'));
      tablaSimple(zt, ['formato', 'bytes por vector', 'ahorro', 'hit@1', 'hit@3', 'MRR', 'recall@10 vs float32', 'top-5 que cambian', 'cambio máx. del coseno'], d.filas.map((f) => [
        f.nombre, miles(f.bytes), f.bytes === base.bytes ? '—' : f.bytes > base.bytes ? `×${(f.bytes / base.bytes).toFixed(0)} más` : `÷${(base.bytes / f.bytes).toFixed(0)}`,
        pct(f.hit1), pct(f.hit3), num(f.mrr), pct(f.recall10), `${f.cambios_top5} de ${base ? 19 : '—'}`,
        f.dif_coseno_max !== undefined ? Number(f.dif_coseno_max).toExponential(1) : '—']));
      zt.append(h('p', { class: 'lectura' }, datos.nota));
    }
    tabla();
    const det = datos.modelos[datos.detalle];
    if (det?.vector_ejemplo) {
      const v = det.vector_ejemplo;
      res.append(h('div', { class: 'etiqueta' }, `El mismo vector antes y después (primeros 48 números de un trozo, ${nombreDe(datos.detalle)})`));
      const maxAbs = Math.max(...v.float32.map(Math.abs));
      barcodesAlineados(res, [
        { nombre: 'float32', color: '#5b8def', vector: v.float32 },
        { nombre: 'float16', color: '#3cc9a8', vector: v.float16 },
        { nombre: 'int8 → vuelta', color: '#f5b43c', vector: v.int8_vuelta },
        { nombre: 'binario (signo)', color: '#ff7eb6', vector: v.binaria.map((b) => (b ? maxAbs * 0.6 : -maxAbs * 0.6)) },
      ], { altoFila: 40, escala: maxAbs });
      tablaSimple(res, ['posición', ...v.float32.slice(0, 8).map((_, i) => String(i))], [
        ['float32', ...v.float32.slice(0, 8).map((x) => x.toFixed(5))],
        ['float16', ...v.float16.slice(0, 8).map((x) => x.toFixed(5))],
        ['int8 (código guardado)', ...v.int8_codigo.slice(0, 8).map(String)],
        ['int8 → de vuelta', ...v.int8_vuelta.slice(0, 8).map((x) => x.toFixed(5))],
        ['binario (bit)', ...v.binaria.slice(0, 8).map(String)],
      ]);
      const pts = (aprox, color) => det.dispersion.real.map((x, i) => ({ x, y: det.dispersion[aprox][i], color, radio: 2, tip: `real ${x} · aprox ${det.dispersion[aprox][i]}` }));
      const dos = h('div', { class: 'cm-dos-col' });
      res.append(h('div', { class: 'etiqueta' }, `Coseno real vs aproximado (todas las parejas pregunta × trozo, ${nombreDe(datos.detalle)})`), dos);
      const a = h('div');
      const b = h('div');
      dos.append(a, b);
      dispersionSimple(a, { puntos: pts('int8', '#f5b43c'), x: { titulo: 'coseno real (float32)' }, y: { titulo: 'con int8' }, diagonal: true, alto: 240 });
      dispersionSimple(b, { puntos: pts('binaria', '#ff7eb6'), x: { titulo: 'coseno real (float32)' }, y: { titulo: 'binario: (d − 2·Hamming) / d' }, diagonal: true, alto: 240 });
      res.append(h('p', { class: 'lectura' }, 'sobre la diagonal = aproximación perfecta. int8 casi la sigue; binario la sigue "en orden" (sube cuando sube el real) pero con otra escala y más ruido.'));
    }
    res.append(h('div', { class: 'cm-moraleja' }, h('b', {}, 'Comparación directa: '), conGlosario(`bge-m3 **1024 en float16 = 2.048 B** frente a nomic **768 en float32 = 3.072 B**: el vector "más grande" ocupa MENOS y busca mejor. float16 no cambió ningún top-5 en ningún modelo (cambio del coseno ~0,0001).`)));
    res.append(enSimple('float64 no aporta nada (dobla la memoria; el coseno cambia en la cifra 8). float16 es gratis. int8 ahorra ×4 con cambios mínimos. Binario ahorra ×32 y necesita rescore. PQ comprime todavía más, pero sin rescore pierde mucho. Con cuantización, **el número de dimensiones deja de ser el gran costo**.'));
    res.append(profundizar('presupuesto de bytes: ¿qué conviene a igual memoria?', (c) => presupuesto(c, est, datos)));
    res.append(profundizar('float16 vs float32 vs float64 en detalle', (c) => {
      const d = datos.modelos['bge-m3'] || Object.values(datos.modelos)[0];
      const f = (n) => d.filas.find((x) => x.nombre.startsWith(n));
      c.append(p(`Un número float32 tiene ~7 cifras significativas; float16, ~3; float64, ~16. bge-m3 (1024): nbytes float64 = **${miles(f('float64').bytes)}**, float32 = **${miles(f('float32').bytes)}**, float16 = **${miles(f('float16').bytes)}**. Cambio máximo del coseno: float64 ${Number(f('float64').dif_coseno_max).toExponential(1)}, float16 ${Number(f('float16').dif_coseno_max).toExponential(1)}; top-5 que cambian: ${f('float16').cambios_top5}.`));
      c.append(p('Ollama ya calcula y entrega en float32: pasar a float64 no recupera precisión que nunca existió.'));
    }));
  }
}

async function presupuesto(c, est, cuant) {
  c.append(p('Varias formas de gastar más o menos bytes con bge-m3, y nomic recortado como referencia. Eje x: bytes por vector (log). Eje y: recall@10 frente a bge-m3 completo y hit@3.'));
  const zona = h('div');
  c.append(zona);
  cargando(zona, 'Juntando mediciones…');
  try {
    const r = await get(`${est.API}/reducir`, { senal: est.ctx.senal });
    vaciar(zona);
    const b = cuant.modelos['bge-m3'];
    if (!b) { zona.append('Falta bge-m3.'); return; }
    const f = (n) => b.filas.find((x) => x.nombre.startsWith(n));
    const f256 = r.filas.find((x) => x.dims === 256);
    const pts = [
      { etiqueta: 'float32 1024', bytes: 4096, recall: 1, hit3: f('float32').hit3, color: '#5b8def' },
      { etiqueta: 'int8 1024', bytes: 1024, recall: f('int8 (escalar)').recall10, hit3: f('int8 (escalar)').hit3, color: '#f5b43c' },
      { etiqueta: 'binario 1024', bytes: 128, recall: f('binaria (signo').recall10, hit3: f('binaria (signo').hit3, color: '#ff7eb6' },
      { etiqueta: 'binario + rescore ×2', bytes: 128, recall: f('binaria + rescore ×2').recall10, hit3: f('binaria + rescore ×2').hit3, color: '#ffb3d4' },
      { etiqueta: 'recortado 256', bytes: 1024, recall: f256.truncar.recall10, hit3: f256.truncar.hit3, color: '#3cc9a8' },
      ...(f256.pca.error ? [] : [{ etiqueta: 'PCA 256', bytes: 1024, recall: f256.pca.recall10, hit3: f256.pca.hit3, color: '#b5e04a' }]),
      ...b.filas.filter((x) => x.tipo === 'pq' && !x.nombre.includes('rescore')).map((x) => ({ etiqueta: `PQ M=${x.M}`, bytes: x.bytes, recall: x.recall10, hit3: x.hit3, color: '#8b7cf6' })),
    ];
    dispersionSimple(zona, { puntos: pts.map((x) => ({ x: x.bytes, y: x.recall, color: x.color, etiqueta: x.etiqueta })), x: { titulo: 'bytes por vector (escala log)', log: true, formato: (v) => fmtBytes(v) }, y: { titulo: 'recall@10 vs bge-m3 completo', min: 0, max: 1 }, frontera: true, alto: 280 });
    tablaSimple(zona, ['configuración', 'bytes', 'recall@10', 'hit@3'], [...pts.map((x) => [x.etiqueta, String(x.bytes), pct(x.recall), pct(x.hit3)]),
      ['nomic recortado 256 (otro modelo)', '1024', `${pct(f256.nomic_truncado?.recall10_vs_nomic768)} (vs nomic 768)`, pct(f256.nomic_truncado?.hit3)]]);
    zona.append(enSimple('A igual memoria (1024 B), int8 sobre el vector completo conserva más que recortar a 256 dimensiones. Y un buen modelo comprimido le gana a un modelo peor sin comprimir. Con solo 40 trozos y 19 preguntas los números saltan de a 5 %: mira la tendencia, no el decimal.'));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

export { chip };
