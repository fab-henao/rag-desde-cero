/**
 * Parte 6 · Geometría: 19 maldición de la dimensionalidad · 20 métricas · 21 varianza acumulada y dimensiones atípicas.
 */
import { get, post } from '../../api.js';
import { COLORES, cargando, chip, conGlosario, h, mostrarError, panel, prediccion, segmentado, vaciar } from '../../componentes.js';
import {
  EMBEDDERS, antesDespues2, barcodesAlineados, boton, chipModelo, colorDe, contar, enSimple, graficoLineas, histogramas, mapaCalor, nombreDe, num,
  p, pct, profundizar, rng, siHaces, tablaSimple,
} from './util.js';

const COL_D = { 2: '#ff5d5d', 10: '#f5b43c', 100: '#b5e04a', 768: '#3cc9a8', 1000: '#22d3ee', 1024: '#5b8def', 2560: '#ff7eb6' };

/** Vectores gaussianos normalizados → cosenos de todas las parejas, y contraste de distancias en el cubo [0,1]^d. */
function simular(d, n = 200, semilla = 7) {
  const g = rng(semilla + d);
  const V = [];
  for (let i = 0; i < n; i++) {
    const v = new Float64Array(d);
    let s = 0;
    for (let j = 0; j < d; j++) { v[j] = g.normal(); s += v[j] * v[j]; }
    s = Math.sqrt(s);
    for (let j = 0; j < d; j++) v[j] /= s;
    V.push(v);
  }
  const cos = [];
  for (let i = 0; i < n; i++) for (let k = i + 1; k < n; k++) { let s = 0; for (let j = 0; j < d; j++) s += V[i][j] * V[k][j]; cos.push(s); }
  // contraste: un punto al azar del cubo contra n puntos al azar del cubo
  const q = Array.from({ length: d }, () => g.u());
  const dist = [];
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < d; j++) { const x = g.u() - q[j]; s += x * x; } dist.push(Math.sqrt(s)); }
  const mn = Math.min(...dist);
  const mx = Math.max(...dist);
  const media = cos.reduce((a, b) => a + b, 0) / cos.length;
  const desv = Math.sqrt(cos.reduce((a, b) => a + (b - media) ** 2, 0) / cos.length);
  return { d, cos, media, desv, contraste: (mx - mn) / mn, dmin: mn, dmax: mx };
}

// =====================================================================================
// 19 · Maldición de la dimensionalidad
// =====================================================================================
export function panelMaldicion(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'La maldición de la dimensionalidad (intuición)',
    queVes: '200 flechas **al azar** en 2, 10, 100 y 1000 dimensiones (calculadas en tu navegador). El histograma muestra el [[coseno]] entre todas las parejas: con más dimensiones, casi todas las parejas quedan "perpendiculares" (coseno ≈ 0) y las distancias se parecen todas.',
    ayuda: 'Para vectores al azar en d dimensiones, el coseno entre dos de ellos tiene media 0 y desviación ≈ 1/√d. El "contraste" (distancia máxima − mínima) / mínima, desde un punto a muchos otros, tiende a 0: el más cercano y el más lejano están casi igual de lejos. Ese es el problema de buscar "el más parecido" en muchas dimensiones… si los datos fueran aleatorios.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, res);
  let sims = null;
  const calcular = () => { sims ||= [2, 10, 100, 1000].map((d) => simular(d)); pintar(); return sims; };
  prediccion(zonaPred, {
    pregunta: 'Con 1000 dimensiones, el coseno entre dos flechas tomadas AL AZAR suele ser…',
    opciones: ['Cualquier valor entre −1 y 1, parejo', 'Casi siempre muy cerca de 0', 'Cerca de 1'],
    correcta: 1,
    alRevelar: async () => calcular(),
    explicacion: (_, __, s) => (s ? `Medido ahora: en 2D la desviación es **${num(s[0].desv, 2)}** (los cosenos se reparten por todo el rango); en 1000D es **${num(s[3].desv, 3)}** ≈ 1/√1000 = ${num(1 / Math.sqrt(1000), 3)}. Con tantas direcciones posibles, dos al azar casi nunca coinciden: quedan perpendiculares.` : ''),
  });
  res.append(boton('▶ Simular sin predecir', calcular, 'btn btn-chico btn-fantasma'));
  function pintar() {
    vaciar(res);
    histogramas(res, { series: sims.map((s) => ({ nombre: `${s.d} dimensiones`, color: COL_D[s.d], ...contar(s.cos, -1, 1, 80) })), x: { titulo: 'coseno entre dos vectores al azar' }, alto: 240 });
    tablaSimple(res, ['dimensiones', 'coseno medio', 'desviación', '1/√d', 'distancia mín · máx (cubo)', 'contraste (máx−mín)/mín'], sims.map((s) => [
      String(s.d), num(s.media, 3), num(s.desv, 3), num(1 / Math.sqrt(s.d), 3), `${num(s.dmin, 2)} · ${num(s.dmax, 2)}`, num(s.contraste, 2)]));
    res.append(enSimple('En muchas dimensiones, los puntos **al azar** están todos a casi la misma distancia: "el más cercano" casi no se distingue del resto. Si los embeddings fueran aleatorios, buscar no serviría. Funcionan porque **no lo son**: abajo lo ves con frases reales.'));
    res.append(siHaces('pasas de 2 a 1000 dimensiones con datos al azar', `el contraste de distancias baja de ${num(sims[0].contraste, 1)} a ${num(sims[3].contraste, 2)}: el vecino más cercano está apenas un poco más cerca que el más lejano.`));
    const zonaReal = h('div', { class: 'pila' });
    res.append(h('div', { class: 'etiqueta' }, 'Y con frases REALES: ¿por qué los embeddings igual funcionan?'), zonaReal);
    reales(zonaReal, est);
  }
}

async function reales(zona, est) {
  cargando(zona, 'Calculando cosenos entre 150 frases de los documentos con cada modelo…');
  try {
    const r = await get(`${est.API}/geometria`, { senal: est.ctx.senal });
    vaciar(zona);
    const ms = Object.keys(r.modelos);
    histogramas(zona, {
      series: [...ms.map((m) => ({ nombre: `${nombreDe(m)} (media ${num(r.modelos[m].azar.media, 2)}, desv. ${num(r.modelos[m].azar.desviacion, 3)})`, color: colorDe(m), ...r.modelos[m].azar })),
        { nombre: `gaussianos de 1024 (media ${num(r.gauss[1024].media, 2)}, desv. ${num(r.gauss[1024].desviacion, 3)})`, color: COLORES.texto2, ...r.gauss[1024] }],
      x: { titulo: `coseno entre ${r.n_textos} frases de los documentos (todas las parejas)` }, alto: 250,
    });
    const ev = est.evaluacion;
    if (ev) {
      const filas = ms.map((m) => {
        const v = { 'all-minilm': 'all-minilm', 'nomic-embed-text': 'nomic-embed-text+prefijos', 'bge-m3': 'bge-m3', 'qwen3-embedding:4b': 'qwen3-embedding:4b+instruccion' }[m];
        const R = ev.res[v]?.resultados?.es;
        if (!R) return null;
        const correcto = R.mejor_score.reduce((a, b) => a + b, 0) / R.mejor_score.length;
        const az = r.modelos[m].azar;
        return [chipModelo(m), num(az.media), num(correcto), num((correcto - az.media) / az.desviacion, 1)];
      }).filter(Boolean);
      tablaSimple(zona, ['modelo', 'coseno típico entre frases cualesquiera', 'coseno medio pregunta ↔ su mejor trozo', 'cuántas "desviaciones" sobresale'], filas);
    }
    zona.append(enSimple('Dos cosas: (1) los modelos reales **no** están centrados en 0 (bge-m3 ronda 0,4; nomic 0,65): todos sus vectores apuntan más o menos hacia el mismo lado. Se llama **anisotropía**; por eso un coseno de 0,6 puede ser "nada especial" en nomic y "muy parecido" en qwen3. (2) Lo que importa es que lo relacionado **sobresalga** del montón: la pregunta y su trozo correcto quedan varias desviaciones por encima. Los textos reales viven en una pequeña "superficie" dentro del espacio, no repartidos al azar.'));
    zona.append(profundizar('¿y si comparo 768 vs 1024 vs 2560 al azar?', (c) => {
      const s = [768, 1024, 2560].map((d) => simular(d, 150, 3));
      histogramas(c, { series: s.map((x) => ({ nombre: `${x.d} dims (desv. ${num(x.desv, 3)})`, color: COL_D[x.d], ...contar(x.cos, -0.2, 0.2, 60) })), x: { titulo: 'coseno al azar' }, alto: 200 });
      c.append(p('Entre 768 y 2560 la diferencia es pequeña (1/√768 = 0,036 vs 1/√2560 = 0,020). Pasar de 768 a 1024 dimensiones no cambia la "geometría" de forma importante: cambia la memoria y el tiempo.'));
    }));
  } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e); }
}

// =====================================================================================
// 20 · Métricas: coseno vs producto punto vs euclidiana
// =====================================================================================
export function panelMetricas(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Coseno, producto punto o distancia euclidiana',
    queVes: 'Una pregunta y 5 frases. Las ordenamos de tres formas: por [[coseno]] (ángulo), por [[producto-punto]] (ángulo × largos) y por [[distancia-euclidiana]] (distancia entre las puntas). A la izquierda con los vectores tal como los entrega Ollama (largo 1); a la derecha, "estirados" según el largo de su texto.',
    ayuda: 'Con vectores de largo 1: euclidiana² = 2 − 2·coseno y producto punto = coseno, así que las tres ordenan igual. Si los largos varían, el producto punto premia a los vectores largos y la euclidiana a los que tienen un largo parecido al de la pregunta.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const consulta = h('input', { class: 'campo-consulta', value: '¿Puedo llevar a mi perro?', 'aria-label': 'Pregunta' });
  const frases = h('textarea', { rows: 5, class: 'cm-textarea', 'aria-label': 'Frases (una por línea)' });
  frases.value = ['Se admiten perros y gatos con correa en la terraza.',
    'Las mascotas solo pueden estar en la terraza de Barrio Italia, y siempre hay un plato con agua fresca en la entrada para ellas.',
    'El wifi es gratuito.',
    'Cada primer viernes del mes hay una Noche de Estrellas gratuita con telescopios y una charla breve de astronomía en el local de Valparaíso.',
    'Perros.'].join('\n');
  let modelo = 'bge-m3';
  const ctrl = h('div', { class: 'fila' });
  segmentado(ctrl, EMBEDDERS.map((m) => ({ valor: m, texto: nombreDe(m) })), { valor: modelo, alCambiar: (v) => { modelo = v; } });
  const res = h('div', { class: 'pila' });
  async function calcular() {
    cargando(res, 'Calculando…');
    try {
      const r = await post(`${est.API}/metricas`, { consulta: consulta.value, frases: frases.value.split('\n').map((x) => x.trim()).filter(Boolean).slice(0, 8), modelo }, { senal: est.ctx.senal });
      pintar(r);
      return r;
    } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  pn.cuerpo.append(zonaPred, consulta, frases, h('div', { class: 'fila' }, ctrl, boton('▶ Comparar métricas', calcular, 'btn btn-primario')), res);
  prediccion(zonaPred, {
    pregunta: 'Con vectores normalizados (largo 1), ¿coseno, producto punto y distancia euclidiana ordenan las frases igual?',
    opciones: ['Sí, exactamente igual', 'No, cada una da un orden distinto'],
    correcta: 0,
    alRevelar: () => calcular(),
    explicacion: 'Si todos miden 1, el producto punto ES el coseno, y la distancia euclidiana es √(2 − 2·coseno): una función que baja cuando el coseno sube. Mismo orden. Por eso con modelos que normalizan (todos los de Ollama) da igual elegir Cosine, Dot o Euclid en Qdrant… salvo que estires los vectores.',
  });
  function pintar(r) {
    vaciar(res);
    const lado = (t) => {
      const caja = h('div');
      tablaSimple(caja, ['frase', 'largo', 'coseno', 'punto', 'euclidiana'], r.frases.map((f, i) => [h('span', { 'data-tip': f }, f.length > 46 ? `${f.slice(0, 45)}…` : f), num(t.normas[i], 2),
        `${num(t.coseno[i])} (${t.orden.coseno.indexOf(i) + 1}.º)`, `${num(t.punto[i])} (${t.orden.punto.indexOf(i) + 1}.º)`, `${num(t.euclidiana[i])} (${t.orden.euclidiana.indexOf(i) + 1}.º)`]));
      caja.append(t.iguales ? chip('✔ las tres ordenan igual', 'top') : chip('✖ los órdenes NO coinciden', 'error'));
      return caja;
    };
    res.append(antesDespues2(lado(r.normalizados), lado(r.sin_normalizar), ['NORMALIZADOS (como entrega Ollama)', `ESTIRADOS (× largo del texto / promedio: ${r.factores.join(', ')})`]));
    res.append(enSimple('A la derecha cada vector se estiró en proporción al largo de su frase (una simulación: Ollama no hace esto). El coseno no cambia (solo mira el ángulo); el producto punto pone arriba a la frase **más larga** y la euclidiana se confunde. Regla: con embeddings normalizados usa coseno (o punto, que es igual y más rápido); si no sabes si vienen normalizados, usa coseno.'));
  }
}

// =====================================================================================
// 21 · Varianza acumulada y dimensiones atípicas
// =====================================================================================
export function panelVarianza(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: '¿Se usan todas las dimensiones? Varianza y dimensiones atípicas',
    queVes: 'Con [[pca|PCA]] buscamos las direcciones en las que más varían nuestros textos. La curva dice qué fracción de la variación total explican las primeras k direcciones ([[varianza-explicada]]). Si con 70 de 1024 ya llegas al 80 %, los textos usan una "porción" del espacio.',
    ayuda: 'Ojo: PCA solo puede encontrar tantas direcciones como textos hay (aquí ~300), así que la curva llega al 100 % antes de 300 aunque el modelo tenga 2560 dimensiones. Mide cómo se reparten NUESTROS textos, no la capacidad del modelo.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, res);
  let sel = 'bge-m3';
  let datos = null;
  async function cargar() {
    cargando(res, 'Calculando PCA y estadísticas por dimensión…');
    try { datos = await get(`${est.API}/geometria?modelo=${encodeURIComponent(sel)}`, { senal: est.ctx.senal }); pintar(); return datos; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  prediccion(zonaPred, {
    pregunta: '¿Cuántas direcciones (de las 1024 de bge-m3) hacen falta para explicar el 80 % de la variación entre nuestros ~300 textos?',
    opciones: ['Casi todas (~1000)', 'Unas 70', 'Unas 5'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: (_, __, d) => {
      const x = d?.modelos?.['bge-m3'];
      return x ? `Medido: el 50 % con **${x.hitos['50']}**, el 80 % con **${x.hitos['80']}** y el 95 % con **${x.hitos['95']}** direcciones (de ${x.dims}). Por eso recortar o comprimir funciona razonablemente: mucha de la información se concentra en menos direcciones que las disponibles. Pero cuidado: con más textos y más variados harían falta más.` : '';
    },
  });
  function pintar() {
    vaciar(res);
    const ms = Object.keys(datos.modelos);
    graficoLineas(res, {
      series: ms.map((m) => ({ nombre: `${nombreDe(m)} (${datos.modelos[m].dims} dims)`, color: colorDe(m), puntos: datos.modelos[m].varianza_acumulada.map((y, i) => ({ x: i + 1, y })) })),
      x: { titulo: 'número de direcciones (componentes PCA)', log: true, ticks: [1, 10, 100, 200] }, y: { titulo: 'varianza acumulada', min: 0, max: 1, formato: (v) => `${Math.round(v * 100)}%` },
      alto: 260, marcasY: [{ y: 0.5, texto: '50 %', color: COLORES.texto2 }, { y: 0.8, texto: '80 %', color: COLORES.consulta }, { y: 0.95, texto: '95 %', color: COLORES.error }],
    });
    tablaSimple(res, ['modelo', 'dims', '50 %', '80 %', '95 %'], ms.map((m) => [chipModelo(m), String(datos.modelos[m].dims), ...['50', '80', '95'].map((k) => String(datos.modelos[m].hitos[k]))]));
    res.append(h('p', { class: 'lectura' }, `PCA ajustada con ${datos.modelos[ms[0]].textos_pca} textos (frases y trozos de los documentos).`));
    res.append(enSimple('Más dimensiones no significa que los textos las usen todas: qwen3 tiene 2,5 veces más que bge-m3 y necesita parecido número de direcciones para el 80 %. Las demás guardan detalles finos (o ruido).'));
    res.append(profundizar('dimensiones atípicas: unas pocas posiciones con valores enormes', (c) => {
      const ctrl = h('div', { class: 'fila' });
      c.append(p('En muchos modelos, unas pocas dimensiones tienen un valor medio muy lejos de 0 en **todos** los textos (por eso los cosenos al azar no dan 0: panel 19). ¿Molestan para buscar? Probamos quitarlas, **centrar** (restar el vector promedio) y **estandarizar** (centrar y dividir cada dimensión por su desviación).'), ctrl);
      segmentado(ctrl, ms.map((m) => ({ valor: m, texto: nombreDe(m) })), { valor: sel, alCambiar: (v) => { sel = v; cargar(); } });
      const d = datos.modelos[sel];
      tablaSimple(c, ['5 dimensiones más atípicas', ...d.atipicas.map((x) => `#${x.dim}`)], [['valor medio', ...d.atipicas.map((x) => num(x.media))], ['varianza', ...d.atipicas.map((x) => x.varianza.toExponential(1))]]);
      c.append(p(`Valor medio típico (mediana de |media| entre todas las dimensiones): ${d.media_abs_tipica}.`));
      if (d.medias) {
        barcodesAlineados(c, [{ nombre: 'media por dimensión', color: colorDe(sel), vector: d.medias }, { nombre: 'varianza (×20)', color: COLORES.texto2, vector: d.varianzas.map((v) => v * 20) }], { altoFila: 60 });
        const caja = h('div', { class: 'cm-scroll-x' });
        c.append(h('div', { class: 'etiqueta' }, `Mapa de calor: 40 trozos (filas) × ${d.dims} dimensiones (columnas). Las columnas que se ven del mismo color de arriba abajo son las atípicas.`), caja);
        mapaCalor(caja, { matriz: d.mapa_trozos, divergente: true, tam: Math.max(d.dims, 400) });
      }
      tablaSimple(c, ['versión', 'hit@5', 'MRR', 'margen correcto − mejor incorrecto'], Object.entries(d.calidad).map(([k, x]) => [
        { original: 'original', sin_atipicas: 'sin las 5 atípicas', centrado: 'centrado', centrado_estandarizado: 'centrado + estandarizado' }[k], pct(x.hit5), num(x.mrr), num(x.margen)]));
      c.append(enSimple('En bge-m3 y qwen3, centrar casi no cambia el orden (hit@5, MRR) pero **sí agranda el margen** entre el trozo correcto y el primer incorrecto: los puntajes quedan más separados, útil para fijar un umbral. En nomic y all-minilm, centrar incluso mejora el ranking. Quitar solo 5 dimensiones casi no cambia nada. Con 40 trozos y 19 preguntas, toma estas diferencias con cautela.'));
    }));
  }
  res.append(boton('▶ Ver sin predecir', cargar, 'btn btn-chico btn-fantasma'));
}

export { chip, conGlosario, pct };
