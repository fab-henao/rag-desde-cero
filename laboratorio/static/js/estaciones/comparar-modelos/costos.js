/**
 * Parte 4 · Lo que pagas: 13 velocidad · 14 memoria · 15 búsqueda por fuerza bruta · 16 la frontera y escenarios.
 */
import { get, streamSSE } from '../../api.js';
import { COLORES, cargando, chip, conGlosario, deslizador, h, mostrarError, panel, prediccion, segmentado, vaciar } from '../../componentes.js';
import {
  DIMS, EMBEDDERS, antesDespues2, barraProgreso, barrasAgrupadas, boton, chipModelo, colorDe, dispersionSimple, enSimple, fmtBytes, fmtMs, fmtSeg,
  graficoLineas, miles, nombreDe, num, p, pct, profundizar, siHaces, tablaSimple,
} from './util.js';

const TIPOS = [
  { valor: 'float32', texto: 'float32', bytes: (d) => d * 4, tip: '4 bytes por número (lo que entrega Ollama)' },
  { valor: 'float16', texto: 'float16', bytes: (d) => d * 2, tip: '2 bytes por número' },
  { valor: 'int8', texto: 'int8', bytes: (d) => d, tip: '1 byte por número (cuantización escalar)' },
  { valor: 'binario', texto: 'binario', bytes: (d) => d / 8, tip: '1 bit por número (solo el signo)' },
];
const COLOR_TIPO = { float32: '#5b8def', float16: '#3cc9a8', int8: '#f5b43c', binario: '#ff7eb6' };

// =====================================================================================
// 13 · Velocidad medida
// =====================================================================================
export function panelVelocidad(rejilla, est, numero) {
  const { ctx } = est;
  const pn = panel({
    numero, titulo: 'Velocidad: cuánto tarda cada modelo por texto',
    queVes: 'Tiempos **medidos ahora** en tu PC: un texto a la vez y en lotes de 1, 8, 32 y 128 textos por llamada. Más textos por llamada = la GPU trabaja en paralelo y sube el número de textos por segundo.',
    ayuda: 'Los tiempos incluyen ir y volver de Ollama. Si otros programas usan Ollama al mismo tiempo, los números suben: repite la medición. «Llamada fría» descarga el modelo (keep_alive=0) y mide la primera llamada, que incluye cargarlo. «CPU» lo recarga con num_gpu=0 (sin GPU) y después lo devuelve a la GPU.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const chkFrio = h('input', { type: 'checkbox' });
  const chkCpu = h('input', { type: 'checkbox' });
  const prog = barraProgreso();
  prog.el.style.display = 'none';
  const res = h('div', { class: 'pila' });
  const resultados = {};
  async function medir() {
    prog.el.style.display = '';
    prog.indeterminado('Midiendo…');
    pn.ponerEstado('vivo');
    const lista = [];
    try {
      let i = 0;
      for await (const e of streamSSE(`${est.API}/velocidad`, { frio: chkFrio.checked, cpu: chkCpu.checked }, { senal: ctx.senal })) {
        if (e.paso === 'modelo') prog.poner(i / EMBEDDERS.length, `${nombreDe(e.modelo)}: midiendo…`);
        else if (e.paso === 'lote') prog.texto(`${nombreDe(e.modelo)}: lote de ${e.lote} → ${num(e.textos_por_s, 1)} textos/s`);
        else if (e.paso === 'aviso') prog.texto(`${nombreDe(e.modelo)}: ${e.texto}`);
        else if (e.paso === 'resultado') { i++; resultados[e.modelo] = e; lista.push(e); prog.poner(i / EMBEDDERS.length, `${i} modelos medidos`); pintar(Object.values(resultados)); }
        else if (e.paso === 'error') throw Object.assign(new Error(e.error), { comoArreglar: e.como_arreglar });
      }
      prog.poner(1, 'Listo');
      pn.ponerEstado('MEDIDO', 'ok');
      est.ponerVelocidad(Object.values(resultados));
      return Object.values(resultados);
    } catch (e) { if (e.name !== 'AbortError') { mostrarError(res, e, { vaciarAntes: false }); pn.ponerEstado('ERROR', 'error'); } return null; }
  }
  pn.cuerpo.append(zonaPred,
    h('div', { class: 'fila' }, boton('▶ Medir', medir, 'btn btn-primario'),
      h('label', { class: 'fila', 'data-tip': 'Descarga cada modelo y mide la primera llamada (incluye cargarlo en memoria)' }, chkFrio, 'incluir llamada en frío'),
      h('label', { class: 'fila', 'data-tip': 'Recarga cada modelo sin GPU: tarda bastante, sobre todo qwen3' }, chkCpu, 'probar también en CPU (lento)')),
    prog.el, res);
  prediccion(zonaPred, {
    pregunta: 'qwen3-embedding da vectores 6,7 veces más largos que all-minilm y tiene 175 veces más parámetros (4.000 millones vs 23 millones). ¿Cuántas veces más lento crees que es por texto?',
    opciones: ['Unas 6,7 veces, como las dimensiones', 'Unas 175 veces, como los parámetros', 'Algo intermedio: cada llamada tiene un costo fijo y la GPU calcula en paralelo'],
    correcta: 2,
    alRevelar: () => medir(),
    explicacion: (_, __, r) => {
      const q = r?.find((x) => x.modelo === 'qwen3-embedding:4b');
      const a = r?.find((x) => x.modelo === 'all-minilm');
      const lq = q?.lotes?.find((x) => x.lote === 32);
      const la = a?.lotes?.find((x) => x.lote === 32);
      return lq && la ? `Medido: un texto a la vez, all-minilm **${fmtMs(a.ms_por_texto)}** y qwen3 **${fmtMs(q.ms_por_texto)}** (**${(q.ms_por_texto / a.ms_por_texto).toFixed(1)} veces**); en lotes de 32, ${num(la.textos_por_s, 0)} vs ${num(lq.textos_por_s, 0)} textos/s (**${(la.textos_por_s / lq.textos_por_s).toFixed(1)} veces**). Ni 6,7 ni 175: con modelos chicos domina el costo fijo de cada llamada (ir y volver a Ollama, preparar el texto) y la GPU hace las cuentas de la red en paralelo. El largo del vector final casi no influye: el trabajo está en atravesar las capas.` : 'El costo lo ponen las capas de la red y un costo fijo por llamada; el largo del vector final casi no influye.';
    },
  });
  get(`${est.API}/ultima_velocidad`, { senal: ctx.senal, silencioso: true }).then((r) => {
    if (r?.modelos?.length && !Object.keys(resultados).length) { r.modelos.forEach((m) => { resultados[m.modelo] = m; }); pintar(r.modelos); est.ponerVelocidad(r.modelos); }
  }).catch(() => {});

  function pintar(lista) {
    vaciar(res);
    const ms = EMBEDDERS.filter((m) => lista.find((x) => x.modelo === m));
    const R = (m) => lista.find((x) => x.modelo === m);
    barrasAgrupadas(res, {
      grupos: ms.map(nombreDe),
      series: [{ nombre: 'ms por texto (uno a la vez)', color: COLORES.consulta, valores: ms.map((m) => R(m).ms_por_texto) }],
      y: { titulo: 'milisegundos por texto', formato: (v) => `${v.toFixed(0)} ms` }, alto: 220,
    });
    graficoLineas(res, {
      series: ms.map((m) => ({ nombre: nombreDe(m), color: colorDe(m), puntos: R(m).lotes.map((l) => ({ x: l.lote, y: l.textos_por_s })) })),
      x: { titulo: 'textos por llamada (lote)', log: true, ticks: [1, 8, 32, 128] }, y: { titulo: 'textos por segundo', formato: (v) => v.toFixed(0) }, alto: 240,
    });
    tablaSimple(res, ['modelo', 'ms/texto', 'lote de 32', 'mismo texto solo vs en lote', 'memoria (VRAM)', 'llamada en frío', 'en CPU'], ms.map((m) => {
      const x = R(m);
      const l32 = x.lotes.find((l) => l.lote === 32);
      return [chipModelo(m), fmtMs(x.ms_por_texto), l32 ? `${num(l32.textos_por_s, 0)} textos/s` : '—',
        x.lote_vs_solo ? `dif. máx ${x.lote_vs_solo.dif_max.toExponential(1)} · cos ${x.lote_vs_solo.coseno.toFixed(6)}` : '—',
        x.memoria_bytes ? `${fmtBytes(x.memoria_bytes)} (${fmtBytes(x.vram_bytes)})` : '—',
        x.frio ? (x.frio.error || `${fmtMs(x.frio.ms_total)} (carga ${fmtMs(x.frio.ms_carga)})`) : 'no medido',
        x.cpu ? (x.cpu.error || `${num(x.cpu.textos_por_s, 1)} textos/s (×${x.cpu.veces_mas_lento ?? '—'} más lento)`) : 'no medido'];
    }));
    const ganancia = ms.map((m) => { const l = R(m).lotes; const a = l.find((x) => x.lote === 1); const b = l.find((x) => x.lote === 32); return a && b ? b.textos_por_s / a.textos_por_s : null; }).filter((x) => x);
    const iguales = ms.every((m) => R(m).lote_vs_solo && R(m).lote_vs_solo.dif_max < 1e-6);
    res.append(enSimple(`El **tamaño del modelo** manda en la velocidad y en la memoria que ocupa cargado (columna VRAM), mucho más que el largo del vector. En tu equipo, pasar de lotes de 1 a lotes de 32 multiplica los textos/s entre **×${Math.min(...ganancia).toFixed(1)}** y **×${Math.max(...ganancia).toFixed(1)}** según el modelo (si otros programas usan Ollama a la vez, los números saltan: repite). ${iguales ? 'El mismo texto solo o dentro de un lote da **exactamente** el mismo vector (diferencia 0).' : 'El mismo texto solo o en lote da un vector casi idéntico (diferencias de redondeo).'}`));
    res.append(siHaces('apagas la GPU (num_gpu=0)', 'el mismo cálculo va a la CPU: marca la casilla y mide. Un modelo chico como all-minilm apenas lo nota; cuanto más grande el modelo, más se nota (qwen3 tarda bastante en recargarse en CPU: pruébalo con paciencia).'));
    res.append(profundizar('frío vs caliente, y por qué la primera llamada tarda', (c) => {
      c.append(p('Ollama mantiene el modelo en memoria unos minutos después de usarlo (`keep_alive`, 5 minutos por defecto). La primera llamada tras ese tiempo tiene que **cargar** el archivo del disco a la VRAM: eso es `load_duration`. Con modelos de varios GB son segundos. Si en tu app llegan preguntas espaciadas, cada una puede pagar esa carga: súbele el keep_alive (p. ej. "30m").'));
      c.append(p('Ojo: si tienes varios modelos cargados a la vez (embedder + LLM) y no caben en la VRAM, Ollama descarga uno para cargar otro, y cada cambio cuesta otra carga.'));
    }));
  }
}

// =====================================================================================
// 14 · Calculadora de memoria
// =====================================================================================
export function panelMemoria(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Memoria: cuánto ocupan tus vectores',
    queVes: 'Elige cuántos trozos, cuántas dimensiones y con qué precisión guardas cada número. La cuenta es simple: **bytes por vector = dimensiones × bytes por número**; total = eso × número de trozos. La línea roja es la RAM de tu PC.',
    ayuda: 'No incluye el índice [[hnsw|HNSW]] (con m = 16 suma del orden de 100–150 bytes por vector) ni el [[payload]] (el texto y los metadatos). Qdrant puede guardar los vectores originales en disco (`on_disk`) y dejar en RAM solo una versión cuantizada.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const ctrl = h('div', { class: 'cm-ctrl-memoria' });
  const res = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, ctrl, res);
  let dims = 1024;
  let tipo = 'float32';
  let ram = null;
  est.ficha().then((f) => { ram = f.ram_pc?.total_bytes; dibujar(); }).catch(() => {});
  const nFmt = (e) => { const n = 10 ** e; const r = n >= 1e6 ? Math.round(n / 1e5) * 1e5 : n >= 1e4 ? Math.round(n / 1e3) * 1e3 : Math.round(n / 10) * 10; return r; };
  const desl = deslizador(ctrl, { etiqueta: 'Número de trozos (vectores)', min: 3, max: 7, paso: 0.05, valor: 6, formato: (e) => miles(nFmt(e)), alCambiar: () => dibujar() });
  const filaSeg = h('div', { class: 'fila' });
  ctrl.append(filaSeg);
  segmentado(filaSeg, [256, 384, 512, 768, 1024, 2560].map((d) => ({ valor: String(d), texto: `${d} dims` })), { valor: String(dims), alCambiar: (v) => { dims = +v; dibujar(); } });
  segmentado(filaSeg, TIPOS.map((t) => ({ valor: t.valor, texto: t.texto, tip: t.tip })), { valor: tipo, alCambiar: (v) => { tipo = v; dibujar(); } });
  prediccion(zonaPred, {
    pregunta: '¿Cuánta memoria necesitan 10 millones de vectores de bge-m3 (1024 dimensiones, float32)?',
    opciones: ['Unos 4 GB', 'Unos 41 GB', 'Unos 400 MB'],
    correcta: 1,
    alRevelar: async () => { desl.poner(7); dims = 1024; dibujar(); return null; },
    explicacion: `1024 números × 4 bytes = **4.096 bytes** por vector. × 10.000.000 = **40.960.000.000 bytes ≈ 41 GB**: más que la RAM de muchos PC. En int8 serían 10 GB; en binario, 1,3 GB.`,
  });

  function dibujar() {
    vaciar(res);
    const N = nFmt(desl.valor());
    const t = TIPOS.find((x) => x.valor === tipo);
    const bpv = t.bytes(dims);
    const total = bpv * N;
    res.append(h('div', { class: 'cm-num-grande' },
      h('div', {}, h('b', {}, `${miles(bpv)} B`), h('span', {}, `por vector (${dims} × ${tipo === 'binario' ? '1/8' : t.bytes(1)} byte${tipo === 'float32' || tipo === 'float16' ? 's' : ''})`)),
      h('div', {}, h('b', { style: { color: ram && total > ram ? COLORES.error : COLORES.top } }, fmtBytes(total)), h('span', {}, `para ${miles(N)} trozos${ram ? ` · tu RAM: ${fmtBytes(ram)}` : ''}`))));
    barrasAgrupadas(res, {
      grupos: EMBEDDERS.map((m) => `${nombreDe(m)} (${DIMS[m]})`),
      series: TIPOS.map((tt) => ({ nombre: tt.texto, color: COLOR_TIPO[tt.valor], valores: EMBEDDERS.map((m) => tt.bytes(DIMS[m]) * N) })),
      y: { titulo: 'memoria total (escala log)', log: true, formato: (v) => fmtBytes(v) }, alto: 280,
      lineaY: ram ? { y: ram, texto: `RAM de tu PC (${fmtBytes(ram)})` } : null,
    });
    res.append(antesDespues2(`**float32**: ${miles(dims * 4)} B por vector → ${fmtBytes(dims * 4 * N)}`, `**int8**: ${miles(dims)} B (×4 menos) → ${fmtBytes(dims * N)} · **binario**: ${miles(dims / 8)} B (×32 menos) → ${fmtBytes((dims / 8) * N)}`, ['SIN CUANTIZAR', 'CUANTIZADO']));
    res.append(h('div', { class: 'cm-moraleja' }, h('b', {}, 'Dato que sorprende: '), conGlosario(`1024 dimensiones en **float16** ocupan **${miles(1024 * 2)} B**, menos que 768 en **float32** (**${miles(768 * 4)} B**). La precisión pesa tanto como el número de dimensiones (y en el panel 18 ves que float16 casi no cambia los resultados).`)));
    const orig = dims * 4 * N;
    tablaSimple(res, [`dónde guardas ${miles(N)} vectores de ${dims}`, 'RAM', 'disco', 'velocidad'], [
      ['todo en RAM (float32)', fmtBytes(orig), '—', 'la más rápida'],
      ['originales en disco + int8 en RAM (rescore leyendo del disco)', fmtBytes(dims * N), fmtBytes(orig), 'casi igual; el rescore lee unos pocos del disco'],
      ['originales en disco + binario en RAM', fmtBytes((dims / 8) * N), fmtBytes(orig), 'rápida con oversampling + rescore'],
      ['todo en disco (on_disk)', 'poca (caché del sistema)', fmtBytes(orig), 'la más lenta: depende del disco'],
    ]);
    res.append(enSimple('Duplicar las dimensiones duplica la memoria; pasar de float32 a int8 la divide por 4. Para pocos miles de trozos (como Nébula Café: 40) todo esto son kilobytes y da igual. Importa cuando hablas de millones.'));
  }
  dibujar();
}

// =====================================================================================
// 15 · Búsqueda por fuerza bruta: N × d
// =====================================================================================
export function panelFuerzaBruta(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'Buscar por fuerza bruta: N × d multiplicaciones',
    queVes: 'Comparar la pregunta con TODOS los vectores ([[busqueda-exacta|búsqueda exacta]]) cuesta N × d multiplicaciones. Medimos cuánto tarda tu CPU por multiplicación con numpy y extrapolamos con los deslizadores.',
    ayuda: 'Medido con matrices aleatorias de 5.000 y 20.000 vectores (float32, mediana de 7 repeticiones). Para N enormes la estimación es optimista: la matriz deja de caber en la caché del procesador y además necesitas la RAM del panel 14. Por eso existen los índices [[ann]] como [[hnsw|HNSW]].',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const ctrl = h('div', { class: 'pila' });
  const res = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, ctrl, res);
  let medicion = null;
  let dims = 1024;
  const desl = deslizador(ctrl, { etiqueta: 'Número de vectores N', min: 3, max: 8, paso: 0.05, valor: 6, formato: (e) => miles(10 ** e), alCambiar: () => dibujar() });
  const fila = h('div', { class: 'fila' });
  ctrl.append(fila);
  segmentado(fila, [384, 768, 1024, 2560].map((d) => ({ valor: String(d), texto: `${d} dims` })), { valor: String(dims), alCambiar: (v) => { dims = +v; dibujar(); } });
  async function cargar() {
    if (medicion) return medicion;
    cargando(res, 'Midiendo tu CPU…');
    try { medicion = await get(`${est.API}/fuerza_bruta`, { senal: est.ctx.senal }); dibujar(); return medicion; } catch (e) { if (e.name !== 'AbortError') mostrarError(res, e); return null; }
  }
  prediccion(zonaPred, {
    pregunta: 'Si pasas de 768 a 1024 dimensiones, ¿cuánto más tarda la búsqueda exacta?',
    opciones: ['Lo mismo', 'Un ~33 % más (1024 / 768 = 1,33)', 'El doble'],
    correcta: 1,
    alRevelar: () => cargar(),
    explicacion: 'Cada comparación es un [[producto-punto]]: d multiplicaciones y d sumas. 1024 / 768 = 1,33 → un tercio más de trabajo por vector (y un tercio más de memoria que leer). Con 2560 dimensiones, 3,3 veces más que con 768.',
  });
  function dibujar() {
    if (!medicion) return;
    vaciar(res);
    const ns = medicion.ns_por_multiplicacion;
    const N = 10 ** desl.valor();
    const ms = (N * dims * ns) / 1e6;
    res.append(h('div', { class: 'cm-num-grande' },
      h('div', {}, h('b', {}, miles(N * dims)), h('span', {}, `multiplicaciones (${miles(N)} × ${dims})`)),
      h('div', {}, h('b', { style: { color: ms > 100 ? COLORES.error : COLORES.top } }, fmtMs(ms)), h('span', {}, 'por pregunta (estimado)')),
      h('div', {}, h('b', {}, fmtBytes(N * dims * 4)), h('span', {}, 'a recorrer en float32'))));
    tablaSimple(res, ['dimensiones', 'tiempo estimado', 'razón frente a 768'], [384, 768, 1024, 2560].map((d) => [String(d), fmtMs((N * d * ns) / 1e6), `× ${(d / 768).toFixed(2)}`]));
    graficoLineas(res, {
      series: [384, 768, 1024, 2560].map((d) => ({ nombre: `${d} dims`, color: colorDe(EMBEDDERS[[384, 768, 1024, 2560].indexOf(d)]),
        puntos: [3, 4, 5, 6, 7, 8].map((e) => ({ x: 10 ** e, y: (10 ** e * d * ns) / 1e6 })) })),
      x: { titulo: 'número de vectores N', log: true, formato: (v) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}k` : String(v)) },
      y: { titulo: 'ms por pregunta', formato: (v) => fmtMs(v) }, alto: 230, marcasY: [{ y: 100, texto: '100 ms: se nota la espera' }],
    });
    tablaSimple(res, ['medición real', 'N', 'ms', 'ns por multiplicación', 'MB'], medicion.mediciones.map((m) => [`${m.d} dims`, miles(m.n), num(m.ms, 3), num(m.ns_por_multiplicacion, 4), String(m.mb)]));
    res.append(h('p', { class: 'lectura' }, medicion.nota));
    res.append(enSimple('El tiempo crece en **línea recta** con N y con d. Con millones de vectores la búsqueda exacta se vuelve lenta y por eso Qdrant usa [[hnsw|HNSW]]: mira solo unos cientos de candidatos en vez de todos. Las dimensiones siguen pesando: cada candidato cuesta d multiplicaciones.'));
  }
}

// =====================================================================================
// 16 · La frontera calidad vs costo, duelo, re-indexar y escenarios
// =====================================================================================
export function panelFrontera(rejilla, est, numero) {
  const pn = panel({
    numero, titulo: 'La frontera: calidad frente a costo', acento: 'top',
    queVes: 'Cada punto es un modelo: hacia **arriba** busca mejor (MRR del panel 07), hacia la **derecha** cuesta más (bytes por vector, o milisegundos por texto del panel 13). La línea verde une los que no tienen a nadie "mejor y más barato" a la vez: la **frontera**.',
  });
  rejilla.append(pn);
  const zonaPred = h('div');
  const res = h('div', { class: 'pila' });
  pn.cuerpo.append(zonaPred, res);
  let ev = null;
  let vel = null;
  let ficha = null;
  est.ficha().then((f) => { ficha = f; pintar(); }).catch(() => {});
  est.alEvaluacion((e) => { ev = e; pintar(); });
  est.alVelocidad((v) => { vel = v; pintar(); });
  prediccion(zonaPred, {
    pregunta: '¿El modelo más caro (más bytes y más lento) es el que queda más arriba?',
    opciones: ['Sí, siempre: pagas por calidad', 'No: hay modelos más baratos que buscan igual o mejor'],
    correcta: 1,
    alRevelar: async () => { await est.evaluar(); return null; },
    explicacion: 'Mira el gráfico: bge-m3 (1024) llega a la misma altura que qwen3 (2560) con 2,5 veces menos memoria y mucho menos tiempo. En la frontera solo están los que valen la pena; el resto es "pagar más por lo mismo" o "ahorrar a costa de buscar mal".',
  });
  function pintar() {
    vaciar(res);
    if (!ev) {
      res.append(h('div', { class: 'caja-info' }, 'Necesito la evaluación de calidad (panel 07). ', boton('▶ Calcularla ahora', () => est.evaluar(), 'btn btn-chico')));
      return;
    }
    const vars = ['all-minilm', 'nomic-embed-text+prefijos', 'bge-m3', 'qwen3-embedding:4b+instruccion'].filter((v) => ev.res[v]);
    const modeloDe = (v) => v.split('+')[0];
    const mrr = (v, idi = 'es') => ev.res[v].resultados[idi].mrr;
    const ctrl = h('div', { class: 'fila' });
    res.append(ctrl);
    let idioma = 'es';
    const zonaG = h('div', { class: 'cm-dos-col' });
    res.append(zonaG);
    const dibujarG = () => {
      vaciar(zonaG);
      const a = h('div');
      const b = h('div');
      zonaG.append(a, b);
      dispersionSimple(a, {
        puntos: vars.map((v) => ({ x: ev.res[v].dimensiones * 4, y: mrr(v, idioma), color: colorDe(v), etiqueta: nombreDe(modeloDe(v)) })),
        x: { titulo: 'bytes por vector (float32, escala log)', log: true, formato: (v) => fmtBytes(v) }, y: { titulo: `MRR (${idioma === 'es' ? 'español' : 'inglés'})`, min: 0, max: 1 },
        frontera: true, alto: 260,
      });
      if (vel?.length) {
        const pts = vars.map((v) => { const x = vel.find((y) => y.modelo === modeloDe(v)); return x ? { x: x.ms_por_texto, y: mrr(v, idioma), color: colorDe(v), etiqueta: nombreDe(modeloDe(v)) } : null; }).filter(Boolean);
        dispersionSimple(b, { puntos: pts, x: { titulo: 'ms por texto (medido, escala log)', log: true, formato: (v) => fmtMs(v) }, y: { titulo: 'MRR', min: 0, max: 1 }, frontera: true, alto: 260 });
      } else {
        b.append(h('div', { class: 'caja-info' }, 'Para el gráfico de tiempo, mide la velocidad en el panel 13.'));
      }
    };
    segmentado(ctrl, [{ valor: 'es', texto: 'PREGUNTAS EN ESPAÑOL' }, { valor: 'en', texto: 'EN INGLÉS' }], { valor: idioma, alCambiar: (v) => { idioma = v; dibujarG(); } });
    dibujarG();
    // duelo bge-m3 vs nomic
    const V = (m) => vel?.find((x) => x.modelo === m);
    const F = (m) => ficha?.embedders?.find((x) => x.id === m);
    const duelo = [['bge-m3', 'bge-m3'], ['nomic-embed-text', 'nomic-embed-text+prefijos']].filter(([, v]) => ev.res[v]);
    if (duelo.length === 2) {
      const filas = [
        ['dimensiones', (m, v) => String(ev.res[v].dimensiones), 'menos'],
        ['ms por texto (medido)', (m) => (V(m) ? fmtMs(V(m).ms_por_texto) : '—'), 'menos'],
        ['textos/s en lotes de 32', (m) => { const l = V(m)?.lotes?.find((x) => x.lote === 32); return l ? num(l.textos_por_s, 0) : '—'; }, 'más'],
        ['MB por 1.000 vectores', (m, v) => num((ev.res[v].dimensiones * 4 * 1000) / 1e6, 2), 'menos'],
        ['GB por 1.000.000 de vectores', (m, v) => num((ev.res[v].dimensiones * 4 * 1e6) / 1e9, 2), 'menos'],
        ['tamaño del modelo en disco', (m) => fmtBytes(F(m)?.disco_bytes), 'menos'],
        ['hit@3 preguntas en español', (m, v) => pct(ev.res[v].resultados.es.hit3), 'más'],
        ['hit@3 preguntas en inglés', (m, v) => pct(ev.res[v].resultados.en.hit3), 'más'],
        ['MRR español', (m, v) => num(ev.res[v].resultados.es.mrr), 'más'],
      ];
      res.append(h('div', { class: 'etiqueta' }, 'Duelo bge-m3 (1024) vs nomic (768), con nomic usado como recomienda su autor (con prefijos)'));
      tablaSimple(res, ['medida', ...duelo.map(([m]) => nombreDe(m))], filas.map(([t, f]) => [t, ...duelo.map(([m, v]) => f(m, v))]));
    }
    res.append(h('div', { class: 'etiqueta' }, 'Tres escenarios (recomendación calculada con TUS mediciones)'));
    res.append(escenarios(ev, vel, ficha));
    res.append(enSimple('No hay "mejor modelo" en abstracto: hay mejor modelo **para tu caso**. Pocos documentos → elige por calidad (la memoria es irrelevante). Millones → la memoria y la velocidad mandan, y la [[cuantizacion|cuantización]] (panel 18) suele ganar a cambiar de modelo.'));
  }
}

function escenarios(ev, vel, ficha) {
  const caja = h('div', { class: 'cm-escenarios' });
  const vars = { 'all-minilm': 'all-minilm', 'nomic-embed-text': 'nomic-embed-text+prefijos', 'bge-m3': 'bge-m3', 'qwen3-embedding:4b': 'qwen3-embedding:4b+instruccion' };
  const disp = Object.entries(vars).filter(([, v]) => ev.res[v]);
  const mejorPor = (fn) => disp.reduce((a, b) => (fn(b) > fn(a) ? b : a));
  const tps = (m) => vel?.find((x) => x.modelo === m)?.lotes?.find((l) => l.lote === 32)?.textos_por_s;
  const ram = ficha?.ram_pc?.total_bytes || 16e9;
  // 1 · cafetería
  const [m1, v1] = mejorPor(([, v]) => ev.res[v].resultados.es.mrr);
  const t1 = tps(m1);
  caja.append(h('div', { class: 'cm-escenario' }, h('div', { class: 'cm-esc-tit' }, '☕ Cafetería: 500 documentos en español, PC sin GPU'),
    p(`Memoria: 500 × ${ev.res[v1].dimensiones * 4} B = **${fmtBytes(500 * ev.res[v1].dimensiones * 4)}** (nada). Manda la calidad en español: el mejor MRR es **${nombreDe(m1)}** (${num(ev.res[v1].resultados.es.mrr)}).${t1 ? ` Indexar 500 trozos con GPU: ${fmtSeg(500 / t1)}; sin GPU, varias veces más (mídelo con la casilla CPU del panel 13).` : ''}`),
    h('div', {}, 'Recomendación: ', chipModelo(m1), ' en float32. Sin GPU, mide antes la velocidad en CPU (panel 13): un modelo de 4.000 millones de parámetros como qwen3 será mucho más lento que bge-m3 (567 millones).')));
  // 2 · startup 10 M en inglés
  const filas = disp.map(([m, v]) => ({ m, v, mrr: ev.res[v].resultados.en.mrr, f32: ev.res[v].dimensiones * 4 * 1e7, i8: ev.res[v].dimensiones * 1e7, bin: (ev.res[v].dimensiones / 8) * 1e7 }));
  const caben = filas.filter((f) => f.i8 < ram / 2);
  const elegido = (caben.length ? caben : filas).reduce((a, b) => (b.mrr > a.mrr ? b : a));
  caja.append(h('div', { class: 'cm-escenario' }, h('div', { class: 'cm-esc-tit' }, '🚀 Startup: 10 millones de documentos en inglés'),
    tablaSimple(null, ['modelo', 'MRR (inglés)', 'float32', 'int8', 'binario'], filas.map((f) => [chipModelo(f.m), num(f.mrr), fmtBytes(f.f32), fmtBytes(f.i8), fmtBytes(f.bin)])),
    p(`Con tu RAM (${fmtBytes(ram)}), la regla "que el índice int8 use menos de la mitad" deja a **${nombreDe(elegido.m)}** como el de mejor calidad en inglés: ${fmtBytes(elegido.i8)} en int8 (originales en disco).${tps(elegido.m) ? ` Indexar 10 M de trozos a ${num(tps(elegido.m), 0)} textos/s: **${fmtSeg(1e7 / tps(elegido.m))}** con tu GPU.` : ''}`),
    h('div', {}, 'Recomendación: ', chipModelo(elegido.m), ' + cuantización int8 o binaria con rescore (panel 18).')));
  // 3 · soporte lleno de códigos
  const idx = ev.preguntas.map((q, i) => (q.tipo === 'códigos' ? i : -1)).filter((i) => i >= 0);
  const hitCod = (v) => idx.filter((i) => ev.res[v].resultados.es.rangos[i] <= 3).length / (idx.length || 1);
  const [m3] = mejorPor(([, v]) => hitCod(v) + ev.res[v].resultados.es.mrr / 100);
  caja.append(h('div', { class: 'cm-escenario' }, h('div', { class: 'cm-esc-tit' }, '🛠 Soporte técnico lleno de códigos (E-47, NB-2207…)'),
    p(`En las ${idx.length} preguntas de códigos, hit@3: ${disp.map(([m, v]) => `${nombreDe(m)} ${pct(hitCod(v))}`).join(' · ')}. Los códigos son "palabras raras": los embeddings los entienden a medias; [[bm25|BM25]] los encuentra literalmente.`),
    h('div', {}, 'Recomendación: ', chipModelo(m3), ' + ', h('a', { href: '#mapa?modo=hibrido' }, 'búsqueda híbrida con BM25'), ' (nivel 5).')));
  return caja;
}

export { chip, TIPOS };
