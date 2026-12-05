/**
 * Estación #similitud · panel 08 «Buscar = matriz × consulta» (N3.05 + comparaciones «Métricas de similitud» y
 * «Bucle vs vectorizado»).
 *
 *  ANTES       · 8 textos de Nébula ya convertidos (matriz M de 8 × 1024) y tu consulta q.
 *  LO DEL MEDIO· animación paso a paso: M @ q fila por fila → argsort (las filas se reordenan) → top-k.
 *  DESPUÉS     · el top-k y las 3 líneas de numpy que lo hacen (las mismas de la MiniBase del nivel 3).
 *  Experimento · ¿cambia el top-3 si cambias de métrica (coseno / punto / L2 / L1), con y sin normalizar?
 *  🔎          · bucle de Python frente a numpy, medido en el servidor.
 *
 * Endpoints: POST /api/similitud/busqueda, POST /api/similitud/bucle_vs_matriz.
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, animadorPasos, barras, cargando, conGlosario, crearLienzo, deslizador, h, leyenda, lectura,
  mostrarError, movimientoReducido, panel, prediccion, segmentado, toast, vaciar,
} from '../../componentes.js';
import { animar, fasesVerticales, fijo, profundizar, sp } from './util.js';

const TEXTOS = [
  'El latte cuesta $3.000',
  'El espresso cuesta $1.800',
  'La cafetería abre a las 7:00 de lunes a viernes',
  'Los fines de semana abrimos a las 9:00',
  'La Vesta 3000 muestra el error E-47 cuando falta agua',
  'La leche de avena, almendra o coco cuesta $400 adicionales',
  'Nuestros granos de café vienen de Colombia y Etiopía',
  'El wifi es gratuito y la clave viene en el ticket',
];
const CONSULTAS = ['¿Cuánto vale un café con leche?', 'La máquina pita y no sale café', '¿A qué hora abren el sábado?', '¿De dónde es el café?'];
const METRICAS = [
  { id: 'coseno', nombre: 'coseno', sentido: '↑', mayor: true },
  { id: 'punto', nombre: 'producto punto', sentido: '↑', mayor: true },
  { id: 'l2', nombre: 'euclidiana L2', sentido: '↓', mayor: false },
  { id: 'l1', nombre: 'Manhattan L1', sentido: '↓', mayor: false },
];
const FILA = 34;   // alto de cada fila de la matriz animada (px)

function dibujarBarcode(v, color) {
  return (c, w, alto) => {
    c.fillStyle = '#080c15';
    c.fillRect(0, 0, w, alto);
    if (!v) return;
    let mx = 0;
    for (let i = 0; i < v.length; i++) mx = Math.max(mx, Math.abs(v[i]));
    const medio = alto / 2;
    const bw = w / v.length;
    for (let i = 0; i < v.length; i++) {
      const y = (v[i] / (mx || 1)) * (medio - 1);
      c.fillStyle = v[i] >= 0 ? color : alfa(color, 0.55);
      c.fillRect(i * bw, y >= 0 ? medio - y : medio, Math.max(1, bw), Math.abs(y) || 0.5);
    }
  };
}

export function panelBusqueda(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Buscar = matriz × consulta', acento: 'consulta',
    queVes: 'Ocho textos de Nébula guardados como una **matriz** (8 filas × 1024 números) y tu pregunta como un vector. Buscar es: multiplicar la matriz por la consulta (8 puntajes de una vez), **ordenar** (`argsort`) y quedarte con los primeros ([[top-k]]). Es lo mismo que hace la MiniBase que programas en el nivel 3.',
    ayuda: 'Como los vectores de [[bge-m3]] están [[normalizar|normalizados]], cada producto fila·consulta ya es el [[coseno]]. Esta forma de buscar (comparar con **todas** las filas) se llama [[busqueda-exacta|búsqueda exacta]] o fuerza bruta; con millones de filas, las bases como [[qdrant|Qdrant]] usan índices aproximados ([[hnsw|HNSW]]) para no mirar todas.',
  });
  rejilla.append(p);

  // ---- entrada
  const input = h('input', { type: 'text', class: 'campo-consulta', maxlength: 200, 'aria-label': 'Tu consulta' });
  input.value = ctx.params?.q || CONSULTAS[0];
  const btn = h('button', { class: 'btn btn-consulta', type: 'button' }, '▶ Buscar');
  btn.onclick = () => buscar(true);
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') buscar(true); });
  const zonaError = h('div');
  p.cuerpo.append(
    h('div', { class: 'sim-busq-entrada' }, input, btn),
    h('div', { class: 'sim-sugerencias', style: { margin: '6px 0 10px' } }, 'Prueba:',
      CONSULTAS.map((q) => h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => { input.value = q; buscar(true); } }, `«${q}»`))),
    zonaError);

  const f = fasesVerticales(p.cuerpo, ['tus 8 textos ya son una matriz; tu pregunta, un vector', 'M @ q → argsort → top-k, paso a paso', 'el top-k y el código que lo hace']);

  // ---- ANTES
  const resumenAntes = h('div', { class: 'mono', style: { fontSize: '12.5px' } }, 'esperando datos…');
  f.antes.append(resumenAntes,
    leyenda(null, [{ color: COLORES.vector, etiqueta: 'filas de M: los textos (vectores)' }, { color: COLORES.consulta, etiqueta: 'q: tu consulta' }, { color: COLORES.top, etiqueta: 'top-k' }]));

  // ---- LO DEL MEDIO: matriz animada
  const zonaAnim = h('div');
  const cuentaEl = h('div', { class: 'mono sim-busq-cuenta' }, ' ');
  const filaQ = h('div', { class: 'sim-mat-fila consulta' }, h('span', { class: 'idx' }, 'q'), h('span', { class: 'txt' }, ''), h('div', { class: 'cod' }), h('span', { class: 'pts' }, 'puntaje'));
  const mat = h('div', { class: 'sim-mat', style: { height: `${TEXTOS.length * FILA}px` } });
  f.medio.append(zonaAnim, h('div', { class: 'sim-mat-envoltura' }, filaQ, mat), cuentaEl,
    lectura('cada fila: el índice, el texto, sus 1024 números (rayitas) y el puntaje fila·consulta · la barra verde crece con el puntaje'));
  const kSel = deslizador(f.medio, { etiqueta: 'k (cuántos resultados te quedas)', min: 1, max: 5, paso: 1, valor: 3, alCambiar: () => { if (anim.indice() >= 3) pasoTopK(); pintarDespues(); } });

  let r = null;     // última respuesta de /api/similitud/busqueda
  let filas = [];   // [{el, lz, pts, barra}]
  const lienzos = [];
  ctx.alSalir(() => lienzos.forEach((l) => l.destruir()));
  const lzQ = crearLienzo(filaQ.querySelector('.cod'), { alto: 22, dibujar: (c, w, alto) => dibujarBarcode(r?.vector_consulta, COLORES.consulta)(c, w, alto) });
  lienzos.push(lzQ);

  function construirMatriz() {
    vaciar(mat);
    lienzos.splice(1).forEach((l) => l.destruir());
    filas = r.textos.map((t, i) => {
      const cod = h('div', { class: 'cod' });
      const pts = h('span', { class: 'pts' }, '');
      const barra = h('span', { class: 'barra-pts' });
      const el = h('div', { class: 'sim-mat-fila', style: { top: `${i * FILA}px` } },
        h('span', { class: 'idx' }, String(i)), h('span', { class: 'txt', title: t }, t), cod, h('span', { class: 'pts-caja' }, barra, pts));
      mat.append(el);
      const lz = crearLienzo(cod, { alto: 22, dibujar: dibujarBarcode(r.matriz[i], COLORES.vector) });
      lienzos.push(lz);
      return { el, lz, pts, barra };
    });
    lzQ.redibujar();
    filaQ.querySelector('.txt').textContent = r.consulta;
  }

  function ponerPuntaje(i, visible) {
    const fl = filas[i];
    fl.pts.textContent = visible ? fijo(r.sims[i]) : '';
    fl.barra.style.width = visible ? `${Math.max(0, r.sims[i]) * 100}%` : '0%';
  }
  function ponerOrden(ordenado, ms = 0) {
    filas.forEach((fl, i) => {
      fl.el.style.transitionDuration = `${movimientoReducido() ? 0 : ms}ms`;
      fl.el.style.top = `${(ordenado ? r.orden.indexOf(i) : i) * FILA}px`;
    });
  }
  function marcarTop(k) {
    filas.forEach((fl, i) => {
      const rango = r.orden.indexOf(i);
      fl.el.classList.toggle('top', k > 0 && rango < k);
      fl.el.classList.toggle('apagada', k > 0 && rango >= k);
    });
  }
  function limpiarMarcas() { filas.forEach((fl) => fl.el.classList.remove('activa', 'top', 'apagada')); }

  function pasoTopK() {
    filas.forEach((_, i) => ponerPuntaje(i, true));
    ponerOrden(true, 0);
    marcarTop(kSel.valor());
    const k = kSel.valor();
    cuentaEl.textContent = `top_k = orden[:${k}] = [${r.orden.slice(0, k).join(', ')}]`;
  }

  const pasos = [
    {
      titulo: 'La matriz y la consulta',
      explicacion: 'Cada fila de **M** es el [[vector]] de un texto: lo calculaste una vez, al indexar. **q** es tu pregunta, convertida con el mismo modelo ([[bge-m3]]). Las 1024 rayitas de cada fila son sus números.',
      duracion: 1400,
      ejecutar: () => {
        if (!r) return;
        limpiarMarcas(); ponerOrden(false); filas.forEach((_, i) => ponerPuntaje(i, false));
        cuentaEl.textContent = `M: ${r.textos.length} filas × ${r.dimensiones} columnas · q: ${r.dimensiones} números`;
      },
    },
    {
      titulo: 'M @ q: fila por fila',
      explicacion: 'Multiplicar una **matriz por un vector** es hacer el [[producto-punto|producto punto]] de **cada fila** con q: 1024 multiplicaciones y una suma por fila. numpy hace las 8 de golpe con `M @ q`; aquí las ves una a una.',
      duracion: 600,
      ejecutar: async ({ velocidad, senal }) => {
        if (!r) return;
        limpiarMarcas(); ponerOrden(false); filas.forEach((_, i) => ponerPuntaje(i, false));
        const n = filas.length;
        for (let i = 0; i < n; i++) {
          filas.forEach((fl, j) => fl.el.classList.toggle('activa', j === i));
          cuentaEl.textContent = `fila ${i} · q = m${i}[0]·q[0] + … + m${i}[1023]·q[1023] = ${fijo(r.sims[i])}`;
          await animar(380 / velocidad, senal, (k) => {
            filas[i].pts.textContent = fijo(r.sims[i] * k);
            filas[i].barra.style.width = `${Math.max(0, r.sims[i] * k) * 100}%`;
          });
        }
        filas.forEach((fl) => fl.el.classList.remove('activa'));
        cuentaEl.textContent = `sims = M @ q = [${r.sims.map((s) => fijo(s, 2)).join(', ')}]`;
      },
    },
    {
      titulo: 'argsort: ordenar de mayor a menor',
      explicacion: '`np.argsort(-sims)` no devuelve los puntajes ordenados sino **los índices** de las filas, de la más parecida a la menos. Mira cómo suben las filas con más puntaje (el signo − es para ordenar de mayor a menor).',
      duracion: 1600,
      ejecutar: ({ velocidad }) => {
        if (!r) return;
        limpiarMarcas(); filas.forEach((_, i) => ponerPuntaje(i, true));
        ponerOrden(true, 900 / velocidad);
        cuentaEl.textContent = `orden = np.argsort(-sims) = [${r.orden.join(', ')}]`;
      },
    },
    {
      titulo: 'top-k: quedarse con los primeros',
      explicacion: 'Te quedas con los **k** primeros índices: ese es el [[top-k]] que se le pasa al [[llm]] como contexto en [[rag|RAG]]. Mueve el deslizador **k** para cambiarlo.',
      duracion: 1200,
      ejecutar: () => { if (r) pasoTopK(); },
    },
  ];
  const anim = animadorPasos(zonaAnim, { pasos });
  ctx.alSalir(() => anim.destruir());

  // ---- DESPUÉS
  const listaTop = h('div', { class: 'sim-busq-top' });
  const codigo = h('pre', { class: 'sim-codigo' });
  const tiempos = h('p', { class: 'secundario', style: { fontSize: '12.5px' } });
  f.despues.append(listaTop, codigo, tiempos);
  function pintarDespues() {
    if (!r) return;
    const k = kSel.valor();
    vaciar(listaTop).append(...r.orden.slice(0, k).map((i, pos) => h('div', { class: 'sim-busq-res' },
      h('span', { class: 'rango' }, `#${pos + 1}`), h('span', { class: 'idx mono' }, `fila ${i}`), h('span', {}, r.textos[i]), h('span', { class: 'mono vr' }, fijo(r.sims[i])))));
    codigo.textContent = [
      `sims  = M @ q                # (${r.textos.length}, ${r.dimensiones}) @ (${r.dimensiones},) → ${r.textos.length} puntajes`,
      `orden = np.argsort(-sims)    # [${r.orden.join(', ')}]`,
      `top_k = orden[:${k}]              # [${r.orden.slice(0, k).join(', ')}]`,
    ].join('\n');
    vaciar(tiempos).append(conGlosario(`numpy tardó **${r.us_busqueda} µs** en multiplicar y ordenar. Convertir los ${r.textos.length + 1} textos con bge-m3 tardó ${r.ms_embed} ms: en una búsqueda real casi todo el tiempo se va en el modelo, no en la cuenta. Es la misma idea que \`MiniBase.buscar()\` del nivel 3 (lección 02): \`sims = self.vectores @ q\` y \`np.argsort(-sims)[:k]\`.`));
  }

  // ---- experimento: cambiar la métrica
  const zonaExp = h('div', { class: 'sim-busq-exp' });
  p.cuerpo.append(h('div', { class: 'experimento-titulo', style: { marginTop: '14px' } }, h('span', { class: 'si' }, 'SI CAMBIAS LA MEDIDA'), ' → ', h('span', { class: 'pasa' }, '¿CAMBIA EL RESULTADO?')), zonaExp);

  function pintarExperimento() {
    vaciar(zonaExp);
    const n = r.normalizados.orden;
    const mismo3 = n.l2.slice(0, 3).join() === n.coseno.slice(0, 3).join();
    const invertido = n.l2[0] === n.coseno[n.coseno.length - 1];
    const tablaZona = h('div', { class: 'oculto' });
    prediccion(zonaExp, {
      pregunta: `Con estos vectores **normalizados** (largo 1), si ordenas por **distancia L2** en vez de por **coseno**, ¿cambia el top-3 de «${r.consulta}»?`,
      opciones: ['Sí, cambia el orden', 'No: sale exactamente el mismo top-3', 'Sale al revés: lo más cercano queda último'],
      correcta: mismo3 ? 1 : invertido ? 2 : 0,
      alRevelar: async () => { tablaZona.classList.remove('oculto'); return mismo3; },
      explicacion: () => (mismo3
        ? `Mismo top-3: [${n.coseno.slice(0, 3).join(', ')}]. Con largo 1, la [[distancia-euclidiana|distancia L2]] es √(2 − 2·cos θ): **más coseno = menos distancia**, siempre. Los números son otros y el sentido se invierte (en L2 gana el **menor**), pero el orden es idéntico. Cambia la medida y el tipo de vectores abajo para ver cuándo sí cambia.`
        : `Cambió: coseno [${n.coseno.slice(0, 3).join(', ')}] y L2 [${n.l2.slice(0, 3).join(', ')}]. Revisa si hay empates muy ajustados: con largo 1 la teoría dice que deberían ordenar igual.`),
    });
    zonaExp.append(tablaZona);
    let modo = 'normalizados';
    const sel = h('div', { class: 'fila', style: { gap: '8px 12px' } }, h('span', { class: 'etiqueta' }, 'Vectores'));
    segmentado(sel, [
      { valor: 'normalizados', texto: 'Normalizados (largo 1)', tip: '/api/embed de Ollama: lo que usa todo el curso' },
      { valor: 'sin_normalizar', texto: 'Sin normalizar (largo ≈ 26)', tip: 'Endpoint legado /api/embeddings: misma dirección, largo distinto en cada texto' },
    ], { valor: modo, alCambiar: (v) => { modo = v; pintarTabla(); } });
    const zonaTabla = h('div');
    const veredicto = h('div');
    tablaZona.append(sel, zonaTabla, veredicto);

    function pintarTabla() {
      const d = r[modo];
      const rangoDe = (m, i) => d.orden[m].indexOf(i);
      const t = h('table', { class: 'tabla sim-tabla-busq' },
        h('thead', {}, h('tr', {}, h('th', { class: 'num' }, '#'), h('th', {}, 'texto'),
          modo === 'sin_normalizar' ? h('th', { class: 'num' }, 'largo |v|') : null,
          METRICAS.map((m) => h('th', { class: 'num', 'data-tip': m.mayor ? 'mayor = más parecido' : 'menor = más parecido' }, `${m.nombre} ${m.sentido}`)))),
        h('tbody', {}, r.textos.map((t2, i) => h('tr', {},
          h('td', { class: 'num mono' }, String(i)), h('td', {}, t2),
          modo === 'sin_normalizar' ? h('td', { class: 'num mono' }, fijo(d.normas[i], 2)) : null,
          METRICAS.map((m) => {
            const rg = rangoDe(m.id, i);
            const v = d.valores[m.id][i];
            return h('td', { class: `num mono ${rg < 3 ? 'vr' : ''}` }, Math.abs(v) >= 100 ? fijo(v, 1) : fijo(v), h('small', { class: 'secundario' }, ` #${rg + 1}`));
          })))));
      vaciar(zonaTabla).append(h('div', { class: 'tabla-envoltura' }, t),
        lectura(`verde = entra en el top-3 de esa medida · #n = puesto · ${modo === 'sin_normalizar' ? `consulta: largo ${fijo(d.norma_consulta, 2)}` : 'todos los largos valen 1'}`));
      const top3 = Object.fromEntries(METRICAS.map((m) => [m.id, d.orden[m.id].slice(0, 3)]));
      const ref = top3.coseno.join();
      const distintas = METRICAS.filter((m) => top3[m.id].join() !== ref);
      const maxPunto = Math.max(...d.valores.punto);
      vaciar(veredicto).append(
        h('div', { class: 'sim-chips', style: { margin: '6px 0' } }, METRICAS.map((m) => h('span', { class: `sim-chip ${top3[m.id].join() === ref ? 'ok' : 'cambia'}` }, `${m.nombre}: [${top3[m.id].join(', ')}]`))),
        h('div', { class: distintas.length ? 'caja-aviso' : 'caja-info' }, conGlosario(modo === 'normalizados'
          ? `${distintas.length ? `Cambia el top-3 con: **${distintas.map((m) => m.nombre).join(', ')}**. ` : 'Las cuatro medidas dan el **mismo top-3**. '}Con largo 1, coseno y producto punto son **el mismo número** y la L2 ordena igual (√(2 − 2·cos)). La [[distancia-manhattan|L1]] no es una función del coseno: suele coincidir, pero puede intercambiar dos resultados muy parejos (prueba «La máquina pita y no sale café»).`
          : `Mismas direcciones, largos distintos (de ${fijo(Math.min(...d.normas), 1)} a ${fijo(Math.max(...d.normas), 1)}). El **coseno no cambia** (divide por los largos). El **producto punto** ya no está entre −1 y 1 (llega a ${fijo(maxPunto, 1)}) y premia a los vectores más largos; L2 y L1 también miden el largo. ${distintas.length ? `Aquí cambia el top-3 con: **${distintas.map((m) => m.nombre).join(', ')}**.` : 'Con esta consulta el top-3 aguanta, porque los largos se parecen mucho (prueba «La máquina pita y no sale café»).'} Por eso se [[normalizar|normaliza]] antes de guardar, o se usa el coseno.`)));
    }
    pintarTabla();
  }

  // ---- búsqueda
  let enCurso = 0;
  async function buscar(reproducir) {
    const q = input.value.trim();
    if (!q) { toast('Escribe una consulta.', { tipo: 'aviso' }); return; }
    const mio = ++enCurso;
    btn.disabled = true;
    p.ponerEstado('vivo');
    try {
      const res = await post('/api/similitud/busqueda', { textos: TEXTOS, consulta: q }, { senal: ctx.senal });
      if (mio !== enCurso) return;
      r = res;
      vaciar(zonaError);
      vaciar(resumenAntes).append(
        h('div', {}, sp('vb', 'q'), ` = «${r.consulta}» → ${r.dimensiones} números`),
        h('div', {}, sp('va', 'M'), ` = ${r.textos.length} textos × ${r.dimensiones} números (una fila por texto, índices 0 a ${r.textos.length - 1})`),
        h('ol', { start: 0, class: 'sim-busq-lista' }, r.textos.map((t) => h('li', {}, t))));
      construirMatriz();
      pintarDespues();
      pintarExperimento();
      p.ponerEstado(null);
      anim.reiniciar();
      if (reproducir) anim.reproducir(); else anim.irA(0);
    } catch (e) {
      if (e?.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(zonaError, e, { reintentar: () => buscar(reproducir), vaciarAntes: true });
    } finally {
      if (mio === enCurso) btn.disabled = false;
    }
  }
  buscar(false);

  // 🔎 Profundizar · bucle vs numpy
  p.cuerpo.append(profundizar('¿por qué una multiplicación de matriz y no un bucle?', (cuerpo) => {
    cuerpo.append(h('p', {}, conGlosario('Podrías calcular los puntajes con un bucle de Python: para cada fila, multiplicar sus 1024 números por los de la consulta y sumar. Da **exactamente** lo mismo… pero mucho más lento. El servidor lo mide ahora con vectores al azar:')));
    const nSel = deslizador(cuerpo, { etiqueta: 'filas (textos guardados)', min: 1000, max: 10000, paso: 1000, valor: 5000, formato: (v) => v.toLocaleString('es') });
    const zonaR = h('div');
    const btnM = h('button', { class: 'btn btn-chico btn-primario', type: 'button' }, '▶ Medir bucle vs numpy');
    cuerpo.append(h('div', { class: 'fila' }, btnM), zonaR);
    btnM.onclick = async () => {
      btnM.disabled = true;
      cargando(zonaR, 'Ejecutando el bucle de Python (puede tardar un segundo)…');
      try {
        const m = await post('/api/similitud/bucle_vs_matriz', { n: nSel.valor() }, { senal: ctx.senal });
        vaciar(zonaR);
        barras(zonaR, [
          { etiqueta: 'bucle de Python', valor: m.ms_bucle, color: COLORES.error, detalle: `${m.multiplicaciones.toLocaleString('es')} multiplicaciones, una a una` },
          { etiqueta: 'numpy: M @ q', valor: m.ms_numpy, color: COLORES.top, detalle: 'la misma cuenta, en código compilado' },
        ], { min: 0, formato: (v) => `${v < 1 ? fijo(v, 3) : fijo(v, 1)} ms`, lectura: 'barra más larga = más tiempo (menos es mejor)' });
        zonaR.append(h('p', {}, conGlosario(`${m.n.toLocaleString('es')} filas × ${m.dimensiones} = **${m.multiplicaciones.toLocaleString('es')} multiplicaciones**. Bucle: **${fijo(m.ms_bucle, 1)} ms**; numpy: **${fijo(m.ms_numpy, 3)} ms** → unas **${m.veces_mas_rapido.toLocaleString('es')} veces** más rápido. ¿Mismo top-5? ${m.mismo_top5 ? '✔ sí' : '✖ no'} (diferencia máxima entre puntajes: ${m.diferencia_maxima.toExponential(1)}, puro redondeo). Python interpreta cada \`a * b\` por separado; numpy hace todo el bloque en código compilado y usa instrucciones del procesador que multiplican varios números a la vez.`)));
      } catch (e) {
        if (e?.name !== 'AbortError') mostrarError(zonaR, e, { reintentar: () => btnM.click() });
      } finally { btnM.disabled = false; }
    };
  }));
  return p;
}
