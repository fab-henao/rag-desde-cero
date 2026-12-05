/**
 * qdrant/hnsw_extra.js — experimentos extra del panel 06 (HNSW de juguete) de la estación #qdrant.
 *
 *   06·B  Si cambias M (vecinos por nodo) → recall, comparaciones, enlaces y memoria          N3.14 · comparación "HNSW m"
 *   🔎 06·C  ef_construct: tiempo de construcción vs recall con ef fijo                       N3.15 · "HNSW ef_construct"
 *   🔎 06·D  IVF de juguete: celdas de Voronoi y nprobe                                       N3.11 · "IVF" y "Tipos de índice"
 *   🔎 06·E  Recall del índice vs hit@3: cambiar ef no es cambiar de modelo (Qdrant real)      N5.04 · "Recall del índice vs recall del RAG"
 *
 * Los tres primeros corren en el navegador (qdrant/juguete.js); el último usa /api/qdrant_extra/hnsw/modelos.
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, barras, cargando, conGlosario, crearLienzo, experimento, h, lectura, leyenda, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import { buscarFuerzaBruta, buscarIvf, crearIvf, crearMundo, medirHnsw, medirIvf } from './juguete.js';
import { API, bloque, lineas, miles, nota, pct, profundizar } from './util.js';

const bytes = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(0)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(1)} KB` : `${b} B`);

export function extrasHnsw(cont, p, ctx) {
  bloqueM(cont);
  profundizar(cont, '[[ef-construct|ef_construct]]: construir con más cuidado, ¿sirve?', (c) => bloqueEfc(c));
  profundizar(cont, 'Otro índice: [[ivf|IVF]] de juguete (celdas y `nprobe`)', (c) => bloqueIvf(c, ctx));
  profundizar(cont, '[[recall]] del índice vs [[hit-rate|hit@3]]: ¿el problema es el índice o el modelo?', (c) => bloqueModelos(c, p, ctx));
}

// ------------------------------------------------------------------ 06·B M
function bloqueM(cont) {
  const b = bloque(cont, {
    codigo: '06·B', titulo: 'Si cambias M (vecinos por nodo) → pasa esto', acento: 'consulta',
    queVes: 'Mueve **M** en los controles de arriba y mira cómo se redibuja el grafo. Aquí se mide, para cada M, con 500 consultas al azar y ef = 1: el [[recall]] (acierta el más cercano), las comparaciones por consulta, los enlaces que guarda el grafo y lo que ocuparían en memoria.',
  });
  experimento(b.cuerpo, {
    siHaces: 'Construyes el grafo con **M = 2, 4, 8 y 16** ([[parametro-m|vecinos por nodo]]; en el piso 0 cada nodo puede guardar hasta 2·M) y buscas con el mismo ef = 1.',
    pregunta: '¿Qué pasa al subir M?',
    opciones: ['Todo mejora gratis', 'Sube el recall, pero cada búsqueda hace más comparaciones y el grafo ocupa más memoria', 'Baja el recall: demasiados caminos confunden'],
    correcta: 1,
    ejecutar: async (res) => {
      const filas = [2, 4, 8, 16].map((M) => {
        const m = crearMundo({ M, efc: 16 });
        const r = medirHnsw(m, 1);
        return { M, ...r, enlaces: m.enlaces, comps: r.comps, constr: m.compsConstruccion };
      });
      const g = h('div', { class: 'qd-hnsw-tabla' });
      res.append(g);
      const c1 = h('div');
      const c2 = h('div');
      g.append(c1, c2);
      c1.append(h('div', { class: 'etiqueta' }, 'RECALL · acierta el más cercano (ef = 1)'));
      barras(c1, filas.map((f) => ({ etiqueta: `M = ${f.M}`, valor: f.recall * 100, color: COLORES.top })), { max: 100, formato: (v) => `${v.toFixed(0)} %`, lectura: 'más M → acierta más' });
      c2.append(h('div', { class: 'etiqueta' }, 'COMPARACIONES POR CONSULTA (fuerza bruta = 80)'));
      barras(c2, filas.map((f) => ({ etiqueta: `M = ${f.M}`, valor: f.comps, color: COLORES.consulta })), { max: 80, formato: (v) => v.toFixed(1), lectura: 'más M → cada salto revisa más vecinos' });
      res.append(h('table', { class: 'tabla qx-mini' },
        h('thead', {}, h('tr', {}, ...['M', 'enlaces en el juguete', '× 4 bytes', 'fórmula N × M × 2 × 4 B (80 pts)', 'con 1 millón de vectores'].map((t) => h('th', { class: 'num' }, t)))),
        h('tbody', {}, filas.map((f) => h('tr', {}, h('td', { class: 'num' }, String(f.M)), h('td', { class: 'num' }, miles(f.enlaces)), h('td', { class: 'num' }, bytes(f.enlaces * 4)),
          h('td', { class: 'num' }, bytes(80 * f.M * 2 * 4)), h('td', { class: 'num' }, bytes(1e6 * f.M * 2 * 4)))))),
      lectura('memoria de enlaces ≈ N × M × 2 × 4 bytes (piso 0, ids de 4 bytes) · los vectores de 1 millón × 1024 dims ocupan 4,1 GB'));
      return filas;
    },
    explicacion: (_e, _a, f) => `Real: M = 2 → recall ${pct(f[0].recall)} con ${f[0].comps.toFixed(1)} comparaciones; M = 16 → ${pct(f[3].recall)} con ${f[3].comps.toFixed(1)} (¡casi la mitad de los 80 puntos!). Más vecinos = más caminos para no quedarse atascado, pero cada paso revisa más vecinos y el grafo guarda más enlaces: con 1 millón de vectores y M = 16 (el valor por defecto de Qdrant) son ~${bytes(1e6 * 16 * 2 * 4)} solo de enlaces, frente a 4,1 GB de vectores. M se fija al crear la colección (\`hnsw_config.m\`): cambiarlo obliga a reconstruir el grafo.`,
  });
}

// ------------------------------------------------------------------ 🔎 06·C ef_construct
function bloqueEfc(cont) {
  const b = bloque(cont, {
    codigo: '06·C', titulo: 'ef_construct: tiempo de construcción vs recall', acento: 'consulta',
    queVes: 'Al insertar cada punto, HNSW busca sus vecinos con una lista de **ef_construct** candidatos. Aquí se construye el grafo de juguete (M = 2) con ef_construct de 1 a 64 y, con la búsqueda fija (ef = 1), se mide el recall. El "tiempo" de construcción se cuenta en **distancias calculadas** (y en ms de tu navegador).',
  });
  experimento(b.cuerpo, {
    siHaces: 'Construyes el mismo grafo con **ef_construct = 1, 2, 4… 64** (M = 2 fijo) y buscas siempre con ef = 1.',
    pregunta: '¿Qué pasa?',
    opciones: ['El recall no cambia: ef_construct solo afecta a construir', 'Construir cuesta cada vez más; el recall sube al principio y luego se estanca', 'Cuanto más alto, más rápida la búsqueda'],
    correcta: 1,
    ejecutar: async (res) => {
      const filas = [1, 2, 4, 8, 16, 32, 64].map((efc) => {
        const m = crearMundo({ M: 2, efc });
        return { efc, ...medirHnsw(m, 1), constr: m.compsConstruccion, ms: m.msConstruccion, enlaces: m.enlaces };
      });
      const g = h('div', { class: 'qx-dos' });
      res.append(g);
      const c1 = h('div');
      const c2 = h('div');
      g.append(c1, c2);
      lineas(c1, { series: [{ nombre: 'recall (ef = 1)', color: COLORES.top, puntos: filas.map((f) => ({ x: f.efc, y: f.recall * 100 })) }], ejeX: 'ef_construct (escala log)', ejeY: 'recall %', logX: true, minY: 0, maxY: 100, formatoY: (v) => v.toFixed(0), lectura: 'sube y se estanca' });
      c2.append(h('div', { class: 'etiqueta' }, 'COSTO DE CONSTRUIR (distancias calculadas)'));
      barras(c2, filas.map((f) => ({ etiqueta: `ef_construct ${f.efc}`, valor: f.constr, color: COLORES.consulta, detalle: `${f.ms.toFixed(1)} ms en tu navegador` })), { formato: (v) => miles(v), lectura: 'más ef_construct → construir cuesta más (la memoria final es la misma)' });
      return filas;
    },
    explicacion: (_e, _a, f) => {
      const a = f[0];
      const m = f.find((x) => x.efc === 16);
      const z = f[f.length - 1];
      return `Real: ef_construct 1 → recall ${pct(a.recall)} (${miles(a.constr)} distancias); 16 → ${pct(m.recall)} (${miles(m.constr)}); 64 → ${pct(z.recall)} (${miles(z.constr)}). Con más candidatos cada punto encuentra vecinos mejores y el grafo navega mejor, hasta que ya no hay nada que mejorar. No cambia la memoria (siguen siendo M enlaces) ni el costo de buscar. En Qdrant vale 100 por defecto (\`hnsw_config.ef_construct\`); con 80 puntos el techo llega antes.`;
    },
  });
}

// ------------------------------------------------------------------ 🔎 06·D IVF
function bloqueIvf(cont, ctx) {
  const b = bloque(cont, {
    codigo: '06·D', titulo: 'IVF de juguete: celdas de Voronoi y nprobe', acento: 'consulta',
    queVes: 'Los mismos 80 puntos agrupados con [[k-means]] en **8 celdas** (cada zona de color = los puntos cuyo centro ◆ más cercano es ese). Para buscar, [[ivf|IVF]] mira qué centros están más cerca de la consulta y revisa solo los puntos de las **nprobe** celdas más cercanas (en ámbar). Haz clic para mover la consulta.',
  });
  const mundo = crearMundo();
  let nlist = 8;
  let ivf = crearIvf(mundo, nlist);
  let nprobe = 1;
  let q = { x: 0.47, y: 0.5 };
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'celdas (nlist)'));
  segmentado(fila, [4, 8, 16].map((v) => ({ valor: String(v), texto: String(v) })), { valor: '8', alCambiar: (v) => { nlist = +v; ivf = crearIvf(mundo, nlist); nprobe = Math.min(nprobe, nlist); pintarNprobe(); actualizar(); } });
  fila.append(h('span', { class: 'etiqueta' }, 'nprobe'));
  const zonaNp = h('span');
  fila.append(zonaNp);
  let segNp = null;
  function pintarNprobe() {
    vaciar(zonaNp);
    const vals = [1, 2, 3, 4, 8, 16].filter((v) => v <= nlist);
    segNp = segmentado(zonaNp, vals.map((v) => ({ valor: String(v), texto: String(v) })), { valor: String(vals.includes(nprobe) ? nprobe : 1), alCambiar: (v) => { nprobe = +v; actualizar(); } });
    if (!vals.includes(nprobe)) nprobe = 1;
  }
  pintarNprobe();
  b.cuerpo.append(fila);
  leyenda(b.cuerpo, [
    { color: COLORES.consulta, etiqueta: '★ consulta · celdas revisadas' },
    { color: COLORES.vector, etiqueta: 'puntos revisados (brillantes)', forma: 'circulo' },
    { color: COLORES.top, etiqueta: 'el mejor que encontró', forma: 'circulo' },
    { color: COLORES.error, etiqueta: 'el verdadero más cercano, si IVF no lo vio', forma: 'circulo' },
  ]);
  const grid = h('div', { class: 'qx-ivf' });
  const lienzoCont = h('div', { class: 'qd-hnsw-lienzo' });
  const lado = h('div', { class: 'pila' });
  grid.append(lienzoCont, lado);
  b.cuerpo.append(grid);
  const PAD = 18;
  const tonos = ['#3a4b68', '#2b3a55', '#334866', '#283650', '#3d4f6e', '#2f3f5c', '#36486a', '#2a3854', '#3b4c6c', '#2c3b58', '#38496a', '#2d3c59', '#3c4d6d', '#2e3d5a', '#394a6b', '#2b3957'];
  let res = null;
  let fb = null;
  const lz = crearLienzo(lienzoCont, {
    alto: 330,
    dibujar: (c, w, alto) => {
      const aPx = (x, y) => [PAD + x * (w - 2 * PAD), PAD + y * (alto - 2 * PAD)];
      c.fillStyle = '#080c15';
      c.fillRect(0, 0, w, alto);
      const paso = 3;
      const sondas = new Set(res?.celdas || []);
      let anterior = [];
      for (let py = 0; py < alto; py += paso) {
        const filaAct = [];
        for (let px = 0, ix = 0; px < w; px += paso, ix++) {
          const x = (px - PAD) / (w - 2 * PAD);
          const y = (py - PAD) / (alto - 2 * PAD);
          let mj = 0;
          let md = Infinity;
          ivf.centros.forEach((ce, j) => { const d = (ce.x - x) ** 2 + (ce.y - y) ** 2; if (d < md) { md = d; mj = j; } });
          filaAct.push(mj);
          const borde = (ix > 0 && filaAct[ix - 1] !== mj) || (anterior.length && anterior[ix] !== mj);
          c.fillStyle = borde ? 'rgba(215,222,233,0.45)' : sondas.has(mj) ? alfa(COLORES.consulta, 0.18) : alfa(tonos[mj % tonos.length], 0.3);
          c.fillRect(px, py, paso, paso);
        }
        anterior = filaAct;
      }
      const revisados = new Set(res?.revisados || []);
      for (const pt of mundo.pts) {
        const [px, py] = aPx(pt.x, pt.y);
        c.beginPath(); c.arc(px, py, 3.5, 0, Math.PI * 2);
        c.fillStyle = alfa(COLORES.vector, revisados.has(pt.id) ? 1 : 0.25);
        c.fill();
      }
      ivf.centros.forEach((ce) => {
        const [px, py] = aPx(ce.x, ce.y);
        c.beginPath(); c.moveTo(px, py - 6); c.lineTo(px + 5, py); c.lineTo(px, py + 6); c.lineTo(px - 5, py); c.closePath();
        c.fillStyle = '#d7dee9'; c.fill();
      });
      if (res) {
        const [mx, my] = aPx(mundo.pts[res.mejor].x, mundo.pts[res.mejor].y);
        c.strokeStyle = COLORES.top; c.lineWidth = 2.5; c.beginPath(); c.arc(mx, my, 8, 0, Math.PI * 2); c.stroke();
        if (fb.mejor !== res.mejor) {
          const [tx, ty] = aPx(mundo.pts[fb.mejor].x, mundo.pts[fb.mejor].y);
          c.strokeStyle = COLORES.error; c.lineWidth = 2; c.setLineDash([3, 3]); c.beginPath(); c.arc(tx, ty, 12, 0, Math.PI * 2); c.stroke(); c.setLineDash([]);
        }
      }
      const [qx, qy] = aPx(q.x, q.y);
      c.beginPath();
      for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5; const rr = i % 2 ? 4.5 : 10; c.lineTo(qx + rr * Math.cos(a), qy + rr * Math.sin(a)); }
      c.closePath(); c.fillStyle = COLORES.consulta; c.fill(); c.strokeStyle = '#0a0e17'; c.lineWidth = 1.5; c.stroke();
    },
  });
  ctx.alSalir(() => lz.destruir());
  lz.canvas.style.cursor = 'crosshair';
  lz.canvas.setAttribute('role', 'img');
  lz.canvas.setAttribute('aria-label', 'Mapa de celdas IVF; haz clic para mover la consulta');
  lz.canvas.addEventListener('click', (e) => {
    const r = lz.canvas.getBoundingClientRect();
    q = { x: Math.min(1, Math.max(0, (e.clientX - r.left - PAD) / (r.width - 2 * PAD))), y: Math.min(1, Math.max(0, (e.clientY - r.top - PAD) / (r.height - 2 * PAD))) };
    actualizar();
  });

  function actualizar() {
    res = buscarIvf(ivf, mundo, q, nprobe);
    fb = buscarFuerzaBruta(mundo, q);
    lz.redibujar();
    const m = medirIvf(ivf, mundo, nprobe);
    vaciar(lado).append(
      h('div', { class: 'qx-cifra grande' }, h('b', {}, pct(m.recall)), ' de recall'),
      h('div', { class: 'secundario' }, `(500 consultas al azar con nlist = ${nlist}, nprobe = ${nprobe})`),
      h('div', { class: 'qx-cifra' }, h('b', {}, pct(m.pctRevisado)), ` de los puntos revisados (${m.revisados.toFixed(1)} de 80) + ${nlist} centros`),
      h('div', { class: `qd-hnsw-estado ${res.mejor === fb.mejor ? '' : 'mal'}` }, res.mejor === fb.mejor
        ? `✔ Esta consulta: revisó ${res.revisados.length} puntos de ${res.celdas.length} celda(s) y encontró el más cercano (#${res.mejor}).`
        : `≈ Esta consulta: el más cercano (#${fb.mejor}) está en una celda que no revisó. Sube nprobe.`));
  }
  actualizar();

  experimento(b.cuerpo, {
    siHaces: 'Con 8 celdas, revisas solo la más cercana (**nprobe = 1**) en 500 consultas al azar; luego 2, 3, 4 y 8.',
    pregunta: '¿Cuántas veces acierta con nprobe = 1?',
    opciones: ['Siempre: el más cercano está en la celda más cercana', 'Casi siempre, pero falla cuando la consulta cae cerca del borde de una celda', 'Casi nunca'],
    correcta: 1,
    ejecutar: async (r) => {
      const filas = [1, 2, 3, 4, 8].map((np) => ({ np, ...medirIvf(crearIvf(mundo, 8), mundo, np) }));
      lineas(r, {
        series: [{ nombre: 'recall %', color: COLORES.top, puntos: filas.map((f) => ({ x: f.pctRevisado * 100, y: f.recall * 100 })) }],
        ejeX: '% de puntos revisados', ejeY: 'recall %', minY: 0, maxY: 100, marcasX: filas.map((f) => f.pctRevisado * 100),
        formatoX: (v) => `${v.toFixed(0)}`, formatoY: (v) => v.toFixed(0), lectura: `cada punto es un nprobe (${filas.map((f) => f.np).join(', ')})`,
      });
      return filas;
    },
    explicacion: (_e, _a, f) => `Real: nprobe 1 → ${pct(f[0].recall)} revisando ${pct(f[0].pctRevisado)}; nprobe 2 → ${pct(f[1].recall)} (${pct(f[1].pctRevisado)}); nprobe 8 → ${pct(f[4].recall)} (todo). Falla cuando el vecino verdadero está al otro lado de una frontera. IVF es barato de construir y de memoria, pero hay que entrenar los centros con datos representativos y ajustar nprobe. Lo usan FAISS, Milvus y pgvector (ivfflat); Qdrant usa [[hnsw|HNSW]].`,
  });
}

// ------------------------------------------------------------------ 🔎 06·E recall del índice vs hit@3
function bloqueModelos(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '06·E', titulo: 'Recall del índice vs hit@3 (Qdrant de verdad)', acento: 'consulta',
    queVes: 'Los 40 trozos de Nébula Café indexados con **HNSW de verdad** (grafo forzado, m = 16) y las 19 preguntas de `datos/evaluacion.json` que tienen respuesta. Para cada `hnsw_ef` se mide el **[[recall]]@10 del índice** (¿HNSW devolvió los mismos 10 que la búsqueda exacta?) y el **[[hit-rate|hit@3]]** (¿entre los 3 primeros está el trozo con la respuesta?). Luego cambias de modelo con el mismo índice.',
  });
  const MODELOS = [
    { valor: 'bge-m3', texto: 'bge-m3 · 1024' }, { valor: 'nomic-embed-text', texto: 'nomic · 768' },
    { valor: 'all-minilm', texto: 'all-minilm · 384' }, { valor: 'qwen3-embedding:4b', texto: 'qwen3-emb 4b · 2560' },
  ];
  let modelo = 'bge-m3';
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'modelo'));
  const segM = segmentado(fila, MODELOS, { valor: modelo, alCambiar: (v) => { modelo = v; } });
  const btn = h('button', { class: 'btn btn-consulta btn-chico' }, '▶ Medir este modelo');
  fila.append(btn);
  const zona = h('div');
  const resumenZ = h('div');
  const medidos = {};

  function pintar(r) {
    vaciar(zona);
    zona.append(h('div', { class: 'etiqueta' }, `${r.modelo} · ${r.dims} dims · ${r.indexados}/${r.puntos} vectores en el grafo · ${r.preguntas} preguntas`));
    const g = h('div', { class: 'qd-hnsw-tabla' });
    zona.append(g);
    const c1 = h('div');
    const c2 = h('div');
    g.append(c1, c2);
    c1.append(h('div', { class: 'etiqueta' }, 'RECALL@10 DEL ÍNDICE (vs exact)'));
    barras(c1, r.filas.map((f) => ({ etiqueta: `ef = ${f.ef}`, valor: f.recall10 * 100, color: COLORES.vector })), { max: 100, formato: (v) => `${v.toFixed(0)} %`, lectura: 'calidad del algoritmo HNSW' });
    c2.append(h('div', { class: 'etiqueta' }, 'HIT@3 EN evaluacion.json'));
    barras(c2, r.filas.map((f) => ({ etiqueta: `ef = ${f.ef}`, valor: f.hit3 * 100, color: COLORES.top })), { max: 100, formato: (v) => `${v.toFixed(0)} %`, lectura: 'calidad de la recuperación (modelo + troceado)' });
    const fallos = r.ejemplos.filter((x) => !x.acierto);
    if (fallos.length) {
      zona.append(h('details', { class: 'qd-detalles' }, h('summary', {}, `Preguntas que ${r.modelo} falla (${fallos.length})`),
        h('ul', { class: 'qx-ul', style: { margin: '0 10px 10px 24px' } }, fallos.map((x) => h('li', {}, `${x.pregunta} → esperaba ${x.fuente}; top-3: ${x.top3.join(', ')}`)))));
    }
    const ks = Object.keys(medidos);
    vaciar(resumenZ);
    if (ks.length > 1) {
      resumenZ.append(h('div', { class: 'etiqueta', style: { marginTop: '10px' } }, 'MISMO ÍNDICE (ef = 64), DISTINTO MODELO'));
      barras(resumenZ, ks.flatMap((k) => {
        const f = medidos[k].filas.find((x) => x.ef === 64);
        return [{ etiqueta: `${k} · recall índice`, valor: f.recall10 * 100, color: COLORES.vector }, { etiqueta: `${k} · hit@3`, valor: f.hit3 * 100, color: COLORES.top }];
      }), { max: 100, formato: (v) => `${v.toFixed(0)} %`, lectura: 'cian = índice (casi no cambia) · verde = recuperación (cambia con el modelo)' });
    }
  }

  async function medir(m, destino = zona) {
    btn.disabled = true;
    cargando(destino, `Calculando embeddings con ${m} e indexando…`);
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/hnsw/modelos`, { modelo: m }, { senal: ctx.senal });
      medidos[m] = r;
      p.ponerEstado(null);
      if (destino !== zona) vaciar(destino);
      pintar(r);
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(destino, e); }
      return null;
    } finally { btn.disabled = false; }
  }
  btn.onclick = () => medir(modelo);

  experimento(b.cuerpo, {
    siHaces: 'Mides con **bge-m3** bajando `hnsw_ef` de 128 a 4, y luego cambias a **all-minilm** dejando el índice igual.',
    pregunta: '¿Qué número se mueve?',
    opciones: ['Los dos bajan juntos al bajar ef', 'El recall del índice casi no se mueve; el hit@3 cambia mucho al cambiar de modelo', 'Al cambiar de modelo sube el recall del índice'],
    correcta: 1,
    ejecutar: async (res) => {
      cargando(res, 'Midiendo bge-m3 y all-minilm…');
      const a = await medir('bge-m3', res);
      const c = a ? await medir('all-minilm', res) : null;
      segM.poner('all-minilm');
      modelo = 'all-minilm';
      if (a && c) { vaciar(res); res.append(h('div', { class: 'secundario' }, '↓ Resultados abajo. Prueba también nomic y qwen3.')); }
      return a && c ? { a, c } : null;
    },
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo (¿están instalados los modelos? `ollama list`).';
      const fa = r.a.filas.find((x) => x.ef === 64);
      const fc = r.c.filas.find((x) => x.ef === 64);
      const minRec = Math.min(...r.a.filas.map((x) => x.recall10));
      return `Real: con bge-m3 el recall del índice fue ${minRec >= 1 ? '100 %' : `≥ ${pct(minRec)}`} para todos los ef (con solo 40 puntos y k = 10, Qdrant explora al menos max(ef, k) candidatos y el grafo casi siempre los encuentra). Con ef = 64: bge-m3 hit@3 = **${pct(fa.hit3)}**; all-minilm hit@3 = **${pct(fc.hit3)}** con recall del índice ${pct(fc.recall10)}. El índice devuelve fielmente "los más parecidos según el modelo"; si el modelo entiende mal la pregunta, devuelve fielmente los trozos equivocados. Antes de tocar \`hnsw_ef\`, mide el hit@k: casi siempre el problema es el embedding o el troceado.`;
    },
  });
  b.cuerpo.append(fila, zona, resumenZ,
    nota('Los dos "recall" se llaman igual pero miden cosas distintas: el del **índice** compara HNSW con la búsqueda exacta (no sabe nada de respuestas correctas); el de la **recuperación** (hit@k, recall@k del nivel 5) compara con lo que debería salir según `evaluacion.json`. nomic-embed-text suele rendir mejor con los prefijos `search_query:` / `search_document:`; aquí se usa sin prefijos.'));
}
