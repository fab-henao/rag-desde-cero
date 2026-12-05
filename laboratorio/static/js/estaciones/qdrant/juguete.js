/**
 * qdrant/juguete.js — los índices de juguete en 2D del panel 06 (submódulo de la estación #qdrant; no es una estación).
 *
 *   mulberry32(semilla)                    números al azar repetibles
 *   crearMundo({semilla, n, M, efc})       puntos 2D + grafo HNSW construido como el de verdad (inserción uno a uno,
 *                                          búsqueda con ef_construct candidatos, M enlaces, poda a M / 2·M)
 *   buscarFuerzaBruta(mundo, q)            compara con todos
 *   buscarHnsw(mundo, q, ef)               baja por los pisos y explora el piso 0 con ef candidatos (con eventos para animar)
 *   medirHnsw(mundo, ef, nConsultas)       recall@1 y comparaciones medias
 *   crearIvf(mundo, nlist) / buscarIvf     IVF: k-means en nlist celdas y revisar solo las nprobe más cercanas
 *   medirIvf(ivf, mundo, nprobe, n)        recall@1 y % de puntos revisados
 *
 * Todo es determinista (semillas fijas) para que el alumno vea siempre los mismos números.
 */

export function mulberry32(a) {
  return function rnd() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CENTROS = [[0.24, 0.28], [0.72, 0.26], [0.58, 0.72], [0.2, 0.74]];

function generarPuntos(semilla, n) {
  const rnd = mulberry32(semilla);
  const pts = [];
  const agrupados = Math.round(n * 0.8);
  for (let i = 0; i < n; i++) {
    let x;
    let y;
    if (i < agrupados) { const c = CENTROS[i % 4]; x = c[0] + (rnd() - 0.5) * 0.34; y = c[1] + (rnd() - 0.5) * 0.34; } else { x = 0.05 + rnd() * 0.9; y = 0.05 + rnd() * 0.9; }
    const u = rnd();
    pts.push({ id: i, x: Math.min(0.97, Math.max(0.03, x)), y: Math.min(0.97, Math.max(0.03, y)), piso: u < 0.07 ? 2 : u < 0.28 ? 1 : 0 });
  }
  if (!pts.some((p) => p.piso === 2)) pts[0].piso = 2;
  return pts;
}

/**
 * Construye el grafo HNSW de juguete.
 * - Los puntos se insertan uno a uno (como en Qdrant).
 * - Cada uno baja por los pisos y, en cada piso donde vive, busca con `efc` candidatos ([[ef_construct]]) y se une a los M más cercanos.
 * - Un nodo guarda como mucho M enlaces en los pisos de arriba y 2·M en el piso 0 (si se pasa, se queda con los más cercanos).
 * El piso de cada punto se sortea con probabilidades fijas (en el HNSW real dependen de M; aquí se fijan para que el dibujo no salte).
 * @returns {{pts, vecinos: Map<number, Set<number>>[], entrada:number, conteo:number[], M:number, efc:number,
 *            enlaces:number, enlacesPorPiso:number[], compsConstruccion:number, msConstruccion:number}}
 */
export function crearMundo({ semilla = 11, n = 80, M = 2, efc = 8 } = {}) {
  const t0 = performance.now();
  const pts = generarPuntos(semilla, n);
  let comps = 0;
  const dist = (a, b) => { comps++; return Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y); };
  const vecinos = [new Map(), new Map(), new Map()];
  const maxEnlaces = (l) => (l === 0 ? 2 * M : M);

  function buscarPiso(q, entradas, ef, l) {
    const dq = new Map();
    const d = (id) => { if (!dq.has(id)) dq.set(id, dist(q, id)); return dq.get(id); };
    const vistos = new Set(entradas);
    let candidatos = [...entradas];
    let res = [...entradas].sort((a, b) => d(a) - d(b));
    while (candidatos.length) {
      candidatos.sort((a, b) => d(a) - d(b));
      const c = candidatos.shift();
      if (res.length >= ef && d(c) > d(res[res.length - 1])) break;
      for (const v of vecinos[l].get(c) || []) {
        if (vistos.has(v)) continue;
        vistos.add(v);
        if (res.length < ef || d(v) < d(res[res.length - 1])) {
          candidatos.push(v);
          res.push(v);
          res.sort((a, b) => d(a) - d(b));
          if (res.length > ef) res = res.slice(0, ef);
        }
      }
    }
    return res;
  }

  // Selección "heurística" de vecinos (la del artículo de HNSW y la que usa Qdrant): un candidato entra solo si está
  // más cerca del nodo que de cualquier vecino ya elegido. Así se conservan enlaces en varias direcciones
  // (y alguno largo) en vez de quedarse con M vecinos apiñados en el mismo lado.
  function elegir(base, candidatos, cuantos) {
    const orden = [...candidatos].sort((a, b) => dist(base, a) - dist(base, b));
    const elegidos = [];
    const descartados = [];
    for (const c of orden) {
      if (elegidos.length >= cuantos) break;
      const dc = dist(base, c);
      if (elegidos.every((e) => dc < dist(c, e))) elegidos.push(c); else descartados.push(c);
    }
    for (const c of descartados) { if (elegidos.length >= cuantos) break; elegidos.push(c); }
    return elegidos;
  }

  let entrada = null;
  for (const p of pts) {
    for (let l = 0; l <= p.piso; l++) vecinos[l].set(p.id, new Set());
    if (entrada === null) { entrada = p.id; continue; }
    const techo = pts[entrada].piso;
    let ep = [entrada];
    for (let l = techo; l > p.piso; l--) ep = buscarPiso(p.id, ep, 1, l).slice(0, 1);
    for (let l = Math.min(p.piso, techo); l >= 0; l--) {
      const W = buscarPiso(p.id, ep, Math.max(efc, 1), l);
      for (const q of elegir(p.id, W, M)) {
        vecinos[l].get(p.id).add(q);
        const sq = vecinos[l].get(q);
        sq.add(p.id);
        if (sq.size > maxEnlaces(l)) vecinos[l].set(q, new Set(elegir(q, sq, maxEnlaces(l))));
      }
      ep = W;
    }
    if (p.piso > techo) entrada = p.id;
  }
  const enlacesPorPiso = vecinos.map((m) => [...m.values()].reduce((s, v) => s + v.size, 0));
  return {
    pts, vecinos, entrada, M, efc,
    conteo: [0, 1, 2].map((l) => pts.filter((p) => p.piso >= l).length),
    enlaces: enlacesPorPiso.reduce((a, b) => a + b, 0),
    enlacesPorPiso,
    compsConstruccion: comps,
    msConstruccion: performance.now() - t0,
  };
}

export function distancia(m, q, id) { const p = m.pts[id]; return Math.hypot(p.x - q.x, p.y - q.y); }

export function buscarFuerzaBruta(m, q) {
  const eventos = [];
  let mejor = -1;
  let dm = Infinity;
  m.pts.forEach((p, i) => {
    const d = distancia(m, q, p.id);
    if (d < dm) { dm = d; mejor = p.id; }
    eventos.push({ tipo: 'comparar', id: p.id, d, n: i + 1, mejor, piso: 0 });
  });
  eventos.push({ tipo: 'fin', id: mejor, mejor, n: m.pts.length, piso: 0 });
  return { mejor, comparaciones: m.pts.length, eventos };
}

export function buscarHnsw(m, q, ef = 1, conEventos = true) {
  const cache = new Map();
  const eventos = [];
  let piso = 2;
  let mejorVisto = -1;
  const dist = (id) => {
    if (cache.has(id)) return cache.get(id);
    const d = distancia(m, q, id);
    cache.set(id, d);
    if (mejorVisto < 0 || d < cache.get(mejorVisto)) mejorVisto = id;
    if (conEventos) eventos.push({ tipo: 'comparar', id, d, n: cache.size, mejor: mejorVisto, piso });
    return d;
  };
  let actual = m.entrada;
  if (conEventos) eventos.push({ tipo: 'entrada', id: actual, piso, n: 0, mejor: -1 });
  dist(actual);
  for (piso = 2; piso >= 1; piso--) {
    let mejora = true;
    while (mejora) {
      mejora = false;
      let mejor = actual;
      let dm = dist(actual);
      for (const v of m.vecinos[piso].get(actual) || []) { const d = dist(v); if (d < dm) { dm = d; mejor = v; } }
      if (mejor !== actual) { if (conEventos) eventos.push({ tipo: 'mover', desde: actual, hacia: mejor, piso, n: cache.size, mejor: mejorVisto }); actual = mejor; mejora = true; }
    }
    if (conEventos) eventos.push({ tipo: 'bajar', id: actual, piso: piso - 1, n: cache.size, mejor: mejorVisto });
  }
  piso = 0;
  const orden = (arr) => arr.sort((a, b) => dist(a) - dist(b));
  const candidatos = [actual];
  let resultados = [actual];
  const vistos = new Set([actual]);
  let anterior = actual;
  while (candidatos.length) {
    orden(candidatos);
    const c = candidatos.shift();
    orden(resultados);
    if (resultados.length >= ef && dist(c) > dist(resultados[resultados.length - 1])) break;
    if (c !== anterior && conEventos) eventos.push({ tipo: 'mover', desde: anterior, hacia: c, piso: 0, n: cache.size, mejor: mejorVisto });
    anterior = c;
    for (const v of m.vecinos[0].get(c) || []) {
      if (vistos.has(v)) continue;
      vistos.add(v);
      const d = dist(v);
      orden(resultados);
      if (resultados.length < ef || d < dist(resultados[resultados.length - 1])) {
        candidatos.push(v);
        resultados.push(v);
        orden(resultados);
        if (resultados.length > ef) resultados = resultados.slice(0, ef);
      }
    }
  }
  orden(resultados);
  const mejor = resultados[0];
  if (conEventos) eventos.push({ tipo: 'fin', id: mejor, mejor, n: cache.size, piso: 0 });
  return { mejor, comparaciones: cache.size, eventos };
}

/** Consultas al azar repetibles. */
export function consultasAzar(n = 500, semilla = 2024) {
  const rnd = mulberry32(semilla);
  return Array.from({ length: n }, () => ({ x: 0.04 + rnd() * 0.92, y: 0.04 + rnd() * 0.92 }));
}

function masCercano(m, q) {
  let mejor = -1;
  let dm = Infinity;
  for (const p of m.pts) { const d = (p.x - q.x) ** 2 + (p.y - q.y) ** 2; if (d < dm) { dm = d; mejor = p.id; } }
  return mejor;
}

/** recall@1 (fracción de consultas en las que HNSW da el verdadero más cercano) y comparaciones medias. */
export function medirHnsw(m, ef, n = 500) {
  let aciertos = 0;
  let comps = 0;
  for (const q of consultasAzar(n)) {
    const r = buscarHnsw(m, q, ef, false);
    if (r.mejor === masCercano(m, q)) aciertos++;
    comps += r.comparaciones;
  }
  return { recall: aciertos / n, comps: comps / n };
}

// ------------------------------------------------------------------ IVF de juguete
/** k-means en 2D (k-means++ con semilla fija) → nlist celdas (de Voronoi) con sus puntos. */
export function crearIvf(m, nlist = 8, semilla = 5) {
  const rnd = mulberry32(semilla);
  const pts = m.pts;
  const centros = [{ x: pts[Math.floor(rnd() * pts.length)].x, y: pts[Math.floor(rnd() * pts.length)].y }];
  while (centros.length < nlist) {
    const d2 = pts.map((p) => Math.min(...centros.map((c) => (p.x - c.x) ** 2 + (p.y - c.y) ** 2)));
    const total = d2.reduce((a, b) => a + b, 0);
    let r = rnd() * total;
    let i = 0;
    while (r > d2[i] && i < d2.length - 1) { r -= d2[i]; i++; }
    centros.push({ x: pts[i].x, y: pts[i].y });
  }
  let asign = new Array(pts.length).fill(0);
  for (let it = 0; it < 25; it++) {
    asign = pts.map((p) => { let b = 0; let bd = Infinity; centros.forEach((c, j) => { const d = (p.x - c.x) ** 2 + (p.y - c.y) ** 2; if (d < bd) { bd = d; b = j; } }); return b; });
    centros.forEach((c, j) => {
      const mios = pts.filter((_, i) => asign[i] === j);
      if (mios.length) { c.x = mios.reduce((s, p) => s + p.x, 0) / mios.length; c.y = mios.reduce((s, p) => s + p.y, 0) / mios.length; }
    });
  }
  const celdas = centros.map((_, j) => pts.filter((_, i) => asign[i] === j).map((p) => p.id));
  return { centros, asign, celdas, nlist };
}

/** Revisa solo las nprobe celdas cuyo centro está más cerca de la consulta. */
export function buscarIvf(ivf, m, q, nprobe) {
  const orden = ivf.centros.map((c, j) => ({ j, d: Math.hypot(c.x - q.x, c.y - q.y) })).sort((a, b) => a.d - b.d);
  const celdas = orden.slice(0, nprobe).map((o) => o.j);
  let mejor = -1;
  let dm = Infinity;
  const revisados = [];
  for (const j of celdas) {
    for (const id of ivf.celdas[j]) {
      revisados.push(id);
      const d = distancia(m, q, id);
      if (d < dm) { dm = d; mejor = id; }
    }
  }
  return { mejor, celdas, revisados, comparaciones: ivf.nlist + revisados.length };
}

export function medirIvf(ivf, m, nprobe, n = 500) {
  let aciertos = 0;
  let revisados = 0;
  for (const q of consultasAzar(n)) {
    const r = buscarIvf(ivf, m, q, nprobe);
    if (r.mejor === masCercano(m, q)) aciertos++;
    revisados += r.revisados.length;
  }
  return { recall: aciertos / n, revisados: revisados / n, pctRevisado: revisados / n / m.pts.length };
}
