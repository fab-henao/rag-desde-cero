/**
 * Panel 10 · El mismo espacio, tres mapas distintos: PCA vs t-SNE vs UMAP (N2.31).
 * POST /api/mapa/proyeccion → coordenadas (alineadas con Procrustes a la PCA para que la animación muestre
 * cambios reales y no giros), acuerdo de vecinos con el espacio original y el «par engañoso».
 */
import { post } from '../../api.js';
import {
  COLORES, antesMedioDespues, colorFuente, conGlosario, dispersion, formatear, h, mostrarError, prediccion,
  segmentado, tabla, vaciar,
} from '../../componentes.js';
import { cifra, leyendaMini, nombreFuente, panelProfundizar, pct, recortar } from './util.js';

const TEXTO_METODO = {
  pca: '**PCA** (Pearson, 1901): busca las 2 direcciones con más [[varianza-explicada|varianza]] y mide cada trozo en ellas. Es una proyección **lineal** (una sombra): no tiene azar, la semilla no cambia nada.',
  tsne: '**t-SNE** (van der Maaten y Hinton, 2008): coloca los puntos para que cada uno conserve a sus **vecinos cercanos**; la «perplejidad» dice cuántos vecinos mira. Empieza al azar (por eso la semilla cambia el mapa) y deforma las distancias largas.',
  umap: '**UMAP** (McInnes y otros, 2018): construye un grafo con los k vecinos de cada trozo y lo «estira» en 2D con descenso de gradiente. Conserva bien lo local y algo de lo global; la semilla decide el azar del entrenamiento.',
};

export function panelProyecciones(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 10, titulo: 'Tres mapas del mismo espacio: PCA · t-SNE · UMAP', nivel: 'nivel 2', amplia: 'panel 05 (la sombra)',
    queVes: 'Los mismos 40 [[chunk|trozos]] aplastados a 2D con tres métodos distintos. Cambia el método o la semilla y mira cómo se mueven los puntos y cuántos de sus vecinos de verdad siguen siendo sus vecinos en el mapa.',
    ayuda: 'El mapa del panel 01 es una [[pca|PCA]]. t-SNE y UMAP son métodos **no lineales**: doblan y estiran el espacio para que cada punto quede junto a sus vecinos, a costa de deformar las distancias largas. Ninguno sirve para **medir** parecido: la búsqueda siempre usa los vectores completos. Para que la animación sea honesta, cada mapa se gira/refleja (Procrustes) para alinearlo con la PCA: girar no cambia quién es vecino de quién. «Acuerdo de vecinos» = de los 5 trozos más parecidos de verdad ([[coseno]] en 1024 o 768 dimensiones), cuántos siguen entre los 5 más cercanos en el mapa. UMAP se calcula con una versión mínima escrita para el laboratorio (mismo algoritmo que la librería umap-learn, que no está instalada). t-SNE es el de scikit-learn con `init="random"` (con `init="pca"`, su valor por defecto, cambia menos con la semilla).',
    resumen: 'El mapa del panel 01 es **una** forma de aplastar 1024 dimensiones a 2, no la única. Compara PCA con [[t-sne|t-SNE]] y [[umap|UMAP]], cambia la semilla y mide qué conserva cada uno.',
    montar: (zona, p) => montar(zona, p, M),
  });
}

function montar(zona, p, M) {
  const S = { metodo: 'pca', semilla: 0, perplejidad: 10, vecinos: 10, modelo: 'bge-m3', r: null, colorAcuerdo: false, historial: [], sel: null };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);

  prediccion(contPred, {
    titulo: 'Antes de mirar: ¿qué crees?',
    pregunta: 'Proyectas los trozos con la **semilla 0** y luego con la **semilla 1**. ¿Qué mapa cambia?',
    opciones: ['Solo el de PCA', 'Solo los de t-SNE y UMAP', 'Los tres', 'Ninguno: la semilla no influye'],
    correcta: 1,
    alRevelar: async () => {
      const pedir = (metodo, semilla) => post('/api/mapa/proyeccion', { metodo, semilla, perplejidad: 10, vecinos: 10, modelo: 'bge-m3' }, { senal: M.ctx.senal });
      const pares = await Promise.all(['pca', 'tsne', 'umap'].map(async (m) => [m, await pedir(m, 0), await pedir(m, 1)]));
      contExp.classList.remove('mx-oculto-hasta-predecir');
      lanzar();
      return pares.map(([m, a, b]) => ({ m, mov: a.puntos.reduce((s, pa, i) => s + Math.hypot(pa.x - b.puntos[i].x, pa.y - b.puntos[i].y), 0) / a.puntos.length, a, b }));
    },
    explicacion: (_e, _a, r) => {
      if (!Array.isArray(r)) return `No pude calcular las proyecciones: ${r?.message || ''}`;
      const f = (m) => r.find((x) => x.m === m);
      return conGlosario(`Desplazamiento medio de cada punto al pasar de la semilla 0 a la 1 (mapas en la misma escala): **PCA ${formatear(f('pca').mov, 3)}**, t-SNE ${formatear(f('tsne').mov, 2)}, UMAP ${formatear(f('umap').mov, 2)}. La PCA es pura álgebra (una sombra): sin azar. t-SNE y UMAP empiezan o entrenan con azar, así que **cada semilla da otro mapa**, aunque los vecinos cercanos se parezcan. Acuerdo de vecinos con la semilla 0: PCA ${pct(f('pca').a.acuerdo_medio)}, t-SNE ${pct(f('tsne').a.acuerdo_medio)}, UMAP ${pct(f('umap').a.acuerdo_medio)} (al azar sería ${pct(f('pca').a.acuerdo_azar)}).`);
    },
  });

  // ---------- controles
  const ctrl = h('div', { class: 'mx-controles' });
  contExp.append(ctrl);
  const cMet = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'método'));
  segmentado(cMet, [{ valor: 'pca', texto: 'PCA' }, { valor: 'tsne', texto: 't-SNE' }, { valor: 'umap', texto: 'UMAP' }],
    { valor: S.metodo, alCambiar: (v) => { S.metodo = v; pintarParams(); lanzar(); }, etiqueta: 'Método de proyección' });
  const cParam = h('div', { class: 'pila', style: { gap: '4px' } });
  const cMod = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'modelo de embeddings'));
  segmentado(cMod, [{ valor: 'bge-m3', texto: 'bge-m3 · 1024' }, { valor: 'nomic-embed-text', texto: 'nomic · 768' }],
    { valor: S.modelo, alCambiar: (v) => { S.modelo = v; lanzar(); }, etiqueta: 'Modelo' });
  const etqSem = h('b', { class: 'mono' }, '0');
  const btnSem = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↻ OTRA SEMILLA');
  btnSem.onclick = () => { S.semilla = (S.semilla + 1) % 100; etqSem.textContent = String(S.semilla); lanzar(); };
  ctrl.append(cMet, cParam, cMod, h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, h('span', {}, 'semilla '), etqSem), btnSem));
  const btnColor = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'aria-pressed': 'false' }, 'COLOR: DOCUMENTO');
  btnColor.onclick = () => {
    S.colorAcuerdo = !S.colorAcuerdo;
    btnColor.textContent = S.colorAcuerdo ? 'COLOR: ACUERDO' : 'COLOR: DOCUMENTO';
    btnColor.setAttribute('aria-pressed', String(S.colorAcuerdo));
    pintarMapa(false);
  };
  ctrl.append(h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'colorear'), btnColor));

  function pintarParams() {
    vaciar(cParam);
    if (S.metodo === 'tsne') {
      cParam.append(h('span', { class: 'etiqueta' }, 'perplejidad (vecinos que mira)'));
      segmentado(cParam, [5, 10, 30].map((v) => ({ valor: String(v), texto: String(v) })), { valor: String(S.perplejidad), alCambiar: (v) => { S.perplejidad = +v; lanzar(); } });
    } else if (S.metodo === 'umap') {
      cParam.append(h('span', { class: 'etiqueta' }, 'vecinos del grafo (k)'));
      segmentado(cParam, [5, 10, 15].map((v) => ({ valor: String(v), texto: String(v) })), { valor: String(S.vecinos), alCambiar: (v) => { S.vecinos = +v; lanzar(); } });
    } else {
      cParam.append(h('span', { class: 'etiqueta' }, 'parámetros'), h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'ninguno: PCA no tiene azar'));
    }
  }
  pintarParams();

  // ---------- ANTES → MEDIO → DESPUÉS
  const fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · el espacio real', 'LO DEL MEDIO · el método', 'DESPUÉS · el mapa 2D'] });
  const grid = h('div', { class: 'mx-grid-2' });
  contExp.append(grid);
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  grid.append(izq, der);
  const mapa = dispersion(izq, M.datos.puntos.map((pt) => ({ id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 5.5 })), {
    cuadrantes: false, alto: 420, radio: 5.5, ejes: { x: 'dimensión 1 del mapa', y: 'dimensión 2 del mapa' },
    alPasar: (pt) => tooltip(pt.id),
    alClic: (pt) => { S.sel = S.sel === pt.id ? null : pt.id; marcarSeleccion(); },
  });
  mapa.ajustar();
  M.limpiezas.push(() => mapa.destruir());
  izq.append(leyendaMini([[COLORES.top, 'anillo verde = sus 5 vecinos de verdad (clic en un punto)', 'anillo'], [COLORES.error, 'línea roja = el «par engañoso»: pegados en el mapa, poco parecidos de verdad', 'linea']]));
  izq.append(h('p', { class: 'lectura' }, 'color = documento (o, con COLOR: ACUERDO, verde = conserva sus vecinos, rojo = los pierde) · clic en un punto para ver sus vecinos de verdad'));
  const cifras = h('div', { class: 'mx-cifras' });
  const engano = h('div', { class: 'caja-aviso', style: { display: 'none' } });
  const contHist = h('div');
  der.append(cifras, engano, h('div', { class: 'etiqueta' }, 'tus pruebas (para comparar)'), contHist);
  const tablaHist = tabla(contHist, [
    { clave: 'metodo', titulo: 'método' }, { clave: 'modelo', titulo: 'modelo' }, { clave: 'param', titulo: 'parámetro' },
    { clave: 'semilla', titulo: 'semilla', clase: 'num' },
    { clave: 'acuerdo', titulo: 'acuerdo vecinos', clase: 'num', formato: (v) => h('b', { style: { color: COLORES.top } }, pct(v)) },
    { clave: 'global', titulo: 'distancias largas', clase: 'num', formato: (v) => formatear(v, 2) },
  ], [], { maxAlto: '220px' });
  der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'acuerdo más alto = el mapa respeta mejor quién es vecino de quién · «distancias largas» = correlación (Spearman) entre distancias del mapa y distancias reales: 1 = conserva lo global'));

  function tooltip(id) {
    const pt = M.pts.get(id);
    const q = S.r?.puntos.find((x) => x.id === id);
    if (!pt) return id;
    return `${nombreFuente(pt.fuente)} › ${pt.seccion}${q ? `\nconserva ${Math.round(q.acuerdo * 5)} de sus 5 vecinos de verdad` : ''}\n(clic = marcar sus vecinos de verdad)`;
  }

  function marcarSeleccion() {
    mapa.limpiarLineas();
    if (S.r?.par_enganoso) mapa.lineas(S.r.par_enganoso.a, [S.r.par_enganoso.b], { color: COLORES.error, pulso: false, grosor: 2.2, textos: [`cos ${formatear(S.r.par_enganoso.coseno, 2)}`] });
    if (!S.sel || !S.r) { mapa.resaltar([]); return; }
    const q = S.r.puntos.find((x) => x.id === S.sel);
    mapa.resaltar([S.sel, ...q.vecinos_reales], { color: COLORES.top });
    mapa.lineas(S.sel, q.vecinos_reales, { color: COLORES.top, pulso: true, grosor: 1.2 });
  }

  function pintarMapa(mover = true) {
    if (!S.r) return;
    const porId = new Map(S.r.puntos.map((q) => [q.id, q]));
    for (const pt of M.datos.puntos) {
      const q = porId.get(pt.id);
      const punto = mapa.obtenerPunto(pt.id);
      if (!punto || !q) continue;
      punto.color = S.colorAcuerdo ? (q.acuerdo >= 0.6 ? COLORES.top : q.acuerdo >= 0.4 ? COLORES.consulta : COLORES.error) : colorFuente(pt.fuente_indice);
      if (mover) mapa.moverPunto(pt.id, { x: q.x, y: q.y }, 900);
    }
    if (mover) setTimeout(() => mapa.ajustar(), 950);
    mapa.redibujar();
    marcarSeleccion();
  }

  let gen = 0;
  async function lanzar() {
    const mio = ++gen;
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/mapa/proyeccion', { metodo: S.metodo, semilla: S.semilla, perplejidad: S.perplejidad, vecinos: S.vecinos, modelo: S.modelo }, { senal: M.ctx.senal });
      if (!M.vivo() || mio !== gen) return;
      S.r = r;
      pintarMapa(true);
      pintarTodo();
      const param = S.metodo === 'tsne' ? `perplejidad ${r.perplejidad}` : S.metodo === 'umap' ? `k = ${r.vecinos}` : '—';
      S.historial = [{ metodo: { pca: 'PCA', tsne: 't-SNE', umap: 'UMAP' }[S.metodo], modelo: S.modelo === 'bge-m3' ? 'bge-m3' : 'nomic', param, semilla: S.metodo === 'pca' ? '—' : S.semilla, acuerdo: r.acuerdo_medio, global: r.spearman_global },
        ...S.historial.filter((x) => !(x.metodo === ({ pca: 'PCA', tsne: 't-SNE', umap: 'UMAP' }[S.metodo]) && x.param === param && String(x.semilla) === String(S.metodo === 'pca' ? '—' : S.semilla) && x.modelo === (S.modelo === 'bge-m3' ? 'bge-m3' : 'nomic')))].slice(0, 12);
      tablaHist.actualizar(S.historial);
      p.ponerEstado(`${Math.round(r.tiempos.ms_proyeccion)} ms`, 'ok');
    } catch (e) {
      if (e.name === 'AbortError' || !M.vivo()) return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(fases.despues, e, { reintentar: lanzar });
    }
  }

  function pintarTodo() {
    const r = S.r;
    vaciar(fases.antes).append(conGlosario(`${r.n} trozos, cada uno con **${r.dimensiones} números** (${r.modelo}). Cada trozo tiene 5 vecinos «de verdad»: los 5 con mayor [[coseno]].`));
    vaciar(fases.medio).append(conGlosario(TEXTO_METODO[r.metodo]));
    vaciar(fases.despues).append(conGlosario(`2 números por trozo. Acuerdo de vecinos: **${pct(r.acuerdo_medio)}**${r.varianza_mapa !== undefined ? ` · conserva el ${pct(r.varianza_mapa, 1)} de la varianza` : ''}.`));
    vaciar(cifras).append(
      cifra('acuerdo de vecinos', pct(r.acuerdo_medio), { color: COLORES.top, tip: 'De los 5 vecinos de verdad de cada trozo, cuántos siguen entre sus 5 más cercanos en el mapa (media de los 40)', sub: `al azar: ${pct(r.acuerdo_azar)}` }),
      cifra('distancias largas', formatear(r.spearman_global, 2), { tip: 'Correlación de Spearman entre distancias en el mapa y distancias coseno reales (todas las parejas). 1 = conserva el orden de todas las distancias' }),
      r.varianza_mapa !== undefined ? cifra('[[varianza-explicada|varianza]] en 2D', pct(r.varianza_mapa, 1), { tip: 'Solo tiene sentido en PCA' }) : cifra('parámetro', r.metodo === 'tsne' ? `perp. ${r.perplejidad}` : `k = ${r.vecinos}`),
    );
    const pe = r.par_enganoso;
    const a = M.pts.get(pe.a); const b = M.pts.get(pe.b);
    engano.style.display = '';
    vaciar(engano).append(conGlosario(`**Par engañoso:** «${recortar(a?.seccion, 30)}» (${nombreFuente(a?.fuente)}) y «${recortar(b?.seccion, 30)}» (${nombreFuente(b?.fuente)}) son **vecinos inmediatos en este mapa**, pero su coseno real es **${formatear(pe.coseno, 2)}** (la media entre dos trozos cualesquiera es ${formatear(pe.coseno_medio, 2)}): de verdad, b es el vecino **#${pe.puesto_real}** de a. Un mapa 2D sirve para intuir, nunca para medir.`));
  }
}
