/**
 * Panel 11 · Centroides y k-means: agrupar sin etiquetas (N3.08).
 * GET /api/mapa/grupos → centroides por documento, clasificación de preguntas por centroide y k-means (k = 2..10)
 * calculado en 1024 dimensiones con scikit-learn. En el mapa, el centro de un grupo es el promedio de las posiciones
 * de sus puntos: como la PCA es lineal, la sombra del promedio es el promedio de las sombras.
 */
import { get } from '../../api.js';
import {
  COLORES, antesMedioDespues, colorFuente, conGlosario, deslizador, dispersion, formatear, h, mostrarError,
  prediccion, tabla, vaciar,
} from '../../componentes.js';
import { cifra, cortoFuente, graficoLineas, leyendaMini, muestra, nombreFuente, panelProfundizar, pct, recortar } from './util.js';

export function panelGrupos(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 11, titulo: 'Centroides y k-means: agrupar sin etiquetas', nivel: 'nivel 3', amplia: 'panel 01 (el mapa)',
    queVes: 'Dos ideas con el mismo ingrediente, el **promedio de vectores**. 1) El [[centroide]] de cada documento: el «trozo promedio» de ese documento. 2) [[k-means]]: un algoritmo que, sin saber de qué documento es cada trozo, los reparte en k grupos. ¿Coinciden los grupos con los documentos de verdad?',
    ayuda: 'El centroide de un grupo de [[vector|vectores]] es su promedio dimensión a dimensión (aquí, en 1024 dimensiones, y luego se [[normalizar|normaliza]]). Sirve para resumir un documento o para clasificar algo nuevo por el centro más cercano. **k-means** (Lloyd, 1957; publicado en 1982): 1) elige k centros iniciales (k-means++), 2) asigna cada trozo a su centro más cercano, 3) mueve cada centro al promedio de sus trozos, 4) repite hasta que nada cambia. Se calcula con `sklearn.cluster.KMeans(n_init=10)` sobre los vectores de [[bge-m3]]. La **pureza** mide cuánto se parecen los grupos a los documentos: en cada grupo se cuenta el documento mayoritario, se suman y se divide entre 40. k-means es la base del índice IVF de las bases vectoriales (nivel 3).',
    resumen: 'Promedia vectores y obtendrás el «centro» de un documento. Deja que [[k-means]] agrupe los 40 trozos sin decirle de qué documento es cada uno y compara sus grupos con los documentos reales ([[pureza]]).',
    montar: (zona, p) => montar(zona, p, M),
  });
}

async function montar(zona, p, M) {
  const S = { r: null, k: 6, verCentroides: true, verGrupos: true };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  const cargar = async () => {
    if (S.r) return S.r;
    p.ponerEstado('vivo');
    S.r = await get('/api/mapa/grupos?semilla=0', { senal: M.ctx.senal });
    p.ponerEstado(`${Math.round(S.r.ms)} ms`, 'ok');
    return S.r;
  };
  prediccion(contPred, {
    titulo: 'Antes de agrupar: ¿qué crees?',
    pregunta: 'Le pides a k-means **6 grupos** (tantos como documentos) sin decirle de qué documento es cada trozo. ¿Coincidirán sus grupos con los 6 documentos?',
    opciones: ['Sí, exactamente: pureza 100 %', 'Bastante, pero no del todo: algunos grupos mezclan documentos', 'Nada que ver: los grupos son al azar'],
    correcta: 1,
    alRevelar: async () => { const r = await cargar(); contExp.classList.remove('mx-oculto-hasta-predecir'); construir(); return r; },
    explicacion: (_e, _a, r) => {
      if (!r?.kmeans) return `No pude calcular los grupos: ${r?.message || ''}`;
      const k6 = r.kmeans.find((x) => x.k === 6);
      const mezclados = k6.grupos.filter((g) => g.pureza < 1).sort((a, b) => a.pureza - b.pureza);
      const g0 = mezclados[0];
      const comp = g0 ? g0.por_fuente.map((n, i) => (n ? `${n} de «${cortoFuente(r.fuentes[i])}»` : '')).filter(Boolean).join(', ') : '';
      return conGlosario(`Pureza real con k = 6: **${pct(k6.pureza, 1)}**. ${mezclados.length} de los 6 grupos mezclan trozos de varios documentos; el más mezclado junta ${comp}.${(() => { const doms = k6.grupos.map((g) => g.dominante); const rep = doms.find((d, i) => doms.indexOf(d) !== i); return rep ? ` Y dos grupos se reparten «${nombreFuente(rep)}», mientras que algún documento se queda sin grupo propio.` : ''; })()} k-means agrupa por **significado**, no por archivo: si dos trozos de documentos distintos hablan de cosas parecidas, acaban juntos. Mueve k abajo.`);
    },
  });

  function construir() {
    const r = S.r;
    const fases = antesMedioDespues(contExp, {
      etiquetas: ['ANTES · 40 trozos sin etiqueta', 'LO DEL MEDIO · k-means', 'DESPUÉS · k grupos'],
      antes: conGlosario(`${r.n} [[vector|vectores]] de 1024 números. k-means **no** sabe de qué documento viene cada uno (eso lo usamos solo al final, para medir la pureza).`),
      medio: conGlosario('1) Elige k centros. 2) Cada trozo se va con el centro más cercano. 3) Cada centro se mueve al **promedio** de sus trozos. 4) Repite hasta que nadie cambia de grupo.'),
    });
    const despues = fases.despues;
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const cK = h('div', { style: { minWidth: '220px', flex: 1 } });
    deslizador(cK, { etiqueta: 'k = número de grupos', min: 2, max: 10, paso: 1, valor: S.k, formato: (v) => `k = ${v}`, alCambiar: (v) => { S.k = v; pintar(); } });
    const btnC = h('button', { class: 'btn btn-chico activo', type: 'button', 'aria-pressed': 'true' }, 'CENTROIDES POR DOCUMENTO: SÍ');
    btnC.onclick = () => { S.verCentroides = !S.verCentroides; btnC.textContent = `CENTROIDES POR DOCUMENTO: ${S.verCentroides ? 'SÍ' : 'NO'}`; btnC.classList.toggle('activo', S.verCentroides); btnC.setAttribute('aria-pressed', String(S.verCentroides)); pintar(); };
    const btnG = h('button', { class: 'btn btn-chico activo', type: 'button', 'aria-pressed': 'true' }, 'GRUPOS K-MEANS: SÍ');
    btnG.onclick = () => { S.verGrupos = !S.verGrupos; btnG.textContent = `GRUPOS K-MEANS: ${S.verGrupos ? 'SÍ' : 'NO'}`; btnG.classList.toggle('activo', S.verGrupos); btnG.setAttribute('aria-pressed', String(S.verGrupos)); pintar(); };
    ctrl.append(cK, btnC, btnG);

    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    const izq = h('div', { class: 'pila' });
    const der = h('div', { class: 'pila' });
    grid.append(izq, der);
    const mapa = dispersion(izq, [], {
      cuadrantes: true, alto: 440, radio: 5.5, ejes: { x: 'Eje 1 · PCA', y: 'Eje 2 · PCA' },
      alPasar: (pt) => pt.datos?.tip || pt.etiqueta,
      alClic: (pt) => { if (M.pts.has(pt.id)) M.mostrarDetalle(pt.id, { desplazar: true }); },
    });
    M.limpiezas.push(() => mapa.destruir());
    izq.append(leyendaMini([
      [COLORES.texto2, 'color del punto = documento real'],
      [COLORES.texto, '◆ blanco = centro de un grupo de k-means (líneas = sus trozos)', 'diamante'],
      [colorFuente(2), '◆ de color = centroide de un documento', 'diamante'],
    ]));
    izq.append(h('p', { class: 'lectura' }, 'un grupo «puro» tiene todas sus líneas hacia puntos del mismo color · centro = promedio de sus puntos'));
    const cifras = h('div', { class: 'mx-cifras' });
    const contTabla = h('div');
    der.append(cifras, h('div', { class: 'etiqueta' }, 'los grupos que encontró k-means'), contTabla);
    const contCurva = h('div');
    der.append(h('div', { class: 'etiqueta' }, 'pureza según k (cian) · inercia (gris, «codo»)'), contCurva);
    const curvaPureza = r.kmeans.map((x) => [x.k, x.pureza]);
    const maxIn = Math.max(...r.kmeans.map((x) => x.inercia));
    contCurva.append(graficoLineas({
      series: [{ nombre: 'pureza', color: COLORES.vector, puntos: curvaPureza }, { nombre: 'inercia (relativa)', color: COLORES.texto2, discontinua: true, puntos: r.kmeans.map((x) => [x.k, x.inercia / maxIn]) }],
      xMin: 2, xMax: 10, yMin: 0, yMax: 1, ticksX: [2, 4, 6, 8, 10], ticksY: [0, 0.5, 1], etiquetaX: 'k (número de grupos)', etiquetaY: 'pureza', alto: 180,
    }));
    der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'más grupos = más puros, pero con k = 40 cada trozo sería su propio grupo: la pureza alta no siempre es útil'));

    // centroides y clasificación
    const bloqueC = h('div', { class: 'mx-bloque' });
    contExp.append(bloqueC);
    const cl = r.clasificacion;
    const errores = cl.preguntas.filter((q) => q.por_centroide !== q.real);
    const faq = r.centroides.slice().sort((a, b) => a.coseno_medio_miembros - b.coseno_medio_miembros)[0];
    bloqueC.append(h('div', { class: 'subtitulo-mini' }, conGlosario('Clasificar preguntas por el [[centroide]] más cercano')));
    bloqueC.append(h('div', { class: 'mx-cifras' },
      cifra('acierta el documento (centroide)', pct(cl.precision_centroide), { color: COLORES.consulta, sub: `${cl.n} preguntas de evaluación` }),
      cifra('acierta el documento (trozo más cercano)', pct(cl.precision_trozo), { color: COLORES.top })));
    bloqueC.append(h('p', {}, conGlosario(`Cada pregunta de evaluación se asigna al documento cuyo centroide tiene mayor [[coseno]]. Falla en ${errores.length}: ${errores.map((q) => `«${recortar(q.pregunta, 44)}» → ${cortoFuente(q.por_centroide)} (era ${cortoFuente(q.real)})`).join('; ') || 'ninguna'}.`)));
    bloqueC.append(h('div', { class: 'caja-info' }, conGlosario(`**El promedio de cosas muy distintas no representa a ninguna.** «${nombreFuente(faq.fuente)}» habla de reservas, wifi, mascotas, pagos…: es el documento cuyos trozos se parecen menos a su propio centroide (coseno medio ${formatear(faq.coseno_medio_miembros, 2)}; el promedio de los demás es ${formatear(r.centroides.filter((c) => c !== faq).reduce((s, c) => s + c.coseno_medio_miembros, 0) / (r.centroides.length - 1), 2)}). Su centro queda en «tierra de nadie» y atrae preguntas de otros temas: eso explica los fallos. Buscar por el trozo más cercano (lo que hace un RAG) no tiene ese problema.`)));
    if (r.mezcla) {
      const a = M.pts.get(r.mezcla.a); const b = M.pts.get(r.mezcla.b);
      bloqueC.append(h('p', { class: 'secundario', style: { fontSize: '13px' } }, conGlosario(`Experimento extremo: promedio de «${a?.seccion}» y «${b?.seccion}» (coseno entre ellos ${formatear(r.mezcla.coseno_a_b, 2)}). El promedio queda a medio camino (◆ gris en el mapa): coseno ${formatear(r.mezcla.coseno_a, 2)} con cada uno, pero no es ninguno de los dos, y su tercer vecino ya es «${M.pts.get(r.mezcla.vecinos[2]?.id)?.seccion}» (${formatear(r.mezcla.vecinos[2]?.coseno, 2)}).`)));
    }

    const tablaG = tabla(contTabla, [
      { clave: 'grupo', titulo: 'grupo', formato: (v) => `G${v + 1}` },
      { clave: 'n', titulo: 'trozos', clase: 'num' },
      { clave: 'por_fuente', titulo: 'de qué documentos', formato: (v, f) => h('div', { class: 'mx-apilada', 'data-tip': v.map((n, i) => (n ? `${cortoFuente(r.fuentes[i])}: ${n}` : '')).filter(Boolean).join('\n') },
        v.map((n, i) => (n ? h('div', { style: { width: `${(n / f.n) * 100}%`, background: colorFuente(i) } }) : null))) },
      { clave: 'pureza', titulo: 'pureza', clase: 'num', formato: (v, f) => h('span', {}, muestra(f.fuente_indice), ` ${pct(v)}`) },
    ], [], { maxAlto: '260px' });

    function pintar() {
      const km = r.kmeans.find((x) => x.k === S.k);
      const puntos = M.datos.puntos.map((pt) => ({ id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 5.5,
        datos: { tip: `${nombreFuente(pt.fuente)} › ${pt.seccion}\ngrupo de k-means: G${km.etiquetas[M.datos.puntos.indexOf(pt)] + 1}` } }));
      if (S.verGrupos) {
        km.grupos.forEach((g) => puntos.push({ id: `g-${g.grupo}`, x: g.xy[0], y: g.xy[1], color: COLORES.texto, forma: 'diamante', radio: 8, etiqueta: `G${g.grupo + 1}`, mostrarEtiqueta: true,
          datos: { tip: `Grupo G${g.grupo + 1} de k-means · ${g.n} trozos\nmayoría: ${nombreFuente(g.dominante)} (${pct(g.pureza)})` } }));
      }
      if (S.verCentroides) {
        r.centroides.forEach((c) => puntos.push({ id: `c-${c.fuente_indice}`, x: c.xy[0], y: c.xy[1], color: colorFuente(c.fuente_indice), forma: 'diamante', radio: 9, etiqueta: `centro ${cortoFuente(c.fuente)}`, mostrarEtiqueta: true,
          datos: { tip: `Centroide de «${nombreFuente(c.fuente)}» (promedio de sus ${c.n} trozos)\ncoseno medio de sus trozos con él: ${formatear(c.coseno_medio_miembros, 2)}` } }));
        if (r.mezcla) puntos.push({ id: 'mezcla', x: r.mezcla.xy[0], y: r.mezcla.xy[1], color: COLORES.texto2, forma: 'diamante', radio: 7, etiqueta: 'promedio mascotas + cafés', mostrarEtiqueta: true, datos: { tip: 'Promedio de dos trozos muy distintos: no representa bien a ninguno' } });
      }
      mapa.ponerPuntos(puntos, { ajustar: !mapa._ajustado });
      mapa._ajustado = true;
      mapa.limpiarLineas();
      if (S.verGrupos) km.grupos.forEach((g) => mapa.lineas(`g-${g.grupo}`, M.datos.puntos.filter((_, i) => km.etiquetas[i] === g.grupo).map((pt) => pt.id), { color: COLORES.texto3, pulso: false, grosor: 1 }));
      tablaG.actualizar(km.grupos);
      vaciar(cifras).append(
        cifra('[[pureza]] de los grupos', pct(km.pureza, 1), { color: COLORES.top, tip: 'Suma del documento mayoritario de cada grupo / 40' }),
        cifra('inercia', formatear(km.inercia, 2), { tip: 'Suma de distancias² de cada trozo a su centro. Baja siempre al subir k' }),
        cifra('iteraciones', String(km.iteraciones), { tip: 'Vueltas de «asignar → promediar» hasta que nadie cambió de grupo' }));
      vaciar(despues).append(conGlosario(`Con k = ${S.k}: pureza **${pct(km.pureza, 1)}** en ${km.iteraciones} iteraciones. ${S.k === r.fuentes.length ? 'Mismo número de grupos que de documentos, y aun así no coinciden del todo.' : ''}`));
    }
    pintar();
  }

  try { await cargar(); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(contPred, e, { vaciarAntes: false }); } }
}
