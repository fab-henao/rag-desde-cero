/**
 * Panel 12 · Duplicados que acaparan el top-k (N4.04).
 * POST /api/mapa/duplicados → inyecta (en memoria, nunca en Qdrant) 5 copias levemente distintas del trozo de mascotas
 * y un aviso legal repetido en cada documento; devuelve el top-k limpio, con duplicados y deduplicado (hash + coseno).
 */
import { post } from '../../api.js';
import {
  COLORES, antesMedioDespues, colorFuente, conGlosario, deslizador, dispersion, formatear, h, mostrarError,
  prediccion, tabla, vaciar,
} from '../../componentes.js';
import { cifra, cortoFuente, leyendaMini, muestra, nombreFuente, panelProfundizar, recortar } from './util.js';

const PREGUNTAS = ['¿Puedo ir al café con mi perro?', '¿Quién es el dueño de estos documentos?', '¿Puedo llevar a mi gato a la terraza?', '¿Cuánto cuesta el Café Aurora?'];

export function panelDuplicados(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 12, titulo: 'Duplicados que acaparan el top-k', nivel: 'nivel 4', amplia: 'panel 02 (resultados)',
    queVes: 'Qué pasa cuando el corpus tiene texto repetido: 5 copias casi iguales de un trozo y un aviso legal pegado al final de cada documento. Enciende el interruptor y mira cómo las copias se adueñan del [[top-k]]; después, [[deduplicacion|deduplica]] y compara.',
    ayuda: 'En los documentos reales hay mucho texto repetido: avisos legales, menús de navegación, la misma FAQ copiada en tres sitios. Como las copias tienen casi el mismo [[embedding]], si una entra en el top-k **entran todas**, y desplazan información útil. La [[deduplicacion]] tiene dos pasos: 1) **hash exacto** del texto normalizado (minúsculas, sin símbolos de Markdown, espacios colapsados): atrapa copias idénticas aunque cambien espacios o negritas; 2) **coseno ≥ umbral** con un trozo ya conservado: atrapa casi-copias. Se recorre en orden, así siempre se queda el original. Todo ocurre en memoria: la colección `lab_nebula` no se toca.',
    resumen: 'Si metes 5 copias del mismo trozo, ¿qué pasa con los 5 resultados? Enciende el interruptor **inyectar duplicados** y compara el top-5 antes, con copias y después de deduplicar.',
    montar: (zona, p) => montar(zona, p, M),
  });
}

function montar(zona, p, M) {
  const S = { pregunta: PREGUNTAS[0], umbral: 0.95, inyectar: false, dedup: false, r: null };
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  const pedir = async () => {
    p.ponerEstado('vivo');
    const r = await post('/api/mapa/duplicados', { pregunta: S.pregunta, umbral: S.umbral, k: 5 }, { senal: M.ctx.senal });
    if (!M.vivo()) return r;
    S.r = r;
    p.ponerEstado(`${Math.round(r.ms)} ms`, 'ok');
    return r;
  };
  prediccion(contPred, {
    titulo: 'Antes de encender el interruptor: ¿qué crees?',
    pregunta: `Añades al corpus **5 copias casi iguales** del trozo «¿Puedo ir con mi mascota?» y preguntas «${S.pregunta}». ¿Qué pasa con el top-5?`,
    opciones: ['Nada: el top-5 sigue igual', 'Las copias ocupan casi todo el top-5 y desaparecen las demás fuentes', 'Las copias se descartan solas porque la base de datos detecta que son iguales'],
    correcta: 1,
    alRevelar: async () => { const r = await pedir(); contExp.classList.remove('mx-oculto-hasta-predecir'); construir(); S.inyectar = true; refrescar(); return r; },
    explicacion: (_e, _a, r) => {
      if (!r?.top) return `No pude hacer el experimento: ${r?.message || ''}`;
      const c = r.top.con_duplicados; const l = r.top.limpio;
      return conGlosario(`Medido: con las copias, **${c.inyectados} de los 5** resultados son trozos inyectados y el top-5 pasa de ${l.fuentes_distintas} fuentes distintas a **${c.fuentes_distintas}**. Las copias tienen casi el mismo vector (coseno ≥ 0,99 con el original), así que si una entra, entran todas. Ni Qdrant ni ninguna base vectorial deduplica por ti: guarda lo que le das. Por eso la limpieza se hace **antes** de indexar (nivel 4).`);
    },
  });

  let fases; let mapa; let cifras; let tablaM; let contDedup; let btnIny; let btnDed; let contAntes; let contDesp;
  function construir() {
    const ctrl = h('div', { class: 'mx-controles' });
    contExp.append(ctrl);
    const sel = h('select', { 'aria-label': 'Pregunta' }, PREGUNTAS.map((q) => h('option', { value: q }, q)));
    sel.onchange = async () => { S.pregunta = sel.value; await recargar(); };
    btnIny = h('button', { class: 'btn btn-chico', type: 'button', 'aria-pressed': 'false' });
    btnIny.onclick = () => { S.inyectar = !S.inyectar; if (!S.inyectar) S.dedup = false; refrescar(); };
    btnDed = h('button', { class: 'btn btn-chico', type: 'button', 'aria-pressed': 'false' });
    btnDed.onclick = () => { if (!S.inyectar) return; S.dedup = !S.dedup; refrescar(); };
    const cU = h('div', { style: { minWidth: '220px', flex: 1 } });
    deslizador(cU, { etiqueta: 'umbral de coseno para «casi copia»', min: 0.85, max: 0.99, paso: 0.01, valor: S.umbral, formato: (v) => formatear(v, 2), alSoltar: async (v) => { S.umbral = v; await recargar(); } });
    ctrl.append(h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'pregunta'), sel),
      h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'interruptor'), btnIny),
      h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'limpieza'), btnDed), cU);

    fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · corpus limpio', 'LO DEL MEDIO · deduplicar', 'DESPUÉS · top-5 final'] });
    contAntes = fases.antes; contDedup = fases.medio; contDesp = fases.despues;
    const grid = h('div', { class: 'mx-grid-2' });
    contExp.append(grid);
    const izq = h('div', { class: 'pila' });
    const der = h('div', { class: 'pila' });
    grid.append(izq, der);
    mapa = dispersion(izq, [], {
      cuadrantes: true, alto: 420, radio: 5.5, ejes: { x: 'Eje 1 · PCA', y: 'Eje 2 · PCA' },
      alPasar: (pt) => pt.datos?.tip || pt.etiqueta,
      alClic: (pt) => { if (M.pts.has(pt.id)) M.mostrarDetalle(pt.id, { desplazar: true }); },
    });
    M.limpiezas.push(() => mapa.destruir());
    izq.append(leyendaMini([[COLORES.consulta, 'tu pregunta', 'estrella'], [COLORES.error, '■ trozo inyectado (copia o aviso)', 'anillo'], [COLORES.top, 'línea = está en el top-5', 'linea']]));
    izq.append(h('p', { class: 'lectura' }, 'las 5 copias caen casi en el mismo punto: para el modelo son el mismo texto'));
    cifras = h('div', { class: 'mx-cifras' });
    der.append(cifras);
    der.append(h('div', { class: 'etiqueta' }, `con las ${S.r.n_preguntas} preguntas de evaluación (top-5)`));
    tablaM = tabla(der, [
      { clave: 'corpus', titulo: 'corpus' }, { clave: 'n_trozos', titulo: 'trozos', clase: 'num' },
      { clave: 'fuentes_distintas_media', titulo: 'fuentes distintas', clase: 'num', formato: (v) => formatear(v, 2) },
      { clave: 'inyectados_en_top_media', titulo: 'inyectados en top-5', clase: 'num', formato: (v) => formatear(v, 2) },
      { clave: 'hit', titulo: 'hit@5', clase: 'num', formato: (v) => `${Math.round(v * 100)} %` },
    ], []);
    der.append(h('p', { class: 'lectura', style: { marginTop: 0 } }, 'hit@5 = la respuesta está entre los 5 (una copia del trozo correcto también la contiene) · fuentes distintas = cuántos documentos aportan algo'));
    der.append(h('div', { class: 'caja-info' }, conGlosario('Fíjate en que **hit@5 apenas cambia**: las copias del trozo correcto también contienen la respuesta. El daño está en la **diversidad**: el LLM recibe 4 veces lo mismo y pierde el resto del contexto. Con el aviso legal pasa algo peor: una pregunta genérica se llena de avisos que no responden nada.')));
  }

  async function recargar() {
    try { await pedir(); if (M.vivo()) refrescar(); } catch (e) { if (e.name !== 'AbortError' && M.vivo()) { p.ponerEstado('ERROR', 'error'); mostrarError(contDesp, e); } }
  }

  function itemsTop(lista) {
    return h('ol', { class: 'mx-lista' }, lista.items.map((it, i) => h('li', { class: it.tipo !== 'original' ? 'mx-inyectado' : '', 'data-tip': `${nombreFuente(it.fuente)} › ${it.seccion}${it.tipo !== 'original' ? `\n(${it.tipo === 'copia' ? 'copia inyectada' : 'aviso legal inyectado'})` : ''}` },
      h('span', { class: 'p' }, `#${i + 1}`), muestra(M.datos.fuentes.indexOf(it.fuente)), h('span', { class: 'e' }, `${it.tipo === 'copia' ? '⧉ ' : it.tipo === 'aviso' ? '⚖ ' : ''}${recortar(it.seccion, 30)}`),
      h('span', { class: 's' }, formatear(it.score, 3)))));
  }

  function refrescar() {
    const r = S.r;
    if (!r || !mapa) return;
    btnIny.textContent = `INYECTAR DUPLICADOS: ${S.inyectar ? 'SÍ' : 'NO'}`;
    btnIny.classList.toggle('activo', S.inyectar); btnIny.setAttribute('aria-pressed', String(S.inyectar));
    btnDed.textContent = `DEDUPLICAR: ${S.dedup ? 'SÍ' : 'NO'}`;
    btnDed.disabled = !S.inyectar;
    btnDed.classList.toggle('activo', S.dedup); btnDed.setAttribute('aria-pressed', String(S.dedup));
    const estado = !S.inyectar ? 'limpio' : S.dedup ? 'deduplicado' : 'con_duplicados';
    const quedan = new Set(r.quedan);
    const visibles = new Set(M.datos.puntos.map((pt) => pt.id));
    if (S.inyectar) r.inyectados.forEach((d) => { if (!S.dedup || quedan.has(d.id)) visibles.add(d.id); });
    const puntos = M.datos.puntos.map((pt) => ({ id: pt.id, x: pt.x, y: pt.y, color: colorFuente(pt.fuente_indice), etiqueta: pt.seccion, radio: 5,
      datos: { tip: `${nombreFuente(pt.fuente)} › ${pt.seccion}\ncoseno con la pregunta: ${formatear(r.scores[pt.id], 3)}` } }));
    r.inyectados.filter((d) => visibles.has(d.id)).forEach((d) => puntos.push({ id: d.id, x: d.xy[0], y: d.xy[1], color: colorFuente(M.datos.fuentes.indexOf(d.fuente)), forma: 'cuadro', radio: 6, etiqueta: d.tipo === 'copia' ? 'copia' : 'aviso legal',
      datos: { tip: `${d.tipo === 'copia' ? 'Copia inyectada' : 'Aviso legal inyectado'} (${d.como})\n${recortar(d.texto.split('\n').slice(1).join(' '), 140)}\ncoseno con la pregunta: ${formatear(r.scores[d.id], 3)}` } }));
    puntos.push({ id: 'consulta', x: r.consulta_xy[0], y: r.consulta_xy[1], color: COLORES.consulta, forma: 'estrella', radio: 10, etiqueta: 'tu pregunta', mostrarEtiqueta: true });
    mapa.ponerPuntos(puntos, { ajustar: !mapa._ajustado });
    mapa._ajustado = true;
    const top = r.top[estado];
    const inyIds = r.inyectados.filter((d) => visibles.has(d.id)).map((d) => d.id);
    mapa.resaltar(inyIds, { color: COLORES.error });
    mapa.limpiarLineas();
    mapa.lineas('consulta', top.items.map((it) => it.id), { color: COLORES.top, pulso: true, textos: top.items.map((it) => formatear(it.score, 2)) });

    vaciar(contAntes).append(itemsTop(r.top.limpio), h('div', { class: 'secundario', style: { fontSize: '12px' } }, `${r.top.limpio.fuentes_distintas} fuentes distintas`));
    vaciar(contDedup);
    if (!S.inyectar) contDedup.append(h('div', { class: 'secundario' }, conGlosario('Enciende **INYECTAR DUPLICADOS**: se añaden 5 copias del trozo de mascotas y 6 avisos legales (51 trozos en total).')));
    else {
      contDedup.append(h('div', { style: { fontSize: '12.5px' } }, conGlosario(`**Paso 1 · hash exacto** (texto normalizado → huella SHA-1): quita ${r.dedup.por_hash.length}.`)),
        h('ul', { class: 'mx-mini-lista' }, r.dedup.por_hash.map((d) => h('li', {}, `${etiquetaIny(r, d.id)} = «${recortar(M.pts.get(d.igual_a)?.seccion || d.igual_a, 24)}» (huella ${d.hash})`))),
        h('div', { style: { fontSize: '12.5px', marginTop: '6px' } }, conGlosario(`**Paso 2 · coseno ≥ ${formatear(S.umbral, 2)}**: quita ${r.dedup.por_coseno.length}.`)),
        h('ul', { class: 'mx-mini-lista' }, r.dedup.por_coseno.map((d) => h('li', {}, `${etiquetaIny(r, d.id)} ≈ ${M.pts.get(d.parecido_a)?.seccion ? `«${recortar(M.pts.get(d.parecido_a).seccion, 24)}»` : etiquetaIny(r, d.parecido_a)} (${formatear(d.coseno, 3)})`))),
        r.dedup.originales_borrados.length
          ? h('div', { class: 'caja-error', style: { marginTop: '6px', fontSize: '12.5px' } }, `⚠ Con este umbral también borrarías ${r.dedup.originales_borrados.length} trozo(s) ORIGINAL(es) que no son copias: umbral demasiado bajo.`)
          : h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '6px' } }, `Ningún original se borra: el par de originales más parecido tiene coseno ${formatear(r.dedup.max_coseno_entre_originales.coseno, 3)} («${recortar(M.pts.get(r.dedup.max_coseno_entre_originales.a)?.seccion, 18)}» / «${recortar(M.pts.get(r.dedup.max_coseno_entre_originales.b)?.seccion, 18)}»).`));
    }
    vaciar(contDesp).append(itemsTop(top), h('div', { class: 'secundario', style: { fontSize: '12px' } }, `${top.fuentes_distintas} fuentes distintas · ${top.inyectados} inyectados`));
    const nombres = { limpio: 'limpio (40)', con_duplicados: `con duplicados (${r.metricas.con_duplicados.n_trozos})`, deduplicado: `deduplicado (${r.metricas.deduplicado.n_trozos})` };
    vaciar(cifras).append(
      cifra('fuentes distintas en el top-5', `${r.top.limpio.fuentes_distintas} → ${top.fuentes_distintas}`, { color: top.fuentes_distintas < r.top.limpio.fuentes_distintas ? COLORES.error : COLORES.top, sub: 'limpio → ahora' }),
      cifra('trozos inyectados en el top-5', String(top.inyectados), { color: top.inyectados ? COLORES.error : COLORES.top }),
      cifra('trozos en el corpus', String(visibles.size), { sub: S.inyectar ? (S.dedup ? `tras quitar ${r.dedup.por_hash.length + r.dedup.por_coseno.length}` : '+11 inyectados') : 'originales' }));
    tablaM.actualizar(['limpio', 'con_duplicados', 'deduplicado'].map((k) => ({ corpus: h('span', { style: { color: k === estado ? COLORES.consulta : '' } }, `${k === estado ? '▶ ' : ''}${nombres[k]}`), ...r.metricas[k] })));
  }

  function etiquetaIny(r, id) {
    const d = r.inyectados.find((x) => x.id === id);
    if (!d) return M.pts.get(id)?.seccion || id;
    return d.tipo === 'copia' ? `copia ${id.split('-').pop()} (${d.como})` : `aviso de ${cortoFuente(d.fuente)}`;
  }
}
