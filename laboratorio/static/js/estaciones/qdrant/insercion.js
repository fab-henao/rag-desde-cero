/**
 * qdrant/insercion.js — experimento extra del panel 04 (Insertar y borrar) de la estación #qdrant.
 *
 *   04·B  Insertar N puntos: tamaño de lote y wait → puntos/s y visibilidad     N4.13 · comparación "Tamaño de lote"
 *
 * Endpoints: /api/qdrant_extra/lotes y /api/qdrant_extra/lotes/embeddings (colección lab_qdrant_lotes).
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, antesMedioDespues, barras, cargando, conGlosario, experimento, h, lectura, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import { registroRest } from '../_rest-vista.js';
import { API, bloque, codigo, miles, nota } from './util.js';

export function extrasInsertar(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '04·B', titulo: 'Insertar muchos puntos: tamaño de lote y wait', acento: 'top',
    queVes: 'Vectores **ya calculados** (sintéticos, 1024 números) que se guardan en **lab_qdrant_lotes** con la API REST, igual que lo haría tu código. Eliges cuántos puntos van en cada petición ([[ingesta-por-lotes|lote]]) y si esperas a que Qdrant confirme (`wait=true`). Se mide cuántos puntos por segundo entran y si el último ya se ve al instante.',
  });
  const op = { n: 1000, lote: 128, wait: true };
  const fila = h('div', { class: 'fila qx-controles' });
  fila.append(h('span', { class: 'etiqueta' }, 'puntos'));
  segmentado(fila, [500, 1000, 2000, 5000].map((v) => ({ valor: String(v), texto: miles(v) })), { valor: '1000', alCambiar: (v) => { op.n = +v; } });
  fila.append(h('span', { class: 'etiqueta' }, 'lote'));
  segmentado(fila, [1, 16, 128, 1024].map((v) => ({ valor: String(v), texto: String(v) })), { valor: '128', alCambiar: (v) => { op.lote = +v; } });
  fila.append(h('span', { class: 'etiqueta' }, 'wait'));
  segmentado(fila, [{ valor: 'true', texto: 'true', tip: 'Qdrant contesta cuando el punto ya está guardado y se puede buscar' }, { valor: 'false', texto: 'false', tip: 'Qdrant contesta en cuanto recibe la petición (lo aplica después)' }],
    { valor: 'true', alCambiar: (v) => { op.wait = v === 'true'; } });
  const btn = h('button', { class: 'btn btn-primario btn-chico' }, '⬆ Insertar');
  fila.append(btn);
  const historial = [];
  const zonaHist = h('div', { class: 'qx-hist' });
  const ultimo = h('div');

  async function insertar(opciones, destino) {
    const r = await post(`${API}/lotes`, opciones, { senal: ctx.senal });
    historial.push(r);
    pintarHistorial();
    if (destino) pintarUno(destino, r);
    return r;
  }

  function pintarUno(destino, r) {
    vaciar(destino);
    const amd = antesMedioDespues(destino, { etiquetas: ['ANTES · lo que tienes', 'LO DEL MEDIO · las peticiones', 'DESPUÉS · lo que se midió'] });
    amd.antes.append(h('p', { class: 'qx-p' }, conGlosario(`**${miles(r.n)}** vectores de 1024 números ya en memoria (no se cuenta el tiempo de calcularlos). Lote = **${r.lote}**, \`wait=${r.wait}\`.`)),
      codigo(`for i in range(0, ${r.n}, ${r.lote}):\n    qc.upsert(coleccion, puntos[i:i+${r.lote}],\n              wait=${r.wait ? 'True' : 'False'})`));
    amd.medio.append(h('div', { class: 'qx-cifra' }, h('b', {}, miles(r.peticiones)), ' peticiones HTTP'),
      h('div', { class: 'qx-cifra' }, h('b', {}, `${r.ms_por_peticion.toFixed(1)} ms`), ' por petición'),
      h('details', { class: 'qd-detalles' }, h('summary', {}, 'Ver la primera petición (PUT …/points)'), registroRest(r.registro, { compacto: true })));
    amd.despues.append(h('div', { class: 'qx-cifra grande' }, h('b', {}, miles(Math.round(r.puntos_por_s))), ' puntos/s'),
      h('div', { class: 'qx-cifra' }, h('b', {}, `${(r.ms_total / 1000).toFixed(2)} s`), ' en total'),
      h('div', { class: 'qx-cifra' }, r.ultimo_visible_al_instante ? '✔ ' : '✖ ', conGlosario(r.ultimo_visible_al_instante
        ? `el último punto **ya se veía** justo al terminar (count = ${miles(r.conteo_al_instante)})`
        : `el último punto **aún no se veía** al terminar (count = ${miles(r.conteo_al_instante)}; completo tras ${r.ms_hasta_completo} ms)`)));
  }

  function pintarHistorial() {
    vaciar(zonaHist);
    if (!historial.length) return;
    zonaHist.append(h('div', { class: 'etiqueta' }, 'TUS INSERCIONES (puntos por segundo)'));
    barras(zonaHist, historial.map((r) => ({
      etiqueta: `${miles(r.n)} · lote ${r.lote} · wait ${r.wait}`, valor: r.puntos_por_s,
      color: r.lote === 1 ? COLORES.error : alfa(COLORES.top, r.wait ? 1 : 0.65),
      detalle: `${r.peticiones} peticiones · ${r.ms_total} ms · visible al instante: ${r.ultimo_visible_al_instante ? 'sí' : 'no'}`,
    })), { formato: (v) => `${miles(Math.round(v))}/s`, lectura: 'barra más larga = entra más rápido · rojo = de uno en uno' });
  }

  btn.onclick = async () => {
    btn.disabled = true;
    p.ponerEstado('vivo');
    cargando(ultimo, `Insertando ${miles(op.n)} puntos de ${op.lote} en ${op.lote}…`);
    try { await insertar({ ...op }, ultimo); p.ponerEstado(null); } catch (e) { if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(ultimo, e); } } finally { btn.disabled = false; }
  };

  experimento(b.cuerpo, {
    siHaces: 'Insertas **1.000 vectores ya calculados**: primero de **1 en 1** (1.000 peticiones) y luego en lotes de **128** (8 peticiones), con `wait=true`.',
    pregunta: '¿Cuánto cambia la velocidad?',
    opciones: ['Nada: son los mismos datos', 'En lotes entra varias veces más rápido: cada petición paga su viaje de ida y vuelta', 'De 1 en 1 es más rápido porque cada petición es pequeña'],
    correcta: 1,
    ejecutar: async (res) => {
      cargando(res, 'Insertando 1.000 puntos de 1 en 1 y luego de 128 en 128…');
      p.ponerEstado('vivo');
      try {
        const a = await insertar({ n: 1000, lote: 1, wait: true });
        const c = await insertar({ n: 1000, lote: 128, wait: true });
        p.ponerEstado(null);
        vaciar(res);
        barras(res, [
          { etiqueta: 'de 1 en 1 (1.000 peticiones)', valor: a.puntos_por_s, color: COLORES.error },
          { etiqueta: 'lotes de 128 (8 peticiones)', valor: c.puntos_por_s, color: COLORES.top },
        ], { formato: (v) => `${miles(Math.round(v))} puntos/s`, lectura: `de ${(a.ms_total / 1000).toFixed(2)} s a ${(c.ms_total / 1000).toFixed(2)} s` });
        return { a, c };
      } catch (e) {
        if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(res, e); }
        return null;
      }
    },
    explicacion: (_e, _a, r) => (r
      ? `Real: de 1 en 1, **${miles(Math.round(r.a.puntos_por_s))} puntos/s** (${r.a.ms_por_peticion.toFixed(1)} ms por petición); en lotes de 128, **${miles(Math.round(r.c.puntos_por_s))} puntos/s** (×${(r.c.puntos_por_s / r.a.puntos_por_s).toFixed(1)}). Cada petición HTTP tiene un costo fijo (conexión, cabeceras, confirmar en disco); con lotes lo pagas pocas veces. Lotes enormes tampoco son gratis: el JSON de 1.024 vectores de 1024 números pesa unos 9 MB. Prueba combinaciones con los botones de arriba.`
      : 'No pude medirlo (mira el error).'),
  });
  b.cuerpo.append(fila, ultimo, zonaHist);

  // Cuello de botella: embeddings vs Qdrant
  const zonaEmb = h('div', { class: 'qx-emb' });
  const btnEmb = h('button', { class: 'btn btn-chico' }, '◈ ¿Y cuánto tarda calcular los embeddings?');
  btnEmb.onclick = async () => {
    btnEmb.disabled = true;
    cargando(zonaEmb, 'bge-m3 calculando los 40 trozos…');
    try {
      const e = await post(`${API}/lotes/embeddings`, {}, { senal: ctx.senal });
      const mejor = historial.length ? Math.max(...historial.map((x) => x.puntos_por_s)) : null;
      vaciar(zonaEmb);
      barras(zonaEmb, [
        { etiqueta: `${e.modelo} (Ollama): embeddings`, valor: e.textos_por_s, color: COLORES.vector },
        ...(mejor ? [{ etiqueta: 'Qdrant: tu mejor inserción', valor: mejor, color: COLORES.top }] : []),
      ], { formato: (v) => `${miles(Math.round(v))}/s`, lectura: 'textos (o puntos) por segundo' });
      zonaEmb.append(lectura(mejor
        ? `bge-m3 calcula ${e.textos_por_s} textos/s; Qdrant guarda ${miles(Math.round(mejor))} puntos/s: el cuello de botella de un RAG local es el modelo de embeddings, no la base de datos.`
        : `bge-m3 calcula ${e.textos_por_s} textos/s (${e.ms} ms para ${e.textos}). Inserta arriba para compararlo con Qdrant.`));
    } catch (err) { if (err.name !== 'AbortError') mostrarError(zonaEmb, err); } finally { btnEmb.disabled = false; }
  };
  b.cuerpo.append(h('div', { class: 'fila', style: { marginTop: '10px' } }, btnEmb), zonaEmb,
    nota('Con `wait=false` Qdrant responde en cuanto **recibe** los puntos y los aplica justo después: en tu PC suele verse al instante, pero con mucha carga una búsqueda inmediata podría no encontrarlos todavía. Para una carga inicial grande, `wait=false` y lotes de 64–256 suelen ser lo más rápido.'));
}
