/**
 * qdrant/filtros.js — experimentos extra del panel 03 (Filtrar por payload) de la estación #qdrant.
 *
 *   03·B  Si filtras DESPUÉS → te quedas sin resultados (postfiltro vs query_filter)      N3.21 · comparación "Filtrar"
 *   03·C  Parecido no es vigente: la carta 2023 frente a la vigente                       N4.15
 *   🔎 03·D  ¿Quién pregunta? Permisos con un filtro obligatorio (cliente / empleado / RR. HH.)   N6.12 · "Acceso por rol"
 *   🔎 03·E  Filtros muy estrictos, HNSW e índice de payload (selectividad 0,01 %–50 %)   N5.47 · "Índice de payload"
 *
 * Endpoints: /api/qdrant_extra/filtro/{postfiltro, vigencia, rol, selectividad}.
 */
import { post } from '../../api.js';
import {
  COLORES, antesMedioDespues, barras, cargando, conGlosario, experimento, h, lectura, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import { jsonVista } from '../_rest-vista.js';
import {
  API, FUENTES_LAB, bloque, codigo, etiquetaColor, f3, miles, nota, pct, profundizar, tablaTop, verRegistros,
} from './util.js';

function campoPregunta(valor, etiqueta) {
  return h('input', { type: 'text', class: 'campo-consulta qx-campo', value: valor, maxlength: 300, 'aria-label': etiqueta });
}

export function extrasFiltro(cont, p, ctx) {
  bloquePostfiltro(cont, p, ctx);
  bloqueVigencia(cont, p, ctx);
  profundizar(cont, '¿Quién pregunta? Permisos con un [[filtro]] obligatorio (cliente / empleado / RR. HH.)', (c) => bloqueRol(c, p, ctx));
  profundizar(cont, 'Filtros muy estrictos: [[selectividad]], [[hnsw|HNSW]] e [[indice-de-payload|índice de payload]]', (c) => bloqueSelectividad(c, p, ctx));
}

// ------------------------------------------------------------------ 03·B postfiltro vs query_filter
function bloquePostfiltro(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '03·B', titulo: 'Si filtras DESPUÉS → te quedas sin resultados', acento: 'consulta',
    queVes: 'Dos formas de "buscar solo en un documento". **Postfiltro**: pides el [[top-k]] a [[qdrant|Qdrant]] y luego tiras en Python lo que no es de esa fuente. **query_filter**: le pasas el [[filtro]] a Qdrant y filtra *mientras* busca. Mismo vector, misma pregunta.',
  });
  const pregunta = campoPregunta('¿Tienen opciones veganas?', 'Pregunta');
  const selFuente = h('select', { class: 'qd-select', 'aria-label': 'Fuente para filtrar' }, FUENTES_LAB.map((f) => h('option', { value: f }, f)));
  selFuente.value = 'preguntas_frecuentes.md';
  let k = 5;
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'pregunta'), pregunta,
    h('span', { class: 'etiqueta' }, 'solo de'), selFuente, h('span', { class: 'etiqueta' }, 'k'));
  segmentado(fila, [3, 5, 10].map((v) => ({ valor: String(v), texto: String(v) })), { valor: '5', alCambiar: (v) => { k = +v; } });
  b.cuerpo.append(fila);

  async function correr(res) {
    cargando(res, 'Buscando dos veces en lab_nebula…');
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/filtro/postfiltro`, { pregunta: pregunta.value.trim() || '¿Tienen opciones veganas?', fuente: selFuente.value, k }, { senal: ctx.senal });
      p.ponerEstado(null);
      vaciar(res);
      const amd = antesMedioDespues(res, { etiquetas: [`ANTES · top-${r.k} sin filtro`, 'LO DEL MEDIO · dónde se filtra', 'DESPUÉS · lo que te queda'] });
      amd.antes.append(tablaTop(r.sin_filtro, { marcar: (x) => (x.fuente === r.fuente ? 'top' : null) }),
        lectura(`en verde, los de ${r.fuente}: ${r.postfiltro.length} de ${r.k}`));
      amd.medio.append(
        h('div', { class: 'etiqueta' }, 'POSTFILTRO (en tu código Python)'),
        codigo(`top = qc.query_points(coleccion, query=v, limit=${r.k}).points\ntop = [p for p in top\n       if p.payload["fuente"] == "${r.fuente}"]`),
        h('div', { class: 'etiqueta', style: { marginTop: '8px' } }, 'QUERY_FILTER (dentro de Qdrant)'),
        jsonVista(r.filtro, { maxAlto: '120px' }),
        h('p', { class: 'qx-p' }, conGlosario(`Qdrant cuenta **${r.cumplen}** de ${r.total} puntos que cumplen el [[filtro]] (\`points/count\`) y busca el top-${r.k} **solo entre ellos**.`)));
      const cols = h('div', { class: 'qx-dos' });
      const c1 = h('div', {}, h('div', { class: 'etiqueta' }, `POSTFILTRO → ${r.postfiltro.length} resultado(s)`), tablaTop(r.postfiltro, { vacio: '0 resultados: los buenos estaban más abajo del top-k' }));
      const c2 = h('div', {}, h('div', { class: 'etiqueta' }, `QUERY_FILTER → ${r.con_filtro.length} resultado(s)`), tablaTop(r.con_filtro, { marcar: () => 'top' }));
      cols.append(c1, c2);
      amd.despues.append(cols, barras(h('div'), [
        { etiqueta: 'postfiltro', valor: r.postfiltro.length, color: COLORES.error },
        { etiqueta: 'query_filter', valor: r.con_filtro.length, color: COLORES.top },
      ], { max: r.k, formato: (v) => `${v} de ${r.k}`, lectura: false }).el);
      res.append(verRegistros(r.registros),
        h('button', { class: 'btn btn-chico btn-consulta', style: { marginTop: '8px' }, onclick: () => correr(res) }, '↻ Repetir con la pregunta y la fuente de arriba'));
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(res, e); }
      return null;
    }
  }

  experimento(b.cuerpo, {
    siHaces: 'Buscas la pregunta de arriba **solo en la fuente elegida**: primero con postfiltro (top-k y luego filtrar en Python) y después con `query_filter`.',
    pregunta: '¿Cuántos resultados te quedan con cada forma?',
    opciones: ['Los mismos: filtrar antes o después da igual', 'Con postfiltro, muy pocos (0–2); con query_filter, los k que pediste', 'Con query_filter, menos: es más estricto'],
    correcta: 1,
    ejecutar: correr,
    explicacion: (_e, _a, r) => (r
      ? `Real: el postfiltro dejó **${r.postfiltro.length}** de ${r.k} (los demás trozos del top-${r.k} eran de otras fuentes) y \`query_filter\` devolvió **${r.con_filtro.length}**, porque había ${r.cumplen} puntos que cumplían y Qdrant buscó solo entre ellos. Filtrar después del [[top-k]] tira resultados que ya no puedes recuperar; filtrar dentro de Qdrant ([[filtro]]) nunca te deja corto mientras haya puntos que cumplan.`
      : 'No pude medirlo (mira el error). La idea: el postfiltro recorta un top-k que ya venía lleno de otras fuentes; query_filter busca solo entre los que cumplen.'),
  });
}

// ------------------------------------------------------------------ 03·C carta 2023 vs vigente
function bloqueVigencia(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '03·C', titulo: 'Parecido no es vigente: la carta de 2023', acento: 'consulta',
    queVes: 'Una copia de la colección (**lab_qdrant_filtros**) a la que el laboratorio añadió la carta **antigua** de 2023, con otros precios y `vigente: false` en el [[payload]]. ¿Qué pasa al preguntar un precio sin [[filtro]]? ¿Y filtrando por `vigente = true`?',
  });
  const pregunta = campoPregunta('¿Cuánto cuesta el Café Aurora?', 'Pregunta de precio');
  b.cuerpo.append(h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'pregunta'), pregunta));
  const marcaVig = (x) => (x.vigente === false ? 'error' : null);
  const colVig = [{ titulo: 'vigente', valor: (x) => (x.vigente === false ? etiquetaColor(`${x.temporada} · vieja`, COLORES.error) : etiquetaColor('sí', COLORES.top)) }];

  async function correr(res) {
    cargando(res, 'Buscando con y sin filtro…');
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/filtro/vigencia`, { pregunta: pregunta.value.trim() || '¿Cuánto cuesta el Café Aurora?' }, { senal: ctx.senal });
      p.ponerEstado(null);
      vaciar(res);
      const amd = antesMedioDespues(res, { etiquetas: ['ANTES · sin filtro', 'LO DEL MEDIO · el filtro', 'DESPUÉS · vigente = true'] });
      const viejos = r.antes.filter((x) => x.vigente === false);
      amd.antes.append(tablaTop(r.antes, { marcar: marcaVig, extra: colVig }),
        lectura(viejos.length ? `en rojo, ${viejos.length} trozo(s) de la carta vieja dentro del top-5` : 'ningún trozo viejo en el top-5 con esta pregunta'));
      amd.medio.append(jsonVista(r.filtro, { maxAlto: '120px' }),
        h('p', { class: 'qx-p' }, conGlosario(`La colección tiene **${r.total}** puntos; **${r.puntos_viejos}** son de la carta 2023. El [[embedding]] de un precio viejo y uno nuevo es casi igual: solo el [[payload]] sabe cuál vale.`)));
      amd.despues.append(tablaTop(r.despues, { marcar: () => 'top', extra: colVig }), lectura('solo la carta vigente puede llegar al contexto del LLM'));
      res.append(verRegistros(r.registros),
        h('button', { class: 'btn btn-chico btn-consulta', style: { marginTop: '8px' }, onclick: () => correr(res) }, '↻ Repetir con la pregunta de arriba'));
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(res, e); }
      return null;
    }
  }

  experimento(b.cuerpo, {
    siHaces: 'Preguntas **"¿Cuánto cuesta el Café Aurora?"** en la colección que tiene la carta vigente (2026, $3.900) y la carta vieja (2023, $3.100), **sin filtro**.',
    pregunta: '¿Qué trozos salen arriba?',
    opciones: ['Solo los de la carta vigente: Qdrant sabe cuál es la actual', 'También los de la carta 2023, con un score casi igual al vigente', 'Solo los de 2023'],
    correcta: 1,
    ejecutar: correr,
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo. La idea: la similitud mide parecido, no vigencia; el filtro por payload sí la conoce.';
      const v = r.antes.find((x) => x.vigente === false);
      const n = r.antes.find((x) => x.vigente !== false);
      return v
        ? `Real: el trozo vigente sacó **${f3(n?.score)}** y el de 2023 **${f3(v.score)}** (puesto ${r.antes.indexOf(v) + 1}). Para la [[busqueda-semantica|búsqueda semántica]] son casi el mismo texto: la similitud no es verdad ni vigencia. Si los dos entran al contexto, el LLM puede contestar $3.100. Con el [[filtro]] \`vigente = true\` la carta vieja **no puede entrar**, la busques como la busques.`
        : `Con esta pregunta ningún trozo viejo entró al top-5 (vigente ${f3(n?.score)}). Prueba con "¿Cuánto cuesta el Café Aurora?": la carta 2023 suele quedar pegada a la vigente. El filtro \`vigente = true\` garantiza que nunca entre.`;
    },
  });
}

// ------------------------------------------------------------------ 🔎 03·D acceso por rol
function bloqueRol(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '03·D', titulo: '¿Quién pregunta? Permisos con un filtro obligatorio', acento: 'error',
    queVes: 'En **lab_qdrant_filtros** cada trozo lleva `rol` en el [[payload]]: `publico` (carta, preguntas frecuentes…), `empleado` (manual del equipo) y `rrhh` (un documento **ficticio** de sueldos creado por el laboratorio). Elige quién pregunta: a la izquierda, la búsqueda sin filtro; a la derecha, con el filtro de su rol.',
  });
  const pregunta = campoPregunta('¿Cuál es el sueldo de un barista?', 'Pregunta');
  let rol = 'cliente';
  let destino = null;
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'soy'));
  const segRol = segmentado(fila, [{ valor: 'cliente', texto: '🙋 cliente' }, { valor: 'empleado', texto: '☕ empleado' }, { valor: 'rrhh', texto: '🗂 RR. HH.' }], {
    valor: rol, alCambiar: (v) => { rol = v; if (destino) correr(destino); },
  });
  fila.append(h('span', { class: 'etiqueta' }, 'pregunta'), pregunta);
  b.cuerpo.append(fila);
  const nombresRol = { cliente: 'cliente', empleado: 'empleado', rrhh: 'RR. HH.' };

  async function correr(res) {
    cargando(res, 'Buscando sin y con el filtro de tu rol…');
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/filtro/rol`, { pregunta: pregunta.value.trim() || '¿Cuál es el sueldo de un barista?', rol }, { senal: ctx.senal });
      p.ponerEstado(null);
      vaciar(res);
      const prohibido = (x) => !r.permitidos.includes(x.rol);
      const colRol = [{ titulo: 'rol', valor: (x) => etiquetaColor(x.rol, prohibido(x) ? COLORES.error : COLORES.top) }];
      const fugas = r.antes.filter(prohibido);
      const amd = antesMedioDespues(res, { etiquetas: ['ANTES · sin filtro de permisos', `LO DEL MEDIO · filtro para ${nombresRol[r.rol]}`, 'DESPUÉS · con el filtro'] });
      amd.antes.append(tablaTop(r.antes, { marcar: (x) => (prohibido(x) ? 'error' : null), extra: colRol }),
        lectura(fugas.length ? `en rojo, ${fugas.length} trozo(s) que un ${nombresRol[r.rol]} NO debería ver` : `nada prohibido para ${nombresRol[r.rol]} en el top-5`));
      amd.medio.append(jsonVista(r.filtro, { maxAlto: '130px' }),
        h('p', { class: 'qx-p' }, conGlosario(`Puntos por rol: público ${r.conteo_por_rol.publico}, empleado ${r.conteo_por_rol.empleado}, rrhh ${r.conteo_por_rol.rrhh}. El filtro lo pone **tu servidor** según quién inició sesión, nunca el usuario ni el LLM.`)));
      amd.despues.append(tablaTop(r.despues, { marcar: () => 'top', extra: colRol }), lectura('lo prohibido no entra al contexto: el LLM no puede filtrarlo porque nunca lo ve'));
      res.append(verRegistros(r.registros));
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(res, e); }
      return null;
    }
  }

  experimento(b.cuerpo, {
    siHaces: 'Eres **cliente** y preguntas "¿Cuál es el sueldo de un barista?" en una colección donde también están los sueldos (confidenciales), **sin filtro de permisos**.',
    pregunta: '¿Qué pasa?',
    opciones: ['No sale nada confidencial: el LLM sabrá callarse', 'El trozo confidencial de sueldos sale el primero: la búsqueda no sabe quién eres', 'Qdrant oculta solo los documentos confidenciales'],
    correcta: 1,
    ejecutar: (res) => { rol = 'cliente'; segRol.poner('cliente'); destino = res; return correr(res); },
    explicacion: (_e, _a, r) => {
      if (!r) return 'No pude medirlo. La idea: el permiso va en el payload y se aplica como filtro antes de buscar.';
      const fuga = r.antes.find((x) => !r.permitidos.includes(x.rol));
      return fuga
        ? `Real: sin filtro, el puesto ${r.antes.indexOf(fuga) + 1} es **${fuga.fuente}** (${fuga.seccion}, ${f3(fuga.score)}). La [[busqueda-semantica|búsqueda]] solo mide parecido. Pedirle al LLM "no reveles sueldos" no basta (una pregunta indirecta lo salta). Lo seguro es el [[filtro]] obligatorio por rol: con él, el trozo **nunca entra al contexto**. Cambia de rol arriba (empleado, RR. HH.) y el resultado se recalcula.`
        : 'Con esta pregunta nada prohibido entró al top-5, pero podría: prueba "¿Cuál es el sueldo de un barista?". El filtro por rol lo impide siempre.';
    },
  });
  b.cuerpo.append(nota('Para cientos de clientes distintos (multi-inquilino) se usa **una** colección con un campo `tenant_id` indexado (`is_tenant`) y el mismo filtro obligatorio, en vez de una colección por cliente.'));
}

// ------------------------------------------------------------------ 🔎 03·E selectividad e índice de payload
function bloqueSelectividad(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '03·E', titulo: 'Filtros muy estrictos: ¿se rompe HNSW?', acento: 'consulta',
    queVes: 'Tres colecciones idénticas de **50.000 vectores sintéticos agrupados de 256 dimensiones** (más pequeñas que bge-m3 para que se construyan en segundos), con un campo entero `g` de 0 a 9.999. Un [[filtro]] `g < corte` deja pasar el porcentaje que elijas. Se compara HNSW contra la [[busqueda-exacta]] con el mismo filtro: [[recall]]@10 y [[latencia]].',
  });
  const VALORES = [0.01, 0.1, 1, 10, 50];
  let indice = 2;
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'el filtro deja pasar'));
  const seg = segmentado(fila, VALORES.map((v, i) => ({ valor: String(i), texto: `${String(v).replace('.', ',')} %` })), { valor: String(indice), alCambiar: (v) => { indice = +v; } });
  const btn = h('button', { class: 'btn btn-consulta btn-chico' }, '▶ Medir');
  fila.append(btn);
  b.cuerpo.append(fila);
  const res = h('div');
  const historial = [];

  async function correr(destino = res) {
    btn.disabled = true;
    cargando(destino, historial.length ? 'Midiendo…' : 'La primera vez construyo las 3 colecciones (~15 s)…');
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/filtro/selectividad`, { porcentaje: VALORES[indice] }, { senal: ctx.senal });
      p.ponerEstado(null);
      historial.push(r);
      vaciar(destino);
      const amd = antesMedioDespues(destino, { etiquetas: ['ANTES · el filtro', 'LO DEL MEDIO · cómo lo resuelve Qdrant', 'DESPUÉS · recall@10 y latencia'] });
      amd.antes.append(jsonVista(r.filtro, { maxAlto: '110px' }),
        h('p', { class: 'qx-p' }, conGlosario(`Cumplen **${miles(r.cumplen)}** de ${miles(r.n)} puntos (${String(r.porcentaje).replace('.', ',')} %).`)));
      amd.medio.append(h('p', { class: 'qx-p' }, conGlosario(r.cumplen * r.dims * 4 / 1024 < 10000
        ? `Pasan pocos (sus vectores ocupan menos que \`full_scan_threshold\` = 10.000 KB). Con [[indice-de-payload|índice de payload]], Qdrant saca la lista de los que cumplen y los compara **todos**: exacto y rapidísimo. Sin índice, tiene que leer el payload de todos los puntos.`
        : `Pasan muchos: Qdrant recorre el grafo [[hnsw|HNSW]] saltándose los que no cumplen. Con índice creado **antes** del grafo, añade enlaces extra por valor para que no queden islas.`)));
      barras(amd.despues, r.escenarios.map((e) => ({ etiqueta: e.titulo, valor: e.ms_servidor, color: e.escenario === 'sin' ? COLORES.error : COLORES.top })),
        { formato: (v) => `${v.toFixed(2)} ms`, lectura: 'latencia media dentro de Qdrant (más corta = mejor)' });
      amd.despues.append(h('table', { class: 'tabla qx-mini' }, h('thead', {}, h('tr', {}, h('th', {}, 'escenario'), h('th', { class: 'num' }, 'recall@10'), h('th', { class: 'num' }, 'ms'))),
        h('tbody', {}, r.escenarios.map((e) => h('tr', {}, h('td', {}, e.titulo), h('td', { class: 'num' }, pct(e.recall10, 1)), h('td', { class: 'num' }, e.ms_servidor.toFixed(2)))))));
      if (historial.length > 1) {
        destino.append(h('div', { class: 'etiqueta', style: { marginTop: '10px' } }, 'TUS MEDICIONES'),
          h('table', { class: 'tabla qx-mini' }, h('thead', {}, h('tr', {}, h('th', {}, 'pasa'), ...r.escenarios.map((e) => h('th', { class: 'num' }, `${e.escenario} · ms / recall`)))),
            h('tbody', {}, historial.map((x) => h('tr', {}, h('td', {}, `${String(x.porcentaje).replace('.', ',')} %`),
              ...x.escenarios.map((e) => h('td', { class: 'num' }, `${e.ms_servidor.toFixed(2)} / ${pct(e.recall10)}`)))))));
      }
      destino.append(verRegistros([r.registro], 'Ver una de las peticiones'));
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(destino, e); }
      return null;
    } finally { btn.disabled = false; }
  }
  btn.onclick = () => correr(res);

  experimento(b.cuerpo, {
    siHaces: 'Filtras para que pase solo el **0,01 %** (5 de 50.000 puntos) y buscas con HNSW en las tres colecciones: sin [[indice-de-payload|índice de payload]], con índice creado después del grafo y con índice creado antes.',
    pregunta: '¿Qué le pasa al recall de Qdrant?',
    opciones: ['Se desploma en las tres: con tan pocos puntos el grafo queda roto', 'Se mantiene: Qdrant ve que pasan pocos y los compara todos; el índice decide lo rápido que va', 'Da error por no haber suficientes puntos'],
    correcta: 1,
    ejecutar: (r) => { indice = 0; seg.poner('0'); return correr(r); },
    explicacion: (_e, _a, r) => (r
      ? `Real: recall ${r.escenarios.map((e) => `${e.escenario} ${pct(e.recall10)}`).join(' · ')}; latencia ${r.escenarios.map((e) => `${e.escenario} ${e.ms_servidor.toFixed(2)} ms`).join(' · ')}. Un HNSW "ingenuo" perdería recall porque el filtro rompe el grafo en islas. Qdrant tiene un **planificador**: estima cuántos cumplen y, si son pocos, usa el índice de payload y compara solo con ellos (exacto). Sin índice también acierta, pero leyendo el payload de los 50.000: por eso tarda más. Mueve el porcentaje y pulsa ▶ Medir para ver cuándo cambia de estrategia.`
      : 'No pude medirlo (mira el error).'),
  });
  b.cuerpo.append(res);
}
