/**
 * qdrant/ficha.js — extras del panel 05 (La colección por dentro) de la estación #qdrant.
 *
 *   05·B  Qué significan estado, segmentos y optimizador (green / yellow / grey / red)          N6.10 (explicación)
 *   05·C  Dónde viven estos datos: contenedor, volumen qdrant_data y qué sobrevive a "down"      N0.04 · comparación "Persistencia"
 *   🔎 05·D  Umbral de indexado: tandas de 1024 vs 768 dims hasta que Qdrant construye el grafo   N3.20 · "Umbral de indexado"
 *   🔎 05·E  Insertar miles y borrar la mitad: el optimizador trabajando (0 s, 10 s, 60 s)         N6.10 (experimento)
 *   Limpieza de las colecciones lab_qdrant_* que crean los experimentos.
 *
 * Endpoints: /api/qdrant_extra/{docker, umbral/tanda, umbral/estado, segmentos/iniciar, segmentos/estado, colecciones, limpiar}.
 */
import { get, post } from '../../api.js';
import {
  COLORES, cargando, conGlosario, experimento, h, lectura, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import { registroRest } from '../_rest-vista.js';
import { API, bloque, etiquetaColor, miles, nota, profundizar } from './util.js';

const COLOR_ESTADO = { green: COLORES.top, yellow: COLORES.consulta, grey: COLORES.texto2, red: COLORES.error };
const mb = (kb) => (kb == null ? '—' : `${(kb / 1024).toFixed(1)} MB`);
const estadoChip = (s) => etiquetaColor(s || '—', COLOR_ESTADO[s] || COLORES.texto2);

export function extrasFicha(cont, p, ctx) {
  bloqueEstados(cont);
  bloqueDocker(cont, p, ctx);
  profundizar(cont, '[[umbral-de-indexado|Umbral de indexado]]: ¿cuándo construye Qdrant el grafo?', (c) => bloqueUmbral(c, p, ctx));
  profundizar(cont, 'Insertar miles y borrar la mitad: [[segmento|segmentos]] y [[optimizador]] en vivo', (c) => bloqueSegmentos(c, p, ctx));
  bloqueLimpiar(cont, p, ctx);
}

// ------------------------------------------------------------------ 05·B estados
function bloqueEstados(cont) {
  const b = bloque(cont, { codigo: '05·B', titulo: 'Estado, segmentos y optimizador' });
  b.cuerpo.append(
    h('div', { class: 'qx-estados' },
      h('div', {}, estadoChip('green'), conGlosario(' todo listo: los datos están guardados e indexados.')),
      h('div', {}, estadoChip('yellow'), conGlosario(' el [[optimizador]] está trabajando (construye el [[hnsw|grafo HNSW]], fusiona o limpia). **Sigue respondiendo**, solo que algunas búsquedas van sin índice.')),
      h('div', {}, estadoChip('grey'), conGlosario(' hay optimizaciones pendientes que aún no empezaron (por ejemplo, tras reiniciar).')),
      h('div', {}, estadoChip('red'), conGlosario(' una optimización falló: mira los registros del contenedor (`docker logs qdrant`).'))),
    h('p', { class: 'qx-p' }, conGlosario('Por dentro, una [[coleccion|colección]] se reparte en varios **[[segmento|segmentos]]** (archivos con una parte de los puntos; aquí son 6: Qdrant elige cuántos según los núcleos de tu CPU). Los puntos nuevos caen en segmentos sin índice; en segundo plano el **[[optimizador]]** los fusiona, les construye el grafo y limpia lo borrado. Borrar un punto solo lo **marca**: el espacio se recupera después (el "vacuum").')));
}

// ------------------------------------------------------------------ 05·C docker
function bloqueDocker(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '05·C', titulo: 'Dónde viven estos datos',
    queVes: 'Qdrant corre dentro de un [[contenedor]] de [[docker|Docker]]. Sus datos no están "dentro" del contenedor sino en un [[volumen]] (`qdrant_data`), una carpeta que Docker guarda aparte. Esto es lo que dice Docker ahora mismo (`docker inspect qdrant`).',
  });
  const zona = h('div');
  const btn = h('button', { class: 'btn btn-chico btn-fantasma' }, '↻ Volver a mirar');
  b.cuerpo.append(zona, h('div', { class: 'fila' }, btn));
  async function cargar() {
    cargando(zona, 'Preguntando a Docker…');
    try {
      const r = await get(`${API}/docker`, { senal: ctx.senal });
      vaciar(zona);
      if (!r.contenedor) {
        zona.append(h('div', { class: 'caja-aviso' }, conGlosario(`No pude leer el contenedor: ${r.mensaje || 'sin datos'}. Si Qdrant funciona, puede que no corra en Docker o que el comando \`docker\` no esté en el PATH de este servidor.`)));
      } else {
        const c = r.contenedor;
        const vol = r.montajes.find((m) => m.tipo === 'volume');
        const filas = [
          ['contenedor', `${c.nombre} · ${c.imagen}`],
          ['estado', h('span', {}, etiquetaColor(c.estado, c.estado === 'running' ? COLORES.top : COLORES.error), ` desde ${String(c.iniciado || '').slice(0, 19).replace('T', ' ')} UTC · reinicios ${c.reinicios ?? 0} · política "${c.politica_reinicio}"`)],
          ['puertos', [...new Set(r.puertos.map((x) => `${x.pc.replace(':::', '[::]:')} → ${x.contenedor}`))].join(' · ')],
          ['volumen', vol ? `${vol.nombre} → montado en ${vol.destino}` : 'sin volumen (los datos morirían con el contenedor)'],
          ['ocupa', r.almacenamiento ? `${mb(r.almacenamiento.total_kb)} en total` : '—'],
        ];
        zona.append(h('table', { class: 'tabla qx-mini' }, h('tbody', {}, filas.map(([k, v]) => h('tr', {}, h('td', { class: 'mono secundario' }, k), h('td', {}, v))))));
        const labs = (r.almacenamiento?.colecciones || []).filter((x) => x.nombre.startsWith('lab_'));
        if (labs.length) {
          zona.append(h('details', { class: 'qd-detalles' }, h('summary', {}, `Cuánto ocupa cada colección del laboratorio (${labs.length})`),
            h('table', { class: 'tabla qx-mini', style: { margin: '0 10px 10px' } }, h('tbody', {}, labs.map((x) => h('tr', {}, h('td', { class: 'mono' }, x.nombre), h('td', { class: 'num' }, mb(x.kb))))))));
        }
      }
      zona.append(h('div', { class: 'etiqueta', style: { marginTop: '10px' } }, 'SI HACES ESTO → ¿SIGUEN TUS COLECCIONES?'),
        h('table', { class: 'tabla qx-mini' },
          h('thead', {}, h('tr', {}, h('th', {}, 'comando'), h('th', {}, 'contenedor'), h('th', {}, 'volumen (tus datos)'))),
          h('tbody', {}, [
            ['docker compose restart qdrant', 'se reinicia', true],
            ['docker compose stop · detener.ps1', 'se detiene', true],
            ['docker compose down', 'se borra', true],
            ['docker compose down -v', 'se borra', false],
            ['docker run qdrant/qdrant (sin -v)', 'vive mientras exista', false],
          ].map(([cmd, cont2, ok]) => h('tr', {}, h('td', { class: 'mono' }, cmd), h('td', {}, cont2),
            h('td', {}, etiquetaColor(ok ? '✔ siguen' : '✖ se pierden', ok ? COLORES.top : COLORES.error)))))),
        lectura('la imagen es la receta; el contenedor, la receta en marcha; el volumen, la despensa que sobrevive aunque tires la olla'));
    } catch (e) { if (e.name !== 'AbortError') mostrarError(zona, e, { reintentar: cargar }); }
  }
  btn.onclick = cargar;
  cargar();
}

// ------------------------------------------------------------------ 🔎 05·D umbral de indexado
function bloqueUmbral(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '05·D', titulo: 'Umbral de indexado: tandas hasta que aparece el grafo', acento: 'consulta',
    queVes: 'Una colección nueva **con la configuración por defecto** (`lab_qdrant_umbral_1024` o `_768`). Cada clic añade una tanda de 2.500 vectores sintéticos y muestra lo que dice Qdrant: `points_count`, `indexed_vectors_count` (cuántos ya están en el [[hnsw|grafo HNSW]]), segmentos y estado.',
  });
  let dims = 1024;
  const filas = { 1024: [], 768: [] };
  const fila = h('div', { class: 'fila qx-controles' }, h('span', { class: 'etiqueta' }, 'dimensiones'));
  segmentado(fila, [{ valor: '1024', texto: '1024 (bge-m3)' }, { valor: '768', texto: '768 (nomic)' }], { valor: '1024', alCambiar: (v) => { dims = +v; pintar(); } });
  const btnTanda = h('button', { class: 'btn btn-primario btn-chico' }, '+ Añadir tanda de 2.500');
  const btnCero = h('button', { class: 'btn btn-chico btn-fantasma' }, '⟲ Empezar de cero');
  fila.append(btnTanda, btnCero);
  const zona = h('div');
  const vivo = h('div', { class: 'secundario qx-vivo' });
  let sondeo = null;

  function pintar() {
    vaciar(zona);
    const fs = filas[dims];
    if (!fs.length) { zona.append(h('div', { class: 'vacio qx-vacio' }, 'Pulsa "+ Añadir tanda" para empezar.')); return; }
    const u = fs[fs.length - 1];
    zona.append(h('table', { class: 'tabla qx-mini' },
      h('thead', {}, h('tr', {}, ...['tras', 'points_count', 'por segmento', 'KB por segmento', 'indexed_vectors_count', 'segmentos', 'estado'].map((t) => h('th', { class: 'num' }, t)))),
      h('tbody', {}, fs.map((x) => h('tr', { class: x.indexados > 0 ? 'qx-marca-top' : '' },
        h('td', { class: 'num' }, x.etiqueta), h('td', { class: 'num' }, miles(x.puntos)), h('td', { class: 'num' }, miles(Math.round(x.puntos_por_segmento))),
        h('td', { class: 'num', style: { color: x.kb_por_segmento >= x.umbral_kb ? COLORES.consulta : null } }, `${miles(Math.round(x.kb_por_segmento))} / ${miles(x.umbral_kb)}`),
        h('td', { class: 'num' }, miles(x.indexados)), h('td', { class: 'num' }, String(x.segmentos)), h('td', { class: 'num' }, estadoChip(x.estado)))))),
    lectura(`umbral = ${miles(u.umbral_kb)} KB de vectores por segmento → con ${dims} dims (${u.kb_por_vector} KB por vector) hacen falta ${miles(u.puntos_para_cruzar_por_segmento)} por segmento × ${u.segmentos} segmentos ≈ ${miles(u.puntos_para_cruzar_por_segmento * u.segmentos)} puntos`));
  }

  async function sondear() {
    try {
      const e = await get(`${API}/umbral/estado?dims=${dims}`, { senal: ctx.senal, silencioso: true });
      const fs = filas[dims];
      const u = fs[fs.length - 1];
      if (u && u.puntos === e.puntos) { Object.assign(u, { indexados: e.indexados, estado: e.estado, segmentos: e.segmentos }); pintar(); }
      vivo.textContent = `● en vivo: ${miles(e.indexados)} de ${miles(e.puntos)} indexados · ${e.estado}`;
      if (e.estado === 'green') { clearInterval(sondeo); sondeo = null; }
    } catch { clearInterval(sondeo); sondeo = null; }
  }

  async function tanda(reiniciar = false) {
    btnTanda.disabled = true;
    p.ponerEstado('vivo');
    try {
      const r = await post(`${API}/umbral/tanda`, { dims, reiniciar }, { senal: ctx.senal });
      if (reiniciar) filas[dims] = [];
      filas[dims].push({ ...r, etiqueta: `tanda ${filas[dims].length + 1}` });
      p.ponerEstado(null);
      pintar();
      vivo.textContent = '';
      if (r.estado !== 'green' && !sondeo) { sondeo = setInterval(sondear, 1000); ctx.alSalir(() => clearInterval(sondeo)); }
      return r;
    } catch (e) {
      if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(zona, e); }
      return null;
    } finally { btnTanda.disabled = false; }
  }
  btnTanda.onclick = () => tanda(!filas[dims].length);
  btnCero.onclick = () => { filas[dims] = []; tanda(true); };

  experimento(b.cuerpo, {
    siHaces: 'Vas metiendo tandas de 2.500 vectores de **1024 dims** en una colección nueva con la configuración por defecto (`indexing_threshold` = 10.000 KB por segmento, 6 segmentos).',
    pregunta: '¿Cuándo empieza `indexed_vectors_count` a subir de 0?',
    opciones: ['Desde la primera tanda: Qdrant siempre indexa', 'Solo cuando cada segmento pasa de ~10 MB de vectores: unos 15.000 puntos', 'Nunca solo: hay que pedírselo'],
    correcta: 1,
    ejecutar: async (res) => {
      res.append(h('div', { class: 'secundario' }, '↓ Usa los botones de abajo: añade tandas hasta que la columna indexed_vectors_count deje de ser 0. Luego cambia a 768 dims y compara.'));
      return true;
    },
    explicacion: 'Con 1024 dims cada vector ocupa 4 KB; 10.000 KB por segmento son 2.500 vectores por segmento, y con 6 segmentos ≈ **15.000 puntos** (medido: a 12.500 sigue en 0 y a 15.000 pasa a yellow y empieza a indexar). Con 768 dims (3 KB) hacen falta ≈ **20.000**. Por debajo, buscar comparando con todos tarda microsegundos, así que construir el grafo no compensa: por eso lab_nebula (40 puntos) tiene `indexed_vectors_count = 0` y está bien.',
  });
  b.cuerpo.append(fila, vivo, zona);
  pintar();
}

// ------------------------------------------------------------------ 🔎 05·E segmentos y optimizador
function bloqueSegmentos(cont, p, ctx) {
  const b = bloque(cont, {
    codigo: '05·E', titulo: 'Insertar 20.000 y borrar la mitad', acento: 'consulta',
    queVes: 'Se crea **lab_qdrant_segmentos**, se insertan 20.000 vectores (1024 dims, configuración por defecto) y se borran los 10.000 pares con un [[filtro]]. Después se pregunta a Qdrant cada segundo durante un minuto: puntos, vectores indexados, [[segmento|segmentos]], estado y lo que ocupa en el disco del contenedor.',
  });
  const btn = h('button', { class: 'btn btn-primario btn-chico' }, '▶ Insertar 20.000 y borrar la mitad');
  const zona = h('div');
  const vivo = h('div', { class: 'secundario qx-vivo' });
  let sondeo = null;
  let filas = [];

  function pintar() {
    vaciar(zona);
    if (!filas.length) return;
    zona.append(h('table', { class: 'tabla qx-mini' },
      h('thead', {}, h('tr', {}, ...['momento', 'points_count', 'count exacto', 'indexed_vectors_count', 'segmentos', 'estado', 'disco'].map((t) => h('th', { class: 'num' }, t)))),
      h('tbody', {}, filas.map((x) => h('tr', {},
        h('td', { class: 'num' }, x.momento), h('td', { class: 'num' }, miles(x.puntos)), h('td', { class: 'num' }, x.conteo_exacto != null ? miles(x.conteo_exacto) : '—'),
        h('td', { class: 'num', style: { color: x.indexados > x.puntos ? COLORES.consulta : null } }, miles(x.indexados)),
        h('td', { class: 'num' }, String(x.segmentos)), h('td', { class: 'num' }, estadoChip(x.estado)), h('td', { class: 'num' }, mb(x.kb_disco)))))),
    lectura('ámbar = el índice todavía guarda vectores de puntos borrados · disco = du dentro del contenedor'));
  }

  function correr() {
    return new Promise((resolve) => {
      btn.disabled = true;
      filas = [];
      cargando(zona, 'Insertando 20.000 vectores y borrando la mitad…');
      p.ponerEstado('vivo');
      post(`${API}/segmentos/iniciar`, { n: 20000 }, { senal: ctx.senal }).then((r) => {
        filas.push({ momento: 'tras insertar', ...r.tras_insertar }, { momento: 'justo tras borrar (0 s)', ...r.t0 });
        pintar();
        zona.append(h('details', { class: 'qd-detalles' }, h('summary', {}, 'Ver la petición de borrado (POST …/points/delete con filtro)'), registroRest(r.registro_borrar, { compacto: true })));
        const marcas = [10, 60];
        const vistos = new Set();
        let ultimo = null;
        sondeo = setInterval(async () => {
          try {
            const e = await get(`${API}/segmentos/estado`, { senal: ctx.senal, silencioso: true });
            ultimo = e;
            vivo.textContent = `● ${e.segundos.toFixed(0)} s · ${miles(e.puntos)} puntos · ${miles(e.indexados)} indexados · ${e.segmentos} segmentos · ${e.estado} · ${mb(e.kb_disco)}`;
            for (const m of marcas) {
              if (!vistos.has(m) && e.segundos >= m) { vistos.add(m); filas.push({ momento: `a los ${m} s`, ...e }); pintar(); }
            }
            if (vistos.size === marcas.length) { clearInterval(sondeo); sondeo = null; p.ponerEstado(null); btn.disabled = false; vivo.textContent = ''; resolve({ r, filas, ultimo }); }
          } catch { clearInterval(sondeo); sondeo = null; btn.disabled = false; resolve(null); }
        }, 1000);
        ctx.alSalir(() => clearInterval(sondeo));
      }).catch((e) => {
        btn.disabled = false;
        if (e.name !== 'AbortError') { p.ponerEstado('ERROR', 'error'); mostrarError(zona, e); }
        resolve(null);
      });
    });
  }
  btn.onclick = () => correr();

  experimento(b.cuerpo, {
    siHaces: 'Insertas 20.000 puntos y, nada más terminar, **borras 10.000** con un filtro. Miras la colección al instante, a los 10 s y a los 60 s.',
    pregunta: '¿Qué ves justo después de borrar?',
    opciones: ['Todo limpio al instante: 10.000 puntos, índice y disco a la mitad', 'points_count ya dice 10.000, pero el índice y el disco aún guardan lo borrado; el optimizador limpia en segundo plano', 'Sigue diciendo 20.000 hasta reiniciar Qdrant'],
    correcta: 1,
    ejecutar: async (res) => {
      res.append(h('div', { class: 'secundario' }, '↓ La tabla de abajo se va llenando durante 60 s (puedes seguir usando la página).'));
      return correr();
    },
    explicacion: (_e, _a, x) => {
      if (!x) return 'No pude completar la medición (mira el error).';
      const t0 = x.filas[1];
      const t60 = x.filas[x.filas.length - 1];
      return `Real: al instante points_count = ${miles(t0.puntos)} pero indexed_vectors_count = ${miles(t0.indexados)}, estado **${t0.estado}** y ${mb(t0.kb_disco)} en disco; a los 60 s: ${miles(t60.indexados)} indexados, **${t60.estado}**, ${mb(t60.kb_disco)}. Borrar solo **marca** los puntos (dejan de salir en las búsquedas al momento); el [[optimizador]] reescribe los [[segmento|segmentos]] sin ellos, reconstruye su grafo y libera disco cuando le toca (\`deleted_threshold\` = 20 % borrado). Mientras, el estado es yellow pero Qdrant sigue respondiendo.`;
    },
  });
  b.cuerpo.append(h('div', { class: 'fila' }, btn), vivo, zona);
}

// ------------------------------------------------------------------ limpieza
function bloqueLimpiar(cont, p, ctx) {
  const btn = h('button', { class: 'btn btn-chico btn-peligro' }, '🗑 Borrar las colecciones de experimentos (lab_qdrant_*)');
  const zona = h('div', { class: 'secundario qx-p' });
  btn.onclick = async () => {
    let lista = [];
    try { lista = (await get(`${API}/colecciones`, { senal: ctx.senal })).colecciones; } catch { /* toast */ }
    if (!lista.length) { ctx.toast('No hay colecciones de experimentos que borrar.', { tipo: 'info' }); return; }
    if (!window.confirm(`¿Borrar ${lista.length} colecciones de experimentos?\n\n${lista.join('\n')}\n\nNo toca lab_nebula ni lab_experimentos. Se vuelven a crear solas si repites un experimento.`)) return;
    try {
      const r = await post(`${API}/limpiar`, {}, { senal: ctx.senal });
      zona.textContent = `Borradas: ${r.borradas.join(', ') || 'ninguna'}.`;
      ctx.toast(`Borré ${r.borradas.length} colecciones de experimentos`, { tipo: 'ok' });
    } catch { /* toast ya mostrado */ }
  };
  cont.append(nota('Los experimentos de esta estación crean colecciones `lab_qdrant_*` (la más grande, la de 100.000 vectores, ocupa ~450 MB). Puedes borrarlas cuando quieras: se recrean solas al repetir el experimento.'),
    h('div', { class: 'fila' }, btn), zona);
}
