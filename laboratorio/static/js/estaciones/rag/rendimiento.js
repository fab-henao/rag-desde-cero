/**
 * Experimentos de rendimiento (nivel 0 y 1):
 *  08 · Frío vs caliente (keep_alive=0) y GPU vs CPU (num_gpu=0)
 *  09 · ¿Cuánto costaría en una API de pago? (precio por millón de tokens, editable)
 *  10 · Si alargas el prompt: prefill vs decode (k = 1/4/8/16) + caché KV
 * También exporta el estado de precios y `lineaCosto` para el panel 04.
 */
import { get, post } from '../../api.js';
import {
  COLORES, conGlosario, h, lectura, leyenda, tabla, vaciar,
} from '../../componentes.js';
import {
  chipCarga, cifra, consultar, contiene, fmtMs, fmtN, graficoLineas, nota, panelProfundizar, prediccionViva,
} from './util.js';

// ------------------------------------------------------------------ precios (compartidos con el panel 04)
const CLAVE_PRECIOS = 'rag.precios.v1';
const PRECIOS_EJEMPLO = { entrada: 0.15, salida: 0.6, embed: 0.02 };
export const precios = (() => {
  try { return { ...PRECIOS_EJEMPLO, ...JSON.parse(localStorage.getItem(CLAVE_PRECIOS) || '{}') }; } catch { return { ...PRECIOS_EJEMPLO }; }
})();
const oyentes = new Set();
export function alCambiarPrecios(fn) { oyentes.add(fn); return () => oyentes.delete(fn); }
function guardarPrecios() {
  try { localStorage.setItem(CLAVE_PRECIOS, JSON.stringify(precios)); } catch { /* sin almacenamiento */ }
  oyentes.forEach((f) => f());
}
export const costoConsulta = (fin) => ((fin?.tokens_prompt || 0) * precios.entrada + (fin?.tokens_generados || 0) * precios.salida) / 1e6;
export const fmtUsd = (v) => (v === null || v === undefined ? '—' : v >= 0.01 ? `US$ ${v.toFixed(4)}` : `US$ ${v.toFixed(6)}`);

/** Línea "en una API de pago costaría…" bajo las métricas del panel 04. */
export function lineaCosto(contenedor, fin) {
  const pintar = () => {
    vaciar(contenedor);
    if (!fin?.tokens_prompt) return;
    const c = costoConsulta(fin);
    contenedor.append(h('div', { class: 'rx-costo' },
      h('span', { class: 'etiqueta' }, '💲 En una API de pago costaría'),
      h('b', { class: 'mono' }, fmtUsd(c)),
      h('span', { class: 'secundario' }, conGlosario(`= ${fmtN(fin.tokens_prompt)} tokens de entrada × US$ ${precios.entrada}/M + ${fmtN(fin.tokens_generados)} de salida × US$ ${precios.salida}/M · ×1000 consultas ≈ ${fmtUsd(c * 1000)}. En tu PC con [[ollama|Ollama]]: 0 (pagas la luz y el equipo).`))));
  };
  pintar();
  return alCambiarPrecios(pintar);
}

// ------------------------------------------------------------------ 08 frío/caliente y GPU/CPU
function tablaTiempos(cont, filas) {
  tabla(cont, [
    { clave: 'nombre', titulo: 'consulta' },
    { clave: 'embed_load', titulo: 'carga bge-m3', clase: 'num', formato: (v) => h('span', { style: { color: v > 500 ? COLORES.vector : null } }, fmtMs(v)) },
    { clave: 'embed_ms', titulo: 'embedding total', clase: 'num', formato: fmtMs },
    { clave: 'llm_load', titulo: 'carga gemma3', clase: 'num', formato: (v) => h('span', { style: { color: v > 500 ? COLORES.llm : null } }, fmtMs(v)) },
    { clave: 'ttft', titulo: '1er token', clase: 'num', formato: fmtMs },
    { clave: 'prefill', titulo: 'lee (tok/s)', clase: 'num', formato: (v) => fmtN(v) },
    { clave: 'tps', titulo: 'escribe (tok/s)', clase: 'num', formato: (v) => fmtN(v, 1) },
    { clave: 'total', titulo: 'total', clase: 'num', formato: fmtMs },
  ], filas);
}
const filaDe = (nombre, fin) => ({
  nombre, embed_load: fin?.embed_load_ms, embed_ms: fin?.embed_ms, llm_load: fin?.load_ms, ttft: fin?.ms_primer_token,
  prefill: fin?.prefill_tokens_por_segundo, tps: fin?.tokens_por_segundo, total: fin?.ms_total,
});

function tablaPs(cont, modelos) {
  vaciar(cont).append(h('div', { class: 'rx-ps' }, modelos.length ? modelos.map((m) => h('span', { class: 'chip', 'data-tip': `${(m.bytes / 1e9).toFixed(2)} GB en total · ${m.pct_gpu} % en la tarjeta gráfica (VRAM) · contexto ${m.contexto ?? '—'}` }, `${m.modelo} · ${m.pct_gpu} % GPU · ${(m.bytes / 1e9).toFixed(1)} GB`)) : h('span', { class: 'secundario' }, 'ningún modelo cargado')));
}

export function panelFrioCpu(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 8, titulo: 'Si haces esto: el modelo está frío, o va en CPU', acento: 'llm', nivel: 'Nivel 0 · Ollama', amplia: 'panel 02',
    queVes: 'La misma consulta medida en tres situaciones: **caliente** (modelos ya en memoria), **fría** (los saco de la memoria con keep_alive = 0) y **en CPU** (num_gpu = 0, sin tarjeta gráfica). Las columnas son lo que mide [[ollama|Ollama]] en cada paso.',
    ayuda: '**load_duration** = tiempo que Ollama tarda en cargar el modelo del disco a la memoria antes de trabajar. Si es mayor de ~0,5 s lo marcamos ❄ FRÍO. Ollama descarga un modelo tras 5 minutos sin uso (`keep_alive`), y también cuando otro modelo necesita la [[gpu-vram|VRAM]]. **num_gpu** = cuántas capas del modelo van a la GPU; con 0 todo el cálculo lo hace el procesador. Ojo: cambiar num_gpu o [[ventana-de-contexto|num_ctx]] obliga a Ollama a RECARGAR el modelo.',
    resumen: 'Mide el **arranque en frío** (load_duration) y compara la velocidad con tarjeta gráfica y sin ella. Tarda entre 30 s y 2 min: hay que cargar y descargar modelos.',
    montar: (zona, p) => {
      const est = { pregunta: () => R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?' };
      const psEl = h('div');
      const btnPs = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, '↻ ¿Qué hay cargado ahora? (ollama ps)');
      const refrescarPs = async () => { try { tablaPs(psEl, (await get('/api/rag_extra/ps', { senal: R.ctx.senal, silencioso: true })).modelos); } catch { /* ignorar */ } };
      btnPs.onclick = refrescarPs;
      zona.append(h('div', { class: 'fila-entre' }, h('span', { class: 'etiqueta' }, 'Memoria de Ollama ahora'), btnPs), psEl);
      refrescarPs();

      // A · frío vs caliente
      zona.append(h('h3', { class: 'rx-h3' }, 'A · Frío vs caliente (keep_alive = 0)'));
      const resA = h('div');
      const predA = h('div');
      zona.append(predA, resA);
      prediccionViva(predA, {
        pregunta: 'Saco bge-m3 y gemma3 de la memoria (keep_alive = 0) y repito la misma consulta. ¿Qué pasará con el tiempo?',
        opciones: ['Tarda lo mismo: el modelo ya está descargado en el disco', 'La primera consulta tarda mucho más (hay que cargar los modelos) y la siguiente vuelve a ser rápida', 'A partir de ahora todas las consultas serán lentas'],
        textoEspera: 'Caliente → descargar → fría → caliente otra vez…',
        alReiniciar: () => vaciar(resA),
        resolver: async () => {
          p.ponerEstado('vivo');
          const cuerpo = { pregunta: est.pregunta(), k: 4, temperatura: 0, seed: 1, num_predict: 80, modelo: R.opciones.modelo || undefined };
          const filas = [];
          const tab = h('div');
          vaciar(resA).append(tab);
          const r1 = await consultar(cuerpo, R.ctx.senal);
          filas.push(filaDe('1 · antes (como esté)', r1.fin)); vaciar(tab); tablaTiempos(tab, filas);
          const d = await post('/api/rag_extra/descargar', { que: 'ambos', modelo: R.opciones.modelo || undefined }, { senal: R.ctx.senal });
          tablaPs(psEl, d.despues);
          const r2 = await consultar(cuerpo, R.ctx.senal);
          filas.push(filaDe('2 · después de descargar (FRÍA)', r2.fin)); vaciar(tab); tablaTiempos(tab, filas);
          const r3 = await consultar(cuerpo, R.ctx.senal);
          filas.push(filaDe('3 · otra vez (CALIENTE)', r3.fin)); vaciar(tab); tablaTiempos(tab, filas);
          refrescarPs();
          const cargaFria = (r2.fin.load_ms || 0) + (r2.fin.embed_load_ms || 0);
          resA.append(h('div', { class: 'rx-cifras', style: { marginTop: '10px' } },
            cifra('carga en frío (bge-m3 + gemma3)', fmtMs(cargaFria), { color: COLORES.vector }),
            cifra('total fría', fmtMs(r2.fin.ms_total), { color: COLORES.consulta }),
            cifra('total caliente', fmtMs(r3.fin.ms_total), { color: COLORES.top }),
            cifra('veces más lenta', `× ${fmtN(r2.fin.ms_total / Math.max(1, r3.fin.ms_total), 1)}`)),
          h('div', { class: 'fila', style: { gap: '6px', marginTop: '8px' } }, chipCarga(r2.fin.embed_load_ms), chipCarga(r2.fin.load_ms), chipCarga(r3.fin.load_ms)),
          lectura('columna "carga" grande = el modelo no estaba en memoria · solo afecta a la primera consulta'));
          p.ponerEstado('LISTO', 'ok');
          const ok = cargaFria > 500 && (r3.fin.ms_total < r2.fin.ms_total);
          return {
            correcta: ok ? 1 : 0,
            explicacion: ok
              ? `Descargado, el modelo vive en el disco: antes de trabajar hay que copiar sus pesos a la memoria (y a la [[gpu-vram|VRAM]]). Esta vez la carga costó **${fmtMs(cargaFria)}**. La consulta siguiente encontró los modelos ya cargados: load_duration ≈ ${fmtMs(r3.fin.load_ms)}. Por eso las apps reales mantienen el modelo "caliente" con keep_alive (por defecto 5 min) o lo calientan al arrancar (el laboratorio carga bge-m3 al iniciar).`
              : `Esta vez casi no se notó (carga ${fmtMs(cargaFria)}). Puede pasar si el sistema operativo aún tenía el archivo del modelo en su caché de disco. Repite el experimento: normalmente la carga en frío cuesta varios segundos.`,
          };
        },
      });

      // B · GPU vs CPU
      zona.append(h('h3', { class: 'rx-h3' }, 'B · GPU vs CPU (num_gpu = 0)'));
      const resB = h('div');
      const predB = h('div');
      zona.append(predB, resB);
      prediccionViva(predB, {
        pregunta: 'Repito la consulta obligando a Ollama a NO usar la tarjeta gráfica (num_gpu = 0). ¿Cuánto más lento escribirá?',
        opciones: ['Igual de rápido: un modelo de 4 B es pequeño', 'Algo más lento (menos del doble)', 'Mucho más lento: varias veces menos tokens por segundo'],
        textoEspera: 'GPU → CPU (recarga) → vuelvo a dejarlo en GPU…',
        alReiniciar: () => vaciar(resB),
        resolver: async () => {
          p.ponerEstado('vivo');
          const cuerpo = { pregunta: est.pregunta(), k: 4, temperatura: 0, seed: 1, num_predict: 80, modelo: R.opciones.modelo || undefined };
          const tab = h('div');
          vaciar(resB).append(tab);
          const g = await consultar(cuerpo, R.ctx.senal);
          vaciar(tab); tablaTiempos(tab, [filaDe('GPU (normal)', g.fin)]);
          const c = await consultar({ ...cuerpo, num_gpu: 0 }, R.ctx.senal);
          vaciar(tab); tablaTiempos(tab, [filaDe('GPU (normal)', g.fin), filaDe('CPU (num_gpu = 0)', c.fin)]);
          const ps = await get('/api/rag_extra/ps', { senal: R.ctx.senal, silencioso: true });
          tablaPs(psEl, ps.modelos);
          // devolver los modelos a la GPU: si no, la próxima consulta normal reutilizaría la copia en CPU
          await post('/api/rag_extra/descargar', { que: 'ambos', modelo: R.opciones.modelo || undefined }, { senal: R.ctx.senal });
          refrescarPs();
          const veces = (g.fin.tokens_por_segundo || 0) / Math.max(0.1, c.fin.tokens_por_segundo || 0);
          const vecesPre = (g.fin.prefill_tokens_por_segundo || 0) / Math.max(0.1, c.fin.prefill_tokens_por_segundo || 0);
          resB.append(h('div', { class: 'rx-antes-despues', style: { marginTop: '10px' } },
            h('div', {}, h('div', { class: 'rx-ad-etq antes' }, 'GPU'), h('div', { class: 'rx-cifras' },
              cifra('escribe', `${fmtN(g.fin.tokens_por_segundo, 1)} tok/s`, { color: COLORES.llm }), cifra('lee el prompt', `${fmtN(g.fin.prefill_tokens_por_segundo)} tok/s`), cifra('embedding', fmtMs(g.fin.embed_ms), { color: COLORES.vector }))),
            h('div', { class: 'rx-ad-medio' }, '→'),
            h('div', {}, h('div', { class: 'rx-ad-etq despues' }, 'CPU'), h('div', { class: 'rx-cifras' },
              cifra('escribe', `${fmtN(c.fin.tokens_por_segundo, 1)} tok/s`, { color: COLORES.llm }), cifra('lee el prompt', `${fmtN(c.fin.prefill_tokens_por_segundo)} tok/s`), cifra('embedding', fmtMs(c.fin.embed_ms), { color: COLORES.vector })))),
          nota(`⚠ Para no dejarte el modelo en CPU, al terminar lo saqué de la memoria: la **próxima consulta normal tardará unos segundos más** (carga en frío, de nuevo en GPU). Nota: el embedding en CPU incluye la recarga de bge-m3 (${fmtMs(c.fin.embed_load_ms)}).`, 'caja-aviso'));
          p.ponerEstado('LISTO', 'ok');
          const correcta = veces >= 2 ? 2 : veces > 1.05 ? 1 : 0;
          return {
            correcta,
            explicacion: `Medido: escribir **× ${fmtN(veces, 1)}** más lento y leer el prompt **× ${fmtN(vecesPre, 0)}** más lento en CPU. Generar un [[token]] obliga a recorrer TODOS los [[parametros|parámetros]] del modelo (≈ 4 000 millones) con multiplicaciones de matrices; una GPU hace miles en paralelo y su memoria es mucho más rápida. Leer el prompt (prefill) es aún más paralelo, por eso ahí la diferencia es enorme. Ver [[tokens-por-segundo]] y [[gpu-vram]].`,
          };
        },
      });
    },
  });
}

// ------------------------------------------------------------------ 09 costo
export function panelCosto(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 9, titulo: '¿Cuánto costaría en una API de pago?', acento: 'consulta', nivel: 'Nivel 0 · por qué local', amplia: 'panel 04',
    queVes: 'Los [[token|tokens]] reales de tu última consulta (los que contó [[ollama|Ollama]]) multiplicados por un precio por millón que puedes cambiar. Abajo, lo que costaría **indexar** los documentos de Nébula Café (los tokens que leyó bge-m3 al convertirlos en vectores).',
    ayuda: 'Las APIs cobran por token: los de **entrada** (tu prompt, con todos los trozos) suelen ser más baratos que los de **salida** (lo que escribe el modelo). Los precios que vienen puestos son **de ejemplo**: cámbialos por los de tu proveedor. Los tokens de otro proveedor no serán exactamente los mismos (cada modelo tiene su [[tokenizador]]), pero el orden de magnitud sí.',
    resumen: 'Pon un precio por millón de tokens y mira cuánto costaría tu consulta, mil consultas al día y la indexación del corpus.',
    montar: async (zona, p) => {
      const ent = (clave, etq) => {
        const i = h('input', { type: 'number', min: 0, step: 0.01, value: precios[clave], style: { width: '100px' }, 'aria-label': etq });
        i.addEventListener('input', () => { const v = parseFloat(i.value); if (!Number.isNaN(v) && v >= 0) { precios[clave] = v; guardarPrecios(); } });
        return h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, etq), i);
      };
      const consultasDia = h('input', { type: 'number', min: 1, step: 100, value: 1000, style: { width: '100px' }, 'aria-label': 'consultas al día' });
      zona.append(h('div', { class: 'rx-controles' }, ent('entrada', 'US$ / millón de tokens de ENTRADA'), ent('salida', 'US$ / millón de SALIDA'), ent('embed', 'US$ / millón para EMBEDDINGS'),
        h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'consultas al día'), consultasDia)));
      zona.append(h('div', { class: 'secundario', style: { fontSize: '12px' } }, 'Precios de ejemplo (no son de ningún proveedor concreto). Se guardan solo en este navegador.'));
      const res = h('div', { style: { marginTop: '12px' } });
      const resIdx = h('div', { style: { marginTop: '12px' } });
      const pred = h('div');
      zona.append(pred, res, resIdx);
      let corpus = null;
      const pintar = () => {
        vaciar(res);
        const u = R.ultima();
        if (!u?.fin?.tokens_prompt) {
          res.append(nota('Todavía no hay consulta: pulsa ▶ Preguntar con RAG en el panel 01 y vuelve aquí.', 'caja-aviso'));
        } else {
          const c = costoConsulta(u.fin);
          const n = Math.max(1, +consultasDia.value || 1);
          res.append(h('div', { class: 'etiqueta' }, `Tu última consulta: «${u.pregunta}»`),
            h('div', { class: 'rx-cifras' },
              cifra('tokens de entrada', fmtN(u.fin.tokens_prompt), { sub: `× US$ ${precios.entrada}/M = ${fmtUsd(u.fin.tokens_prompt * precios.entrada / 1e6)}` }),
              cifra('tokens de salida', fmtN(u.fin.tokens_generados), { sub: `× US$ ${precios.salida}/M = ${fmtUsd(u.fin.tokens_generados * precios.salida / 1e6)}` }),
              cifra('esta consulta', fmtUsd(c), { color: COLORES.consulta }),
              cifra(`${fmtN(n)} consultas/día × 30`, fmtUsd(c * n * 30), { color: COLORES.consulta, sub: 'al mes' })),
            lectura('la entrada pesa más de lo que parece: cada consulta envía el sistema + los k trozos + la pregunta'));
        }
        vaciar(resIdx);
        if (corpus) {
          const ci = corpus.tokens * precios.embed / 1e6;
          resIdx.append(h('div', { class: 'etiqueta' }, 'Indexar los documentos de Nébula Café (una sola vez)'),
            h('div', { class: 'rx-cifras' },
              cifra('trozos', fmtN(corpus.trozos)), cifra('caracteres', fmtN(corpus.caracteres)),
              cifra('tokens (prompt_eval_count de bge-m3)', fmtN(corpus.tokens), { color: COLORES.vector, sub: `medido en ${fmtMs(corpus.ms)}` }),
              cifra('costo de indexar', fmtUsd(ci), { color: COLORES.consulta, sub: `≈ ${fmtN(corpus.caracteres / corpus.tokens, 1)} caracteres por token` })));
        }
      };
      prediccionViva(pred, {
        pregunta: 'Indexar los 6 documentos de Nébula Café (convertir sus 40 trozos en vectores) con un precio de US$ 0,02 por millón de tokens, ¿cuánto costaría?',
        opciones: ['Menos de un centavo de dólar', 'Entre 1 y 10 dólares', 'Más de 10 dólares'],
        textoEspera: 'Contando los tokens con bge-m3…',
        resolver: async () => {
          p.ponerEstado('vivo');
          corpus = await get('/api/rag_extra/tokens_corpus', { senal: R.ctx.senal, silencioso: true });
          p.ponerEstado('LISTO', 'ok');
          pintar();
          const c = corpus.tokens * 0.02 / 1e6;
          return { correcta: c < 0.01 ? 0 : c < 10 ? 1 : 2, explicacion: `Ollama contó **${fmtN(corpus.tokens)} tokens** al embeber los ${corpus.trozos} trozos (campo prompt_eval_count). A US$ 0,02 por millón: ${fmtUsd(c)}. Los embeddings son baratos; lo caro de un RAG en la nube es la **generación**: cada pregunta reenvía cientos de tokens de contexto al LLM.` };
        },
      });
      consultasDia.addEventListener('input', pintar);
      const quitar = alCambiarPrecios(pintar);
      const quitar2 = R.alUltima(pintar);
      R.ctx.alSalir(() => { quitar(); quitar2(); });
      pintar();
    },
  });
}

// ------------------------------------------------------------------ 10 longitud del prompt
export function panelLargo(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 10, titulo: 'Si alargas el prompt: leer vs escribir', acento: 'llm', nivel: 'Nivel 1 · LLM', amplia: 'panel 02',
    queVes: 'La misma pregunta con k = 1, 4, 8 y 16 trozos. A la izquierda, cuánto tarda el modelo en **leer** el prompt (prefill → tiempo hasta el primer token); a la derecha, a qué velocidad **escribe** (decode, tokens por segundo).',
    ayuda: 'Un LLM trabaja en dos fases. **Prefill**: lee TODO el prompt de golpe (en paralelo) y prepara su memoria interna (la caché KV). **Decode**: escribe la respuesta de un [[token]] en uno, y cada token cuesta más o menos lo mismo. Por eso alargar el prompt retrasa el primer token pero casi no cambia los [[tokens-por-segundo]]. Para que cada medición sea limpia añadimos al principio del sistema un identificador único `[consulta xxxx]`: así Ollama no puede reutilizar la caché de la consulta anterior.',
    resumen: 'Repite la pregunta con 1, 4, 8 y 16 trozos y grafica tokens del prompt frente al tiempo hasta el primer token y los tokens/s.',
    montar: (zona, p) => {
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      const ks = [1, 4, 8, 16];
      prediccionViva(pred, {
        pregunta: 'Si paso de 1 a 16 trozos (un prompt ~10 veces más largo), ¿qué cambia?',
        opciones: ['Tarda más en empezar Y escribe más lento', 'Tarda más en empezar, pero escribe casi a la misma velocidad', 'No cambia nada: el modelo es muy rápido'],
        textoEspera: 'Haciendo 4 consultas (k = 1, 4, 8, 16)…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const pregunta = R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?';
          const dato = R.dato();
          const filas = [];
          const tab = h('div');
          const graf = h('div', { class: 'rx-dos-col' });
          vaciar(res).append(h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, `Pregunta: ${pregunta}`), graf, tab);
          // calentar: que la primera medición no incluya la carga del modelo
          await consultar({ pregunta, k: 1, temperatura: 0, num_predict: 1, modelo: R.opciones.modelo || undefined }, R.ctx.senal);
          for (const k of ks) {
            const r = await consultar({ pregunta, k, temperatura: 0, seed: 1, num_predict: 80, evitar_cache: true, modelo: R.opciones.modelo || undefined }, R.ctx.senal);
            filas.push({ k, tokens: r.fin.tokens_prompt, prefill: r.fin.prompt_eval_ms, ttft: r.fin.ms_primer_token, tps: r.fin.tokens_por_segundo, pre_tps: r.fin.prefill_tokens_por_segundo, carga: r.fin.load_ms, dato: dato ? contiene(r.respuesta, dato) : null });
            vaciar(tab);
            tabla(tab, [
              { clave: 'k', titulo: 'k trozos', clase: 'num' },
              { clave: 'tokens', titulo: 'tokens del prompt', clase: 'num', formato: (v) => fmtN(v) },
              { clave: 'prefill', titulo: 'prefill (lee)', clase: 'num', formato: fmtMs },
              { clave: 'ttft', titulo: '1er token', clase: 'num', formato: fmtMs },
              { clave: 'tps', titulo: 'decode (escribe) tok/s', clase: 'num', formato: (v) => fmtN(v, 1) },
              { clave: 'carga', titulo: 'carga', clase: 'num', formato: fmtMs },
              ...(dato ? [{ clave: 'dato', titulo: `¿contiene «${dato}»?`, formato: (v) => (v ? '✔' : '✖') }] : []),
            ], filas);
          }
          const xMax = Math.max(...filas.map((f) => f.tokens)) * 1.08;
          const yMaxT = Math.max(...filas.map((f) => f.ttft)) * 1.15;
          const yMaxS = Math.max(...filas.map((f) => f.tps)) * 1.3;
          const tick = (m, n = 4) => Array.from({ length: n + 1 }, (_, i) => Math.round((m / n) * i));
          vaciar(graf).append(
            h('div', {}, h('div', { class: 'etiqueta' }, 'LEER · tiempo hasta el 1er token'), graficoLineas({
              series: [{ nombre: '1er token', color: COLORES.consulta, puntos: filas.map((f) => [f.tokens, f.ttft, `k=${f.k}`]) },
                { nombre: 'prefill (Ollama)', color: COLORES.llm, discontinua: true, puntos: filas.map((f) => [f.tokens, f.prefill, `k=${f.k}`]) }],
              xMin: 0, xMax, yMax: yMaxT, etiquetaX: 'tokens del prompt', etiquetaY: 'ms', fmtX: (v) => fmtN(v), fmtY: (v) => fmtN(v), ticksX: tick(xMax), ticksY: tick(yMaxT),
            }), lectura('sube con el largo del prompt: hay que leerlo todo antes de escribir')),
            h('div', {}, h('div', { class: 'etiqueta' }, 'ESCRIBIR · tokens por segundo'), graficoLineas({
              series: [{ nombre: 'decode', color: COLORES.llm, puntos: filas.map((f) => [f.tokens, f.tps, `k=${f.k}`]) }],
              xMin: 0, xMax, yMax: yMaxS, etiquetaX: 'tokens del prompt', etiquetaY: 'tokens/s', fmtX: (v) => fmtN(v), fmtY: (v) => fmtN(v), ticksX: tick(xMax), ticksY: tick(yMaxS),
            }), lectura('casi plana: escribir cada token cuesta parecido')));
          leyenda(res, [{ color: COLORES.consulta, etiqueta: 'tiempo hasta el 1er token (medido por el servidor)' }, { color: COLORES.llm, etiqueta: 'prefill y decode (medidos por Ollama)' }]);
          p.ponerEstado('LISTO', 'ok');
          const a = filas[0]; const b = filas[filas.length - 1];
          const cambioT = b.ttft / Math.max(1, a.ttft);
          const cambioS = b.tps / Math.max(0.1, a.tps);
          const correcta = cambioT > 1.3 && cambioS > 0.8 ? 1 : cambioT > 1.3 ? 0 : 2;
          res.append(h('details', { class: 'rx-prof' }, h('summary', {}, '🔎 Profundizar · la caché KV: repetir el MISMO prompt'), montarCacheKV(R, pregunta)));
          return {
            correcta,
            explicacion: `De k = 1 a k = 16 el prompt pasó de ${fmtN(a.tokens)} a ${fmtN(b.tokens)} tokens: el primer token tardó **× ${fmtN(cambioT, 1)}** (prefill ${fmtMs(a.prefill)} → ${fmtMs(b.prefill)}), pero la escritura cambió **× ${fmtN(cambioS, 2)}** (${fmtN(a.tps, 1)} → ${fmtN(b.tps, 1)} tok/s). Leer es caro y proporcional al largo; escribir depende sobre todo del tamaño del modelo. En RAG, más trozos = más espera antes de ver la primera palabra (y más costo en una API).`,
          };
        },
      });
    },
  });
}

function montarCacheKV(R, pregunta) {
  const caja = h('div');
  const btn = h('button', { class: 'btn btn-chico btn-llm', type: 'button' }, '▶ Mandar el mismo prompt 2 veces seguidas');
  const res = h('div');
  caja.append(h('p', { class: 'secundario rx-p' }, conGlosario('Al leer el prompt, el modelo guarda cálculos intermedios de cada token (la **caché KV**). Si la siguiente petición empieza con exactamente el mismo texto, Ollama reutiliza esa parte y no la vuelve a leer. Por eso conviene poner lo que no cambia (las reglas) al principio y lo variable (la pregunta) al final.')), btn, res);
  btn.onclick = async () => {
    btn.disabled = true;
    vaciar(res).append(h('span', { class: 'secundario' }, 'Midiendo…'));
    try {
      const cuerpo = { pregunta, k: 8, temperatura: 0, seed: 1, num_predict: 30, modelo: R.opciones.modelo || undefined };
      const a = await consultar({ ...cuerpo, evitar_cache: true }, R.ctx.senal);
      const marca = a.prompt?.marca_cache;
      // misma marca → mismo prompt exacto: debería reutilizar la caché
      const b = await consultar({ ...cuerpo, evitar_cache: false }, R.ctx.senal);
      const c = await consultar({ ...cuerpo, evitar_cache: false }, R.ctx.senal);
      vaciar(res);
      tabla(res, [
        { clave: 'n', titulo: 'envío' },
        { clave: 'tokens', titulo: 'prompt_eval_count', clase: 'num', formato: (v) => fmtN(v) },
        { clave: 'ms', titulo: 'prompt_eval_duration', clase: 'num', formato: fmtMs },
      ], [
        { n: `con marca nueva ${marca || ''} (sin caché)`, tokens: a.fin.tokens_prompt, ms: a.fin.prompt_eval_ms },
        { n: '1.º sin marca', tokens: b.fin.tokens_prompt, ms: b.fin.prompt_eval_ms },
        { n: '2.º sin marca (idéntico al anterior)', tokens: c.fin.tokens_prompt, ms: c.fin.prompt_eval_ms },
      ]);
      res.append(nota(`Ollama sigue informando ${fmtN(c.fin.tokens_prompt)} tokens leídos, pero el tiempo de lectura bajó a **${fmtMs(c.fin.prompt_eval_ms)}** (frente a ${fmtMs(a.fin.prompt_eval_ms)}): reutilizó la caché del envío anterior.`));
    } catch (e) {
      vaciar(res).append(h('span', { class: 'caja-error' }, e.message));
    } finally { btn.disabled = false; }
  };
  return caja;
}

