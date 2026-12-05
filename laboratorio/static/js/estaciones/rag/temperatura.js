/**
 * Panel 07 (temperatura) ampliado:
 *  · montarSoftmax: logits editables de 5 tokens candidatos → softmax con temperatura → barras de probabilidad,
 *    recorte top_p y "muestrear 1000" con histograma comparado (todo en el navegador, con la fórmula a la vista).
 *    Botón para traer los 5 candidatos REALES de gemma3 (POST /api/rag_extra/logprobs).
 *  · montarSemilla: seed y top_p contra el LLM real: 5 repeticiones sin seed vs 5 con seed (POST /api/rag_extra/consulta).
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, conGlosario, deslizador, h, lectura, leyenda, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import { cifra, consultar, fmtMs, prediccionViva, recortar } from './util.js';

const EJEMPLO = [
  { token: '␣$', logit: 2.0 }, { token: '␣3', logit: 1.0 }, { token: '␣solo', logit: 0.0 },
  { token: '␣unos', logit: -1.0 }, { token: '␣lo', logit: -2.0 },
];

/** softmax con temperatura; T = 0 → todo al más probable (argmax). */
export function softmaxT(logits, T) {
  if (T <= 0.001) {
    const m = Math.max(...logits);
    const n = logits.filter((z) => z === m).length;
    return logits.map((z) => (z === m ? 1 / n : 0));
  }
  const m = Math.max(...logits.map((z) => z / T));
  const e = logits.map((z) => Math.exp(z / T - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** Recorte top_p (núcleo): se quedan los más probables hasta sumar top_p; el resto pasa a 0 y se renormaliza. */
export function recorteTopP(p, topP) {
  if (topP >= 1) return { p: p.slice(), dentro: p.map(() => true) };
  const orden = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const dentro = p.map(() => false);
  let acum = 0;
  for (const [v, i] of orden) {
    dentro[i] = true;
    acum += v;
    if (acum >= topP) break;
  }
  const s = p.reduce((a, v, i) => a + (dentro[i] ? v : 0), 0) || 1;
  return { p: p.map((v, i) => (dentro[i] ? v / s : 0)), dentro };
}

function azar(semilla) {
  let s = (semilla >>> 0) || 1;
  return () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
}

export function montarSoftmax(contenedor, R) {
  const caja = h('div', { class: 'rx-softmax' });
  contenedor.append(h('h3', { class: 'rx-h3' }, 'Lo del medio · de puntuaciones a probabilidades'),
    h('p', { class: 'secundario rx-p' }, conGlosario('Antes de escribir cada [[token]], el [[llm|LLM]] da una puntuación (un **logit**) a cada candidato. La [[temperatura]] divide esas puntuaciones y **softmax** las convierte en probabilidades que suman 100 %. Luego se **sortea** un token con esas probabilidades. Cambia los logits o la temperatura y mira cómo se estiran o se aplastan las barras.')),
    caja);
  let cand = EJEMPLO.map((c) => ({ ...c }));
  let T = Math.max(0, R.opciones.temperatura);
  let topP = 1;
  let semilla = 42;
  let muestras = null;
  let origen = 'ejemplo';

  const filasLogits = h('div', { class: 'rx-logits' });
  const barrasEl = h('div', { class: 'rx-probs' });
  const formulaEl = h('div', { class: 'rx-formula mono' });
  const origenEl = h('div', { class: 'secundario', style: { fontSize: '12px' } });
  const controles = h('div', { class: 'rx-controles' });
  const cT = h('div', { style: { minWidth: '220px', flex: '1 1 220px' } });
  const sliderT = deslizador(cT, { etiqueta: 'temperatura T', min: 0, max: 2, paso: 0.05, valor: T, formato: (v) => v.toFixed(2), alCambiar: (v) => { T = v; muestras = null; pintar(); } });
  const cP = h('div', { style: { minWidth: '200px', flex: '1 1 200px' } });
  deslizador(cP, { etiqueta: 'top_p (núcleo)', min: 0.1, max: 1, paso: 0.05, valor: 1, formato: (v) => (v >= 1 ? '1 (sin recorte)' : v.toFixed(2)), alCambiar: (v) => { topP = v; muestras = null; pintar(); } });
  const inSemilla = h('input', { type: 'number', value: semilla, min: 0, step: 1, style: { width: '90px' }, 'aria-label': 'semilla del sorteo' });
  inSemilla.addEventListener('change', () => { semilla = Math.max(0, Math.round(+inSemilla.value || 0)); });
  const btnMuestrear = h('button', { class: 'btn btn-llm btn-chico', type: 'button' }, '🎲 Muestrear 1000');
  const btnReal = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'data-tip': 'Pide a gemma3 sus 5 candidatos más probables para seguir el texto (logprobs reales de Ollama)' }, '⌁ Traer 5 candidatos reales de gemma3');
  const inTexto = h('input', { type: 'text', class: 'campo-consulta', value: 'El café más vendido de Nébula Café se llama', 'aria-label': 'Texto que el modelo debe continuar', style: { flex: '1 1 260px' } });
  controles.append(cT, cP, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, conGlosario('semilla del sorteo')), inSemilla), btnMuestrear);
  caja.append(controles, h('div', { class: 'rx-softmax-grid' }, h('div', {}, h('div', { class: 'etiqueta' }, '1 · ANTES: logits (edítalos)'), filasLogits, origenEl),
    h('div', {}, h('div', { class: 'etiqueta' }, '2 · LO DEL MEDIO: softmax(z / T)'), formulaEl),
    h('div', {}, h('div', { class: 'etiqueta' }, '3 · DESPUÉS: probabilidad de cada token'), barrasEl)),
  h('div', { class: 'fila', style: { marginTop: '10px', gap: '8px', flexWrap: 'wrap' } }, inTexto, btnReal));
  leyenda(caja, [{ color: COLORES.llm, etiqueta: 'probabilidad teórica (softmax)' }, { color: alfa(COLORES.llm, 0.35), etiqueta: 'frecuencia en 1000 sorteos' }, { color: COLORES.texto3, etiqueta: 'fuera del núcleo top_p (prob. 0)' }]).style.marginTop = '8px';
  caja.append(lectura('barra más larga = token más probable · con T baja gana casi siempre el primero; con T alta se reparten'));

  function pintarLogits() {
    vaciar(filasLogits);
    cand.forEach((c, i) => {
      const inp = h('input', { type: 'number', step: 0.1, value: c.logit, 'aria-label': `logit de ${c.token}`, style: { width: '74px' } });
      inp.addEventListener('input', () => { const v = parseFloat(inp.value); if (!Number.isNaN(v)) { cand[i].logit = v; muestras = null; origen = 'editado'; pintar(); } });
      filasLogits.append(h('div', { class: 'rx-logit' }, h('span', { class: 'tok mono' }, c.token), inp));
    });
  }

  function pintar() {
    const z = cand.map((c) => c.logit);
    const p0 = softmaxT(z, T);
    const { p, dentro } = recorteTopP(p0, topP);
    vaciar(formulaEl);
    const i0 = p0.indexOf(Math.max(...p0));
    if (T <= 0.001) {
      formulaEl.append(conGlosario(`T = 0 → no hay sorteo: se elige siempre el de mayor logit (**${cand[i0].token}**, z = ${z[i0]}). Por eso con temperatura 0 la misma pregunta da la misma respuesta.`));
    } else {
      const ez = z.map((v) => Math.exp(v / T));
      const s = ez.reduce((a, b) => a + b, 0);
      formulaEl.append(
        h('div', {}, `z / T = (${z.map((v) => (v / T).toFixed(2)).join(', ')})`),
        h('div', {}, `e^(z/T) = (${ez.map((v) => (v >= 100 ? v.toFixed(0) : v.toFixed(2))).join(', ')})`),
        h('div', {}, `suma = ${s >= 100 ? s.toFixed(0) : s.toFixed(3)}`),
        h('div', { style: { color: COLORES.llm } }, `p(${cand[i0].token}) = ${ez[i0] >= 100 ? ez[i0].toFixed(0) : ez[i0].toFixed(2)} / ${s >= 100 ? s.toFixed(0) : s.toFixed(3)} = ${(p0[i0] * 100).toFixed(1)} %`),
        topP < 1 ? h('div', { style: { color: COLORES.texto2, marginTop: '4px' } }, `top_p = ${topP.toFixed(2)} → se quedan ${dentro.filter(Boolean).length} de 5 y se reparten de nuevo el 100 %`) : null);
    }
    vaciar(barrasEl);
    cand.forEach((c, i) => {
      const fuera = !dentro[i];
      const frec = muestras ? muestras[i] / 1000 : null;
      barrasEl.append(h('div', { class: `rx-prob ${fuera ? 'fuera' : ''}`, 'data-tip': `${c.token}: ${(p[i] * 100).toFixed(1)} %${frec !== null ? ` · salió ${muestras[i]} de 1000 veces` : ''}${fuera ? ' · fuera del núcleo top_p' : ''}` },
        h('span', { class: 'tok mono' }, c.token),
        h('span', { class: 'pista' },
          h('span', { class: 'teo', style: { width: `${p[i] * 100}%` } }),
          frec !== null ? h('span', { class: 'emp', style: { width: `${frec * 100}%` } }) : null),
        h('span', { class: 'v mono' }, `${(p[i] * 100).toFixed(1)} %${frec !== null ? ` · ${muestras[i]}` : ''}`)));
    });
    origenEl.textContent = origen === 'real' ? `Logprobs reales de gemma3 para seguir: «${inTexto.value}»` : origen === 'editado' ? 'Logits editados por ti.' : 'Ejemplo para empezar (z = 2, 1, 0, −1, −2). Pulsa ⌁ para traer números reales.';
  }

  btnMuestrear.onclick = () => {
    const { p } = recorteTopP(softmaxT(cand.map((c) => c.logit), T), topP);
    const rnd = azar(semilla);
    muestras = cand.map(() => 0);
    for (let n = 0; n < 1000; n++) {
      let u = rnd(); let i = 0;
      while (i < p.length - 1 && u >= p[i]) { u -= p[i]; i += 1; }
      muestras[i] += 1;
    }
    pintar();
  };

  btnReal.onclick = async () => {
    btnReal.disabled = true;
    const txt = btnReal.textContent;
    btnReal.textContent = 'Preguntando a gemma3…';
    try {
      const r = await post('/api/rag_extra/logprobs', { texto: inTexto.value.trim() || 'El café más vendido de Nébula Café se llama' }, { senal: R.ctx.senal });
      cand = r.candidatos.map((c) => ({ token: c.token.replace(/ /g, '␣').replace(/\n/g, '⏎') || '∅', logit: Math.round(c.logprob * 100) / 100 }));
      origen = 'real';
      muestras = null;
      T = 1;
      sliderT.poner(1);
      pintarLogits();
      pintar();
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(caja, e, { vaciarAntes: false });
    } finally {
      btnReal.disabled = false;
      btnReal.textContent = txt;
    }
  };

  caja.append(h('details', { class: 'rx-prof' }, h('summary', {}, '🔎 Profundizar · ¿de dónde salen los logits y por qué sirven los logprobs?'),
    h('div', {}, conGlosario('La última capa del modelo produce un número por CADA token de su vocabulario (gemma3 tiene ~262 000): esos son los logits. Ollama no los entrega en crudo, pero sí sus **logprobs** = log(probabilidad) con T = 1. Como log p = z − log Σ e^z, los logprobs son los logits con una constante restada: softmax da exactamente lo mismo, por eso aquí los usamos como logits. Al quedarnos con 5 candidatos, softmax reparte el 100 % solo entre ellos (en el modelo real el resto del vocabulario se lleva una pequeña parte). **top_k** (gemma3 usa 64 por defecto) recorta por cantidad; **top_p** (0,95 por defecto) recorta por probabilidad acumulada.'))));
  pintarLogits();
  pintar();
}

// ------------------------------------------------------------------ seed y top_p contra el LLM real
export function montarSemilla(contenedor, R, inputPregunta) {
  const caja = h('div', { class: 'rx-semilla' });
  contenedor.append(h('h3', { class: 'rx-h3' }, 'Si haces esto: fijas la semilla (seed) o recortas con top_p'), caja);
  const est = { temperatura: 1.2, top_p: 1, seed: 42 };
  const controles = h('div', { class: 'rx-controles' });
  const cT = h('div', { style: { flex: '1 1 180px' } });
  deslizador(cT, { etiqueta: 'temperatura', min: 0, max: 1.5, paso: 0.1, valor: est.temperatura, formato: (v) => v.toFixed(1), alCambiar: (v) => { est.temperatura = Math.round(v * 10) / 10; } });
  const cP = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'top_p'));
  segmentado(cP, [{ valor: '1', texto: '1 (sin recorte)' }, { valor: '0.9', texto: '0.9' }, { valor: '0.5', texto: '0.5' }], { valor: '1', alCambiar: (v) => { est.top_p = +v; } });
  const inSeed = h('input', { type: 'number', value: est.seed, min: 0, step: 1, style: { width: '90px' }, 'aria-label': 'seed' });
  inSeed.addEventListener('change', () => { est.seed = Math.max(0, Math.round(+inSeed.value || 0)); });
  controles.append(cT, cP, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'seed fija'), inSeed));
  caja.append(h('p', { class: 'secundario rx-p' }, conGlosario('La "aleatoriedad" del sorteo sale de un generador de números pseudoaleatorios. La **seed** (semilla) es su punto de partida: misma seed + mismo prompt + mismas opciones = mismo sorteo. **top_p** quita del sorteo los tokens raros (deja solo los que suman el p % más probable).')), controles);
  const res = h('div', { style: { marginTop: '12px' } });
  const pred = h('div');
  caja.append(pred, res);
  prediccionViva(pred, {
    pregunta: 'Repito la pregunta **5 veces SIN seed** y **5 veces CON la misma seed**, a temperatura alta. ¿Qué pasará?',
    opciones: ['Las 10 respuestas salen distintas', 'Sin seed varían; con la misma seed las 5 salen idénticas', 'Las 10 salen idénticas'],
    textoEspera: 'Haciendo 10 consultas cortas al LLM…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      const pregunta = inputPregunta.value.trim() || 'Cuéntame cómo nació Nébula Café.';
      const base = { pregunta, k: 3, modo: 'vectorial', temperatura: est.temperatura, num_predict: 70, modelo: R.opciones.modelo || undefined };
      if (est.top_p < 1) base.top_p = est.top_p;
      const colSin = h('div', { class: 'rx-col' });
      const colCon = h('div', { class: 'rx-col' });
      vaciar(res).append(h('div', { class: 'rx-antes-despues' },
        h('div', {}, h('div', { class: 'rx-ad-etq antes' }, 'ANTES · sin seed'), colSin),
        h('div', { class: 'rx-ad-medio' }, '→'),
        h('div', {}, h('div', { class: 'rx-ad-etq despues' }, `DESPUÉS · seed = ${est.seed}`), colCon)));
      const sin = []; const con = [];
      for (let i = 0; i < 5; i++) {
        const r = await consultar(base, R.ctx.senal);
        sin.push(r.respuesta.trim());
        colSin.append(h('div', { class: 'rx-rep' }, h('span', { class: 'n' }, `#${i + 1}`), recortar(r.respuesta, 220)));
      }
      for (let i = 0; i < 5; i++) {
        const r = await consultar({ ...base, seed: est.seed }, R.ctx.senal);
        con.push(r.respuesta.trim());
        colCon.append(h('div', { class: 'rx-rep' }, h('span', { class: 'n' }, `#${i + 1}`), recortar(r.respuesta, 220), i === 4 ? h('div', { class: 'secundario', style: { fontSize: '11px' } }, `${fmtMs(r.fin?.ms_total)} · ${r.fin?.tokens_generados ?? '—'} tokens`) : null));
      }
      const dSin = new Set(sin).size;
      const dCon = new Set(con).size;
      res.append(h('div', { class: 'rx-cifras', style: { marginTop: '10px' } },
        cifra('distintas sin seed', `${dSin} de 5`, { color: dSin > 1 ? COLORES.consulta : COLORES.top }),
        cifra(`distintas con seed ${est.seed}`, `${dCon} de 5`, { color: dCon > 1 ? COLORES.consulta : COLORES.top }),
        cifra('temperatura · top_p', `${est.temperatura} · ${est.top_p}`)));
      const correcta = dSin > 1 && dCon === 1 ? 1 : dSin === 1 && dCon === 1 ? 2 : 0;
      const textos = [
        `Salieron distintas incluso con seed (${dCon} versiones). La seed fija el sorteo, pero si algo más cambia (el modelo se recargó, otra petición usó la tarjeta gráfica a la vez, o hubo cálculos en paralelo) el resultado puede variar un poco. En la práctica, seed + temperatura baja es lo más reproducible.`,
        `Sin seed, cada consulta arranca el sorteo en un punto distinto: ${dSin} versiones diferentes. Con seed = ${est.seed}, el sorteo empieza siempre igual y sale **la misma respuesta** aunque la [[temperatura]] sea ${est.temperatura}. Ojo: la seed no hace la respuesta "mejor", solo **repetible** (útil para depurar y para evaluar).`,
        `Salieron iguales también sin seed. Con respuestas muy cortas o un contexto muy claro, el token más probable gana casi siempre. Sube la temperatura o usa una pregunta más abierta.`,
      ];
      return { correcta, explicacion: textos[correcta] };
    },
  });
}

