/**
 * La ventana de contexto y la forma del prompt:
 *  · montarControlesPrompt (dentro del panel 03): num_ctx 2048/4096/8192 con la barra de la ventana
 *    (sistema | trozos | pregunta | respuesta | libre, en rojo lo que Ollama recortaría), interruptor
 *    "ver cómo lo lee el modelo" (plantilla real de gemma3 con sus tokens especiales) y selector de plantilla.
 *  · 11 · La ventana se queda corta (num_ctx real: prompt_eval_count recortado)
 *  · 12 · Todo el corpus vs k trozos
 *  · 13 · Plantillas del prompt lado a lado
 */
import { get, post } from '../../api.js';
import {
  COLORES, chip, conGlosario, deslizador, h, lectura, leyenda, mostrarError, segmentado, vaciar,
} from '../../componentes.js';
import {
  PLANTILLAS, barraVentana, chipCarga, chipsDato, cifra, citasDe, consultar, construirMensajes, enlaceProfundizar,
  fmtMs, fmtN, nota, panelProfundizar, prediccionViva, renderTexto, selector,
} from './util.js';

let ctxDefecto = 4096;
export const numCtxEfectivo = (R) => R.opciones.num_ctx || ctxDefecto;

/** Igual que rag_extra.renderizar_gemma: system y user como turnos "user"; al final se abre el turno "model". */
export function renderGemma(mensajes) {
  let s = '<bos>';
  mensajes.forEach((m, i) => {
    const ultimo = i === mensajes.length - 1;
    if (m.role === 'user' || m.role === 'system') {
      s += `<start_of_turn>user\n${m.content}<end_of_turn>\n`;
      if (ultimo) s += '<start_of_turn>model\n';
    } else if (m.role === 'assistant') {
      s += `<start_of_turn>model\n${m.content}`;
      if (!ultimo) s += '<end_of_turn>\n';
    }
  });
  return s;
}

function pintarPlantillaModelo(cont, texto) {
  const frag = document.createDocumentFragment();
  for (const parte of texto.split(/(<bos>|<start_of_turn>|<end_of_turn>)/)) {
    if (!parte) continue;
    if (/^<(bos|start_of_turn|end_of_turn)>$/.test(parte)) frag.append(h('span', { class: 'rx-especial', 'data-tip': { '<bos>': 'inicio de secuencia (begin of sequence)', '<start_of_turn>': 'empieza un turno; la palabra siguiente dice de quién (user / model)', '<end_of_turn>': 'termina el turno (también es la palabra de parada del modelo)' }[parte] }, parte));
    else frag.append(parte);
  }
  vaciar(cont).append(frag);
}

/**
 * Controles del panel 03. op = {obtener: () => ({prompt, top, fin}), alCambiarPlantilla: (plantilla) => void}
 * Devuelve {actualizar()} para repintar la barra cuando llegan el prompt o el fin.
 */
export function montarControlesPrompt(contenedor, R, op) {
  const caja = h('div', { class: 'rx-ctrl-prompt' });
  contenedor.append(caja);
  const fila = h('div', { class: 'rx-controles' });
  const cCtx = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, conGlosario('num_ctx · tamaño de la [[ventana-de-contexto]]')));
  const seg = segmentado(cCtx, [
    { valor: '', texto: 'POR DEFECTO', tip: 'Lo que use tu Ollama (se lee de "ollama ps")' },
    { valor: '2048', texto: '2048' }, { valor: '4096', texto: '4096' }, { valor: '8192', texto: '8192' },
  ], { valor: R.opciones.num_ctx ? String(R.opciones.num_ctx) : '', alCambiar: (v) => { R.opciones.num_ctx = v ? +v : null; actualizar(); } });
  const selPlantilla = selector('plantilla del prompt', PLANTILLAS, R.opciones.plantilla, (v) => { R.opciones.plantilla = v; op.alCambiarPlantilla?.(v); actualizar(); });
  const verInput = h('input', { type: 'checkbox' });
  const ver = h('label', { class: 'rx-check', 'data-tip': 'Muestra el texto EXACTO que entra en gemma3: con sus tokens especiales de turno' }, verInput, h('span', {}, '👁 ver cómo lo lee el modelo'));
  fila.append(cCtx, selPlantilla, ver);
  const barraEl = h('div', { class: 'rx-barra-zona' });
  const notaCtx = h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '4px' } });
  const vista = h('div', { class: 'rx-vista-modelo oculto' });
  caja.append(fila, barraEl, notaCtx, vista,
    h('div', { class: 'fila', style: { gap: '6px', flexWrap: 'wrap', marginTop: '6px' } },
      enlaceProfundizar(R, 11, 'La ventana se queda corta'), enlaceProfundizar(R, 13, 'Comparar plantillas lado a lado')));
  leyenda(caja, [
    { color: COLORES.llm, etiqueta: 'sistema + plantilla' }, { color: COLORES.top, etiqueta: 'trozos (color de su documento)' },
    { color: COLORES.consulta, etiqueta: 'pregunta' }, { color: COLORES.texto3, etiqueta: 'hueco para la respuesta / libre' }, { color: COLORES.error, etiqueta: 'lo que Ollama recortaría' },
  ]).style.marginTop = '6px';

  get('/api/rag_extra/ps', { senal: R.ctx.senal, silencioso: true }).then((r) => {
    const llm = r.modelos.find((m) => m.modelo.startsWith((R.opciones.modelo || r.llm).split(':')[0]));
    const algun = llm || r.modelos[0];
    if (algun?.contexto) ctxDefecto = algun.contexto;
    actualizar();
  }).catch(() => {});

  let ultimaVista = null;
  async function pintarVista() {
    if (!verInput.checked) { vista.classList.add('oculto'); return; }
    vista.classList.remove('oculto');
    const { prompt } = op.obtener();
    if (!prompt?.mensajes?.length) { vaciar(vista).append(h('span', { class: 'secundario' }, 'Haz una consulta primero.')); return; }
    const pre = h('div', { class: 'rx-plantilla mono' });
    const med = h('div', { class: 'rx-cifras', style: { marginTop: '8px' } }, h('span', { class: 'secundario' }, 'Midiendo con Ollama cuántos tokens añade la plantilla…'));
    vaciar(vista).append(h('div', { class: 'etiqueta' }, conGlosario('Así entra en gemma3 (plantilla de chat de [[ollama|Ollama]]): los mensajes se envuelven en tokens especiales')), pre, med);
    pintarPlantillaModelo(pre, renderGemma(prompt.mensajes));
    const clave = JSON.stringify(prompt.mensajes);
    if (ultimaVista?.clave === clave) { pintarMedida(med, ultimaVista.r); return; }
    try {
      const r = await post('/api/rag_extra/plantilla_modelo', { mensajes: prompt.mensajes, modelo: prompt.modelo || R.opciones.modelo || undefined }, { senal: R.ctx.senal, silencioso: true });
      ultimaVista = { clave, r };
      if (r.renderizado) pintarPlantillaModelo(pre, r.renderizado);
      pintarMedida(med, r);
    } catch (e) { if (e.name !== 'AbortError') mostrarError(med, e); }
  }
  function pintarMedida(med, r) {
    const m = r.medido || {};
    vaciar(med).append(
      cifra('tokens con plantilla', fmtN(m.tokens_con_plantilla), { color: COLORES.llm, tip: 'prompt_eval_count de /api/chat' }),
      cifra('solo el texto', fmtN(m.tokens_solo_texto), { tip: 'prompt_eval_count de /api/generate con raw=true (sin plantilla)' }),
      cifra('la plantilla añade', `+${fmtN(m.tokens_que_anade)} tokens`, { color: COLORES.consulta, sub: 'medido por Ollama' }),
      h('details', { class: 'rx-prof', style: { flexBasis: '100%' } }, h('summary', {}, '🔎 Profundizar · la plantilla original (lenguaje de plantillas de Go)'),
        h('p', { class: 'secundario rx-p' }, conGlosario('Cada modelo se entrenó con un formato de conversación concreto. Ollama guarda esa plantilla junto al modelo (`ollama show gemma3:4b --template`) y la aplica a tu lista de mensajes. gemma3 no tiene rol "system": Ollama lo mete como otro turno "user". Si mandas el texto sin plantilla (raw), el modelo no sabe dónde acaba tu turno y suele responder peor.')),
        h('pre', { class: 'rx-plantilla mono' }, r.plantilla_go || '—')));
  }
  verInput.addEventListener('change', pintarVista);

  function actualizar() {
    const { prompt, top, fin } = op.obtener();
    const n = numCtxEfectivo(R);
    notaCtx.textContent = R.opciones.num_ctx
      ? `Se aplicará num_ctx = ${R.opciones.num_ctx} en la próxima consulta (cambiarlo obliga a Ollama a recargar el modelo: la primera tardará más).`
      : `Por defecto tu Ollama usa una ventana de ${ctxDefecto} tokens.`;
    if (!prompt?.segmentos) {
      vaciar(barraEl).append(h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, 'La barra aparece cuando haces una consulta: muestra cuánto ocupa cada parte del prompt.'));
    } else {
      const reales = fin?.tokens_prompt && (fin.opciones?.num_ctx || ctxDefecto) === n ? fin.tokens_prompt : null;
      barraVentana(barraEl, prompt.segmentos, { numCtx: n, tokensReales: reales, fuentes: (top || []).map((t) => t.fuente_indice) });
      if (fin?.tokens_prompt) barraEl.append(h('div', { class: 'secundario', style: { fontSize: '11.5px' } }, `Partes contadas con el tokenizador de bge-m3 (× ${prompt.segmentos.razon_gemma_bge}); Ollama midió ${fin.tokens_prompt} tokens reales con num_ctx ${fin.opciones?.num_ctx || 'por defecto'}.`));
    }
    pintarVista();
  }
  actualizar();
  return { actualizar, poner: (v) => seg.poner(v ? String(v) : '') };
}

// ------------------------------------------------------------------ 11 la ventana se queda corta
export function panelVentanaCorta(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 11, titulo: 'Si haces esto: la ventana se queda corta', acento: 'error', nivel: 'Niveles 1 y 4', amplia: 'panel 03',
    queVes: 'Arriba, el presupuesto de [[token|tokens]]: sistema + k trozos + pregunta frente al tamaño de la [[ventana-de-contexto]] (num_ctx). Mueve k y num_ctx y mira cuándo deja de caber. Abajo, lo que pasa DE VERDAD cuando no cabe.',
    ayuda: 'Medido en este equipo con gemma3:4b: un prompt de 2951 tokens con num_ctx = 2048 se quedó en **1027** tokens leídos; uno de ~5900 con num_ctx = 4096 se quedó en **2051**. Ollama no avisa al usuario: conserva unos pocos tokens del principio y aproximadamente la **última mitad** de la ventana, y descarta el resto. Lo primero que se pierde son las reglas del [[system-prompt]] y los primeros trozos (¡los mejores del [[top-k]]!).',
    resumen: 'Barra de presupuesto (sistema / k trozos / pregunta) frente a num_ctx 2048 / 4096 / 8192 y una consulta real que lo demuestra con prompt_eval_count.',
    montar: (zona, p) => {
      const est = { k: 40, ctx: 2048 };
      const barra = h('div');
      const ctrl = h('div', { class: 'rx-controles' });
      const cK = h('div', { style: { flex: '1 1 240px' } });
      deslizador(cK, { etiqueta: 'k · trozos en el prompt', min: 1, max: 40, valor: est.k, formato: (v) => (v === 40 ? '40 (todo el corpus)' : `${v}`), alSoltar: (v) => { est.k = v; cargar(); } });
      const cC = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'num_ctx'));
      segmentado(cC, [{ valor: '2048', texto: '2048' }, { valor: '4096', texto: '4096' }, { valor: '8192', texto: '8192' }], { valor: String(est.ctx), alCambiar: (v) => { est.ctx = +v; pintar(); } });
      ctrl.append(cK, cC);
      zona.append(ctrl, barra);
      let pres = null;
      const pintar = () => { if (pres) barraVentana(barra, pres.segmentos, { numCtx: est.ctx, fuentes: pres.top.map((t) => t.fuente_indice) }); };
      async function cargar() {
        try {
          pres = await post('/api/rag_extra/presupuesto', { pregunta: R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?', k: est.k, todo_corpus: est.k >= 40 }, { senal: R.ctx.senal, silencioso: true });
          pintar();
        } catch (e) { if (e.name !== 'AbortError') mostrarError(barra, e); }
      }
      cargar();
      const res = h('div');
      const pred = h('div', { style: { marginTop: '12px' } });
      zona.append(pred, res);
      prediccionViva(pred, {
        pregunta: 'Meto los 40 trozos (~4100 tokens) con **num_ctx = 2048**. ¿Qué hace Ollama?',
        opciones: ['Da un error: "el prompt es demasiado largo"', 'Recorta el FINAL (la pregunta) y responde a otra cosa', 'Recorta el PRINCIPIO (las reglas y los primeros trozos) sin avisar', 'Lo lee todo igualmente'],
        textoEspera: 'Dos consultas: num_ctx 2048 y 8192 (cada cambio recarga el modelo, ~10–40 s)…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const pregunta = R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?';
          const dato = R.dato();
          const ladoA = h('div'); const ladoB = h('div');
          vaciar(res).append(h('div', { class: 'rx-antes-despues' },
            h('div', {}, h('div', { class: 'rx-ad-etq antes' }, 'num_ctx = 2048'), ladoA),
            h('div', { class: 'rx-ad-medio' }, '→'),
            h('div', {}, h('div', { class: 'rx-ad-etq despues' }, 'num_ctx = 8192'), ladoB)));
          const base = { pregunta, todo_corpus: true, temperatura: 0, seed: 1, num_predict: 120, modelo: R.opciones.modelo || undefined };
          const pintarLado = (lado, r, n) => {
            const citas = citasDe(r.respuesta);
            vaciar(lado).append(
              h('div', { class: 'rx-cifras' },
                cifra('tokens estimados', fmtN(pres?.total), { tip: 'suma de las partes (tokenizador bge-m3 × 1,07)' }),
                cifra('tokens que LEYÓ', fmtN(r.fin.tokens_prompt), { color: r.fin.tokens_prompt < (pres?.total || 0) * 0.9 ? COLORES.error : COLORES.top, sub: `prompt_eval_count · num_ctx ${n}` })),
              h('div', { class: 'rag-respuesta', style: { minHeight: '70px', marginTop: '8px', fontSize: '14px' } }, renderTexto(r.respuesta, { top: r.top, grupo: 'cmp' })),
              h('div', { class: 'rag-conteo', style: { marginTop: '6px' } }, chipsDato(r.respuesta, dato), chip(citas.length ? `cita ${citas.map((c) => `[${c}]`).join(' ')}` : 'sin citas', citas.length ? 'top' : 'error'), chipCarga(r.fin.load_ms)));
          };
          const a = await consultar({ ...base, num_ctx: 2048 }, R.ctx.senal);
          pintarLado(ladoA, a, 2048);
          const b = await consultar({ ...base, num_ctx: 8192 }, R.ctx.senal);
          pintarLado(ladoB, b, 8192);
          p.ponerEstado('LISTO', 'ok');
          const recorto = a.fin.tokens_prompt < b.fin.tokens_prompt * 0.8;
          res.append(lectura('"tokens que LEYÓ" en rojo = Ollama descartó parte del prompt sin decir nada'));
          return {
            correcta: recorto ? 2 : 3,
            explicacion: recorto
              ? `Con num_ctx 2048 Ollama leyó solo **${fmtN(a.fin.tokens_prompt)}** de ${fmtN(b.fin.tokens_prompt)} tokens: no dio error, simplemente se quedó con el final. Se perdieron las reglas del [[system-prompt]] (citar, decir "No lo encuentro") y los primeros trozos, que son justo los más parecidos a la pregunta. Con 8192 cupo todo. Moraleja: calcula el presupuesto (sistema + k × tamaño del trozo + pregunta + respuesta) antes de subir k.`
              : `Esta vez leyó ${fmtN(a.fin.tokens_prompt)} tokens con 2048: quizá tu Ollama ajustó la ventana. Mira el campo prompt_eval_count y compáralo con el estimado.`,
          };
        },
      });
    },
  });
}

// ------------------------------------------------------------------ 12 todo el corpus vs k
export function panelTodoCorpus(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 12, titulo: 'Si haces esto: metes TODO el corpus en vez de k trozos', acento: 'llm', nivel: 'Nivel 4 · RAG', amplia: 'panel 05',
    queVes: 'La misma pregunta dos veces: con los k = 4 trozos que encuentra la búsqueda, y con los 40 trozos de Nébula Café pegados en el prompt (num_ctx = 8192 para que quepan). Mira los tokens, el tiempo hasta el primer token y la respuesta.',
    ayuda: 'Los modelos modernos aceptan ventanas enormes, así que una alternativa a RAG es "meterlo todo". Funciona con 6 documentos, pero cada pregunta paga leer miles de tokens (más lento y, en una API, más caro), y con un corpus de verdad (miles de documentos) simplemente no cabe. Además, entre tanto texto el modelo puede distraerse (ver panel 18).',
    resumen: 'Compara k = 4 trozos frente a los 40 trozos: tokens, tiempo hasta el primer token y respuesta lado a lado.',
    montar: (zona, p) => {
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      prediccionViva(pred, {
        pregunta: 'Si en vez de 4 trozos le doy los 40, ¿qué pasa?',
        opciones: ['Responde mejor y igual de rápido', 'Responde parecido, pero tarda bastante más en empezar (lee ~10 veces más)', 'No puede responder: no cabe'],
        textoEspera: 'Dos consultas (la de 8192 puede recargar el modelo)…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const pregunta = R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?';
          const dato = R.dato();
          const base = { pregunta, temperatura: 0, seed: 1, num_predict: 150, modelo: R.opciones.modelo || undefined };
          const lA = h('div'); const lB = h('div');
          vaciar(res).append(h('div', { class: 'rx-antes-despues' },
            h('div', {}, h('div', { class: 'rx-ad-etq antes' }, 'k = 4 trozos (RAG)'), lA),
            h('div', { class: 'rx-ad-medio' }, '⇄'),
            h('div', {}, h('div', { class: 'rx-ad-etq despues' }, 'los 40 trozos (todo el corpus)'), lB)));
          const pintar = (lado, r) => vaciar(lado).append(
            h('div', { class: 'rx-cifras' },
              cifra('tokens del prompt', fmtN(r.fin.tokens_prompt), { color: COLORES.consulta }),
              cifra('1er token', fmtMs(r.fin.ms_primer_token), { color: COLORES.llm, sub: r.fin.load_ms > 500 ? `incluye ${fmtMs(r.fin.load_ms)} de recarga` : `prefill ${fmtMs(r.fin.prompt_eval_ms)}` }),
              cifra('escribe', `${fmtN(r.fin.tokens_por_segundo, 1)} tok/s`)),
            h('div', { class: 'rag-respuesta', style: { minHeight: '70px', marginTop: '8px', fontSize: '14px' } }, renderTexto(r.respuesta, { top: r.top, grupo: 'cmp' })),
            h('div', { class: 'rag-conteo', style: { marginTop: '6px' } }, chipsDato(r.respuesta, dato), chipCarga(r.fin.load_ms)));
          // primero calentar con num_ctx 8192 para que la carga no ensucie la comparación del prefill
          const b = await consultar({ ...base, todo_corpus: true, num_ctx: 8192 }, R.ctx.senal);
          const a = await consultar({ ...base, k: 4, num_ctx: 8192 }, R.ctx.senal);
          pintar(lA, a); pintar(lB, b);
          res.append(nota(`Para comparar en igualdad las dos consultas usaron num_ctx = 8192 (los 40 trozos no caben en ${ctxDefecto}). Prefill medido por Ollama: ${fmtMs(a.fin.prompt_eval_ms)} con 4 trozos frente a ${fmtMs(b.fin.prompt_eval_ms)} con 40.`));
          p.ponerEstado('LISTO', 'ok');
          const veces = (b.fin.tokens_prompt || 1) / Math.max(1, a.fin.tokens_prompt || 1);
          return {
            correcta: 1,
            explicacion: `Con todo el corpus leyó **× ${fmtN(veces, 1)}** más tokens (${fmtN(a.fin.tokens_prompt)} → ${fmtN(b.fin.tokens_prompt)}). Con solo 6 documentos cabe y suele acertar igual, pero cada pregunta paga ese costo. RAG existe porque los corpus reales son miles de veces más grandes que la [[ventana-de-contexto]] y porque elegir bien 4 trozos es más barato que leerlo todo.`,
          };
        },
      });
    },
  });
}

// ------------------------------------------------------------------ 13 plantillas lado a lado
export function panelPlantillas(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 13, titulo: 'Si haces esto: cambias la plantilla del prompt', acento: 'top', nivel: 'Nivel 4 · RAG', amplia: 'panel 03',
    queVes: 'Dos plantillas para meter los mismos trozos en el [[prompt]]. Arriba de cada lado, el mensaje que recibe el modelo; abajo, su respuesta y si cita bien.',
    ayuda: '**Numerada**: `[1] (fuente: menu.md › Bebidas)` + texto (la del curso). **Texto plano**: los trozos pegados, sin números ni fuentes → el modelo no tiene a qué referirse al citar. **Etiquetas**: `<documento id="1" fuente="…">` (formato tipo XML, muy claro para los LLM). **Pregunta repetida**: la pregunta antes y después del contexto, para que no se "pierda" tras un contexto largo.',
    resumen: 'Elige dos plantillas (numerada, texto plano, etiquetas, pregunta repetida) y compara el prompt y la respuesta lado a lado.',
    montar: (zona, p) => {
      const est = { a: 'numerada', b: 'plano' };
      zona.append(h('div', { class: 'rx-controles' },
        selector('plantilla A (antes)', PLANTILLAS, est.a, (v) => { est.a = v; }),
        selector('plantilla B (después)', PLANTILLAS, est.b, (v) => { est.b = v; })));
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      prediccionViva(pred, {
        pregunta: 'Paso de la plantilla **numerada** a **texto plano** (sin [1] [2] ni fuentes). ¿Qué pasa con las citas? (Si eliges otras plantillas, la pregunta es la misma: ¿cambian las citas?)',
        opciones: ['Nada: el modelo cita igual de bien', 'Desaparecen o se vuelven inventadas: ya no hay números a los que referirse', 'El modelo deja de responder'],
        textoEspera: 'Dos consultas con temperatura 0…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const pregunta = R.input.value.trim() || '¿Cuánto cuesta el Café Aurora?';
          const dato = R.dato();
          const base = { pregunta, k: R.opciones.k, modo: R.opciones.modo, temperatura: 0, seed: 1, num_predict: 150, modelo: R.opciones.modelo || undefined };
          const ladoA = h('div'); const ladoB = h('div');
          vaciar(res).append(h('div', { class: 'rx-antes-despues' },
            h('div', {}, h('div', { class: 'rx-ad-etq antes' }, `A · ${PLANTILLAS.find((x) => x.valor === est.a).texto}`), ladoA),
            h('div', { class: 'rx-ad-medio' }, '⇄'),
            h('div', {}, h('div', { class: 'rx-ad-etq despues' }, `B · ${PLANTILLAS.find((x) => x.valor === est.b).texto}`), ladoB)));
          const datos = [];
          for (const [lado, plantilla] of [[ladoA, est.a], [ladoB, est.b]]) {
            const r = await consultar({ ...base, plantilla }, R.ctx.senal);
            const citas = citasDe(r.respuesta);
            const validas = plantilla === 'plano' ? [] : citas.filter((c) => c >= 1 && c <= r.top.length);
            const usuario = r.prompt?.mensajes?.[1]?.content || construirMensajes(pregunta, r.top, plantilla)[1].content;
            datos.push({ citas, validas });
            vaciar(lado).append(
              h('details', { class: 'rx-prof', open: true }, h('summary', {}, 'el mensaje USER que recibe el modelo'), h('pre', { class: 'rx-plantilla mono rx-alto' }, usuario)),
              h('div', { class: 'rag-respuesta', style: { minHeight: '70px', marginTop: '8px', fontSize: '14px' } }, renderTexto(r.respuesta, { top: plantilla === 'plano' ? [] : r.top, grupo: 'cmp' })),
              h('div', { class: 'rag-conteo', style: { marginTop: '6px' } }, chipsDato(r.respuesta, dato),
                chip(`${citas.length} citas`, citas.length ? 'top' : 'error'),
                chip(`${validas.length} válidas`, validas.length === citas.length && citas.length ? 'top' : 'consulta'),
                chip(`${fmtN(r.fin.tokens_prompt)} tokens`, '')));
          }
          p.ponerEstado('LISTO', 'ok');
          const [A, B] = datos;
          const cambio = A.validas.length !== B.validas.length || A.citas.length !== B.citas.length;
          return {
            correcta: cambio ? 1 : 0,
            explicacion: cambio
              ? `Citas válidas: A ${A.validas.length} de ${A.citas.length}, B ${B.validas.length} de ${B.citas.length}. El modelo solo puede citar [n] si el prompt le da esos números: con texto plano no hay a qué referirse y las citas desaparecen o se inventan (la regla del sistema sigue pidiendo citar). La plantilla es parte del "programa" de un RAG: cambiarla cambia la [[fidelidad]] comprobable.`
              : 'Esta vez las citas no cambiaron entre A y B. Prueba numerada frente a texto plano: sin números en el contexto, una cita [n] ya no apunta a nada comprobable.',
          };
        },
      });
    },
  });
}
