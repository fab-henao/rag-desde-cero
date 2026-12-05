/**
 * Estación #similitud · panel 09 «Caché semántica» (N6.18 y la comparación «Caché»).
 *
 * Una caché semántica guarda (pregunta → respuesta). Cuando llega una pregunta nueva, mide el coseno con las
 * guardadas: si supera un umbral, devuelve la respuesta guardada sin buscar ni llamar al LLM.
 * Aquí: 20 parejas reales (10 paráfrasis que SÍ deberían reutilizar la respuesta y 10 preguntas casi iguales que NO),
 * coseno medido en vivo con bge-m3, y un umbral que mueves (0.98 / 0.93 / 0.85 o libre) para ver cuáles servirían
 * la respuesta equivocada. Puedes añadir tus propias parejas.
 *
 * Endpoint: POST /api/similitud/pares (los cosenos de bge-m3).
 */
import { post } from '../../api.js';
import {
  COLORES, alfa, antesMedioDespues, cargando, conGlosario, deslizador, h, leyenda, lectura, mostrarError, panel,
  prediccion, segmentado, toast, vaciar,
} from '../../componentes.js';
import { fijo, profundizar, sp } from './util.js';

// Respuestas tomadas de datos/documentos (menu.md y preguntas_frecuentes.md).
const R = {
  latte: 'El latte cuesta $3.000.',
  cafe: 'Un espresso cuesta $1.800.',
  desayuno: 'El desayuno se sirve de lunes a viernes hasta las 11:30.',
  wifi: 'Sí, el wifi es gratuito; la clave viene impresa en el ticket.',
  avena: 'La leche de avena cuesta $400 adicionales.',
  mascota: 'Sí, se admiten perros y gatos con correa o transportín.',
  pagos: 'Efectivo, tarjetas de débito y crédito, y pago con el celular.',
  aurora: 'El Café Aurora cuesta $3.900.',
};
const PARES = [
  // misma respuesta (paráfrasis): la caché DEBERÍA reutilizarla
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuánto cuesta un latte?', respuesta: R.latte, misma: true },
  { guardada: '¿Hasta qué hora se sirve el desayuno?', nueva: '¿Hasta qué hora hay desayuno?', respuesta: R.desayuno, misma: true },
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuál es el precio del latte?', respuesta: R.latte, misma: true },
  { guardada: '¿Cuánto cuesta el latte?', nueva: 'cuanto cuesta el latte', respuesta: R.latte, misma: true },
  { guardada: '¿Hay wifi?', nueva: '¿Tienen wifi?', respuesta: R.wifi, misma: true },
  { guardada: '¿Cuánto cuesta la leche de avena?', nueva: '¿Cuánto cobran por la leche de avena?', respuesta: R.avena, misma: true },
  { guardada: '¿Puedo ir con mi mascota?', nueva: '¿Puedo llevar a mi mascota?', respuesta: R.mascota, misma: true },
  { guardada: '¿Hay wifi?', nueva: '¿El wifi es gratis?', respuesta: R.wifi, misma: true },
  { guardada: '¿Qué medios de pago aceptan?', nueva: '¿Cómo se puede pagar?', respuesta: R.pagos, misma: true },
  { guardada: '¿Puedo ir con mi mascota?', nueva: '¿Se admiten perros?', respuesta: R.mascota, misma: true },
  // respuesta distinta (engañosas): la caché NO debería reutilizarla
  { guardada: '¿Cuánto cuesta un café?', nueva: '¿Cuánto cuestan dos cafés?', respuesta: R.cafe, correcta: 'Dos espressos: $3.600.', misma: false },
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuánto cuestan dos lattes?', respuesta: R.latte, correcta: 'Dos lattes: $6.000.', misma: false },
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuánto costaba el latte el año pasado?', respuesta: R.latte, correcta: 'La carta solo trae los precios de 2026: no lo sé.', misma: false },
  { guardada: '¿Hasta qué hora se sirve el desayuno?', nueva: '¿Hasta qué hora se sirve el desayuno los sábados?', respuesta: R.desayuno, correcta: 'Los sábados no hay menú de desayuno (es solo de lunes a viernes).', misma: false },
  { guardada: '¿Hasta qué hora se sirve el desayuno?', nueva: '¿Hasta qué hora se sirve el almuerzo?', respuesta: R.desayuno, correcta: 'Los documentos no hablan de almuerzo: no lo sé.', misma: false },
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuánto cuesta el latte con leche de avena?', respuesta: R.latte, correcta: '$3.000 + $400 = $3.400.', misma: false },
  { guardada: '¿Cuánto cuesta la leche de avena?', nueva: '¿Cuánto cuesta la leche sin lactosa?', respuesta: R.avena, correcta: 'La leche sin lactosa no tiene costo adicional.', misma: false },
  { guardada: '¿Puedo ir con mi mascota?', nueva: '¿Puedo ir con mi mascota al local de Barrio Italia?', respuesta: R.mascota, correcta: 'En Barrio Italia las mascotas solo pueden estar en la terraza.', misma: false },
  { guardada: '¿Cuánto cuesta el latte?', nueva: '¿Cuánto cuesta el moka?', respuesta: R.latte, correcta: 'El moka no está en la carta.', misma: false },
  { guardada: '¿Cuánto cuesta el Café Aurora?', nueva: '¿Cuánto cuesta el Agujero Negro?', respuesta: R.aurora, correcta: 'El Agujero Negro cuesta $3.200.', misma: false },
];
const UMBRALES = [0.98, 0.93, 0.85];

/** Qué pasa con una pareja con un umbral dado. */
function resultado(par, umbral) {
  const sirve = par.coseno >= umbral;
  if (sirve && par.misma) return { clave: 'acierto', texto: '✔ acierto de caché', clase: 'vr' };
  if (sirve && !par.misma) return { clave: 'error', texto: '✖ respuesta equivocada', clase: 'vn' };
  if (!par.misma) return { clave: 'bien', texto: '↻ busca de nuevo (bien hecho)', clase: 'vg' };
  return { clave: 'perdida', texto: '↻ busca de nuevo (se pudo ahorrar)', clase: 'res' };
}

export function panelCache(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Caché semántica: ¿responder sin buscar?', acento: 'error',
    queVes: 'Una [[cache-semantica|caché semántica]] guarda preguntas ya respondidas. Si llega una pregunta **parecida** (coseno mayor que un [[umbral-de-score|umbral]]), devuelve la respuesta guardada sin buscar ni llamar al [[llm]]. Ahorra tiempo… pero ¿qué pasa con preguntas casi iguales que piden otra cosa? Mueve el umbral y mira.',
    ayuda: 'Cada punto es una pareja (pregunta guardada → pregunta nueva) medida en vivo con [[bge-m3]]. **Verde** = deberían recibir la misma respuesta (paráfrasis). **Rojo** = parecen iguales pero piden otra cosa (otro producto, otra cantidad, otro día). Las respuestas salen de los documentos de Nébula (menu.md y preguntas_frecuentes.md).',
  });
  rejilla.append(p);
  const zona = h('div');
  p.cuerpo.append(zona);

  let pares = [];
  let umbral = 0.93;
  let seleccion = 0;
  let msPorPregunta = null;

  async function cargar() {
    cargando(zona, 'Midiendo 20 parejas de preguntas con bge-m3…');
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/similitud/pares', { pares: PARES.map((x) => ({ a: x.guardada, b: x.nueva })) }, { senal: ctx.senal });
      pares = PARES.map((x, i) => ({ ...x, coseno: r.pares[i].coseno }));
      msPorPregunta = r.ms_embed / new Set(PARES.flatMap((x) => [x.guardada, x.nueva])).size;
      p.ponerEstado(null);
      montar();
    } catch (e) {
      if (e?.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(zona, e, { reintentar: cargar, vaciarAntes: true });
    }
  }

  function montar() {
    vaciar(zona);
    const errores085 = pares.filter((x) => !x.misma && x.coseno >= 0.85).length;
    const vista = h('div', { class: 'oculto' });
    prediccion(zona, {
      pregunta: 'Un umbral de **0.85** suena exigente («85 % de parecido»). De las **10 preguntas que piden otra cosa**, ¿cuántas recibirían una respuesta equivocada de la caché?',
      opciones: ['Ninguna: 0.85 es muy alto', '1 o 2', '3 o más'],
      correcta: errores085 === 0 ? 0 : errores085 <= 2 ? 1 : 2,
      alRevelar: async () => { umbral = 0.85; vista.classList.remove('oculto'); repintar(); return errores085; },
      explicacion: () => `Con 0.85, **${errores085} de 10** preguntas distintas reciben la respuesta guardada de otra. Las más peligrosas no son las de otro producto («latte» / «moka»: ${fijo(pares.find((x) => x.nueva.includes('moka')).coseno)}) sino las que repiten casi todas las palabras y cambian **un detalle**: una cantidad, un día, un tiempo verbal. Mueve el umbral abajo.`,
    });
    zona.append(vista);

    // controles
    const ctrl = h('div', { class: 'sim-cache-ctrl' });
    const seg = segmentado(ctrl, UMBRALES.map((u) => ({ valor: u, texto: fijo(u, 2) })), { valor: umbral, etiqueta: 'Umbral', alCambiar: (v) => { umbral = v; desl.poner(v); repintar(); } });
    const desl = deslizador(ctrl, { etiqueta: 'umbral de la caché', min: 0.7, max: 1, paso: 0.005, valor: umbral, formato: (v) => fijo(v, 3), alCambiar: (v) => { umbral = v; seg.poner(UMBRALES.includes(v) ? v : null); repintar(); } });
    const contadores = h('div', { class: 'sim-cache-cont' });
    const tira = h('div');
    const zonaAMD = h('div');
    const zonaTabla = h('div');
    vista.append(ctrl, contadores, tira,
      leyenda(null, [
        { color: COLORES.top, etiqueta: 'paráfrasis: misma respuesta' },
        { color: COLORES.error, etiqueta: 'pide otra cosa: respuesta distinta' },
        { color: COLORES.texto, etiqueta: 'umbral', forma: 'linea' },
      ]),
      lectura('a la derecha de la línea, la caché responde con lo guardado · punto relleno = se sirvió · haz clic en un punto para ver el antes y el después'),
      zonaAMD, zonaTabla, formularioPropio());

    function repintar() {
      desl.poner(umbral);
      seg.poner(UMBRALES.includes(umbral) ? umbral : null);
      const res = pares.map((x) => resultado(x, umbral));
      const cuenta = (k) => res.filter((x) => x.clave === k).length;
      const nMisma = pares.filter((x) => x.misma).length;
      const nDist = pares.length - nMisma;
      vaciar(contadores).append(
        h('div', { class: 'sim-cache-num vr' }, h('b', {}, `${cuenta('acierto')}/${nMisma}`), h('span', {}, 'paráfrasis servidas desde la caché')),
        h('div', { class: 'sim-cache-num vn' }, h('b', {}, `${cuenta('error')}/${nDist}`), h('span', {}, 'respuestas equivocadas servidas')),
        h('div', { class: 'sim-cache-num' }, h('b', {}, `${cuenta('perdida')}`), h('span', {}, 'paráfrasis que vuelven a buscar (solo cuesta tiempo)')));
      pintarTira(res);
      pintarAMD();
      pintarTabla(res);
    }

    function pintarTira(res) {
      const W = 640;
      const Hh = 132;
      const x0 = 0.55;
      const x = (v) => 24 + ((Math.max(x0, v) - x0) / (1 - x0)) * (W - 48);
      const svg = h('svg:svg', { viewBox: `0 0 ${W} ${Hh}`, class: 'sim-cache-tira', role: 'img', 'aria-label': `Parejas de preguntas según su coseno; umbral ${fijo(umbral, 3)}` });
      svg.append(h('svg:rect', { x: x(umbral), y: 8, width: Math.max(0, W - 24 - x(umbral)), height: Hh - 36, fill: alfa(COLORES.texto, 0.05) }));
      svg.append(h('svg:text', { x: W - 26, y: 20, 'text-anchor': 'end', 'font-size': 10.5, fill: COLORES.texto2 }, 'zona de caché →'));
      svg.append(h('svg:text', { x: 26, y: 38, 'font-size': 10.5, fill: COLORES.top }, 'misma respuesta'));
      svg.append(h('svg:text', { x: 26, y: 84, 'font-size': 10.5, fill: COLORES.error }, 'respuesta distinta'));
      [0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.98, 1].forEach((v) => {
        svg.append(h('svg:line', { x1: x(v), y1: Hh - 28, x2: x(v), y2: Hh - 24, stroke: COLORES.texto3 }));
        svg.append(h('svg:text', { x: x(v), y: Hh - 12, 'text-anchor': 'middle', 'font-size': 10, fill: UMBRALES.includes(v) ? COLORES.texto : COLORES.texto2 }, fijo(v, 2)));
      });
      svg.append(h('svg:line', { x1: 24, y1: Hh - 28, x2: W - 24, y2: Hh - 28, stroke: COLORES.borde2 }));
      // puntos: carriles alternos para que no se tapen
      const usados = { true: [], false: [] };
      pares.forEach((par, i) => {
        const cx = x(par.coseno);
        const lista = usados[par.misma];
        let fila = 0;
        while (lista.some(([px, pf]) => pf === fila && Math.abs(px - cx) < 13)) fila += 1;
        lista.push([cx, fila]);
        const cy = (par.misma ? 50 : 96) - fila * 12;
        const color = par.misma ? COLORES.top : COLORES.error;
        const servido = par.coseno >= umbral;
        const g = h('svg:g', { class: `sim-cache-pt ${i === seleccion ? 'sel' : ''}`, tabindex: 0, role: 'button', 'aria-label': `${par.guardada} → ${par.nueva}: ${fijo(par.coseno)} (${res[i].texto})` },
          h('svg:circle', { cx, cy, r: i === seleccion ? 7 : 5.5, fill: servido ? color : 'transparent', stroke: color, 'stroke-width': 2 }),
          h('svg:title', {}, `«${par.guardada}» → «${par.nueva}»: ${fijo(par.coseno)}`));
        const elegir = () => { seleccion = i; repintar(); };
        g.addEventListener('click', elegir);
        g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); elegir(); } });
        svg.append(g);
      });
      svg.append(h('svg:line', { x1: x(umbral), y1: 6, x2: x(umbral), y2: Hh - 26, stroke: COLORES.texto, 'stroke-width': 2 }));
      svg.append(h('svg:text', { x: x(umbral) - 4, y: 14, 'text-anchor': 'end', 'font-size': 11, 'font-weight': 700, fill: COLORES.texto }, `umbral ${fijo(umbral, 3)}`));
      vaciar(tira).append(svg);
    }

    function pintarAMD() {
      const par = pares[seleccion];
      const res = resultado(par, umbral);
      vaciar(zonaAMD);
      const fases = antesMedioDespues(zonaAMD, {});
      fases.antes.append(
        h('div', { class: 'etiqueta' }, 'llega la pregunta'), h('div', { class: 'sim-cache-preg vb' }, `«${par.nueva}»`),
        h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, 'en la caché hay'), h('div', {}, `«${par.guardada}»`),
        h('div', { class: 'secundario' }, `→ «${par.respuesta}»`));
      fases.medio.append(conGlosario(`[[bge-m3]] convierte la pregunta nueva en un vector y mide el [[coseno]] con la guardada:`),
        h('div', { class: 'mono sim-cache-comp' }, `${fijo(par.coseno)} ${par.coseno >= umbral ? '≥' : '<'} ${fijo(umbral, 3)}`),
        h('div', {}, par.coseno >= umbral ? '→ «se parece lo bastante»: se sirve lo guardado, sin buscar.' : '→ no se parece lo bastante: se hace la búsqueda y la respuesta completas (RAG).'));
      fases.despues.append(
        h('div', { class: `sim-cache-res ${res.clave}` }, h('b', { class: res.clase }, res.texto)),
        par.coseno >= umbral ? h('div', {}, 'Respuesta servida: ', h('b', {}, `«${par.respuesta}»`)) : h('div', { class: 'secundario' }, 'Se busca en los documentos y responde el LLM (más lento).'),
        par.misma ? h('div', { class: 'secundario' }, 'Esta pregunta pide lo mismo: la respuesta guardada es correcta.') : h('div', {}, 'Lo correcto sería: ', h('b', { class: 'vr' }, `«${par.correcta}»`)));
    }

    function pintarTabla(res) {
      const t = h('table', { class: 'tabla sim-cache-tabla' },
        h('thead', {}, h('tr', {}, h('th', {}, 'guardada'), h('th', {}, 'nueva'), h('th', { class: 'num' }, 'coseno'), h('th', {}, '¿misma respuesta?'), h('th', {}, `con umbral ${fijo(umbral, 3)}`))),
        h('tbody', {}, pares.map((par, i) => i).sort((a, b) => pares[b].coseno - pares[a].coseno).map((i) => {
          const par = pares[i];
          return h('tr', { class: i === seleccion ? 'sel' : '', style: { cursor: 'pointer' }, onclick: () => { seleccion = i; repintar(); } },
            h('td', {}, par.guardada), h('td', {}, par.nueva), h('td', { class: 'num mono' }, fijo(par.coseno)),
            h('td', {}, par.misma ? sp('vr', 'sí') : sp('vn', 'no')), h('td', {}, sp(res[i].clase, res[i].texto)));
        })));
      vaciar(zonaTabla).append(h('div', { class: 'tabla-envoltura', style: { maxHeight: '320px' } }, t));
    }

    function formularioPropio() {
      const g = h('input', { type: 'text', maxlength: 200, placeholder: 'pregunta guardada', 'aria-label': 'Pregunta guardada' });
      const n = h('input', { type: 'text', maxlength: 200, placeholder: 'pregunta nueva', 'aria-label': 'Pregunta nueva' });
      const misma = h('select', { 'aria-label': '¿Debería dar la misma respuesta?' }, h('option', { value: 'si' }, 'misma respuesta'), h('option', { value: 'no' }, 'respuesta distinta'));
      const btn = h('button', { class: 'btn btn-chico btn-consulta', type: 'button' }, '+ Añadir y medir');
      btn.onclick = async () => {
        if (!g.value.trim() || !n.value.trim()) { toast('Escribe las dos preguntas.', { tipo: 'aviso' }); return; }
        btn.disabled = true;
        try {
          const r = await post('/api/similitud/pares', { pares: [{ a: g.value.trim(), b: n.value.trim() }] }, { senal: ctx.senal });
          const esMisma = misma.value === 'si';
          pares.push({ guardada: g.value.trim(), nueva: n.value.trim(), respuesta: '(tu respuesta guardada)', correcta: '(otra respuesta)', misma: esMisma, coseno: r.pares[0].coseno });
          seleccion = pares.length - 1;
          repintar();
          toast(`Coseno ${fijo(r.pares[0].coseno)} · añadida a la lista.`, { tipo: 'ok' });
        } catch (e) {
          if (e?.name !== 'AbortError') toast(e.message || 'No pude medir la pareja.', { tipo: 'error' });
        } finally { btn.disabled = false; }
      };
      return h('div', { class: 'sim-cache-propia' }, h('div', { class: 'etiqueta' }, 'Prueba tu pareja'), h('div', { class: 'sim-cache-form' }, g, n, misma, btn));
    }
    repintar();
  }
  cargar();

  // 🔎 Profundizar
  p.cuerpo.append(profundizar('caché exacta, invalidar y lo que ahorras', (cuerpo) => {
    cuerpo.append(
      h('p', {}, conGlosario('**Caché exacta.** La clave es el texto de la pregunta (en minúsculas y sin espacios de más). Solo acierta con preguntas **idénticas**, así que nunca responde otra pregunta… pero acierta poco. La semántica acierta mucho más y se puede equivocar, como has visto: por eso su [[umbral-de-score|umbral]] se calibra con parejas reales como estas, **por modelo** (cada modelo tiene su escala).')),
      h('p', {}, conGlosario('**Invalidar.** Si mañana el latte sube de $3.000 a $3.200 en `menu.md` y reindexas, la caché **seguirá respondiendo «$3.000»**: guardó la respuesta, no el documento. Soluciones: guardar con cada respuesta qué documentos usó y borrarla cuando esos documentos cambian, ponerle caducidad (TTL) o vaciar la caché en cada reindexado.')),
      h('p', {}, conGlosario(`**Lo que ahorras.** Consultar la caché cuesta un [[embedding]] de la pregunta (aquí, unos **${msPorPregunta ? fijo(msPorPregunta, 1) : '—'} ms** por pregunta, medido al cargar este panel) y una comparación de cosenos (microsegundos). Una respuesta [[rag|RAG]] completa además busca y genera texto con el [[llm]]: mide su tiempo en la estación RAG. Otra caché más segura es la de **embeddings**: guardar el vector de cada texto ya convertido para no volver a llamar al modelo; esa nunca da una respuesta equivocada.`)),
      h('p', { class: 'secundario' }, conGlosario(separacion())));
    function separacion() {
      if (!pares.length) return 'Abre esto después de que carguen las parejas para ver si existe un umbral perfecto.';
      const minPar = Math.min(...pares.filter((x) => x.misma).map((x) => x.coseno));
      const maxEng = Math.max(...pares.filter((x) => !x.misma).map((x) => x.coseno));
      return (minPar < maxEng
        ? `Con estas parejas **no existe un umbral perfecto**: la paráfrasis menos parecida da ${fijo(minPar)} y la pregunta engañosa más parecida ${fijo(maxEng)}. Cualquier umbral sacrifica aciertos o deja pasar errores.`
        : `Con estas parejas sí hay un hueco entre ${fijo(maxEng)} (engañosa más alta) y ${fijo(minPar)} (paráfrasis más baja), pero con preguntas nuevas puede cerrarse.`)
        + ' En producción se combina con reglas (no usar la caché si cambian números, fechas o nombres de producto) o con un [[reranking|reranker]] que confirme.';
    }
  }));
  return p;
}
