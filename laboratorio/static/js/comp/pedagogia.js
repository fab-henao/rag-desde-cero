/**
 * comp/pedagogia.js — piezas del patrón pedagógico: tuberia, prediccion, experimento,
 * antesDespues, antesMedioDespues y animadorPasos. Úsalas desde js/componentes.js.
 */
import { COLORES, aNodo, esperar, h, vaciar } from './base.js';

// ------------------------------------------------------------------ tubería (pipeline)
/**
 * Diagrama de pipeline: nodos conectados por flechas con partículas que viajan hacia el paso activo.
 * Cada nodo es clicable y muestra su explicación debajo.
 * @param {HTMLElement} contenedor
 * @param {{id:string, titulo:string, detalle?:string|Node, color?:string, icono?:string}[]} pasos
 *   color: p. ej. 'var(--c-llm)' o COLORES.llm (el color del paso activo y sus partículas)
 * @param {{alClicPaso?:(id:string)=>void, mostrarDetalle?:boolean}} [op]
 * @returns {{el:HTMLElement, activar:(id:string)=>void, completar:(id:string, resumen?:string)=>void,
 *            error:(id:string, mensaje?:string)=>void, omitir:(id:string, resumen?:string)=>void,
 *            ponerDetalle:(id:string, contenido:string|Node)=>void, seleccionar:(id:string)=>void, reiniciar:()=>void}}
 * @example
 *   const t = tuberia(p.cuerpo, [
 *     { id: 'embed', titulo: 'Embedding', detalle: 'Tu pregunta se convierte en un [[vector]].', color: COLORES.vector },
 *     { id: 'busqueda', titulo: 'Búsqueda', color: COLORES.top },
 *     { id: 'llm', titulo: 'LLM', color: COLORES.llm },
 *   ]);
 *   t.activar('embed'); ... t.completar('embed', '12 ms');
 */
export function tuberia(contenedor, pasos, op = {}) {
  const o = { mostrarDetalle: true, ...op };
  const fila = h('div', { class: 'tuberia', role: 'list' });
  const detalle = h('div', { class: 'tub-detalle oculto', 'aria-live': 'polite' });
  const el = h('div', {}, fila, detalle);
  contenedor.append(el);
  const nodos = new Map();
  const conectores = new Map();
  const extras = new Map();
  let seleccionado = null;

  pasos.forEach((p, i) => {
    if (i > 0) {
      const c = h('div', { class: 'tub-conector', 'aria-hidden': 'true', style: { '--color-paso': p.color || COLORES.vector } },
        h('span', { class: 'particula' }), h('span', { class: 'particula' }), h('span', { class: 'particula' }));
      c.style.setProperty('--color-paso', p.color || COLORES.vector);
      fila.append(c);
      conectores.set(p.id, c);
    }
    const resumen = h('span', { class: 'tub-resumen' }, '');
    const icono = h('span', { class: 'tub-icono' }, p.icono || '○');
    const nodo = h('button', {
      class: 'tub-nodo', type: 'button', role: 'listitem', 'aria-label': `Paso ${i + 1}: ${p.titulo}`,
      onclick: () => { seleccionar(p.id); o.alClicPaso?.(p.id); },
    }, icono, h('span', { class: 'tub-num' }, `PASO ${i + 1}`), h('span', { class: 'tub-titulo' }, p.titulo), resumen);
    nodo.style.setProperty('--color-paso', p.color || COLORES.vector);
    nodo._resumen = resumen;
    nodo._icono = icono;
    nodo._iconoBase = p.icono || '○';
    fila.append(nodo);
    nodos.set(p.id, nodo);
  });

  function estado(id, clase) {
    const n = nodos.get(id);
    if (!n) return null;
    n.classList.remove('activo', 'completo', 'error', 'omitido');
    if (clase) n.classList.add(clase);
    return n;
  }
  function seleccionar(id) {
    if (!o.mostrarDetalle) return;
    const p = pasos.find((x) => x.id === id);
    if (!p) return;
    if (seleccionado === id && !detalle.classList.contains('oculto')) {
      detalle.classList.add('oculto');
      nodos.get(id)?.classList.remove('seleccionado');
      seleccionado = null;
      return;
    }
    seleccionado = id;
    nodos.forEach((n, k) => n.classList.toggle('seleccionado', k === id));
    vaciar(detalle).classList.remove('oculto');
    detalle.style.setProperty('--color-paso', p.color || COLORES.vector);
    detalle.append(h('h4', { style: { color: p.color || COLORES.vector } }, p.titulo));
    if (p.detalle) detalle.append(h('div', {}, aNodo(p.detalle)));
    if (extras.has(id)) detalle.append(h('div', { style: { marginTop: '8px' } }, aNodo(extras.get(id))));
  }

  return {
    el,
    activar(id) {
      const n = estado(id, 'activo');
      if (!n) return;
      n._icono.textContent = '●';
      conectores.get(id)?.classList.add('fluye');
      conectores.get(id)?.classList.remove('completo');
    },
    completar(id, resumen) {
      const n = estado(id, 'completo');
      if (!n) return;
      n._icono.textContent = '✔';
      if (resumen !== undefined) n._resumen.textContent = resumen;
      const c = conectores.get(id);
      c?.classList.remove('fluye');
      c?.classList.add('completo');
    },
    error(id, mensaje) {
      const n = estado(id, 'error');
      if (!n) return;
      n._icono.textContent = '✖';
      if (mensaje) n._resumen.textContent = mensaje;
      conectores.get(id)?.classList.remove('fluye');
    },
    omitir(id, resumen = 'omitido') {
      const n = estado(id, 'omitido');
      if (!n) return;
      n._icono.textContent = '–';
      n._resumen.textContent = resumen;
      conectores.get(id)?.classList.remove('fluye', 'completo');
    },
    ponerDetalle(id, contenido) {
      extras.set(id, contenido);
      if (seleccionado === id) { seleccionado = null; seleccionar(id); }
    },
    seleccionar,
    reiniciar() {
      nodos.forEach((n) => {
        n.classList.remove('activo', 'completo', 'error', 'omitido', 'seleccionado');
        n._icono.textContent = n._iconoBase;
        n._resumen.textContent = '';
      });
      conectores.forEach((c) => c.classList.remove('fluye', 'completo'));
      extras.clear();
      detalle.classList.add('oculto');
      seleccionado = null;
    },
  };
}

// ------------------------------------------------------------------ predicción
/**
 * Widget "¿Qué crees que pasará?": eliges una opción, se ejecuta el experimento (alRevelar)
 * y luego ves si acertaste y por qué.
 * @param {HTMLElement} contenedor
 * @param {{pregunta:string, opciones:string[], correcta:number|number[],
 *          explicacion:string|Node|((eleccion:number, acierto:boolean, resultado:any)=>string|Node),
 *          alRevelar?:(eleccion:number, acierto:boolean)=>any|Promise<any>, titulo?:string}} op
 * @returns {{el:HTMLElement, reiniciar:()=>void}}
 * @example
 *   prediccion(p.cuerpo, {
 *     pregunta: 'Si cambias "perro" por "can", ¿qué pasa con el coseno?',
 *     opciones: ['Baja mucho', 'Casi no cambia', 'Sube a 1 exacto'], correcta: 1,
 *     explicacion: 'Son sinónimos: el [[embedding]] captura el significado, no las letras.',
 *     alRevelar: async () => { await compararFrases('perro', 'can'); },
 *   });
 */
export function prediccion(contenedor, op) {
  const correctas = Array.isArray(op.correcta) ? op.correcta : [op.correcta];
  const el = h('div', { class: 'prediccion' });
  contenedor.append(el);
  function montar() {
    vaciar(el);
    el.append(h('div', { class: 'prediccion-cab' }, op.titulo || '¿Qué crees que pasará?'));
    el.append(h('div', { class: 'prediccion-pregunta' }, aNodo(op.pregunta)));
    const botones = op.opciones.map((texto, i) => h('button', {
      class: 'prediccion-opcion', type: 'button',
      onclick: () => revelar(i),
    }, h('span', { class: 'letra' }, String.fromCharCode(65 + i)), h('span', {}, aNodo(texto)), h('span', { class: 'marca-res' })));
    const zona = h('div', { class: 'prediccion-opciones' }, botones);
    el.append(zona);
    async function revelar(i) {
      botones.forEach((b) => { b.disabled = true; });
      botones[i].classList.add('elegida');
      const acierto = correctas.includes(i);
      const espera = h('div', { class: 'cargando', style: { padding: '8px 0 0' } }, h('span', { class: 'girador' }), 'Comprobando en vivo…');
      el.append(espera);
      let resultado;
      try { resultado = await op.alRevelar?.(i, acierto); } catch (e) { resultado = e; }
      espera.remove();
      botones.forEach((b, j) => {
        if (correctas.includes(j)) { b.classList.add('correcta'); b.querySelector('.marca-res').textContent = '✔'; }
        else if (j === i) { b.classList.add('incorrecta'); b.querySelector('.marca-res').textContent = '✖'; }
      });
      const texto = typeof op.explicacion === 'function' ? op.explicacion(i, acierto, resultado) : op.explicacion;
      el.append(h('div', { class: `prediccion-explicacion ${acierto ? '' : 'fallo'}` },
        h('div', { class: 'veredicto', style: { color: acierto ? COLORES.top : COLORES.consulta } },
          acierto ? '✔ ¡Acertaste! Por qué pasa:' : '✖ No era esa. Por qué pasa:'),
        aNodo(texto),
        h('div', { style: { marginTop: '8px' } }, h('button', { class: 'btn btn-chico btn-fantasma', onclick: montar }, '↻ Volver a intentarlo'))));
    }
  }
  montar();
  return { el, reiniciar: montar };
}

/**
 * Bloque "SI HACES ESTO → PASA ESTO" con predicción primero y zona de resultado.
 * @param {HTMLElement} contenedor
 * @param {{siHaces:string, pregunta?:string, opciones:string[], correcta:number|number[],
 *          explicacion:any, ejecutar:(resultado:HTMLElement)=>any|Promise<any>}} op
 *   ejecutar recibe un contenedor vacío donde pintar el resultado ("así se ve después").
 * @returns {{el:HTMLElement, resultado:HTMLElement, reiniciar:()=>void}}
 */
export function experimento(contenedor, op) {
  const resultado = h('div', { class: 'experimento-resultado' });
  const el = h('div', { class: 'experimento' },
    h('div', { class: 'experimento-titulo' }, h('span', { class: 'si' }, 'SI HACES ESTO'), ' → ', h('span', { class: 'pasa' }, 'PASA ESTO')),
    h('div', {}, aNodo(op.siHaces)));
  contenedor.append(el);
  const pred = prediccion(el, {
    pregunta: op.pregunta || '¿Qué crees que pasará?',
    opciones: op.opciones,
    correcta: op.correcta,
    explicacion: op.explicacion,
    alRevelar: async () => { vaciar(resultado); return op.ejecutar(resultado); },
  });
  el.append(resultado);
  return { el, resultado, reiniciar: () => { vaciar(resultado); pred.reiniciar(); } };
}

// ------------------------------------------------------------------ antes / después
/**
 * Comparador ANTES/DESPUÉS lado a lado; el deslizador (o arrastrar el divisor) reparte el ancho entre los dos lados.
 * 'LADO A LADO' fija 50/50.
 * @param {HTMLElement} contenedor
 * @param {{antes:string|Node, despues:string|Node, etiquetas?:[string, string], posicion?:number, modo?:'deslizador'|'lado'}} op
 * @returns {{el:HTMLElement, ponerPosicion:(pct:number)=>void, ponerContenido:(antes:any, despues:any)=>void, ponerModo:(m:'deslizador'|'lado')=>void}}
 * @example antesDespues(p.cuerpo, { antes: 'Sin RAG: inventa', despues: 'Con RAG: cita [1]', etiquetas: ['SIN RAG', 'CON RAG'] })
 */
export function antesDespues(contenedor, op) {
  const etq = op.etiquetas || ['ANTES', 'DESPUÉS'];
  const ladoA = h('div', { class: 'lado lado-antes' });
  const ladoD = h('div', { class: 'lado lado-despues' });
  const divisor = h('div', { class: 'comparador-divisor' });
  const escena = h('div', { class: 'comparador-escena' }, ladoA, ladoD, divisor);
  const rango = h('input', { type: 'range', min: 0, max: 100, value: op.posicion ?? 50, 'aria-label': `Deslizar entre ${etq[0]} y ${etq[1]}` });
  const btnModo = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button' }, 'LADO A LADO');
  const el = h('div', { class: 'comparador' },
    h('div', { class: 'comparador-etqs' }, h('span', { style: { color: COLORES.texto2 } }, `◀ ${etq[0]}`), btnModo, h('span', { style: { color: COLORES.top } }, `${etq[1]} ▶`)),
    escena, rango);
  contenedor.append(el);
  function ponerPosicion(pct) {
    const v = Math.max(0, Math.min(100, pct));
    escena.style.setProperty('--pos', `${v}%`);
    rango.value = v;
  }
  function ponerContenido(antes, despues) {
    vaciar(ladoA).append(h('div', { class: 'lado-int' }, aNodo(antes)));
    vaciar(ladoD).append(h('div', { class: 'lado-int' }, aNodo(despues)));
  }
  function ponerModo(m) {
    el.classList.toggle('lado-a-lado', m === 'lado');
    rango.classList.toggle('oculto', m === 'lado');
    btnModo.textContent = m === 'lado' ? 'DESLIZADOR' : 'LADO A LADO';
  }
  rango.addEventListener('input', () => ponerPosicion(+rango.value));
  btnModo.onclick = () => ponerModo(el.classList.contains('lado-a-lado') ? 'deslizador' : 'lado');
  let arrastrando = false;
  const mover = (e) => {
    const r = escena.getBoundingClientRect();
    ponerPosicion(((e.clientX - r.left) / r.width) * 100);
  };
  escena.addEventListener('pointerdown', (e) => {
    if (el.classList.contains('lado-a-lado')) return;
    arrastrando = true; escena.setPointerCapture(e.pointerId); mover(e);
  });
  escena.addEventListener('pointermove', (e) => { if (arrastrando) mover(e); });
  escena.addEventListener('pointerup', () => { arrastrando = false; });
  ponerContenido(op.antes, op.despues);
  ponerPosicion(op.posicion ?? 50);
  ponerModo(op.modo || 'deslizador');
  return { el, ponerPosicion, ponerContenido, ponerModo };
}

/**
 * Tres columnas 1 · ANTES → 2 · LO DEL MEDIO → 3 · DESPUÉS (el patrón de todas las estaciones).
 * @param {HTMLElement} contenedor
 * @param {{antes?:string|Node, medio?:string|Node, despues?:string|Node, etiquetas?:[string, string, string]}} [op]
 * @returns {{el:HTMLElement, antes:HTMLElement, medio:HTMLElement, despues:HTMLElement}}
 *   antes/medio/despues son los contenedores donde pintar cada fase.
 */
export function antesMedioDespues(contenedor, op = {}) {
  const etq = op.etiquetas || ['ANTES', 'LO DEL MEDIO', 'DESPUÉS'];
  const caja = (n, t, contenido) => {
    const cuerpo = h('div', {}, contenido !== undefined ? aNodo(contenido) : null);
    const el = h('div', { class: 'tiempo' }, h('span', { class: 'tiempo-etq' }, h('b', {}, `${n} · `), t), cuerpo);
    el.cuerpo = cuerpo;
    return el;
  };
  const a = caja(1, etq[0], op.antes);
  const m = caja(2, etq[1], op.medio);
  const d = caja(3, etq[2], op.despues);
  const el = h('div', { class: 'tres-tiempos' }, a, h('div', { class: 'tiempo-flecha', 'aria-hidden': 'true' }, '→'), m,
    h('div', { class: 'tiempo-flecha', 'aria-hidden': 'true' }, '→'), d);
  contenedor.append(el);
  return { el, antes: a.cuerpo, medio: m.cuerpo, despues: d.cuerpo };
}

// ------------------------------------------------------------------ animador de pasos
/**
 * Reproductor de pasos con ⏯ (reproducir/pausar), ⟲ (repetir), ⏭ (paso siguiente) y velocidad 0.5× / 1× / 2×.
 * Cada paso tiene un título, una explicación (se muestra al llegar) y una función ejecutar() que deja la
 * escena como corresponde a ese paso. Al hacer clic en un paso se salta a él.
 * IMPORTANTE: ejecutar debe ser idempotente (poder llamarse fuera de orden), porque el alumno puede saltar.
 * @param {HTMLElement} contenedor
 * @param {{pasos:{titulo:string, explicacion?:string|Node, ejecutar?:(c:{velocidad:number, indice:number, senal:AbortSignal})=>any, duracion?:number}[],
 *          autoReproducir?:boolean, alTerminar?:()=>void, alReiniciar?:()=>void, alCambiar?:(i:number)=>void}} op
 * @returns {{el:HTMLElement, reproducir:()=>Promise<void>, pausar:()=>void, siguiente:()=>Promise<void>, irA:(i:number)=>Promise<void>,
 *            reiniciar:()=>void, indice:()=>number, velocidad:()=>number, destruir:()=>void}}
 * @example
 *   const anim = animadorPasos(p.cuerpo, { pasos: [
 *     { titulo: 'Tokenizar', explicacion: 'Partimos el texto en [[token|tokens]].', ejecutar: () => mostrarTokens() },
 *     { titulo: 'Vector', explicacion: 'El modelo devuelve 1024 números.', ejecutar: ({ velocidad }) => mostrarVector(velocidad) },
 *   ]});
 *   anim.reproducir();
 */
export function animadorPasos(contenedor, op) {
  const pasos = op.pasos || [];
  let indice = -1;
  let velocidad = 1;
  let reproduciendo = false;
  let control = new AbortController();

  const btnPlay = h('button', { class: 'btn btn-icono', type: 'button', title: 'Reproducir / pausar', 'aria-label': 'Reproducir o pausar' }, '⏯');
  const btnRepetir = h('button', { class: 'btn btn-icono', type: 'button', title: 'Repetir desde el principio', 'aria-label': 'Repetir' }, '⟲');
  const btnSig = h('button', { class: 'btn btn-icono', type: 'button', title: 'Paso siguiente', 'aria-label': 'Paso siguiente' }, '⏭');
  const velBtns = [0.5, 1, 2].map((v) => h('button', {
    type: 'button', 'aria-pressed': String(v === 1),
    onclick: () => { velocidad = v; velBtns.forEach((b, i) => b.setAttribute('aria-pressed', String([0.5, 1, 2][i] === v))); },
  }, `${v}×`));
  const estado = h('span', { class: 'etiqueta', style: { marginLeft: 'auto' } }, '');
  const chips = pasos.map((p, i) => h('button', {
    class: 'animador-paso', type: 'button',
    onclick: () => { pausar(); irA(i); },
  }, `${i + 1}. ${p.titulo}`));
  const explicacion = h('div', { class: 'animador-explicacion', 'aria-live': 'polite' }, 'Pulsa ⏯ para ver los pasos uno a uno, o haz clic en cualquier paso.');
  const el = h('div', { class: 'animador' },
    h('div', { class: 'animador-controles' }, btnPlay, btnRepetir, btnSig,
      h('span', { class: 'etiqueta', style: { marginLeft: '8px' } }, 'velocidad'),
      h('div', { class: 'segmentado', role: 'group', 'aria-label': 'Velocidad' }, velBtns), estado),
    h('div', { class: 'animador-pasos' }, chips),
    explicacion);
  contenedor.append(el);

  function pintar() {
    chips.forEach((c, i) => {
      c.classList.toggle('actual', i === indice);
      c.classList.toggle('hecho', i < indice);
    });
    estado.textContent = reproduciendo ? '● REPRODUCIENDO' : indice >= 0 ? `PASO ${indice + 1} DE ${pasos.length}` : '';
    estado.style.color = reproduciendo ? COLORES.vector : '';
    if (indice >= 0) {
      const p = pasos[indice];
      vaciar(explicacion).append(h('b', { class: 'paso-n' }, `PASO ${indice + 1} · ${p.titulo.toUpperCase()}`), aNodo(p.explicacion || ''));
    }
  }

  async function irA(i) {
    if (i < 0 || i >= pasos.length) return;
    indice = i;
    pintar();
    op.alCambiar?.(i);
    try {
      await pasos[i].ejecutar?.({ velocidad, indice: i, senal: control.signal });
    } catch (e) {
      if (e?.name !== 'AbortError') console.error(e);
    }
  }

  async function reproducir() {
    if (reproduciendo) return;
    if (indice >= pasos.length - 1) { indice = -1; op.alReiniciar?.(); }
    control = new AbortController();
    const senal = control.signal;
    reproduciendo = true;
    pintar();
    try {
      while (reproduciendo && indice < pasos.length - 1) {
        await irA(indice + 1);
        if (!reproduciendo) break;
        await esperar((pasos[indice].duracion ?? 1400) / velocidad, senal);
      }
      if (reproduciendo && indice >= pasos.length - 1) op.alTerminar?.();
    } catch (e) {
      if (e?.name !== 'AbortError') console.error(e);
    }
    reproduciendo = false;
    pintar();
  }

  function pausar() {
    reproduciendo = false;
    control.abort();
    control = new AbortController();
    pintar();
  }

  function reiniciar() {
    pausar();
    indice = -1;
    op.alReiniciar?.();
    pintar();
    vaciar(explicacion).append('Pulsa ⏯ para ver los pasos uno a uno, o haz clic en cualquier paso.');
  }

  btnPlay.onclick = () => (reproduciendo ? pausar() : reproducir());
  btnRepetir.onclick = () => { reiniciar(); reproducir(); };
  btnSig.onclick = () => { pausar(); irA(indice + 1); };
  pintar();
  if (op.autoReproducir) reproducir();

  return {
    el, reproducir, pausar, irA, reiniciar,
    siguiente: () => { pausar(); return irA(indice + 1); },
    indice: () => indice,
    velocidad: () => velocidad,
    destruir: () => { pausar(); el.remove(); },
  };
}
