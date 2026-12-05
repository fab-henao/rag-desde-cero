/**
 * Práctica en el navegador para la estación #progreso: quiz, examen, diagnóstico y repaso.
 * Usa /api/practica/iniciar · /responder · /terminar (mismas reglas y mismo progreso.json que `uv run curso`).
 *
 *   montarPractica(contenedor, app, params)
 *     app = { ctx, datos(), recargar(), irA(vista, params), ambito }   (ver progreso.js)
 */
import { post } from '../../api.js';
import { COLORES, barras, chip, conGlosario, h, lectura, markdown, mostrarError, panel, toast, vaciar } from '../../componentes.js';
import { colorNivel, legible, pct, termometro } from './graficos.js';

/** Práctica en curso: sobrevive a cambiar de pestaña dentro de la estación (y a salir y volver). */
let sesion = null;

export const hayPracticaEnCurso = () => !!(sesion && !sesion.resultado);
export function olvidarPractica() { sesion = null; }

const LETRAS = 'ABCDEFGH';
const TIPOS_TEXTO = {
  opcion_multiple: 'Elige UNA respuesta',
  verdadero_falso: '¿Verdadero o falso?',
  multiple_respuesta: 'Marca TODAS las correctas (puede haber varias)',
  numerica: 'Escribe un número',
  ordenar: 'Ordena arrastrando (o con las flechas ↑ ↓)',
  completar: 'Escribe la palabra que falta',
};

function barajar(lista) {
  const a = [...lista];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Primera línea de una pregunta, sin marcas de markdown (para listas y resúmenes). */
export function lineaPlana(texto, max = 140) {
  const t = String(texto || '').split('\n').find((l) => l.trim()) || '';
  const limpio = t.replace(/\*\*|__|`/g, '').replace(/\[\[([^\]|]+)\|?([^\]]*)\]\]/g, (_, a, b) => b || a).trim();
  return limpio.length > max ? `${limpio.slice(0, max - 1)}…` : limpio;
}

// ------------------------------------------------------------------ definición de los modos
function modos(app) {
  const d = app.datos();
  const nDiag = d?.diagnostico?.n_preguntas ?? 0;
  const nRepaso = d?.repaso?.filter((r) => r.existe).length ?? 0;
  return {
    quiz: {
      icono: '✎', nombre: 'Quiz', acento: 'vector',
      resumen: '8 preguntas de práctica con corrección al instante.',
      chips: ['corrección inmediata', '8 preguntas', 'tu mejor quiz = 15 % de la nota'],
      pasos: [
        'Se eligen 8 preguntas de quiz del nivel, **repartidas entre todos sus temas**.',
        'Respondes una a una. Al pulsar **Comprobar** ves si acertaste y **por qué**.',
        'Tu nota se guarda en progreso.json (tu mejor quiz cuenta 15 % de la nota del nivel). Lo que falles pasa a tu **cola de repaso**.',
      ],
      conNivel: true,
    },
    examen: {
      icono: '⧗', nombre: 'Examen', acento: 'consulta',
      resumen: 'Sin ayudas ni corrección hasta el final. Necesitas 90 % para aprobar.',
      chips: ['corrección al final', 'tiempo sugerido', 'aprobar = 90 %'],
      pasos: [
        'Se eligen las preguntas de examen del nivel repartidas entre los temas (**cambian en cada intento**).',
        'Respondes sin saber si aciertas. Puedes ir y volver entre preguntas; el reloj marca el **tiempo sugerido**.',
        'Al entregar ves la corrección pregunta por pregunta y por tema. Con **90 % o más** apruebas y **se desbloquea el nivel siguiente**.',
      ],
      conNivel: true,
    },
    diagnostico: {
      icono: '◎', nombre: 'Diagnóstico', acento: 'bm25',
      resumen: `${nDiag} preguntas de todos los niveles, siempre las mismas.`,
      chips: ['corrección al final', 'mismas preguntas siempre', 'no cuenta para la nota'],
      pasos: [
        `Son ${nDiag} preguntas (unas pocas de cada nivel), **siempre las mismas y en el mismo orden**.`,
        'Contesta lo que creas: al principio es normal fallar casi todo. No hay reloj.',
        'Se guarda tu dominio por nivel. Si lo repites al final del curso, el panel te muestra **ANTES vs DESPUÉS**.',
      ],
      conNivel: false,
    },
    repaso: {
      icono: '↻', nombre: 'Repaso', acento: 'top',
      resumen: nRepaso ? `${nRepaso} pregunta(s) que fallaste antes te esperan.` : 'No tienes preguntas pendientes. 👌',
      chips: ['corrección inmediata', `${nRepaso} pendientes`, 'sale al acertar 2 seguidas'],
      pasos: [
        'Se toman hasta 10 de tus preguntas falladas, **primero las que más veces fallaste**.',
        'Corrección inmediata, como en el quiz.',
        'Cada pregunta que aciertes **2 veces seguidas** sale de la cola ([[repeticion-espaciada|repaso espaciado]]). Si la vuelves a fallar, suma un fallo.',
      ],
      conNivel: false,
    },
  };
}

// ------------------------------------------------------------------ entrada
export function montarPractica(cont, app, params = {}) {
  vaciar(cont);
  if (sesion?.resultado) return pintarResultado(cont, app);
  if (sesion) return pintarSesion(cont, app);
  if (params.iniciar && params.tipo) return iniciar(cont, app, params.tipo, params.nivel !== undefined ? +params.nivel : null, params.forzar === '1');
  return pintarEleccion(cont, app, params);
}

// ------------------------------------------------------------------ 1 · elegir modo y nivel
function pintarEleccion(cont, app, params) {
  const datos = app.datos();
  const niveles = datos?.niveles || [];
  const M = modos(app);
  let tipo = M[params.tipo] ? params.tipo : 'quiz';
  let nivel = params.nivel !== undefined ? +params.nivel : (datos?.siguiente?.nivel ?? niveles[0]?.nivel ?? 0);
  let forzar = false;

  const rejilla = h('div', { class: 'rejilla' });
  cont.append(rejilla);
  const p1 = panel({
    numero: 1, titulo: 'Elige qué practicar', clase: 'col-7',
    queVes: 'Las cuatro formas de practicar del curso. Elige una, elige el nivel y pulsa Empezar.',
    ayuda: 'Es exactamente lo mismo que `uv run curso quiz 2`, `uv run curso examen 2`, `uv run curso diagnostico` y `uv run curso repaso` en la terminal: mismas preguntas, mismas reglas y el **mismo progreso.json**.',
  });
  const p2 = panel({ numero: 2, titulo: 'Cómo funciona', clase: 'col-5', queVes: 'Qué pasa ANTES, DURANTE y DESPUÉS del modo elegido.' });
  rejilla.append(p1, p2);

  const cajaModos = h('div', { class: 'pg-modos' });
  const filaNivel = h('div', { class: 'pg-fila-nivel' });
  const notaNivel = h('div', { class: 'secundario pg-nota-nivel' });
  const cajaForzar = h('label', { class: 'pg-forzar oculto' },
    h('input', { type: 'checkbox', onchange: (e) => { forzar = e.target.checked; pintar(); } }),
    ' Ya domino el tema: quiero hacer el examen aunque esté bloqueado (como ', h('code', {}, '--forzar'), ' en la terminal)');
  const btnEmpezar = h('button', { class: 'btn btn-consulta pg-btn-grande', onclick: () => iniciar(cont, app, tipo, M[tipo].conNivel ? nivel : null, forzar) });
  p1.cuerpo.append(cajaModos, h('div', { class: 'etiqueta', style: { margin: '14px 0 6px' } }, 'Nivel'), filaNivel, notaNivel, cajaForzar,
    h('div', { class: 'fila', style: { marginTop: '14px' } }, btnEmpezar));

  function pintar() {
    vaciar(cajaModos);
    for (const [clave, m] of Object.entries(M)) {
      cajaModos.append(h('button', {
        type: 'button', class: `pg-modo pg-acento-${m.acento}`, 'aria-pressed': String(clave === tipo),
        onclick: () => { tipo = clave; pintar(); },
      },
      h('span', { class: 'pg-modo-icono' }, m.icono),
      h('span', { class: 'pg-modo-nombre' }, m.nombre),
      h('span', { class: 'pg-modo-resumen' }, m.resumen),
      h('span', { class: 'pg-modo-chips' }, m.chips.map((c) => chip(c)))));
    }
    const m = M[tipo];
    vaciar(filaNivel);
    const nvSel = niveles.find((n) => n.nivel === nivel);
    if (m.conNivel) {
      for (const nv of niveles) {
        const bloqueado = tipo === 'examen' && !nv.desbloqueado && !forzar;
        const icono = nv.resumen.completo ? '🏅' : nv.desbloqueado ? '🔓' : '🔒';
        filaNivel.append(h('button', {
          type: 'button', class: 'pg-nivel-btn', 'aria-pressed': String(nv.nivel === nivel), disabled: bloqueado,
          'data-tip': `Nivel ${nv.nivel}: ${nv.titulo}${nv.desbloqueado ? '' : '\n🔒 Bloqueado: aprueba antes el examen del nivel anterior con 90 %.'}`,
          onclick: () => { nivel = nv.nivel; pintar(); },
        }, h('span', {}, icono), `N${nv.nivel}`));
      }
      notaNivel.textContent = nvSel ? `Nivel ${nvSel.nivel} · ${nvSel.titulo}` : '';
      if (tipo === 'examen' && nvSel) notaNivel.textContent += ` · ${nvSel.examen_cfg.num_preguntas} preguntas · ${nvSel.examen_cfg.minutos} min sugeridos`;
    } else {
      filaNivel.append(h('span', { class: 'secundario' }, tipo === 'diagnostico' ? 'Todos los niveles a la vez.' : 'Mezcla de todos los niveles: lo que tengas pendiente.'));
      notaNivel.textContent = '';
    }
    const bloqueadoSel = tipo === 'examen' && nvSel && !nvSel.desbloqueado;
    cajaForzar.classList.toggle('oculto', !bloqueadoSel);
    const sinRepaso = tipo === 'repaso' && !(datos?.repaso || []).some((r) => r.existe);
    btnEmpezar.disabled = (bloqueadoSel && !forzar) || sinRepaso;
    btnEmpezar.textContent = `▶ Empezar ${m.nombre.toLowerCase()}${m.conNivel ? ` del nivel ${nivel}` : ''}`;

    vaciar(p2.cuerpo);
    const etiquetas = ['1 · ANTES', '2 · DURANTE', '3 · DESPUÉS'];
    p2.cuerpo.append(h('div', { class: 'pg-como' }, m.pasos.map((t, i) => h('div', { class: 'pg-como-paso' },
      h('span', { class: 'tiempo-etq' }, h('b', {}, etiquetas[i])), h('div', {}, conGlosario(t))))));
    if (tipo === 'examen') {
      p2.cuerpo.append(h('div', { class: 'caja-aviso', style: { marginTop: '10px' } },
        h('strong', {}, '¿Por qué 90 %? '), 'Porque cada nivel se apoya en el anterior: si entras al siguiente con huecos, se notan enseguida. Si no llegas, repasa los temas en rojo y vuelve: las preguntas cambian.'));
    }
  }
  pintar();
}

// ------------------------------------------------------------------ 2 · iniciar
async function iniciar(cont, app, tipo, nivel, forzar = false) {
  vaciar(cont);
  const espera = h('div', { class: 'cargando' }, h('span', { class: 'girador' }), 'Preparando las preguntas…');
  cont.append(espera);
  try {
    const r = await post('/api/practica/iniciar', { tipo, nivel, forzar }, { senal: app.ctx.senal, silencioso: true });
    sesion = {
      ...r,
      inicio: Date.now(),
      actual: 0,
      qs: r.preguntas.map((q) => ({
        pub: q,
        // las opciones se muestran mezcladas, pero se envía siempre el índice ORIGINAL
        orden: q.opciones ? barajar(q.opciones.map((_, i) => i)) : null,
        borrador: q.tipo === 'ordenar' ? q.elementos.map((e) => e.indice) : (q.tipo === 'multiple_respuesta' ? [] : null),
        enviada: undefined,
        feedback: null,
      })),
      resultado: null,
    };
    vaciar(cont);
    pintarSesion(cont, app);
  } catch (e) {
    if (e.name === 'AbortError') return;
    vaciar(cont);
    const caja = h('div', {});
    cont.append(caja);
    mostrarError(caja, e, { reintentar: () => montarPractica(cont, app, { tipo, nivel }) });
    caja.append(h('div', { style: { marginTop: '10px' } }, h('button', { class: 'btn btn-chico', onclick: () => montarPractica(cont, app, { tipo, nivel }) }, '◀ Volver a elegir')));
  }
}

// ------------------------------------------------------------------ 3 · responder
function pintarSesion(cont, app) {
  const s = sesion;
  const inmediato = s.feedback_inmediato;
  const nombre = { quiz: 'Quiz', examen: 'Examen', diagnostico: 'Diagnóstico', repaso: 'Repaso' }[s.tipo];
  const rejilla = h('div', { class: 'rejilla' });
  cont.append(rejilla);
  const pQ = panel({
    numero: 1, titulo: `${nombre}${s.nivel !== null && s.nivel !== undefined ? ` · nivel ${s.nivel}` : ''}`, clase: 'col-8',
    acento: s.tipo === 'examen' ? 'consulta' : s.tipo === 'repaso' ? 'top' : undefined,
    queVes: inmediato
      ? 'Una pregunta cada vez. Elige tu respuesta y pulsa Comprobar: verás al instante si acertaste y por qué.'
      : 'Una pregunta cada vez, SIN corrección hasta que entregues. Puedes ir y volver con los números de la derecha.',
  });
  const pS = panel({ numero: 2, titulo: 'Tu avance', clase: 'col-4', queVes: inmediato ? 'Verde = acertada · rojo = fallada · gris = pendiente.' : 'Cian = ya respondida · gris = pendiente. Pulsa un número para ir a esa pregunta.' });
  rejilla.append(pQ, pS);
  pQ.ponerEstado('vivo');

  // ---- columna lateral
  const reloj = h('div', { class: 'pg-reloj' });
  const puntos = h('div', { class: 'pg-puntos' });
  const contador = h('div', { class: 'pg-contador mono' });
  const confirmar = h('div', {});
  const btnEntregar = h('button', { class: 'btn btn-consulta', onclick: () => entregar() }, s.tipo === 'examen' ? '✔ Entregar examen' : '✔ Terminar y ver resultado');
  const btnAbandonar = h('button', { class: 'btn btn-fantasma btn-chico', onclick: () => abandonar() }, '✕ Abandonar sin guardar');
  pS.cuerpo.append(
    s.tipo === 'examen' ? reloj : '',
    h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Preguntas'), puntos, contador,
    h('div', { class: 'pila', style: { marginTop: '12px' } }, inmediato ? null : btnEntregar, confirmar, btnAbandonar),
    h('p', { class: 'secundario', style: { fontSize: '12.5px', marginTop: '10px' } },
      s.tipo === 'examen' ? `Necesitas ${pct(s.umbral)} para aprobar: ${Math.ceil(s.umbral * s.total - 1e-9)} de ${s.total} aciertos.` : inmediato ? 'Al responder la última verás tu resultado y se guardará.' : 'Las que dejes sin responder contarán como falladas.'));

  // ---- reloj del examen (tiempo sugerido; no corta, igual que el CLI)
  if (s.tipo === 'examen' && s.minutos) {
    const tick = () => {
      const pasados = (Date.now() - s.inicio) / 1000;
      const total = s.minutos * 60;
      const quedan = total - pasados;
      const mmss = (seg) => `${String(Math.floor(Math.abs(seg) / 60)).padStart(2, '0')}:${String(Math.floor(Math.abs(seg) % 60)).padStart(2, '0')}`;
      const clase = quedan < 0 ? 'pasado' : quedan < 120 ? 'poco' : '';
      vaciar(reloj).append(
        h('div', { class: `pg-reloj-cifra ${clase}` }, quedan >= 0 ? mmss(quedan) : `+${mmss(quedan)}`),
        h('div', { class: 'pg-reloj-etq' }, quedan >= 0 ? `quedan de ${s.minutos} min sugeridos` : 'sobre el tiempo sugerido (no se corta, pero queda registrado)'),
        h('div', { class: 'progreso' }, h('div', { class: 'progreso-relleno', style: { width: `${Math.max(0, Math.min(100, (quedan / total) * 100))}%`, background: quedan < 120 ? COLORES.consulta : undefined } })));
    };
    tick();
    app.ambito.intervalo(tick, 1000);
  }

  function pintarPuntos() {
    vaciar(puntos);
    s.qs.forEach((q, i) => {
      let clase = '';
      if (q.feedback) clase = q.feedback.correcto ? 'ok' : 'mal';
      else if (q.enviada !== undefined) clase = 'respondida';
      puntos.append(h('button', {
        type: 'button', class: `pg-punto-q ${clase} ${i === s.actual ? 'actual' : ''}`,
        'aria-label': `Pregunta ${i + 1}`, 'aria-current': i === s.actual ? 'step' : null,
        onclick: () => irA(i),
      }, String(i + 1)));
    });
    const respondidas = s.qs.filter((q) => q.enviada !== undefined || q.feedback).length;
    const aciertos = s.qs.filter((q) => q.feedback?.correcto).length;
    contador.textContent = inmediato
      ? `Respondidas ${respondidas}/${s.total} · aciertos ${aciertos}`
      : `Respondidas ${respondidas}/${s.total}`;
  }

  // ---- pregunta actual
  let widget = null;
  function pintarPregunta() {
    vaciar(pQ.cuerpo);
    const q = s.qs[s.actual];
    const pub = q.pub;
    const estrellas = '★'.repeat(pub.dificultad || 1) + '☆'.repeat(Math.max(0, 3 - (pub.dificultad || 1)));
    pQ.cuerpo.append(
      h('div', { class: 'pg-q-cab' },
        h('span', { class: 'pg-q-num mono' }, `PREGUNTA ${s.actual + 1}/${s.total}`),
        chip(legible(pub.tema), 'vector'),
        pub.nivel !== undefined && pub.nivel !== null && s.nivel === null ? chip(`nivel ${pub.nivel}`) : null,
        h('span', { class: 'pg-q-dif mono', 'data-tip': `Dificultad ${pub.dificultad || 1} de 3` }, estrellas),
        h('span', { class: 'pg-q-tipo' }, TIPOS_TEXTO[pub.tipo] || pub.tipo)),
      h('div', { class: 'pg-q-texto' }, markdown(pub.pregunta)),
      pub.codigo ? h('pre', {}, h('code', {}, pub.codigo)) : '');

    widget = widgetRespuesta(q, { alEnviar: () => accionPrincipal() });
    pQ.cuerpo.append(widget.el);

    const zonaFeedback = h('div', {});
    pQ.cuerpo.append(zonaFeedback);
    if (q.feedback) pintarFeedback(zonaFeedback, q.feedback);

    const anterior = h('button', { class: 'btn btn-fantasma', disabled: s.actual === 0, onclick: () => irA(s.actual - 1) }, '◀ Anterior');
    const esUltima = s.actual === s.total - 1;
    let principal;
    if (inmediato) {
      if (!q.feedback) principal = h('button', { class: 'btn btn-consulta', onclick: () => accionPrincipal() }, 'Comprobar ⏎');
      else if (esUltima || s.qs.every((x) => x.feedback)) principal = h('button', { class: 'btn btn-primario', onclick: () => entregar() }, 'Ver mi resultado ▶');
      else principal = h('button', { class: 'btn btn-primario', onclick: () => irA(siguientePendiente()) }, 'Siguiente ▶');
    } else {
      principal = h('button', { class: 'btn btn-primario', onclick: () => accionPrincipal() }, esUltima ? 'Guardar respuesta ✔' : 'Guardar y seguir ▶');
    }
    pQ.cuerpo.append(h('div', { class: 'fila-entre pg-q-pie' }, inmediato ? h('span') : anterior, h('div', { class: 'fila' },
      !inmediato && !esUltima ? h('button', { class: 'btn btn-fantasma btn-chico', onclick: () => irA(s.actual + 1) }, 'Saltar') : null, principal)));
    pintarPuntos();
    setTimeout(() => widget?.enfocar?.(), 30);
  }

  function siguientePendiente() {
    for (let k = 1; k <= s.total; k++) {
      const i = (s.actual + k) % s.total;
      if (!s.qs[i].feedback) return i;
    }
    return Math.min(s.actual + 1, s.total - 1);
  }

  async function accionPrincipal() {
    const q = s.qs[s.actual];
    if (inmediato && q.feedback) {
      if (s.qs.every((x) => x.feedback)) return entregar();
      return irA(siguientePendiente());
    }
    const valor = widget.valor();
    if (valor === null) {
      toast(widget.faltaTexto || 'Elige o escribe una respuesta antes de seguir.', { tipo: 'aviso' });
      return;
    }
    const ok = await enviar(q, valor);
    if (!ok) return;
    if (inmediato) { pintarPregunta(); return; }
    if (s.actual < s.total - 1) irA(s.actual + 1);
    else { pintarPregunta(); toast('Respuesta guardada. Cuando quieras, pulsa «Entregar».', { tipo: 'ok' }); }
  }

  async function enviar(q, valor) {
    if (!inmediato && JSON.stringify(q.enviada) === JSON.stringify(valor)) return true;
    try {
      const r = await post('/api/practica/responder', { sesion: s.sesion, id_pregunta: q.pub.id, respuesta: valor }, { senal: app.ctx.senal });
      q.enviada = valor;
      if (inmediato) q.feedback = r;
      return true;
    } catch (e) {
      if (e.name !== 'AbortError' && e.estado === 404) { sesion = null; toast('La sesión se perdió (¿se reinició el servidor?). Empieza otra.', { tipo: 'error' }); montarPractica(cont, app, {}); }
      return false;
    }
  }

  async function irA(i) {
    if (i < 0 || i >= s.total) return;
    if (!inmediato) await guardarBorrador();
    s.actual = i;
    pintarPregunta();
  }

  /** En examen/diagnóstico, al moverte se guarda lo que hayas elegido (sin avisos si está vacío). */
  async function guardarBorrador() {
    const v = widget?.valor(true);
    if (v !== null && v !== undefined) await enviar(s.qs[s.actual], v);
  }

  async function entregar(confirmado = false) {
    if (!inmediato) await guardarBorrador();
    const sinResponder = s.qs.filter((q) => q.enviada === undefined && !q.feedback).length;
    if (sinResponder && !confirmado) {
      vaciar(confirmar).append(h('div', { class: 'caja-aviso' },
        h('div', {}, `Te faltan ${sinResponder} pregunta(s) sin responder: contarán como falladas.`),
        h('div', { class: 'fila', style: { marginTop: '8px' } },
          h('button', { class: 'btn btn-chico btn-consulta', onclick: () => entregar(true) }, 'Entregar igual'),
          h('button', { class: 'btn btn-chico', onclick: () => { vaciar(confirmar); irA(s.qs.findIndex((q) => q.enviada === undefined && !q.feedback)); } }, 'Ir a la primera pendiente'))));
      return;
    }
    vaciar(confirmar).append(h('div', { class: 'cargando' }, h('span', { class: 'girador' }), 'Corrigiendo y guardando…'));
    try {
      const r = await post('/api/practica/terminar', { sesion: s.sesion }, { senal: app.ctx.senal });
      s.resultado = r;
      await app.recargar();
      vaciar(cont);
      pintarResultado(cont, app);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (e) {
      if (e.name === 'AbortError') return;
      mostrarError(confirmar, e, { reintentar: () => entregar(true) });
    }
  }

  function abandonar() {
    vaciar(confirmar).append(h('div', { class: 'caja-aviso' },
      h('div', {}, '¿Seguro? Lo que respondiste en esta práctica no se guardará.'),
      h('div', { class: 'fila', style: { marginTop: '8px' } },
        h('button', { class: 'btn btn-chico btn-peligro', onclick: () => { sesion = null; montarPractica(cont, app, {}); } }, 'Sí, abandonar'),
        h('button', { class: 'btn btn-chico', onclick: () => vaciar(confirmar) }, 'Seguir practicando'))));
  }

  pintarPregunta();
}

function pintarFeedback(zona, f) {
  vaciar(zona).append(h('div', { class: `prediccion-explicacion ${f.correcto ? '' : 'fallo'}`, style: { borderLeftColor: f.correcto ? COLORES.top : COLORES.error } },
    h('div', { class: 'veredicto', style: { color: f.correcto ? COLORES.top : COLORES.error } }, f.correcto ? '✔ ¡Correcto!' : '✖ Incorrecto'),
    f.correcto ? null : h('div', { style: { marginBottom: '6px' } }, h('span', { class: 'secundario' }, 'Respuesta correcta: '), h('strong', {}, f.respuesta_correcta)),
    f.explicacion ? h('div', { class: 'pg-explicacion' }, h('span', { class: 'etiqueta' }, 'Por qué'), markdown(f.explicacion)) : null));
}

// ------------------------------------------------------------------ widgets de respuesta (los 6 tipos)
/**
 * @param {object} q  estado de la pregunta en la sesión ({pub, orden, borrador, enviada, feedback})
 * @param {{alEnviar:()=>void}} op
 * @returns {{el:HTMLElement, valor:()=>any, enfocar?:()=>void, faltaTexto?:string}}
 */
function widgetRespuesta(q, op) {
  const pub = q.pub;
  const f = q.feedback;
  const bloqueado = !!f;
  const actual = q.borrador ?? q.enviada ?? null;

  if (pub.tipo === 'opcion_multiple' || pub.tipo === 'verdadero_falso') {
    const opciones = pub.tipo === 'verdadero_falso'
      ? [{ valor: true, texto: 'Verdadero' }, { valor: false, texto: 'Falso' }]
      : q.orden.map((i) => ({ valor: i, texto: pub.opciones[i] }));
    let elegido = q.enviada ?? q.borrador;
    const botones = opciones.map((o, k) => {
      const b = h('button', {
        type: 'button', class: 'prediccion-opcion pg-opcion', disabled: bloqueado,
        onclick: () => { elegido = o.valor; q.borrador = o.valor; marcar(); },
        ondblclick: () => { elegido = o.valor; q.borrador = o.valor; marcar(); op.alEnviar(); },
      }, h('span', { class: 'letra' }, pub.tipo === 'verdadero_falso' ? (o.valor ? 'V' : 'F') : LETRAS[k]), h('span', {}, conGlosario(String(o.texto))), h('span', { class: 'marca-res' }));
      b.dataset.valor = String(o.valor);
      return b;
    });
    function marcar() {
      botones.forEach((b, k) => {
        const o = opciones[k];
        b.classList.toggle('elegida', o.valor === elegido);
        if (f) {
          const esCorrecta = pub.tipo === 'verdadero_falso' ? o.valor === f.correcta_valor : (f.correcta_indices || []).includes(o.valor);
          b.classList.toggle('correcta', esCorrecta);
          b.classList.toggle('incorrecta', !esCorrecta && o.valor === elegido);
          b.querySelector('.marca-res').textContent = esCorrecta ? '✔' : o.valor === elegido ? '✖' : '';
        }
      });
    }
    marcar();
    const el = h('div', { class: `prediccion-opciones pg-opciones ${pub.tipo === 'verdadero_falso' ? 'pg-vf' : ''}`, role: 'radiogroup' }, botones);
    el.addEventListener('keydown', (e) => {
      if (bloqueado) return;
      const k = pub.tipo === 'verdadero_falso' ? { v: 0, f: 1 }[e.key.toLowerCase()] : LETRAS.toLowerCase().indexOf(e.key.toLowerCase());
      if (k !== undefined && k >= 0 && k < botones.length) { botones[k].click(); botones[k].focus(); }
      if (e.key === 'Enter' && elegido !== null && elegido !== undefined) { e.preventDefault(); op.alEnviar(); }
    });
    return {
      el, valor: () => (elegido === null || elegido === undefined ? null : elegido),
      enfocar: () => (botones.find((b) => b.classList.contains('elegida')) || botones[0])?.focus(),
      faltaTexto: 'Elige una opción (también puedes pulsar su letra en el teclado).',
    };
  }

  if (pub.tipo === 'multiple_respuesta') {
    const sel = new Set(Array.isArray(actual) ? actual : []);
    const botones = q.orden.map((i, k) => {
      const b = h('button', {
        type: 'button', class: 'prediccion-opcion pg-opcion pg-check', disabled: bloqueado, role: 'checkbox',
        onclick: () => { if (sel.has(i)) sel.delete(i); else sel.add(i); q.borrador = [...sel].sort((a, c) => a - c); marcar(); },
      }, h('span', { class: 'pg-casilla' }), h('span', { class: 'letra' }, LETRAS[k]), h('span', {}, conGlosario(String(pub.opciones[i]))), h('span', { class: 'marca-res' }));
      return b;
    });
    function marcar() {
      botones.forEach((b, k) => {
        const i = q.orden[k];
        const on = sel.has(i);
        b.classList.toggle('elegida', on);
        b.setAttribute('aria-checked', String(on));
        if (f) {
          const correcta = (f.correcta_indices || []).includes(i);
          b.classList.toggle('correcta', correcta && on);
          b.classList.toggle('incorrecta', !correcta && on);
          b.classList.toggle('faltaba', correcta && !on);
          b.querySelector('.marca-res').textContent = correcta ? (on ? '✔' : '✔ te faltó') : on ? '✖' : '';
        }
      });
    }
    marcar();
    const el = h('div', { class: 'prediccion-opciones pg-opciones' }, botones);
    el.addEventListener('keydown', (e) => {
      if (bloqueado) return;
      const k = LETRAS.toLowerCase().indexOf(e.key.toLowerCase());
      if (k >= 0 && k < botones.length) { botones[k].click(); botones[k].focus(); }
      if (e.key === 'Enter' && sel.size) { e.preventDefault(); op.alEnviar(); }
    });
    return {
      el, valor: () => (sel.size ? [...sel].sort((a, c) => a - c) : null), enfocar: () => botones[0]?.focus(),
      faltaTexto: 'Marca al menos una opción.',
    };
  }

  if (pub.tipo === 'numerica' || pub.tipo === 'completar') {
    const numerica = pub.tipo === 'numerica';
    const input = h('input', {
      type: 'text', class: `pg-input ${numerica ? 'mono' : ''}`, inputmode: numerica ? 'decimal' : null, autocomplete: 'off', spellcheck: 'false',
      placeholder: numerica ? 'p. ej. 0.75' : 'tu respuesta', value: actual ?? '', disabled: bloqueado,
      'aria-label': numerica ? 'Tu respuesta numérica' : 'Tu respuesta',
      oninput: (e) => { q.borrador = e.target.value; aviso.textContent = ''; },
      onkeydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); op.alEnviar(); } },
    });
    const aviso = h('span', { class: 'pg-aviso-input' });
    const el = h('div', { class: 'pg-campo-respuesta' }, input, aviso);
    if (f) {
      input.classList.add(f.correcto ? 'ok' : 'mal');
      if (!f.correcto) el.append(h('span', { class: 'pg-correcta-inline' }, '✔ ', f.respuesta_correcta));
    }
    const w = {
      el, enfocar: () => input.focus(),
      valor: (auto = false) => {
        const t = input.value.trim();
        if (!t) { w.faltaTexto = numerica ? 'Escribe un número.' : 'Escribe tu respuesta.'; return null; }
        if (numerica && !/^[-+]?(\d+([.,]\d*)?|[.,]\d+)([eE][-+]?\d+)?$/.test(t.replace(/\s/g, ''))) {
          w.faltaTexto = 'Escribe solo un número (usa punto o coma para decimales, p. ej. 0.5).';
          if (!auto) aviso.textContent = w.faltaTexto;
          return null;
        }
        return numerica ? t.replace(/\s/g, '') : t;
      },
      faltaTexto: '',
    };
    return w;
  }

  if (pub.tipo === 'ordenar') {
    const textos = Object.fromEntries(pub.elementos.map((e) => [e.indice, e.texto]));
    let orden = Array.isArray(actual) ? [...actual] : pub.elementos.map((e) => e.indice);
    const lista = h('ol', { class: 'pg-ordenar', 'aria-label': 'Elementos para ordenar' });
    let arrastrado = null;
    function guardar(tocado = true) { q.borrador = [...orden]; if (tocado) q.tocado = true; }
    function pintar() {
      vaciar(lista);
      orden.forEach((idx, pos) => {
        const li = h('li', { class: 'pg-ord-item', draggable: bloqueado ? null : 'true', dataset: { indice: String(idx) } },
          h('span', { class: 'pg-ord-asa', 'aria-hidden': 'true' }, '⠿'),
          h('span', { class: 'pg-ord-pos mono' }, String(pos + 1)),
          h('span', { class: 'pg-ord-texto' }, conGlosario(String(textos[idx]))),
          bloqueado ? h('span', { class: 'marca-res mono' }) : h('span', { class: 'pg-ord-btns' },
            h('button', { type: 'button', class: 'btn btn-chico btn-icono', disabled: pos === 0, 'aria-label': 'Subir', onclick: () => mover(pos, pos - 1) }, '↑'),
            h('button', { type: 'button', class: 'btn btn-chico btn-icono', disabled: pos === orden.length - 1, 'aria-label': 'Bajar', onclick: () => mover(pos, pos + 1) }, '↓')));
        if (f) {
          const bien = idx === pos;
          li.classList.add(bien ? 'ok' : 'mal');
          li.querySelector('.marca-res').textContent = bien ? '✔' : `✖ va en el ${idx + 1}`;
        }
        if (!bloqueado) {
          li.addEventListener('dragstart', (e) => { arrastrado = li; li.classList.add('arrastrando'); e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', String(idx)); });
          li.addEventListener('dragend', () => {
            li.classList.remove('arrastrando');
            arrastrado = null;
            orden = [...lista.children].map((x) => +x.dataset.indice);
            guardar();
            pintar();
          });
        }
        lista.append(li);
      });
    }
    function mover(de, a) {
      const [x] = orden.splice(de, 1);
      orden.splice(a, 0, x);
      guardar();
      pintar();
      lista.children[a]?.querySelector(a < de ? 'button' : 'button:last-child')?.focus();
    }
    lista.addEventListener('dragover', (e) => {
      if (!arrastrado) return;
      e.preventDefault();
      const bajo = e.target.closest?.('.pg-ord-item');
      if (!bajo || bajo === arrastrado) return;
      const r = bajo.getBoundingClientRect();
      const despues = e.clientY > r.top + r.height / 2;
      lista.insertBefore(arrastrado, despues ? bajo.nextSibling : bajo);
    });
    pintar();
    const el = h('div', {}, lista);
    if (f && !f.correcto && f.orden_correcto) {
      el.append(h('div', { class: 'caja-info', style: { marginTop: '8px' } }, h('div', { class: 'etiqueta', style: { marginBottom: '4px' } }, 'Orden correcto'),
        h('ol', { style: { margin: 0, paddingLeft: '20px' } }, f.orden_correcto.map((t) => h('li', {}, conGlosario(t))))));
    }
    guardar(false);
    // al navegar (auto) solo se guarda si de verdad la ordenaste; con «Guardar» cuenta tal cual está
    return { el, valor: (auto = false) => (auto && !q.tocado && q.enviada === undefined ? null : [...orden]), enfocar: () => lista.querySelector('button')?.focus() };
  }

  return { el: h('div', { class: 'caja-error' }, `Tipo de pregunta desconocido: ${pub.tipo}`), valor: () => null };
}

// ------------------------------------------------------------------ 4 · resultado
function pintarResultado(cont, app) {
  const s = sesion;
  const r = s.resultado;
  const esExamen = r.tipo === 'examen';
  const rejilla = h('div', { class: 'rejilla' });
  cont.append(rejilla);
  const pR = panel({
    numero: 1, titulo: `Resultado · ${{ quiz: 'quiz', examen: 'examen', diagnostico: 'diagnóstico', repaso: 'repaso' }[r.tipo]}`, clase: 'col-5',
    acento: esExamen ? (r.aprobado ? 'top' : 'error') : 'top',
    queVes: esExamen ? 'Tu nota frente a la línea del 90 % que pide el examen.' : 'Tu nota de esta práctica (ya está guardada).',
  });
  pR.ponerEstado('GUARDADO', 'ok');
  const necesarios = Math.ceil(r.umbral * r.total - 1e-9);
  pR.cuerpo.append(
    h('div', { class: 'pg-nota-grande' },
      h('span', { class: 'mono', style: { color: colorNivel(r.puntaje, r.umbral) } }, pct(r.puntaje)),
      h('span', { class: 'secundario' }, `${r.aciertos} de ${r.total} aciertos`)),
    termometro(r.puntaje, r.umbral, { alto: 18, texto: true }),
    h('div', { style: { height: '22px' } }));
  let mensaje;
  if (esExamen && r.aprobado) {
    mensaje = h('div', { class: 'pg-veredicto ok' }, h('div', { class: 'pg-veredicto-t' }, `🏅 ¡Aprobado! Insignia: ${r.insignia || `nivel ${r.nivel}`}`),
      r.desbloquea !== undefined && r.desbloquea !== null ? `Se desbloquea el nivel ${r.desbloquea}. ` : '¡Era el último nivel! ',
      'Para la insignia completa necesitas además los ejercicios obligatorios y el caso práctico.');
  } else if (esExamen) {
    mensaje = h('div', { class: 'pg-veredicto mal' }, h('div', { class: 'pg-veredicto-t' }, 'No aprobado todavía'),
      `Necesitas ${pct(r.umbral)} (${necesarios} de ${r.total}); te faltaron ${Math.max(0, necesarios - r.aciertos)} acierto(s). Repasa los temas en rojo, usa el repaso y vuelve a intentarlo: las preguntas cambian.`);
  } else if (r.tipo === 'quiz') {
    mensaje = h('div', { class: 'pg-veredicto' }, 'Tu MEJOR quiz del nivel cuenta un 15 % de la nota. Lo que fallaste pasó a tu cola de repaso.');
  } else if (r.tipo === 'diagnostico') {
    mensaje = h('div', { class: 'pg-veredicto' }, 'Guardado. En el panel verás tu dominio por nivel; repítelo al terminar el curso para ver el ANTES vs DESPUÉS.');
  } else {
    const n = (r.dominadas || []).length;
    mensaje = h('div', { class: 'pg-veredicto ok' }, n ? `🎯 ${n} pregunta(s) dominada(s): salen de tu cola. ` : '', `Quedan ${r.quedan_repaso} en repaso.`);
  }
  const tiempo = r.minutos_sugeridos
    ? `${r.minutos} min (sugerido: ${r.minutos_sugeridos} min)${r.minutos > r.minutos_sugeridos ? ' · te pasaste del tiempo sugerido' : ''}`
    : `${r.minutos} min`;
  pR.cuerpo.append(mensaje,
    h('div', { class: 'pg-datos' },
      h('span', {}, h('span', { class: 'etiqueta' }, 'Tiempo '), tiempo),
      r.sin_responder ? h('span', {}, h('span', { class: 'etiqueta' }, 'Sin responder '), String(r.sin_responder)) : null,
      h('span', {}, h('span', { class: 'etiqueta' }, 'En repaso '), String(r.quedan_repaso))),
    h('p', { class: 'secundario', style: { fontSize: '12.5px', margin: '10px 0' } }, 'Guardado en progreso.json ✔ — también lo verás con ', h('code', {}, 'uv run curso'), '.'),
    h('div', { class: 'fila' },
      h('button', { class: 'btn btn-consulta', onclick: () => { sesion = null; montarPractica(cont, app, { iniciar: '1', tipo: r.tipo, nivel: r.nivel ?? undefined, forzar: '1' }); } }, '↻ Otro intento'),
      r.quedan_repaso && r.tipo !== 'repaso' ? h('button', { class: 'btn', onclick: () => { sesion = null; montarPractica(cont, app, { iniciar: '1', tipo: 'repaso' }); } }, `Repasar fallos (${r.quedan_repaso})`) : null,
      h('button', { class: 'btn btn-fantasma', onclick: () => { sesion = null; app.irA('panel'); } }, 'Ver mi panel')));

  // por tema o por nivel
  const pT = panel({
    numero: 2, titulo: r.tipo === 'diagnostico' ? 'Dominio por nivel' : 'Resultado por tema', clase: 'col-7',
    queVes: r.tipo === 'diagnostico'
      ? 'Qué parte de las preguntas de cada nivel acertaste. Al principio lo normal es que casi todo esté bajo.'
      : 'Qué tal te fue en cada tema de esta práctica. Los temas en rojo son los primeros que conviene repasar.',
  });
  rejilla.append(pR, pT);
  if (r.tipo === 'diagnostico') {
    const niveles = app.datos()?.niveles || [];
    const datos = Object.entries(r.por_nivel || {}).sort((a, b) => +a[0] - +b[0]).map(([n, v]) => {
      const t = niveles.find((x) => x.nivel === +n)?.titulo || '';
      const antes = r.primero?.por_nivel?.[n];
      return { etiqueta: `N${n} · ${t}`, valor: v * 100, color: colorNivel(v, r.umbral), detalle: antes !== undefined && r.primero?.fecha !== undefined ? `Primer diagnóstico: ${pct(antes)} · ahora: ${pct(v)}` : `${pct(v)} de aciertos` };
    });
    barras(pT.cuerpo, datos, { max: 100, min: 0, formato: (v) => `${Math.round(v)} %`, lectura: 'barra más larga = dominas más ese nivel' });
  } else {
    const datos = r.por_tema.map((t) => ({ etiqueta: legible(t.tema), valor: (t.aciertos / t.total) * 100, color: colorNivel(t.aciertos / t.total, r.umbral), detalle: `${t.aciertos} de ${t.total} aciertos` }));
    barras(pT.cuerpo, datos, { max: 100, min: 0, formato: (v) => `${Math.round(v)} %`, lectura: 'barra más larga = más aciertos en ese tema · verde = 90 % o más' });
  }

  // revisión pregunta por pregunta
  const pV = panel({
    numero: 3, titulo: 'Revisión pregunta por pregunta', clase: 'col-12',
    queVes: 'Cada pregunta con tu respuesta, la correcta y la explicación. Abre las que fallaste: ahí está lo que más enseña.',
  });
  rejilla.append(pV);
  let filtro = 'todas';
  const lista = h('div', { class: 'pg-revision' });
  const fallos = r.revision.filter((d) => !d.correcto).length;
  const filtros = h('div', { class: 'segmentado', role: 'group' },
    [['todas', `Todas (${r.revision.length})`], ['falladas', `Solo falladas (${fallos})`]].map(([v, t]) => h('button', {
      type: 'button', 'aria-pressed': String(v === filtro), onclick: (e) => { filtro = v; [...e.target.parentElement.children].forEach((b) => b.setAttribute('aria-pressed', String(b === e.target))); pintarLista(); },
    }, t)));
  pV.cuerpo.append(h('div', { class: 'fila', style: { marginBottom: '10px' } }, filtros), lista);
  function pintarLista() {
    vaciar(lista);
    r.revision.forEach((d, i) => {
      if (filtro === 'falladas' && d.correcto) return;
      lista.append(h('details', { class: `pg-rev ${d.correcto ? 'ok' : 'mal'}`, open: !d.correcto && filtro === 'falladas' ? true : null },
        h('summary', {},
          h('span', { class: 'pg-rev-marca' }, d.correcto ? '✔' : '✖'),
          h('span', { class: 'mono secundario' }, String(i + 1).padStart(2, '0')),
          h('span', { class: 'pg-rev-texto' }, lineaPlana(d.pregunta)),
          d.dominada ? chip('dominada', 'top') : null,
          chip(legible(d.tema))),
        h('div', { class: 'pg-rev-cuerpo' },
          h('div', { class: 'pg-q-texto' }, markdown(d.pregunta)),
          h('div', { class: 'pg-rev-resp' },
            h('div', {}, h('span', { class: 'etiqueta' }, 'Tu respuesta'), h('div', { style: { color: d.correcto ? COLORES.top : COLORES.error } }, d.tu_respuesta)),
            h('div', {}, h('span', { class: 'etiqueta' }, 'Respuesta correcta'), h('div', { style: { color: COLORES.top } }, d.respuesta_correcta))),
          d.explicacion ? h('div', { class: 'pg-explicacion' }, h('span', { class: 'etiqueta' }, 'Por qué'), markdown(d.explicacion)) : null)));
    });
    if (!lista.children.length) lista.append(h('div', { class: 'vacio' }, '¡Sin fallos! 🎉'));
  }
  pintarLista();
  pV.cuerpo.append(lectura('✔ verde = acertada · ✖ rojo = fallada. Las falladas en quiz y examen se suman a tu cola de repaso.'));
}
