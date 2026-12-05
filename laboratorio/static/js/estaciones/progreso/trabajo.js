/**
 * Ejercicios de código y casos prácticos para la estación #progreso.
 *   montarEjercicios(contenedor, app, nivel)   GET /api/ejercicios/{nivel} · POST /api/ejercicios/{id}/corregir · GET .../pista
 *   montarCaso(contenedor, app, nivel)         GET /api/caso/{nivel}
 *   mdCaso(texto)                              markdown → nodos DOM (títulos, listas, negritas, código, tablas, citas)
 */
import { get, post } from '../../api.js';
import { COLORES, cargando, chip, conGlosario, h, lectura, markdown, mostrarError, panel, toast, vaciar } from '../../componentes.js';
import { pct } from './graficos.js';

// ------------------------------------------------------------------ utilidades
async function copiar(texto) {
  try {
    await navigator.clipboard.writeText(texto);
  } catch {
    const t = h('textarea', { style: { position: 'fixed', opacity: '0' } }, texto);
    document.body.append(t);
    t.select();
    try { document.execCommand('copy'); } catch { /* sin portapapeles */ }
    t.remove();
  }
  toast('Copiado al portapapeles', { tipo: 'ok', duracion: 1800 });
}

function lineaComando(cmd, tip) {
  return h('div', { class: 'pg-cmd', 'data-tip': tip || null },
    h('span', { class: 'pg-cmd-prompt' }, '>'), h('code', {}, cmd),
    h('button', { class: 'btn btn-chico btn-fantasma', 'aria-label': `Copiar: ${cmd}`, onclick: () => copiar(cmd) }, '⧉ Copiar'));
}

function lineaArchivo(rel, vscode, absoluta) {
  return h('div', { class: 'pg-archivo' },
    h('span', { class: 'pg-archivo-icono' }, '🗎'),
    h('code', { class: 'pg-archivo-ruta', title: absoluta }, rel),
    h('a', { class: 'btn btn-chico', href: vscode, 'data-tip': 'Abre el archivo en VS Code (si está instalado)' }, '✎ Abrir en VS Code'),
    h('button', { class: 'btn btn-chico btn-fantasma', onclick: () => copiar(absoluta), 'data-tip': absoluta }, '⧉ Copiar ruta'));
}

export function selectorNivel(cont, niveles, nivel, alCambiar) {
  const el = h('div', { class: 'pg-fila-nivel' }, niveles.map((nv) => h('button', {
    type: 'button', class: 'pg-nivel-btn', 'aria-pressed': String(nv.nivel === nivel),
    'data-tip': `Nivel ${nv.nivel}: ${nv.titulo}`,
    onclick: () => alCambiar(nv.nivel),
  }, h('span', {}, nv.resumen?.completo ? '🏅' : nv.desbloqueado ? '🔓' : '🔒'), `N${nv.nivel}`)));
  cont.append(el);
  return el;
}

// ------------------------------------------------------------------ ejercicios
export async function montarEjercicios(cont, app, nivel) {
  vaciar(cont);
  const niveles = app.datos()?.niveles || [];
  const cab = h('div', { class: 'pg-cab-vista' });
  cont.append(cab);
  selectorNivel(cab, niveles, nivel, (n) => app.irA('ejercicios', { nivel: n }));
  const nvInfo = niveles.find((x) => x.nivel === nivel);
  if (nvInfo) cab.append(h('span', { class: 'secundario' }, `Nivel ${nivel} · ${nvInfo.titulo}`));

  const rejilla = h('div', { class: 'rejilla' });
  cont.append(rejilla);
  const pL = panel({
    numero: 1, titulo: `Ejercicios del nivel ${nivel}`, clase: 'col-8',
    queVes: 'Cada ejercicio es un archivo .py con funciones por completar. Lo editas en VS Code, guardas y pulsas Corregir: se ejecutan las pruebas reales.',
  });
  const pC = panel({ numero: 2, titulo: 'Cómo se corrige', clase: 'col-4', acento: 'top', queVes: 'Lo que pasa cuando pulsas «Corregir», paso a paso.' });
  rejilla.append(pL, pC);

  const pasos = [
    ['1 · ANTES', 'Tu archivo tiene funciones con `raise NotImplementedError` y comentarios TODO. Escribe el código y **guarda** (Ctrl+S).'],
    ['2 · LO DEL MEDIO', 'El corrector carga tu archivo y ejecuta cada prueba `test_…`. Cada prueba llama a tu función con datos conocidos y comprueba el resultado con `assert`.'],
    ['3 · DESPUÉS', 'Si TODAS pasan (✔), el ejercicio queda **aprobado** en progreso.json. Si alguna falla (✖), su mensaje te dice qué revisar.'],
  ];
  pC.cuerpo.append(h('div', { class: 'pg-como' }, pasos.map(([t, x]) => h('div', { class: 'pg-como-paso' }, h('span', { class: 'tiempo-etq' }, h('b', {}, t)), h('div', {}, conGlosario(x))))),
    h('div', { class: 'caja-info', style: { marginTop: '10px' } },
      'Es lo mismo que ejecutar en la terminal ', h('code', {}, 'uv run curso ejercicio 2.1'), '. Cada corrección suma un intento; las pistas también quedan registradas (como en el CLI).'),
    h('div', { class: 'caja-aviso', style: { marginTop: '10px' } },
      h('strong', {}, '¿Atascado? '), 'Pide una pista: cada una te acerca un poco más. Ver la solución no enseña; pelearte un rato con el error, sí.'));

  cargando(pL.cuerpo, 'Leyendo los ejercicios…');
  let datos;
  try {
    datos = await get(`/api/ejercicios/${nivel}`, { senal: app.ctx.senal, silencioso: true });
  } catch (e) {
    if (e.name === 'AbortError') return;
    mostrarError(pL.cuerpo, e, { reintentar: () => montarEjercicios(cont, app, nivel) });
    return;
  }
  vaciar(pL.cuerpo);
  if (!datos.ejercicios.length) {
    pL.cuerpo.append(h('div', { class: 'vacio' }, 'Este nivel todavía no tiene ejercicios.'));
    return;
  }
  const hechos = datos.ejercicios.filter((e) => e.estado.aprobado).length;
  pL.ponerEstado(`${hechos}/${datos.ejercicios.length} APROBADOS`, hechos === datos.ejercicios.length ? 'ok' : '');
  for (const ej of datos.ejercicios) pL.cuerpo.append(tarjetaEjercicio(ej, app, pL));
}

function estadoEj(ej) {
  if (ej.estado.aprobado) return chip('✔ aprobado', 'top');
  if (ej.estado.intentos) return chip(`${ej.estado.intentos} intento(s)`, 'consulta');
  return chip('pendiente');
}

function tarjetaEjercicio(ej, app) {
  const estado = h('span', {}, estadoEj(ej));
  const filasPrueba = new Map();
  const listaPruebas = h('div', { class: 'pg-pruebas' });
  function pintarPruebasBase() {
    vaciar(listaPruebas);
    filasPrueba.clear();
    for (const t of ej.pruebas) {
      const fila = h('div', { class: 'pg-prueba' },
        h('span', { class: 'pg-prueba-icono mono' }, '·'),
        h('span', { class: 'pg-prueba-nombre' }, t.legible),
        h('span', { class: 'pg-prueba-tiempo mono secundario' }, ''));
      filasPrueba.set(t.nombre, fila);
      listaPruebas.append(fila);
    }
  }
  pintarPruebasBase();
  const resumen = h('div', { class: 'pg-ej-resumen' });
  const salida = h('div', {});
  const zonaPistas = h('div', { class: 'pg-pistas' });
  const btnCorregir = h('button', { class: 'btn btn-primario', onclick: () => corregir() }, '▶ Corregir');
  const btnPista = h('button', { class: 'btn btn-consulta', onclick: () => pedirPista() });
  function textoPista() {
    btnPista.textContent = ej.pistas_total ? (ej.pistas_usadas >= ej.pistas_total ? `💡 Pistas ${ej.pistas_total}/${ej.pistas_total} (todas)` : `💡 Pista ${ej.pistas_usadas + 1}/${ej.pistas_total}`) : 'Sin pistas';
    btnPista.disabled = !ej.pistas_total || ej.pistas_usadas >= ej.pistas_total;
  }
  textoPista();
  function pintarPistas(lista) {
    vaciar(zonaPistas);
    lista.forEach((p, i) => zonaPistas.append(h('div', { class: 'pg-pista' }, h('span', { class: 'etiqueta' }, `Pista ${i + 1}/${ej.pistas_total}`), h('div', {}, markdown(p)))));
  }
  pintarPistas(ej.pistas_vistas || []);

  const tarjeta = h('article', { class: `pg-ej ${ej.estado.aprobado ? 'aprobado' : ''}` },
    h('div', { class: 'pg-ej-cab' },
      h('span', { class: 'pg-ej-id mono' }, ej.id),
      h('h3', { class: 'pg-ej-titulo' }, ej.titulo),
      chip(`${ej.puntos} pts`),
      ej.obligatorio ? chip('obligatorio', 'consulta') : chip('opcional'),
      (ej.requiere || []).map((r) => h('span', { 'data-tip': `Necesita ${r} funcionando` }, chip(`requiere ${r}`, r === 'ollama' ? 'llm' : 'vector'))),
      h('span', { class: 'crece' }), estado),
    h('p', { class: 'pg-ej-desc' }, conGlosario(ej.descripcion || '')),
    lineaArchivo(ej.archivo, ej.vscode, ej.ruta_absoluta),
    ej.existe ? null : h('div', { class: 'caja-aviso' }, 'No encuentro este archivo. ¿Lo moviste o renombraste?'),
    h('div', { class: 'etiqueta', style: { margin: '10px 0 4px' } }, `Pruebas (${ej.pruebas.length})`),
    listaPruebas, resumen,
    h('div', { class: 'fila', style: { marginTop: '10px' } }, btnCorregir, btnPista,
      h('span', { class: 'secundario', style: { fontSize: '12px' } }, 'o en la terminal: ', h('code', {}, ej.comando))),
    salida, zonaPistas);

  async function corregir() {
    btnCorregir.disabled = true;
    btnCorregir.textContent = '⏳ Ejecutando…';
    vaciar(resumen); vaciar(salida);
    pintarPruebasBase();
    // mientras el servidor ejecuta, un barrido recorre las pruebas
    const filas = [...filasPrueba.values()];
    filas.forEach((f) => { f.classList.add('esperando'); f.querySelector('.pg-prueba-icono').textContent = '◌'; });
    let k = 0;
    const barrido = setInterval(() => {
      filas.forEach((f, i) => f.classList.toggle('activa', i === k % Math.max(1, filas.length)));
      k++;
    }, 260);
    try {
      const r = await post(`/api/ejercicios/${encodeURIComponent(ej.id)}/corregir`, {}, { senal: app.ctx.senal, silencioso: true });
      clearInterval(barrido);
      filas.forEach((f) => f.classList.remove('activa', 'esperando'));
      if (r.faltan?.length) {
        filas.forEach((f) => { f.querySelector('.pg-prueba-icono').textContent = '·'; });
        resumen.append(h('div', { class: 'caja-aviso' }, h('strong', {}, `Este ejercicio necesita: ${r.faltan.join(', ')}. `), r.como_arreglar || '', ' No contó como intento.'));
        return;
      }
      vaciar(listaPruebas);
      const resultados = r.resultados.length ? r.resultados : [];
      for (let i = 0; i < resultados.length; i++) {
        const t = resultados[i];
        const fila = h('div', { class: `pg-prueba entra ${t.ok ? 'ok' : 'mal'}` },
          h('span', { class: 'pg-prueba-icono mono' }, t.ok ? '✔' : '✖'),
          h('span', { class: 'pg-prueba-nombre' }, t.legible),
          h('span', { class: 'pg-prueba-tiempo mono secundario' }, t.ok ? t.mensaje : ''),
          t.ok ? null : h('div', { class: 'pg-prueba-msg' }, t.mensaje));
        listaPruebas.append(fila);
        if (resultados.length > 1) await new Promise((res) => setTimeout(res, 160));
      }
      const color = r.aprobado ? COLORES.top : r.pasan ? COLORES.consulta : COLORES.error;
      resumen.append(h('div', { class: 'pg-ej-barra' },
        h('div', { class: 'progreso' }, h('div', { class: 'progreso-relleno', style: { width: `${r.total ? (r.pasan / r.total) * 100 : 0}%`, background: color } })),
        h('span', { class: 'mono', style: { color } }, `${r.pasan}/${r.total} pruebas superadas`),
        h('span', { class: 'secundario mono' }, `${(r.ms / 1000).toFixed(1)} s`)));
      if (r.aprobado) {
        resumen.append(h('div', { class: 'pg-veredicto ok' }, r.primera_vez ? '🎉 ¡Ejercicio aprobado! Queda guardado en tu progreso.' : '✔ Sigue aprobado. ¡Bien!'));
      } else {
        resumen.append(h('div', { class: 'pg-veredicto' }, 'Lee el mensaje de la primera prueba en rojo: dice qué esperaba y qué revisar. Corrige, guarda (Ctrl+S) y vuelve a pulsar Corregir.'));
      }
      if (r.salida) {
        salida.append(h('details', { class: 'pg-salida' }, h('summary', {}, 'Lo que imprimió tu código'), h('pre', {}, r.salida)));
      }
      ej.estado = { aprobado: r.aprobado_registrado, intentos: r.intentos, fecha: null };
      vaciar(estado).append(estadoEj(ej));
      tarjeta.classList.toggle('aprobado', !!r.aprobado_registrado);
      app.recargar();
    } catch (e) {
      clearInterval(barrido);
      if (e.name === 'AbortError') return;
      pintarPruebasBase();
      mostrarError(resumen, e, { reintentar: corregir });
    } finally {
      btnCorregir.disabled = false;
      btnCorregir.textContent = '▶ Corregir';
    }
  }

  async function pedirPista() {
    btnPista.disabled = true;
    try {
      const r = await get(`/api/ejercicios/${encodeURIComponent(ej.id)}/pista`, { senal: app.ctx.senal });
      ej.pistas_usadas = r.usadas;
      pintarPistas(r.pistas);
      zonaPistas.lastElementChild?.classList.add('nueva');
    } catch (e) {
      if (e.name === 'AbortError') return;
    } finally {
      textoPista();
    }
  }
  return tarjeta;
}

// ------------------------------------------------------------------ caso práctico
export async function montarCaso(cont, app, nivel) {
  vaciar(cont);
  const niveles = app.datos()?.niveles || [];
  const cab = h('div', { class: 'pg-cab-vista' });
  cont.append(cab);
  selectorNivel(cab, niveles, nivel, (n) => app.irA('casos', { nivel: n }));

  const rejilla = h('div', { class: 'rejilla' });
  cont.append(rejilla);
  const pE = panel({
    numero: 1, titulo: `Caso práctico · nivel ${nivel}`, clase: 'col-8',
    queVes: 'Un problema realista de Nébula Café para aplicar lo del nivel. Se responde escribiendo (no es código) y se corrige con una rúbrica.',
  });
  const pD = panel({ numero: 2, titulo: 'Cómo entregarlo', clase: 'col-4', acento: 'llm', queVes: 'Los 3 pasos, con los comandos listos para copiar.' });
  rejilla.append(pE, pD);
  cargando(pE.cuerpo, 'Leyendo el caso…');
  let c;
  try {
    c = await get(`/api/caso/${nivel}`, { senal: app.ctx.senal, silencioso: true });
  } catch (e) {
    if (e.name === 'AbortError') return;
    mostrarError(pE.cuerpo, e, { reintentar: () => montarCaso(cont, app, nivel) });
    return;
  }
  vaciar(pE.cuerpo);
  if (!c.tiene) {
    pE.cuerpo.append(h('div', { class: 'vacio' }, 'Este nivel no tiene caso práctico.'));
    pD.cuerpo.append(h('p', { class: 'secundario' }, 'Nada que entregar aquí.'));
    return;
  }
  pE.cuerpo.append(h('div', { class: 'pg-md' }, mdCaso(c.markdown)), h('p', { class: 'secundario', style: { fontSize: '12px', marginTop: '12px' } }, `Archivo: ${c.archivo}`));

  if (c.registro) {
    const v = c.registro.max ? c.registro.puntaje / c.registro.max : 0;
    pE.ponerEstado(`ENTREGADO · ${c.registro.puntaje}/${c.registro.max}`, 'ok');
    pD.cuerpo.append(h('div', { class: 'pg-veredicto ok', style: { marginBottom: '12px' } },
      h('div', { class: 'pg-veredicto-t' }, `✔ Entregado: ${c.registro.puntaje}/${c.registro.max} (${pct(v)})`),
      `Corregido con ${c.registro.modo === 'ia' ? 'la IA local' : 'autoevaluación'} el ${String(c.registro.fecha || '').replace('T', ' ')}. Puedes volver a entregarlo para mejorar la nota.`));
  }
  const paso = (n, titulo, ...cuerpo) => h('div', { class: 'pg-paso-caso' }, h('div', { class: 'pg-paso-n mono' }, n), h('div', { class: 'pg-paso-c' }, h('div', { class: 'pg-paso-t' }, titulo), ...cuerpo));
  pD.cuerpo.append(
    paso('1', 'Crea tu plantilla de respuesta', lineaComando(c.comandos.plantilla, 'Muestra el caso y crea el archivo de respuesta con un encabezado por entregable'),
      h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, c.respuesta.existe ? 'Tu archivo ya existe:' : 'Se creará aquí:'),
      lineaArchivo(c.respuesta.archivo, c.respuesta.vscode, c.respuesta.ruta_absoluta)),
    paso('2', 'Escribe tu respuesta', h('div', { class: 'secundario', style: { fontSize: '13px' } }, 'Debajo de cada encabezado. Justifica con los conceptos del nivel y haz los cálculos que pida el enunciado.'),
      c.entregables?.length ? h('ul', { class: 'pg-entregables' }, c.entregables.map((e) => h('li', {}, e))) : null),
    paso('3', 'Pide la corrección', lineaComando(c.comandos.evaluar, 'La IA local (gemma3:4b) puntúa cada criterio de la rúbrica'),
      h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, conGlosario('Usa a la IA local como [[llm-como-juez|LLM como juez]]: útil, pero no infalible. Alternativa: te corriges tú con la solución de referencia:')),
      lineaComando(c.comandos.autoevaluar)),
    h('div', { class: 'etiqueta', style: { margin: '14px 0 6px' } }, `Rúbrica · ${c.max} puntos`),
    h('div', { class: 'pg-rubrica' }, c.rubrica.map((r) => h('details', { class: 'pg-rubrica-item' },
      h('summary', {}, h('span', {}, r.criterio), h('span', { class: 'mono pg-rubrica-max' }, `${r.max} pts`)),
      h('div', { class: 'secundario' }, r.descripcion)))),
    lectura('cada criterio se puntúa de 0 a su máximo; el caso pesa un 20 % de la nota del nivel.'));
}

// ------------------------------------------------------------------ markdown del caso (a mano, sin innerHTML)
function enLinea(texto) {
  const frag = document.createDocumentFragment();
  const re = /`([^`]+)`|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*\s][^*]*)\*|(?<![\w])_([^_\s][^_]*)_(?![\w])|\[([^\]]+)\]\(([^)]+)\)/g;
  let ultimo = 0;
  let m;
  while ((m = re.exec(texto))) {
    if (m.index > ultimo) frag.append(texto.slice(ultimo, m.index));
    if (m[1] !== undefined) frag.append(h('code', {}, m[1]));
    else if (m[2] !== undefined || m[3] !== undefined) frag.append(h('strong', {}, enLinea(m[2] ?? m[3])));
    else if (m[4] !== undefined || m[5] !== undefined) frag.append(h('em', {}, enLinea(m[4] ?? m[5])));
    else if (m[6] !== undefined) {
      const url = m[7];
      frag.append(/^https?:/.test(url) ? h('a', { href: url, target: '_blank', rel: 'noopener' }, m[6]) : h('span', {}, m[6]));
    }
    ultimo = re.lastIndex;
  }
  if (ultimo < texto.length) frag.append(texto.slice(ultimo));
  return frag;
}

/**
 * Markdown sencillo → nodos DOM: # títulos, párrafos, listas (- y 1.), **negrita**, *cursiva*, `código`,
 * ```bloques```, tablas | a | b |, citas > y separadores ---. Nunca usa innerHTML.
 * @param {string} md
 * @returns {DocumentFragment}
 */
export function mdCaso(md) {
  const frag = document.createDocumentFragment();
  const lineas = String(md || '').replace(/\r\n/g, '\n').split('\n');
  let i = 0;
  const esTabla = (l) => /^\s*\|.*\|\s*$/.test(l);
  const esSep = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
  const celdas = (l) => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  while (i < lineas.length) {
    const l = lineas[i];
    const t = l.trim();
    if (!t) { i++; continue; }
    if (t.startsWith('```')) {
      const codigo = [];
      i++;
      while (i < lineas.length && !lineas[i].trim().startsWith('```')) codigo.push(lineas[i++]);
      i++;
      frag.append(h('pre', {}, h('code', {}, codigo.join('\n'))));
      continue;
    }
    const tit = /^(#{1,6})\s+(.*)$/.exec(t);
    if (tit) {
      const n = Math.min(4, tit[1].length + 1);
      frag.append(h(`h${n}`, { class: `pg-md-h${tit[1].length}` }, enLinea(tit[2])));
      i++;
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(t)) { frag.append(h('hr')); i++; continue; }
    if (esTabla(l) && i + 1 < lineas.length && esSep(lineas[i + 1])) {
      const cab = celdas(l);
      i += 2;
      const filas = [];
      while (i < lineas.length && esTabla(lineas[i])) filas.push(celdas(lineas[i++]));
      frag.append(h('div', { class: 'tabla-envoltura pg-md-tabla' }, h('table', { class: 'tabla' },
        h('thead', {}, h('tr', {}, cab.map((c) => h('th', {}, enLinea(c))))),
        h('tbody', {}, filas.map((f) => h('tr', {}, f.map((c) => h('td', {}, enLinea(c)))))))));
      continue;
    }
    if (t.startsWith('>')) {
      const cita = [];
      while (i < lineas.length && lineas[i].trim().startsWith('>')) cita.push(lineas[i++].trim().replace(/^>\s?/, ''));
      frag.append(h('blockquote', { class: 'pg-md-cita' }, mdCaso(cita.join('\n'))));
      continue;
    }
    const vineta = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
    if (vineta.test(l)) {
      const numerada = /^\s*\d+[.)]/.test(l);
      const lista = h(numerada ? 'ol' : 'ul');
      while (i < lineas.length && vineta.test(lineas[i])) {
        const [, sangria, , contenido] = vineta.exec(lineas[i]);
        const li = h('li', {}, enLinea(contenido.replace(/^\[( |x)\]\s+/i, (x) => (x.toLowerCase().includes('x') ? '☑ ' : '☐ '))));
        if (sangria.length >= 2 && lista.lastElementChild) {
          let sub = lista.lastElementChild.querySelector(':scope > ul, :scope > ol');
          if (!sub) { sub = h(numerada ? 'ol' : 'ul'); lista.lastElementChild.append(sub); }
          sub.append(li);
        } else {
          lista.append(li);
        }
        i++;
        // líneas de continuación (sangradas, sin viñeta)
        while (i < lineas.length && /^\s{2,}\S/.test(lineas[i]) && !vineta.test(lineas[i])) {
          (lista.lastElementChild || li).append(' ', enLinea(lineas[i].trim()));
          i++;
        }
      }
      frag.append(lista);
      continue;
    }
    const parrafo = [];
    while (i < lineas.length && lineas[i].trim() && !/^(#{1,6}\s|```|>|(-{3,}|\*{3,})$)/.test(lineas[i].trim()) && !vineta.test(lineas[i])
      && !(esTabla(lineas[i]) && i + 1 < lineas.length && esSep(lineas[i + 1]))) {
      parrafo.push(lineas[i++].trim());
    }
    const p = h('p');
    parrafo.forEach((x, j) => { if (j) p.append(' '); p.append(enLinea(x)); });
    frag.append(p);
  }
  return frag;
}
