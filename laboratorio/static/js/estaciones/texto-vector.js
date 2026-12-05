/**
 * Estación #texto-vector — DEL TEXTO AL VECTOR (Y DE VUELTA).
 *
 * 01 · El viaje completo, paso a paso: texto → tokens → bge-m3 → vector → normalizar → guardar en Qdrant.
 *      (+ desplegable "Ver la petición REAL a Ollama" con 🔎 /api/embed vs /api/embeddings, tokens por modelo y puerto equivocado)
 * 02 · Comparador "hola" vs "Hola" vs "hola!" vs "saludos" vs "adiós" (predicción primero).
 *      (+ 02·b texto bien vs mal codificado 'Nébula' / 'NÃ©bula', 🔎 efecto en la búsqueda, 🔎 mayúsculas/tildes/Unicode)
 * 03 · Y de vuelta: del vector al texto (no hay descifrado exacto: se busca y se lee el payload; pero el vector SÍ filtra datos).
 * 04 · Experimentos "si haces esto → pasa esto": largo/corto, otro idioma, emojis, números, textos degenerados (+ 🔎 determinismo).
 * 05 · Ataque por diccionario: el vector delata nombre y monto (completo / truncado / binario / otro modelo).
 * 06 · Pooling: un texto con dos temas vs el promedio de sus frases.
 *
 * Endpoints propios: /api/texto_vector/{convertir, guardar, filas, de_vuelta, comparar} (laboratorio/api/texto_vector.py)
 * y /api/texto_vector_extra/* (laboratorio/api/texto_vector_extra.py; la parte visual vive en ./texto-vector/extra.js).
 */
import { get, post } from '../api.js';
import {
  COLORES, alfa, antesDespues, antesMedioDespues, animadorPasos, barcodeVector, barras, cargando, chip, chipsTokens,
  colorFuente, conGlosario, dispersion, esperar, experimento, formatear, h, heatmapVector, lectura, leyenda, medidor,
  movimientoReducido, mostrarError, panel, prediccion, segmentado, tuberia, vaciar,
} from '../componentes.js';
import { cargarCss, idCorto, listaRegistros, miniBarcode, registroRest } from './_rest-vista.js';
import {
  bloqueCodificacion, bloqueDeterminismo, desplegableOllama, panelAtaque, panelPooling, tarjetaDegenerados,
} from './texto-vector/extra.js';

// ------------------------------------------------------------------ estado del módulo
let limpiezas = [];
let destructoresEscena = [];
let turnoEscena = 0;
let refrescarFilas = null;
const st = { conv: null, guardado: null, nebula: undefined };

const EJEMPLOS = ['hola', 'Hola, ¿a qué hora abre Nébula Café?', 'hello', '👋', 'La Vesta 3000 muestra el error E-47'];

const recorta = (s, n) => { const t = String(s ?? '').replace(/\s+/g, ' ').trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };
const tokTxt = (t) => String(t.texto ?? '').replace(/^▁/, '␣');
const f3 = (x) => formatear(x, 3);

function franja(antes, despues) {
  const caja = (etq, contenido, clase) => h('div', { class: `tv-franja-caja ${clase}` }, h('span', { class: 'etiqueta' }, etq), h('div', { class: 'tv-franja-txt' }, contenido));
  return h('div', { class: 'tv-franja' }, caja('ANTES · entra', antes, 'antes'), h('span', { class: 'tv-franja-flecha', 'aria-hidden': 'true' }, '→'), caja('DESPUÉS · sale', despues, 'despues'));
}

function nota(texto) { return h('p', { class: 'tv-nota' }, conGlosario(texto)); }

function limpiarEscena(esc) {
  turnoEscena++;
  destructoresEscena.forEach((f) => { try { f(); } catch { /* nada */ } });
  destructoresEscena = [];
  vaciar(esc);
  return turnoEscena;
}

// ------------------------------------------------------------------ 01 · escena del modelo (SVG animado)
function escenaModelo(d, velocidad) {
  const toks = d.tokens.length > 7 ? [...d.tokens.slice(0, 6), { texto: `+${d.tokens.length - 6} más`, id: null, mas: true }] : d.tokens;
  const n = toks.length;
  const W = 880;
  const filaH = 38;
  const arriba = 56;
  const H = arriba + n * filaH + 34;
  const yDe = (i) => arriba + i * filaH + filaH / 2;
  const capas = [262, 372, 482, 592];
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'tv-modelo', role: 'img', 'aria-label': 'Animación: los tokens entran en el modelo bge-m3, se mezclan capa a capa y sale un único vector.' });
  const txt = (x, y, t, a = {}) => h('svg:text', { x, y, ...a }, t);
  svg.append(txt(12, 26, 'TOKENS (entran)', { class: 'tv-m-etq' }));
  svg.append(txt(214, 26, 'LO DEL MEDIO · bge-m3 (24 capas)', { class: 'tv-m-etq' }));
  svg.append(txt(690, 26, 'SALE', { class: 'tv-m-etq' }));

  // caja del modelo
  svg.append(h('svg:rect', { x: 204, y: 38, width: 440, height: H - 52, rx: 8, class: 'tv-m-caja' }));
  // aristas: tokens → capa 1, y capa k → capa k+1 (todos con todos = "atención")
  const aristas = [];
  toks.forEach((_, i) => {
    const l = h('svg:line', { x1: 182, y1: yDe(i), x2: capas[0], y2: yDe(i), class: 'tv-arista', 'data-fase': 0 });
    aristas.push(l); svg.append(l);
  });
  for (let k = 0; k < capas.length - 1; k++) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const l = h('svg:line', { x1: capas[k], y1: yDe(i), x2: capas[k + 1], y2: yDe(j), class: `tv-arista ${i === j ? 'recta' : ''}`, 'data-fase': k + 1 });
        aristas.push(l); svg.append(l);
      }
    }
  }
  // nodos
  const nodos = capas.map((x, k) => toks.map((_, i) => {
    const c = h('svg:circle', { cx: x, cy: yDe(i), r: 6, class: `tv-nodo ${k === capas.length - 1 && i !== 0 ? 'resto' : ''}`, 'data-fase': k + 1 });
    svg.append(c);
    return c;
  }));
  ['capa 1', 'capa 2', '…', 'capa 24'].forEach((t, k) => svg.append(txt(capas[k], H - 14, t, { class: 'tv-m-capa', 'text-anchor': 'middle' })));

  // fichas de tokens + su vector inicial (del diccionario)
  toks.forEach((t, i) => {
    const y = yDe(i);
    svg.append(h('svg:rect', { x: 10, y: y - 14, width: 128, height: 28, rx: 4, class: `tv-m-token ${t.especial ? 'especial' : ''}` }));
    svg.append(txt(18, y + 5, recorta(tokTxt(t), 11), { class: 'tv-m-token-txt' }));
    if (t.id != null) svg.append(txt(132, y + 4, String(t.id), { class: 'tv-m-token-id', 'text-anchor': 'end' }));
    if (!t.mas) {
      for (let b = 0; b < 6; b++) {
        const v = Math.sin((t.id ?? i) * 12.9898 + b * 78.233) * 0.5;
        svg.append(h('svg:rect', { x: 146 + b * 5, y: v >= 0 ? y - v * 22 : y, width: 3.5, height: Math.max(1, Math.abs(v) * 22), class: 'tv-m-vecini' }));
      }
    }
  });
  svg.append(txt(146, arriba - 8, 'vector inicial', { class: 'tv-m-mini' }));

  // salida: del primer token (<s>) en la última capa → un vector
  const salida = h('svg:g', { class: 'tv-m-salida' });
  const ySal = yDe(0);
  salida.append(h('svg:path', { d: `M${capas[3] + 8},${ySal} C${capas[3] + 50},${ySal} 640,${ySal} 684,${ySal}`, class: 'tv-m-flecha' }));
  const nb = 48;
  for (let b = 0; b < nb; b++) {
    const v = d.vector[b] / Math.max(1e-6, Math.abs(d.max), Math.abs(d.min));
    salida.append(h('svg:rect', { x: 690 + b * 3.6, y: v >= 0 ? ySal - v * 26 : ySal, width: 2.6, height: Math.max(0.8, Math.abs(v) * 26), class: 'tv-m-salbar' }));
  }
  salida.append(txt(690, ySal + 44, '1 vector · 1024 números', { class: 'tv-m-sal-txt' }));
  salida.append(txt(690, ySal + 60, '(el resumen que queda en <s>)', { class: 'tv-m-mini' }));
  svg.append(salida);

  let fase = -1;
  let temporizador = null;
  const pintar = () => {
    aristas.forEach((a) => a.classList.toggle('activa', +a.dataset.fase === fase));
    nodos.forEach((col, k) => col.forEach((c, i) => c.classList.toggle('activo', k === fase || (fase >= 4 && k === capas.length - 1 && i === 0))));
    if (fase >= 4) salida.classList.add('visible');
  };
  if (movimientoReducido()) {
    aristas.forEach((a) => a.classList.add('estatica'));
    salida.classList.add('visible');
  } else {
    temporizador = setInterval(() => {
      if (!svg.isConnected) { clearInterval(temporizador); return; }
      fase = (fase + 1) % 7;
      pintar();
    }, 620 / velocidad);
  }
  return { svg, destruir: () => clearInterval(temporizador) };
}

// ------------------------------------------------------------------ 01 · renderizadores de cada paso
function rTexto(esc, d) {
  const chars = Array.from(d.texto);
  esc.append(franja(`"${recorta(d.texto, 44)}"`, `${chars.length} caracteres · ${d.bytes_utf8} bytes`));
  esc.append(h('div', { class: 'tv-caracteres' },
    chars.slice(0, 64).map((ch, i) => h('span', {
      class: 'tv-car', style: { animationDelay: `${Math.min(i, 40) * 28}ms` },
      'data-tip': `carácter nº ${i}: "${ch}"\ncódigo ${ch.codePointAt(0)}`,
    }, h('b', {}, ch === ' ' ? '␣' : ch), h('small', {}, String(ch.codePointAt(0))))),
    chars.length > 64 ? h('span', { class: 'secundario' }, `… y ${chars.length - 64} más`) : null));
  esc.append(nota('Para el ordenador cada letra ya es un número (su código): "h" = 104, "o" = 111… Pero esos números **no dicen nada del significado**: "hola" y "saludos" no comparten ni una letra y significan casi lo mismo. Por eso hace falta un [[modelo]] que convierta el texto en números **con significado**.'));
}

function rTokens(esc, d) {
  const normales = d.tokens.filter((t) => !t.especial);
  esc.append(franja(`"${recorta(d.texto, 44)}"`, `${d.n_tokens} tokens: ${d.tokens.slice(0, 7).map(tokTxt).join('  ')}${d.n_tokens > 7 ? '  …' : ''}`));
  if (d.aviso) esc.append(h('div', { class: 'caja-aviso' }, '⚠ ', d.aviso));
  const cortado = h('div', { class: 'tv-texto-cortado', 'aria-label': 'Tu texto con cada token coloreado' });
  let pos = 0;
  normales.forEach((t, k) => {
    const ini = Math.max(t.inicio ?? 0, pos);
    const fin = t.fin ?? ini;
    if (ini > pos) cortado.append(d.texto.slice(pos, ini));
    if (fin > ini) cortado.append(h('span', { class: `tv-trozo t${k % 3}`, 'data-tip': `token "${t.texto}"${t.id != null ? ` · id ${t.id}` : ''}` }, d.texto.slice(ini, fin)));
    pos = Math.max(pos, fin);
  });
  if (pos < d.texto.length) cortado.append(d.texto.slice(pos));
  esc.append(h('div', { class: 'etiqueta' }, 'ASÍ SE CORTA TU TEXTO'), cortado);
  esc.append(h('div', { class: 'etiqueta', style: { marginTop: '10px' } }, 'LOS TOKENS Y SU NÚMERO (ID) EN EL DICCIONARIO'));
  chipsTokens(esc, d.tokens);
  esc.append(h('div', { class: 'fila', style: { marginTop: '8px' } },
    chip(`${normales.length} trozos de tu texto + ${d.n_tokens - normales.length} marcas especiales`),
    chip(`${d.ms_tokenizar} ms`),
    chip('diccionario de bge-m3: ~250 000 tokens')));
  const ej = normales[0];
  esc.append(nota(`El [[tokenizador]] de [[bge-m3]] corta tu texto en trozos que existen en su diccionario. ${ej ? `"${tokTxt(ej)}" es siempre el número ${ej.id ?? '—'}. ` : ''}El símbolo ␣ marca que ahí empieza una palabra. \`<s>\` y \`</s>\` son marcas de inicio y fin que añade el modelo. Las palabras raras se parten en varios trozos; las comunes suelen ser un solo token.`));
}

function rModelo(esc, d, c) {
  const ids = d.tokens.slice(0, 6).map((t) => t.id ?? '—').join(', ');
  esc.append(franja(`${d.n_tokens} tokens (ids ${ids}${d.n_tokens > 6 ? ', …' : ''})`, '1 vector de 1024 números para TODA la frase'));
  const m = escenaModelo(d, c.velocidad);
  destructoresEscena.push(m.destruir);
  esc.append(h('div', { class: 'tv-modelo-caja' }, m.svg));
  esc.append(h('ol', { class: 'tv-pasos-modelo' },
    h('li', {}, conGlosario('**Cada token entra como una lista de números** sacada de un diccionario (siempre la misma para ese token).')),
    h('li', {}, conGlosario('**En cada capa, cada token "mira" a todos los demás** y mezcla su significado con el de ellos ([[atencion|atención]]). Así "banco" en "me senté en el banco" acaba distinto que en "saqué dinero del banco".')),
    h('li', {}, conGlosario('**Tras 24 capas, el modelo se queda con el resumen** que acumuló el primer token (`<s>`): ese es tu [[embedding]], UN vector para la frase entera.'))));
  esc.append(h('div', { class: 'fila' }, chip(`${d.modelo} · ${d.ms_modelo} ms en tu PC`, 'vector'), chip('~568 millones de parámetros'), chip('24 capas')));
}

function barrita(v, escala) {
  const pct = Math.min(100, (Math.abs(v) / escala) * 50);
  return h('span', { class: 'tv-barrita' }, h('span', { class: 'tv-barrita-cero' }),
    h('span', { class: 'tv-barrita-rel', style: { left: v >= 0 ? '50%' : `${50 - pct}%`, width: `${pct}%`, background: v >= 0 ? COLORES.positivo : COLORES.negativo } }));
}

function rVector(esc, d) {
  esc.append(franja(`${d.n_tokens} tokens`, `1 vector · ${d.dimensiones} números (entre ${f3(d.min)} y ${f3(d.max)})`));
  const g = h('div', { class: 'tv-rejilla-2' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  esc.append(g);
  izq.append(h('div', { class: 'etiqueta' }, 'CÓDIGO DE BARRAS · las 1024 dimensiones en fila'));
  const bc = barcodeVector(izq, d.vector, { alto: 120, lectura: 'cada rayita es una [[dimension|dimensión]] · arriba = positivo, abajo = negativo · pasa el ratón para ver el número' });
  destructoresEscena.push(() => bc.destruir());
  izq.append(h('div', { class: 'etiqueta' }, 'LOS PRIMEROS 10 NÚMEROS'));
  const escala = Math.max(...d.vector.slice(0, 10).map(Math.abs), 1e-6);
  izq.append(h('table', { class: 'tabla tv-tabla-valores' },
    h('thead', {}, h('tr', {}, h('th', {}, 'dimensión'), h('th', { class: 'num' }, 'valor'), h('th', {}, ''))),
    h('tbody', {}, d.vector.slice(0, 10).map((v, i) => h('tr', {}, h('td', { class: 'mono' }, `#${i}`), h('td', { class: 'num' }, formatear(v, 4, { signo: true })), h('td', {}, barrita(v, escala))))),
    h('tfoot', {}, h('tr', {}, h('td', { colspan: 3, class: 'secundario' }, `… y otros ${d.dimensiones - 10} números`)))));
  der.append(h('div', { class: 'etiqueta' }, 'MAPA DE CALOR · el mismo vector en 32 × 32'));
  const hm = heatmapVector(der, d.vector, { tamanoMax: 330 });
  destructoresEscena.push(() => hm.destruir());
  der.append(h('div', { class: 'fila' }, chip(`mín ${f3(d.min)}`), chip(`máx ${f3(d.max)}`), chip(`media ${formatear(d.media, 4)}`), chip(`${d.ms_modelo} ms`, 'vector')));
  esc.append(nota('Ningún número por sí solo significa "saludo" o "café": el significado está **repartido entre los 1024**. Por eso no se lee un vector número a número: se **compara** con otros vectores (con el [[coseno]]).'));
}

function rNormalizar(esc, d) {
  esc.append(franja(`norma = ${f3(d.norma_cruda)} (salida cruda del modelo)`, `norma = ${f3(d.norma)} (vector normalizado)`));
  const g = h('div', { class: 'tv-rejilla-2' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  esc.append(g);
  izq.append(h('div', { class: 'etiqueta' }, 'LONGITUD DEL VECTOR (NORMA)'));
  barras(izq, [
    { etiqueta: 'ANTES · crudo', valor: d.norma_cruda, color: COLORES.texto2, detalle: 'lo que sale del modelo sin tocar' },
    { etiqueta: 'DESPUÉS · normalizado', valor: d.norma, color: COLORES.vector, detalle: 'cada número dividido por la norma' },
  ], { max: d.norma_cruda, formato: f3, lectura: 'barra = longitud de la flecha ([[norma]]) · la dirección (el significado) no cambia' });
  const c = d.vector_crudo;
  izq.append(h('div', { class: 'tv-formula' },
    h('div', {}, 'norma = √(x₀² + x₁² + … + x₁₀₂₃²)'),
    h('div', {}, `      = √(${c.slice(0, 3).map((x) => `${formatear(x, 3)}²`).join(' + ')} + …)`),
    h('div', {}, `      = ${f3(d.norma_cruda)}`),
    h('div', { class: 'tv-formula-2' }, `cada número ÷ ${f3(d.norma_cruda)}  →  norma = 1`)));
  der.append(h('div', { class: 'etiqueta' }, 'NÚMERO A NÚMERO'));
  der.append(h('table', { class: 'tabla tv-tabla-valores' },
    h('thead', {}, h('tr', {}, h('th', {}, 'dim.'), h('th', { class: 'num' }, 'antes'), h('th', { class: 'num' }, `÷ ${formatear(d.norma_cruda, 2)}`), h('th', { class: 'num' }, 'después'))),
    h('tbody', {}, c.slice(0, 5).map((x, i) => h('tr', {}, h('td', { class: 'mono' }, `#${i}`), h('td', { class: 'num' }, formatear(x, 4, { signo: true })), h('td', { class: 'num secundario' }, '→'), h('td', { class: 'num', style: { color: COLORES.vector } }, formatear(d.vector[i], 4, { signo: true })))))));
  der.append(h('div', { class: 'etiqueta' }, 'MISMA FORMA, DISTINTO TAMAÑO (fíjate en la escala)'));
  const b1 = barcodeVector(der, c, { alto: 46, color: COLORES.texto2, lectura: false });
  const b2 = barcodeVector(der, d.vector, { alto: 46, lectura: false });
  destructoresEscena.push(() => b1.destruir(), () => b2.destruir());
  esc.append(h('div', { class: d.coincide_con_embed ? 'caja-info' : 'caja-aviso' }, conGlosario(d.coincide_con_embed
    ? `✔ Comprobado: es exactamente el mismo vector que devuelve \`/api/embed\` (coseno ${formatear(d.coseno_con_embed, 6)}). Ollama ya lo entrega normalizado; aquí lo hicimos a mano para que veas el paso.`
    : `Ojo: el vector normalizado a mano y el de \`/api/embed\` tienen coseno ${formatear(d.coseno_con_embed, 6)}.`)));
  esc.append(nota('¿Para qué sirve? Con todos los vectores midiendo 1, el [[coseno]] entre dos textos es solo multiplicar y sumar ([[producto-punto]]). Comparar se vuelve rapidísimo, y solo cuenta la **dirección** (el significado), no el tamaño.'));
}

function filaBD(f, nueva = false) {
  const vista = (f.vista || []).map((x) => formatear(x, 3)).join(', ');
  return h('tr', { class: nueva ? 'tv-fila-nueva' : '' },
    h('td', { class: 'mono', 'data-tip': `id completo:\n${f.id}` }, idCorto(f.id)),
    h('td', { class: 'mono tv-bd-vec' }, `[${vista}, …]`),
    h('td', { class: 'mono tv-bd-payload' }, `{"texto": "${recorta(f.texto, 26)}", "fuente": "${f.fuente}"}`));
}

async function viajar(desde, hacia, duracion) {
  if (movimientoReducido() || !desde.isConnected || !hacia.isConnected) return;
  const a = desde.getBoundingClientRect();
  const b = hacia.getBoundingClientRect();
  const punto = h('div', { class: 'tv-viajero', 'aria-hidden': 'true' });
  document.body.append(punto);
  const x0 = a.left + a.width / 2 - 7;
  const y0 = a.top + a.height / 2 - 7;
  const x1 = b.left + 40;
  const y1 = b.top + b.height / 2 - 7;
  const anim = punto.animate([
    { transform: `translate(${x0}px, ${y0}px) scale(1)`, opacity: 0.2 },
    { transform: `translate(${(x0 + x1) / 2}px, ${Math.min(y0, y1) - 60}px) scale(1.4)`, opacity: 1, offset: 0.5 },
    { transform: `translate(${x1}px, ${y1}px) scale(0.8)`, opacity: 1 },
  ], { duration: duracion, easing: 'cubic-bezier(0.4, 0, 0.2, 1)' });
  try { await anim.finished; } catch { /* cancelada */ }
  punto.remove();
}

async function rGuardar(esc, d, c, ctx, tub, turno) {
  esc.append(franja('vector + texto original', 'una fila nueva (un punto) en la colección lab_experimentos de Qdrant'));
  const g = h('div', { class: 'tv-rejilla-2 tv-rejilla-guardar' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  esc.append(g);
  const origen = h('div', { class: 'tv-origen' }, h('span', { class: 'etiqueta' }, 'TU VECTOR'),
    miniBarcode(d.vector.slice(0, 128), { ancho: 150, alto: 26, tip: 'las primeras 128 de las 1024 dimensiones' }),
    h('span', { class: 'mono secundario' }, `"${recorta(d.texto, 22)}"`));
  const contadorN = h('b', { class: 'tv-contador-n' }, '…');
  const contadorNota = h('span', { class: 'secundario tv-contador-nota' }, '');
  izq.append(h('div', { class: 'fila-entre' }, origen,
    h('div', { class: 'tv-contador' }, h('span', { class: 'etiqueta' }, 'PUNTOS EN lab_experimentos'), contadorN, contadorNota)));
  const tbody = h('tbody');
  const tablaBD = h('div', { class: 'tv-bd' },
    h('div', { class: 'tv-bd-titulo' }, h('span', {}, '▦ TABLA · colección '), h('b', {}, 'lab_experimentos')),
    h('table', { class: 'tabla' }, h('thead', {}, h('tr', {}, h('th', {}, 'id'), h('th', {}, 'vector (1024 números)'), h('th', {}, 'payload (JSON)'))), tbody));
  izq.append(tablaBD);
  const regEl = h('div');
  izq.append(regEl);
  der.append(h('div', { class: 'etiqueta' }, 'MINI-MAPA 2D · dónde cae tu texto'));
  const mapaEl = h('div');
  der.append(mapaEl);
  cargando(tbody.appendChild(h('tr', {}, h('td', { colspan: 3 }))).firstChild, 'Guardando en Qdrant…');

  let r = st.guardado;
  let filas;
  try {
    if (!r || r.payload.texto !== d.texto.trim()) {
      r = await post('/api/texto_vector/guardar', { texto: d.texto }, { senal: ctx.senal });
      st.guardado = r;
      refrescarFilas?.();
    }
    filas = (await get('/api/texto_vector/filas', { senal: ctx.senal })).filas;
    if (st.nebula === undefined) {
      try { st.nebula = await get('/api/coleccion/puntos', { senal: ctx.senal, silencioso: true }); } catch (e) { if (e.name === 'AbortError') throw e; st.nebula = null; }
    }
  } catch (e) {
    if (e.name === 'AbortError' || turno !== turnoEscena) return;
    tub.error('guardar', 'falló');
    mostrarError(izq, e, { reintentar: () => { st.guardado = null; rGuardarDeNuevo(); } });
    return;
  }
  if (turno !== turnoEscena) return;
  const otras = filas.filter((f) => f.id !== r.id).slice(0, 5);
  vaciar(tbody).append(...otras.map((f) => filaBD(f)));
  if (!otras.length) tbody.append(h('tr', { class: 'tv-bd-vacia' }, h('td', { colspan: 3 }, '(la colección estaba vacía)')));
  contadorN.textContent = String(r.conteo_antes);
  await esperar(250 / c.velocidad).catch(() => {});
  await viajar(origen, tablaBD.querySelector('thead'), 1000 / c.velocidad);
  if (turno !== turnoEscena) return;
  tbody.querySelector('.tv-bd-vacia')?.remove();
  tbody.prepend(filaBD({ id: r.id, texto: r.payload.texto, fuente: r.payload.fuente, vista: r.vector.slice(0, 3) }, true));
  contadorN.textContent = String(r.conteo_despues);
  contadorN.classList.add('tv-salta');
  contadorNota.textContent = r.nuevo ? `${r.conteo_antes} → ${r.conteo_despues}: fila nueva` : 'igual: ya existía (mismo id → se sobrescribió)';
  const upsert = r.registros.find((x) => x.metodo === 'PUT' && x.url.includes('/points'));
  regEl.append(h('details', { class: 'tv-detalles' },
    h('summary', {}, conGlosario('Ver la petición REAL que se envió a [[qdrant|Qdrant]] (y su respuesta)')),
    registroRest(upsert, { titulo: 'el guardado se llama upsert: "inserta o, si el id ya existe, sobrescribe"' }),
    h('div', { class: 'etiqueta', style: { margin: '8px 0 4px' } }, 'TODAS LAS LLAMADAS DE ESTE GUARDADO'),
    listaRegistros(r.registros, { abrir: () => false })));
  izq.append(nota(`Un [[punto]] de Qdrant = **id** + **vector** + [[payload]]. El id sale del propio texto ([[id-estable]]): si guardas "${recorta(d.texto, 20)}" otra vez, se sobrescribe la misma fila en vez de duplicarla.`));
  tub.completar('guardar', r.nuevo ? `${r.conteo_antes} → ${r.conteo_despues} puntos` : 'sobrescrito');
  pintarMiniMapa(mapaEl, filas, r, d, c);

  function rGuardarDeNuevo() { const t = limpiarEscena(esc); rGuardar(esc, d, c, ctx, tub, t); }
}

async function pintarMiniMapa(cont, filas, r, d, c) {
  if (!st.nebula) {
    cont.append(h('div', { class: 'caja-info' }, conGlosario('Para ver el mapa necesitas los datos de práctica: ve al Panel de control (#inicio) y pulsa "Preparar datos de práctica". El mapa usa los trozos de Nébula Café como referencia ([[pca|PCA]]).')));
    return;
  }
  const base = st.nebula.puntos.map((p) => ({ id: p.id, x: p.x, y: p.y, color: colorFuente(p.fuente_indice), radio: 3.5, etiqueta: `${p.fuente} › ${p.seccion}` }));
  const exp = filas.filter((f) => f.xy && f.id !== r.id).map((f) => ({ id: f.id, x: f.xy[0], y: f.xy[1], color: COLORES.vector, forma: 'diamante', radio: 6, etiqueta: `tu texto: "${recorta(f.texto, 40)}"` }));
  const disp = dispersion(cont, [...base, ...exp], {
    alto: 320, ejes: { x: 'Eje 1 (PCA)', y: 'Eje 2 (PCA)' }, pista: 'rueda = zoom · arrastrar = mover',
    alPasar: (p) => p.etiqueta,
  });
  destructoresEscena.push(() => disp.destruir());
  leyenda(cont, [
    { color: COLORES.vector, etiqueta: 'tus textos guardados (lab_experimentos)' },
    { color: COLORES.top, etiqueta: 'el que acabas de guardar' },
    { color: COLORES.texto2, etiqueta: 'trozos de Nébula Café (un color por documento)', forma: 'circulo' },
  ]);
  cont.append(lectura('puntos cerca = significados parecidos · es una "sombra" en 2D de las 1024 dimensiones ([[pca|PCA]])'));
  if (r.xy) {
    disp.resaltar([r.id], { color: COLORES.top });
    await disp.agregarPunto({ id: r.id, x: r.xy[0], y: r.xy[1], color: COLORES.vector, forma: 'diamante', radio: 8, etiqueta: `"${recorta(d.texto, 30)}"`, mostrarEtiqueta: true }, { desde: 'arriba', duracion: 900 / c.velocidad });
  }
}

// ------------------------------------------------------------------ 01 · panel
function panelViaje(rejilla, ctx) {
  const p = panel({
    numero: 1, titulo: 'Del texto al vector, paso a paso', clase: 'col-12',
    queVes: 'Escribe un texto y pulsa **Convertir**. Verás los 6 pasos para guardar un texto en una base vectorial: [[token|tokens]] → modelo [[bge-m3]] → [[vector]] de 1024 números → [[normalizar|normalización]] → fila nueva en [[qdrant|Qdrant]]. Cada paso es clicable.',
    ayuda: 'Es lo mismo que pasa con cada [[chunk|trozo]] de los documentos cuando indexas en el nivel 3, y con tu pregunta cada vez que buscas. El paso 6 guarda de verdad tu texto en la colección **lab_experimentos** (tu caja de pruebas; la puedes ver en la estación "Dentro de Qdrant").',
  });
  rejilla.append(p);
  const entrada = h('input', { type: 'text', class: 'tv-entrada', value: 'hola', maxlength: 2000, 'aria-label': 'Texto a convertir', placeholder: 'Escribe un texto…' });
  const btn = h('button', { class: 'btn btn-primario' }, '▶ Convertir');
  p.cuerpo.append(h('div', { class: 'fila tv-entrada-fila' }, entrada, btn,
    h('span', { class: 'etiqueta' }, 'o prueba:'),
    EJEMPLOS.map((t) => h('button', { class: 'btn btn-chico btn-fantasma', onclick: () => { entrada.value = t; convertir(); } }, recorta(t, 26)))));

  const PASOS = [
    { id: 'texto', titulo: 'Texto', icono: 'T', color: COLORES.texto2 },
    { id: 'tokens', titulo: 'Tokens', icono: '▦', color: COLORES.texto },
    { id: 'modelo', titulo: 'bge-m3', icono: '◈', color: COLORES.vector },
    { id: 'vector', titulo: 'Vector', icono: '≡', color: COLORES.vector },
    { id: 'normalizar', titulo: 'Normalizar', icono: '÷', color: COLORES.vector },
    { id: 'guardar', titulo: 'Guardar en Qdrant', icono: '▤', color: COLORES.top },
  ];
  const tub = tuberia(p.cuerpo, PASOS, { mostrarDetalle: false, alClicPaso: (id) => { anim.pausar(); anim.irA(PASOS.findIndex((x) => x.id === id)); } });
  const animCont = h('div', { class: 'tv-animador' });
  const esc = h('div', { class: 'tv-escenario', 'aria-live': 'polite' });
  p.cuerpo.append(animCont, esc);
  desplegableOllama(p.cuerpo, ctx, () => entrada.value);

  const resumen = (i, d) => [
    `${Array.from(d.texto).length} caracteres`, `${d.n_tokens} tokens`, `${d.ms_modelo} ms`, `${d.dimensiones} números`,
    `norma ${formatear(d.norma_cruda, 1)} → 1`, '',
  ][i];
  function marcarTuberia(i) {
    tub.reiniciar();
    if (!st.conv) return;
    PASOS.forEach((pp, j) => { if (j < i) tub.completar(pp.id, resumen(j, st.conv)); });
    tub.activar(PASOS[i].id);
  }

  const renders = [rTexto, rTokens, rModelo, rVector, rNormalizar, null];
  const pintar = (i) => (c) => {
    const turno = limpiarEscena(esc);
    if (!st.conv) { esc.append(h('div', { class: 'vacio' }, 'Pulsa ▶ Convertir para empezar.')); return null; }
    if (i === 5) return rGuardar(esc, st.conv, c, ctx, tub, turno);
    renders[i](esc, st.conv, c);
    return null;
  };
  const anim = animadorPasos(animCont, {
    pasos: [
      { titulo: 'Texto', duracion: 2400, ejecutar: pintar(0), explicacion: 'Esto es lo que entra: tu texto tal cual. Para el ordenador ya son números (un código por letra), pero esos códigos no dicen nada del significado.' },
      { titulo: 'Tokens', duracion: 3200, ejecutar: pintar(1), explicacion: 'El [[tokenizador]] corta el texto en [[token|tokens]]: trozos de palabra que están en el diccionario de [[bge-m3]]. Cada uno tiene un número fijo (su id).' },
      { titulo: 'bge-m3', duracion: 5600, ejecutar: pintar(2), explicacion: 'Lo del medio: el [[modelo]] recibe los tokens; en cada capa cada token mezcla su significado con el de los demás ([[atencion|atención]]) y al final resume la frase entera en UN solo [[vector]].' },
      { titulo: 'Vector', duracion: 3600, ejecutar: pintar(3), explicacion: 'Sale un [[vector]] de 1024 números: el [[embedding]] de tu texto. Cada número es una [[dimension|dimensión]]. Siempre son 1024, escribas "hola" o un párrafo entero.' },
      { titulo: 'Normalizar', duracion: 3600, ejecutar: pintar(4), explicacion: 'Se divide cada número por la longitud total del vector (su [[norma]]) para que mida exactamente 1. Así comparar textos con el [[coseno]] es solo multiplicar y sumar.' },
      { titulo: 'Guardar en Qdrant', duracion: 3000, ejecutar: pintar(5), explicacion: 'El vector viaja a [[qdrant|Qdrant]] y se guarda como un [[punto]]: id + vector + [[payload]] (el texto original). Míralo aparecer en la tabla y en el mapa.' },
    ],
    alCambiar: (i) => { marcarTuberia(i); p.ponerEstado('vivo'); },
    alReiniciar: () => tub.reiniciar(),
    alTerminar: () => p.ponerEstado('LISTO', 'ok'),
  });
  limpiezas.push(() => anim.destruir());

  async function convertir({ reproducir = true } = {}) {
    const texto = entrada.value;
    if (!texto.trim()) { ctx.toast('Escribe algún texto primero.', { tipo: 'aviso' }); entrada.focus(); return; }
    anim.pausar();
    btn.disabled = true;
    p.ponerEstado('vivo');
    limpiarEscena(esc);
    cargando(esc, 'Convirtiendo con bge-m3…');
    try {
      st.conv = await post('/api/texto_vector/convertir', { texto }, { senal: ctx.senal });
      st.guardado = null;
      anim.reiniciar();
      if (reproducir) anim.reproducir(); else { await anim.irA(0); p.ponerEstado(null); }
    } catch (e) {
      if (e.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(esc, e, { reintentar: () => convertir({ reproducir }) });
    } finally {
      btn.disabled = false;
    }
  }
  btn.onclick = () => convertir();
  entrada.addEventListener('keydown', (e) => { if (e.key === 'Enter') convertir(); });
  convertir({ reproducir: false });
}

// ------------------------------------------------------------------ 02 · comparador
const VARIANTES = ['hola', 'Hola', 'hola!', 'saludos', 'adiós'];
const NOTAS = { Hola: 'con mayúscula', 'hola!': 'con exclamación', saludos: 'sinónimo', 'adiós': 'lo contrario' };

async function panelComparador(rejilla, ctx) {
  const p = panel({
    numero: 2, titulo: 'Comparador: ¿cuánto cambia el vector?', acento: 'consulta', clase: 'col-12',
    queVes: 'Cinco textos parecidos a "hola". Primero **predices**; luego ves cómo cambian sus [[token|tokens]] y su [[vector]], número a número, y cuánto se parecen según el [[coseno]].',
    ayuda: 'La **diferencia elemento a elemento** es restar los dos vectores dimensión por dimensión: si las rayitas son cortas, los vectores casi coinciden. El [[coseno]] lo resume en un solo número (1 = misma dirección). La [[distancia-euclidiana]] mide lo mismo de otra forma: el largo del vector diferencia.',
  });
  rejilla.append(p);
  const tarjetas = h('div', { class: 'tv-variantes' });
  const cuerpo = h('div', { class: 'tv-comp' });
  const izq = h('div', { class: 'pila tv-comp-izq' });
  const der = h('div', { class: 'pila tv-comp-der' });
  cuerpo.append(izq, der);
  p.cuerpo.append(tarjetas, cuerpo);
  bloqueCodificacion(p.cuerpo, ctx);
  cargando(der, 'Calculando los 5 vectores con bge-m3…');

  let datos;
  try {
    datos = await post('/api/texto_vector/comparar', { textos: VARIANTES }, { senal: ctx.senal });
  } catch (e) {
    if (e.name !== 'AbortError') mostrarError(der, e, { reintentar: () => { p.remove(); panelComparador(rejilla, ctx); } });
    return;
  }
  const items = datos.items;
  const cosVar = items.slice(1).map((i) => i.coseno_con_base);
  const mejor = cosVar.indexOf(Math.max(...cosVar));
  let revelado = false;
  let seleccion = 1 + mejor;
  let destruir = [];

  function pintarTarjetas() {
    vaciar(tarjetas).append(...items.map((it, i) => h('button', {
      class: `tv-variante ${i === 0 ? 'base' : ''} ${revelado && i === seleccion ? 'activa' : ''}`, type: 'button', disabled: !revelado || i === 0 ? true : null,
      onclick: () => { seleccion = i; pintarTarjetas(); pintarComparacion(); },
    }, h('span', { class: 'tv-variante-txt' }, `"${it.texto}"`),
      h('span', { class: 'etiqueta' }, i === 0 ? 'la base' : (NOTAS[it.texto] || 'tu variante')),
      h('span', { class: 'tv-variante-cos' }, i === 0 ? 'coseno 1.000' : revelado ? `coseno ${f3(it.coseno_con_base)}` : 'coseno ?'))));
  }

  function pintarComparacion() {
    destruir.forEach((f) => f()); destruir = [];
    vaciar(der);
    const a = items[0];
    const b = items[seleccion];
    const dif = b.vector.map((x, i) => x - a.vector[i]);
    const escala = Math.max(...a.vector.map(Math.abs), ...b.vector.map(Math.abs));
    const g = h('div', { class: 'tv-comp-grid' });
    const vis = h('div', { class: 'pila' });
    const lado = h('div', { class: 'pila tv-comp-lado' });
    g.append(vis, lado);
    der.append(g);

    vis.append(h('div', { class: 'etiqueta' }, '1 · LOS TOKENS'));
    const filaTok = (it, etq) => { const f = h('div', { class: 'tv-tok-fila' }, h('span', { class: 'mono tv-tok-etq' }, etq)); chipsTokens(f, it.tokens); return f; };
    vis.append(filaTok(a, `"${a.texto}"`), filaTok(b, `"${b.texto}"`));
    vis.append(h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, '2 · LOS VECTORES (misma escala para poder comparar)'));
    const etqVec = (t, color) => h('div', { class: 'tv-vec-etq', style: { color } }, t);
    vis.append(etqVec(`"${a.texto}"`, COLORES.vector));
    destruir.push(barcodeVector(vis, a.vector, { alto: 52, escala, lectura: false }).destruir);
    vis.append(etqVec(`"${b.texto}"`, COLORES.vector));
    destruir.push(barcodeVector(vis, b.vector, { alto: 52, escala, lectura: false }).destruir);
    vis.append(etqVec(`DIFERENCIA número a número ("${b.texto}" − "${a.texto}")`, '#c9d4e5'));
    destruir.push(barcodeVector(vis, dif, { alto: 52, escala, color: '#c9d4e5', lectura: 'rayitas cortas = los dos vectores casi coinciden en esa dimensión · misma escala que arriba' }).destruir);

    const ordenDims = dif.map((x, i) => [i, x]).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]));
    const cambian = dif.filter((x) => Math.abs(x) > 0.01).length;
    lado.append(h('div', { class: 'etiqueta' }, `3 · ¿CUÁNTO SE PARECEN "${a.texto}" Y "${b.texto}"?`));
    medidor(lado, b.coseno_con_base, { etiqueta: 'similitud coseno' });
    lado.append(h('div', { class: 'fila' }, chip(`distancia ${f3(b.distancia_con_base)}`), chip(`${cambian} de 1024 dims cambian > 0.01`)));
    lado.append(h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, `Las 3 dimensiones que más cambian: ${ordenDims.slice(0, 3).map(([i, x]) => `#${i} (${formatear(x, 3, { signo: true })})`).join(', ')}`));

    der.append(h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, '4 · ANTES Y DESPUÉS EN MAPA DE CALOR (pulsa DESLIZADOR para comparar arrastrando)'));
    const ha = h('div');
    const hb = h('div');
    destruir.push(heatmapVector(ha, a.vector, { escala, tamanoMax: 280, lectura: false }).destruir);
    destruir.push(heatmapVector(hb, b.vector, { escala, tamanoMax: 280, lectura: false }).destruir);
    antesDespues(der, { antes: ha, despues: hb, etiquetas: [`"${a.texto}"`, `"${b.texto}"`], modo: 'lado' });

    der.append(h('div', { class: 'etiqueta', style: { marginTop: '6px' } }, '5 · TODOS CONTRA "hola"'));
    barras(der, items.slice(1).map((it, i) => ({ etiqueta: `"${it.texto}"`, valor: it.coseno_con_base, color: i + 1 === seleccion ? COLORES.vector : alfa(COLORES.vector, 0.45), detalle: NOTAS[it.texto] || 'tu variante' })),
      { max: 1, min: 0, lectura: 'barra más larga = vector más parecido al de "hola" (coseno)', alClic: (dd) => { seleccion = items.findIndex((x) => `"${x.texto}"` === dd.etiqueta); pintarTarjetas(); pintarComparacion(); } });
  }

  // tu propia variante
  const propia = h('input', { type: 'text', placeholder: 'Escribe tu variante (ej.: "holaaa")', maxlength: 200, 'aria-label': 'Tu propia variante' });
  const btnPropia = h('button', { class: 'btn btn-chico' }, 'Comparar con "hola"');
  async function compararPropia() {
    const t = propia.value.trim();
    if (!t) return;
    btnPropia.disabled = true;
    try {
      const r = await post('/api/texto_vector/comparar', { textos: ['hola', t] }, { senal: ctx.senal });
      const it = r.items[1];
      const ya = items.findIndex((x, i) => i >= VARIANTES.length);
      if (ya >= 0) items.splice(ya, 1, it); else items.push(it);
      revelado = true;
      seleccion = items.indexOf(it);
      pintarTarjetas(); pintarComparacion();
    } catch (e) { if (e.name !== 'AbortError') ctx.toast(e.message, { tipo: 'error' }); }
    finally { btnPropia.disabled = false; }
  }
  btnPropia.onclick = compararPropia;
  propia.addEventListener('keydown', (e) => { if (e.key === 'Enter') compararPropia(); });

  function revelar() {
    revelado = true;
    pintarTarjetas();
    pintarComparacion();
    saltar.remove();
  }
  pintarTarjetas();
  vaciar(der).append(h('div', { class: 'tv-candado' }, h('span', { class: 'tv-candado-ico' }, '🔒'), h('div', {}, 'Primero haz tu predicción. Luego verás aquí los tokens, los vectores y la diferencia número a número.')));
  prediccion(izq, {
    pregunta: '¿Cuál de estos 4 textos tendrá el vector MÁS parecido al de "hola"?',
    opciones: VARIANTES.slice(1).map((t) => `"${t}" (${NOTAS[t]})`),
    correcta: mejor,
    alRevelar: async () => { revelar(); },
    explicacion: () => {
      const orden = items.slice(1, VARIANTES.length).map((it) => it).sort((x, y) => y.coseno_con_base - x.coseno_con_base);
      const adios = items[4];
      return `Resultado real: ${orden.map((o) => `"${o.texto}" ${f3(o.coseno_con_base)}`).join(' · ')}. Cambiar una mayúscula o añadir "!" cambia los [[token|tokens]] (míralos a la derecha), y eso mueve un poco el vector, pero el significado casi no cambia. "saludos" no comparte ni una letra con "hola" y aun así queda cerca: el [[embedding]] guarda significado, no letras. Ojo con "adiós" (lo contrario): da ${f3(adios.coseno_con_base)}, no un número negativo. En [[bge-m3]] casi todos los textos comparten una parte del vector, así que en la práctica los valores van de ~0.4 a 1: lo que importa es comparar unos con otros.`;
    },
  });
  const saltar = h('button', { class: 'btn btn-chico btn-fantasma', onclick: revelar }, 'Saltar la predicción y ver los datos');
  izq.append(saltar, h('div', { class: 'tv-propia' }, h('span', { class: 'etiqueta' }, '¿Y SI PRUEBAS TU PROPIA VARIANTE?'), h('div', { class: 'fila' }, propia, btnPropia)));
  limpiezas.push(() => destruir.forEach((f) => f()));
}

// ------------------------------------------------------------------ 03 · y de vuelta
function aBasura(v) {
  return v.slice(0, 44).map((x) => String.fromCharCode(33 + (Math.floor(Math.abs(x) * 100000) % 94))).join('');
}

function panelDeVuelta(rejilla, ctx) {
  const p = panel({
    numero: 3, titulo: 'Y de vuelta: ¿del vector al texto?', acento: 'top', clase: 'col-12',
    queVes: 'Las filas que hay guardadas en Qdrant. Elige una e intenta volver del vector al texto. Spoiler: un [[embedding]] no se "descifra" como un código (no hay una operación inversa exacta), así que un [[rag|RAG]] recupera el texto guardado al lado, en el [[payload]]. Pero ojo: que no se descifre **no** significa que sea secreto (panel 05).',
    ayuda: 'Un embedding es como una **huella digital**: con la huella sola no puedes dibujar la cara de la persona, pero si tienes las huellas de 500 sospechosos, sí sabes quién es. Muchísimos textos distintos dan vectores casi iguales, así que no hay una vuelta atrás única y exacta; por eso las bases vectoriales guardan el texto original en el payload. Pero el vector **sí filtra información**: comparándolo con candidatos se adivinan el tema y datos concretos ([[ataque-por-diccionario|ataque por diccionario]], panel 05), y métodos como [[vec2text]] (2023) reconstruyen buena parte de un texto corto. Conclusión: los embeddings **no anonimizan**; protégelos como al texto.',
  });
  rejilla.append(p);
  const g = h('div', { class: 'tv-vuelta' });
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  g.append(izq, der);
  p.cuerpo.append(g);
  const listaCont = h('div', { class: 'tv-filas' });
  const btnRef = h('button', { class: 'btn btn-chico btn-fantasma', title: 'Volver a leer las filas de Qdrant' }, '↻');
  izq.append(h('div', { class: 'fila-entre' }, h('span', { class: 'etiqueta' }, 'FILAS EN lab_experimentos · elige una'), btnRef), listaCont);
  const predCont = h('div');
  const demoCont = h('div', { class: 'pila' });
  der.append(predCont, demoCont);
  let filas = [];
  let seleccion = null;
  let predicho = false;

  function pintarFilas() {
    vaciar(listaCont);
    if (!filas.length) {
      listaCont.append(h('div', { class: 'caja-info' }, 'Todavía no hay filas guardadas. Convierte un texto en el panel 01 (el paso 6 lo guarda) o pulsa aquí:',
        h('div', { style: { marginTop: '8px' } }, h('button', {
          class: 'btn btn-chico btn-primario',
          onclick: async (e) => { e.target.disabled = true; try { await post('/api/texto_vector/guardar', { texto: 'hola' }, { senal: ctx.senal }); await cargar(); } catch { e.target.disabled = false; } },
        }, 'Guardar "hola" ahora'))));
      return;
    }
    listaCont.append(...filas.map((f) => h('button', {
      class: `tv-fila ${seleccion?.id === f.id ? 'activa' : ''}`, type: 'button',
      onclick: () => elegir(f),
    }, h('span', { class: 'mono tv-fila-id' }, idCorto(f.id)), h('span', { class: 'tv-fila-txt' }, `"${recorta(f.texto, 40)}"`),
      miniBarcode(f.mini, { ancho: 70, alto: 18 }), h('span', { class: 'etiqueta' }, f.fuente))));
  }
  async function cargar() {
    try {
      const r = await get('/api/texto_vector/filas', { senal: ctx.senal, silencioso: true });
      filas = r.filas;
      if (seleccion && !filas.find((f) => f.id === seleccion.id)) seleccion = null;
      pintarFilas();
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(listaCont, e, { reintentar: cargar });
    }
  }
  refrescarFilas = cargar;
  btnRef.onclick = cargar;

  function elegir(f) {
    seleccion = f;
    pintarFilas();
    if (predicho) demo(f);
    else { vaciar(demoCont).append(h('div', { class: 'caja-aviso' }, `Elegiste "${recorta(f.texto, 30)}". Ahora responde la predicción de arriba.`)); }
  }

  async function demo(f) {
    if (!f) { vaciar(demoCont).append(h('div', { class: 'caja-aviso' }, 'Elige una fila de la lista para hacer el experimento.')); return null; }
    cargando(demoCont, 'Buscando con el vector en Qdrant…');
    p.ponerEstado('vivo');
    let r;
    try {
      r = await post('/api/texto_vector/de_vuelta', { id: f.id, k: 5 }, { senal: ctx.senal });
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(demoCont, e, { reintentar: () => demo(f) });
      p.ponerEstado('ERROR', 'error');
      return null;
    }
    p.ponerEstado(null);
    vaciar(demoCont);
    const amd = antesMedioDespues(demoCont, { etiquetas: ['ANTES · solo el vector', 'LO DEL MEDIO · dos intentos', 'DESPUÉS · el texto'] });
    amd.antes.append(h('div', { class: 'mono secundario', style: { fontSize: '12px' } }, `punto ${idCorto(r.punto.id)}`));
    barcodeVector(amd.antes, r.punto.vector, { alto: 64, lectura: false });
    amd.antes.append(h('p', { class: 'tv-nota' }, '1024 números. ¿Dónde está escrita la palabra? En ningún sitio concreto.'));
    amd.medio.append(
      h('div', { class: 'tv-intento mal' }, h('b', {}, '✖ Intento 1 · leer los números como letras'),
        h('code', { class: 'tv-basura' }, aBasura(r.punto.vector)),
        h('p', {}, 'Sale basura. Los números no guardan las letras: guardan una "impresión" del significado. Y como muchos textos distintos dan vectores casi iguales, no hay un descifrado exacto. (Eso no lo hace secreto: comparándolo con candidatos se adivinan datos → panel 05.)')),
      h('div', { class: 'tv-intento bien' }, h('b', {}, '✔ Intento 2 · buscar ese vector en Qdrant'),
        h('p', {}, conGlosario('Le pedimos a [[qdrant|Qdrant]] los 5 [[punto|puntos]] más cercanos a este vector ([[top-k]], medido con el [[coseno]]) y leemos su [[payload]].')),
        h('details', { class: 'tv-detalles' }, h('summary', {}, 'Ver la petición de búsqueda real'), registroRest(r.registros[1]))));
    const yo = r.vecinos[0];
    amd.despues.append(
      h('div', { class: 'tv-recuperado' }, h('span', { class: 'etiqueta' }, 'payload.texto del vecino nº 1'), h('q', {}, yo?.texto ?? '—')),
      yo ? chip(yo.es_el_mismo ? `score ${f3(yo.score)} ≈ 1 → ¡es él mismo!` : `score ${f3(yo.score)}`, 'top') : null);
    const maxS = Math.max(1, ...r.vecinos.map((v) => v.score));
    barras(amd.despues, r.vecinos.map((v) => ({ etiqueta: `"${recorta(v.texto, 24)}"`, valor: v.score, color: v.es_el_mismo ? COLORES.top : alfa(COLORES.top, 0.5), detalle: v.texto })),
      { max: maxS, min: 0, lectura: 'el nº 1 es su propio texto (≈ 1.000); los siguientes son los textos más parecidos' });
    if (r.vecinos_nebula.length) {
      amd.despues.append(h('div', { class: 'etiqueta', style: { marginTop: '8px' } }, 'Y EN LOS DOCUMENTOS DE NÉBULA CAFÉ, LO MÁS PARECIDO:'),
        h('ul', { class: 'tv-nebula' }, r.vecinos_nebula.map((v) => h('li', { 'data-tip': v.texto }, h('span', { class: 'mono', style: { color: COLORES.top } }, f3(v.score)), ` ${v.fuente} › ${v.seccion}`))));
    }
    demoCont.append(h('div', { class: 'caja-info tv-huella' }, h('b', {}, '🫆 La idea clave: '),
      conGlosario('un [[embedding]] es como una huella digital. Sirve para **reconocer y comparar** (el vecino nº 1 es él mismo, con score ≈ 1), pero no se **descifra** de vuelta al texto exacto. Por eso [[qdrant|Qdrant]] guarda el texto original en el [[payload]], al lado del vector: buscar con el vector → leer el payload. Eso es exactamente lo que hace la parte de [[recuperacion|recuperación]] de un [[rag|RAG]].')),
      h('div', { class: 'caja-aviso tv-x-ojo' }, h('b', {}, '⚠ Pero no es secreto: '),
        conGlosario('"no se descifra" ≠ "no revela nada". Reconocer también sirve para **espiar**: si comparas un vector robado con una lista de frases candidatas, la más parecida delata el tema, nombres y montos ([[fuga-de-informacion|fuga de información]]). '),
        h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', onclick: () => document.querySelector('.tv-x-ataque')?.closest('.panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }, 'Verlo en el panel 05 →')));
    return r;
  }

  prediccion(predCont, {
    pregunta: 'Tienes solo el vector de una fila (1024 números). ¿Puedes convertirlo de vuelta en su texto?',
    opciones: ['Sí: el modelo hace la operación al revés', 'No hay una operación inversa exacta: un RAG busca ese vector y lee el texto guardado en el payload', 'No, y además el vector no revela nada del texto'],
    correcta: 1,
    alRevelar: async () => { predicho = true; if (!seleccion && filas.length) { seleccion = filas[0]; pintarFilas(); } return demo(seleccion); },
    explicacion: 'El modelo solo funciona en un sentido (texto → vector). Muchos textos distintos dan vectores casi iguales, así que no hay forma de "deshacer" la cuenta de manera exacta. Lo que hace un [[rag|RAG]] es **buscar**: el vecino más cercano a un vector guardado es él mismo (score ≈ 1), y su [[payload]] contiene el texto original. Ojo con la opción C: es falsa. El vector **sí** revela información; en el panel 05 un atacante adivina nombre y monto solo con el vector.',
  });
  cargar();
}

// ------------------------------------------------------------------ 04 · experimentos
const LARGO = 'Hola, ¿qué tal? Te escribo para preguntarte a qué hora abre Nébula Café los domingos, porque quiero ir con mis amigos a probar el café de especialidad y la tarta de zanahoria.';
const EXPERIMENTOS = [
  {
    tipo: 'largo', textos: ['hola', LARGO],
    siHaces: `Conviertes **"hola"** y una frase de ${LARGO.length} caracteres.`,
    pregunta: '¿Cuántos números tendrá el vector de la frase larga?',
    opciones: ['Más de 1024: hay más texto que guardar', 'Exactamente 1024, igual que "hola"', 'Menos de 1024'],
    correcta: 1,
    explicar: (r) => `Los dos vectores tienen exactamente **${r.dimensiones}** números, aunque uno tiene ${r.items[0].n_tokens} [[token|tokens]] y el otro ${r.items[1].n_tokens}. El modelo siempre resume en un vector de tamaño fijo. Por eso los documentos largos se cortan en [[chunk|trozos]]: meter un libro entero en 1024 números diluye los detalles. (Coseno entre ambos: ${f3(r.items[1].coseno_con_base)}.)`,
  },
  {
    tipo: 'cos', textos: ['hola', 'hello', 'bonjour', 'buenos días', 'mesa'],
    siHaces: 'Comparas **"hola"** con "hello" (inglés), "bonjour" (francés), "buenos días" y "mesa".',
    pregunta: '¿Cómo será el coseno entre "hola" y "hello"?',
    opciones: ['Bajo, como con "mesa": son palabras distintas', 'Alto: bge-m3 entiende varios idiomas y los acerca', 'Exactamente 1: significan lo mismo'],
    correcta: 1,
    explicar: (r) => `"hello" da ${f3(r.items[1].coseno_con_base)} y "bonjour" ${f3(r.items[2].coseno_con_base)}, muy por encima de "mesa" (${f3(r.items[4].coseno_con_base)}). [[bge-m3]] aprendió con más de 100 idiomas a poner cerca las frases que significan lo mismo. No llega a 1 porque el idioma también deja huella en el vector. Por eso puedes preguntar en inglés a documentos en español.`,
  },
  {
    tipo: 'cos', textos: ['👋', 'hola', 'adiós', 'gato', '☕'],
    siHaces: 'Comparas el emoji **👋** (mano que saluda) con "hola", "adiós", "gato" y otro emoji, ☕.',
    pregunta: '¿A qué palabra se parecerá más el emoji 👋?',
    opciones: ['"hola"', '"adiós"', '"gato": los emojis no tienen significado'],
    correcta: 0,
    explicar: (r) => `👋 se parece más a "hola" (${f3(r.items[1].coseno_con_base)}) que a "adiós" (${f3(r.items[2].coseno_con_base)}) o "gato" (${f3(r.items[3].coseno_con_base)}): el modelo vio ese emoji en muchos saludos. Sorpresa: lo que más se le parece es otro emoji, ☕ (${f3(r.items[4].coseno_con_base)}). El vector también guarda "qué tipo de cosa es" (un emoji), no solo lo que significa.`,
  },
  {
    tipo: 'cos', textos: ['3', 'tres', 'three', '30', 'gato'],
    siHaces: 'Comparas el número **"3"** con "tres", "three" (inglés), "30" y "gato".',
    pregunta: '¿Qué se parecerá más a "3"?',
    opciones: ['"tres"', '"three"', '"30"'],
    correcta: 1,
    explicar: (r) => `"3" se parece más a "three" (${f3(r.items[2].coseno_con_base)}) que a "tres" (${f3(r.items[1].coseno_con_base)}), y "30" queda en ${f3(r.items[3].coseno_con_base)}. Una explicación probable: el modelo vio muchísimo más texto en inglés que en español. Lección práctica: los números y los códigos (como el error E-47) no siempre se entienden bien "por significado"; para eso existe la búsqueda por palabras clave ([[bm25|BM25]]).`,
  },
];

function pintarExperimento(resEl, r, ex) {
  if (ex.tipo === 'largo') {
    const [a, b] = r.items;
    resEl.append(h('table', { class: 'tabla tv-tabla-valores' },
      h('thead', {}, h('tr', {}, h('th', {}, 'texto'), h('th', { class: 'num' }, 'caracteres'), h('th', { class: 'num' }, 'tokens'), h('th', { class: 'num' }, 'números del vector'))),
      h('tbody', {}, [a, b].map((it) => h('tr', {}, h('td', {}, `"${recorta(it.texto, 34)}"`), h('td', { class: 'num' }, it.texto.length), h('td', { class: 'num' }, it.n_tokens), h('td', { class: 'num', style: { color: COLORES.top, fontWeight: 700 } }, it.vector.length))))));
    const esc = Math.max(...a.vector.map(Math.abs), ...b.vector.map(Math.abs));
    resEl.append(h('div', { class: 'tv-dos-mini' },
      h('span', { class: 'etiqueta' }, '"hola"'), miniBarcode(a.vector, { ancho: 300, alto: 26, escala: esc }),
      h('span', { class: 'etiqueta' }, 'frase larga'), miniBarcode(b.vector, { ancho: 300, alto: 26, escala: esc })),
      lectura('mismo largo: 1024 rayitas en los dos'));
    return;
  }
  barras(resEl, r.items.slice(1).map((it) => ({ etiqueta: `"${it.texto}"`, valor: it.coseno_con_base, color: COLORES.vector, detalle: `${it.n_tokens} tokens` })),
    { max: 1, min: 0, lectura: `coseno con "${r.items[0].texto}" · barra más larga = más parecido` });
  const toks = h('div', { class: 'tv-exp-toks' });
  r.items.forEach((it) => { const f = h('div', { class: 'tv-tok-fila chica' }, h('span', { class: 'mono tv-tok-etq' }, `"${recorta(it.texto, 12)}"`)); chipsTokens(f, it.tokens, { escalonado: 0 }); toks.append(f); });
  resEl.append(h('details', { class: 'tv-detalles' }, h('summary', {}, 'Ver los tokens de cada texto'), toks));
}

function panelExperimentos(rejilla, ctx) {
  const p = panel({
    numero: 4, titulo: 'Experimentos: si haces esto → pasa esto', clase: 'col-12',
    queVes: 'Cinco preguntas rápidas. Elige tu predicción y el laboratorio lo comprueba en vivo con [[bge-m3]]. Los números son reales, no inventados.',
    ayuda: 'Todos usan el [[coseno]] entre vectores [[normalizar|normalizados]]: 1 = misma dirección. En bge-m3, dos textos sin relación suelen dar ~0.4-0.5, no 0.',
  });
  rejilla.append(p);
  const grid = h('div', { class: 'tv-experimentos' });
  p.cuerpo.append(grid);
  for (const ex of EXPERIMENTOS) {
    const caja = h('div', { class: 'tv-exp' });
    grid.append(caja);
    experimento(caja, {
      siHaces: ex.siHaces, pregunta: ex.pregunta, opciones: ex.opciones, correcta: ex.correcta,
      explicacion: (_e, _a, r) => (r && r.items ? ex.explicar(r) : `No pude comprobarlo en vivo: ${r?.message || 'error desconocido'}.`),
      ejecutar: async (resEl) => {
        try {
          const r = await post('/api/texto_vector/comparar', { textos: ex.textos }, { senal: ctx.senal });
          pintarExperimento(resEl, r, ex);
          return r;
        } catch (e) {
          if (e.name !== 'AbortError') mostrarError(resEl, e);
          return e;
        }
      },
    });
  }
  tarjetaDegenerados(grid, ctx);
  bloqueDeterminismo(p.cuerpo, ctx);
}

// ------------------------------------------------------------------ estación
export default {
  id: 'texto-vector',
  titulo: 'Del texto al vector',
  icono: '⌬',

  async montar(contenedor, ctx) {
    limpiezas = [cargarCss('texto-vector')];
    destructoresEscena = [];
    st.conv = null; st.guardado = null; st.nebula = undefined;
    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⌬'), 'Del texto al vector (y de vuelta)'),
        h('p', { class: 'subtitulo' }, conGlosario('Mira cómo "hola" se convierte en [[token|tokens]], luego en un [[vector]] de 1024 números y por fin en una fila de [[qdrant|Qdrant]]. Y descubre por qué no hay un camino de vuelta exacto, cómo se recupera el texto igualmente… y por qué el vector aun así delata información.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Nivel 2 · Embeddings')));
    leyenda(contenedor, [
      { color: COLORES.vector, etiqueta: 'vectores / embeddings' },
      { color: COLORES.consulta, etiqueta: 'predicción / lo que comparas' },
      { color: COLORES.top, etiqueta: 'guardado / resultado correcto' },
      { color: COLORES.error, etiqueta: 'lo que no funciona o se filtra' },
    ]);
    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);
    panelViaje(rejilla, ctx);
    panelComparador(rejilla, ctx);
    panelDeVuelta(rejilla, ctx);
    panelExperimentos(rejilla, ctx);
    panelAtaque(rejilla, ctx);
    panelPooling(rejilla, ctx);
  },

  desmontar() {
    turnoEscena++;
    destructoresEscena.forEach((f) => { try { f(); } catch { /* nada */ } });
    destructoresEscena = [];
    limpiezas.forEach((f) => { try { f(); } catch { /* nada */ } });
    limpiezas = [];
    refrescarFilas = null;
    document.querySelectorAll('.tv-viajero').forEach((el) => el.remove());
  },
};
