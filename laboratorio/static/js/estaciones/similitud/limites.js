/**
 * Estación #similitud · submódulo de límites del embedding.
 *
 *  panelPolisemia → panel 05 «Una palabra, varios significados» (N2.27): palabra sola frente a palabra en contexto,
 *                   medida contra cada significado. 🔎 otros modelos (nomic-embed-text, all-minilm).
 *  panelLimites   → panel 06 «Lo que un vector no distingue» (N2.28): orden invertido, comparativos, negación,
 *                   precios, códigos y fechas frente a paráfrasis reales y otro tema. 🔎 los mismos pares en 3 modelos.
 *
 * Endpoints: POST /api/similitud/cruce (filas × columnas, por modelo) y /api/similitud/pares_modelos.
 */
import { post } from '../../api.js';
import {
  COLORES, barras, cargando, conGlosario, h, leyenda, lectura, mostrarError, panel, prediccion, segmentado, vaciar,
} from '../../componentes.js';
import { colorCoseno, conSigno, fasesVerticales, fijo, profundizar, sp } from './util.js';

const MODELOS = ['bge-m3', 'nomic-embed-text', 'all-minilm'];

// =====================================================================================
// PANEL 05 · POLISEMIA
// =====================================================================================
/** contexto[i] usa la palabra con el significado[i]. */
const PALABRAS = {
  cola: {
    palabra: 'cola',
    contextos: ['hice cola media hora para pagar', 'el perro movía la cola de alegría', 'pega las piezas con cola blanca'],
    significados: ['esperar turno en una fila', 'rabo de un animal', 'pegamento'],
    pistas: ['pagar', 'perro', 'pega'],
  },
  banco: {
    palabra: 'banco',
    contextos: ['me senté en el banco a leer bajo los árboles', 'fui al banco a abrir una cuenta de ahorros'],
    significados: ['asiento para descansar', 'entidad financiera que guarda dinero'],
    pistas: ['senté', 'ahorros'],
  },
  gato: {
    palabra: 'gato',
    contextos: ['el gato duerme en el sofá', 'usé el gato para cambiar la rueda'],
    significados: ['mascota felina', 'herramienta para levantar el auto'],
    pistas: ['sofá', 'rueda'],
  },
};

/** Parte una frase en palabras y marca la palabra estudiada. */
function chipsFrase(frase, palabra) {
  const objetivo = palabra.toLowerCase();
  return h('div', { class: 'sim-chips' }, frase.split(/\s+/).map((w) => {
    const es = w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '') === objetivo;
    return h('span', { class: `sim-chip ${es ? 'objetivo' : 'vecina'}` }, w);
  }));
}

export function panelPolisemia(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Una palabra, varios significados', acento: 'consulta',
    queVes: 'Una palabra con varios significados ([[polisemia]]) medida **sola** y **dentro de frases**, contra una definición de cada significado. Primero predices; luego ves cómo el contexto mueve el [[vector]] hacia el significado correcto.',
    ayuda: 'Cada barra es un [[coseno]] medido en vivo con [[bge-m3]]. La palabra sola no sabe qué significado le toca, así que su vector queda a medio camino. En una frase, el modelo mezcla la información de las palabras vecinas ([[atencion|atención]]) antes de resumir todo en un vector ([[pooling]]).',
  });
  rejilla.append(p);

  let actual = 'cola';
  const zonaSel = h('div', { class: 'fila', style: { gap: '8px 12px' } }, h('span', { class: 'etiqueta' }, 'Palabra'));
  segmentado(zonaSel, Object.keys(PALABRAS).map((k) => ({ valor: k, texto: `«${k}»` })), { valor: actual, alCambiar: (v) => { actual = v; cargar(); } });
  const zona = h('div');
  p.cuerpo.append(zonaSel, zona);

  let datos = null;
  async function cargar() {
    const caso = PALABRAS[actual];
    cargando(zona, `Midiendo «${caso.palabra}» con bge-m3…`);
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/similitud/cruce', { filas: [caso.palabra, ...caso.contextos], columnas: caso.significados, modelos: ['bge-m3'] }, { senal: ctx.senal });
      datos = { caso, m: r.resultados[0].matriz, ms: r.resultados[0].ms };
      p.ponerEstado(null);
      pintar();
    } catch (e) {
      if (e?.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(zona, e, { reintentar: cargar, vaciarAntes: true });
    }
  }

  function pintar() {
    const { caso, m } = datos;
    vaciar(zona);
    const sola = m[0];
    // el contexto que más cambia el parecido con «su» significado es el que se pregunta
    const deltas = caso.contextos.map((_, i) => m[i + 1][i] - sola[i]);
    const iPreg = deltas.indexOf(Math.max(...deltas));
    const d = deltas[iPreg];
    const correcta = d > 0.05 ? 0 : d < -0.05 ? 2 : 1;
    const resultado = h('div', { class: 'oculto' });
    prediccion(zona, {
      titulo: '¿Qué crees que pasará?',
      pregunta: `Pones «${caso.palabra}» dentro de la frase «${caso.contextos[iPreg]}». Comparada con «${caso.palabra}» **sola**, ¿qué pasa con su parecido a «${caso.significados[iPreg]}»?`,
      opciones: ['Sube: el contexto elige ese significado', 'Se queda igual: la palabra es la misma', 'Baja: la frase tiene palabras que estorban'],
      correcta,
      alRevelar: async () => { resultado.classList.remove('oculto'); return d; },
      explicacion: () => `Con «${caso.palabra}» sola: **${fijo(sola[iPreg])}**. Dentro de la frase: **${fijo(m[iPreg + 1][iPreg])}** (${conSigno(d, 3)}). ${d > 0.05 ? 'El contexto **empuja** el vector hacia el significado que toca.' : 'Aquí el contexto casi no lo movió: el significado más frecuente de la palabra pesa mucho.'} Abajo tienes el antes, lo del medio y el después con todos los significados.`,
    });
    zona.append(resultado);

    const f = fasesVerticales(resultado, [`«${caso.palabra}» sola`, 'el modelo lee las palabras vecinas', 'cada frase frente a cada significado']);
    // ANTES
    const rango = Math.max(...sola) - Math.min(...sola);
    barras(f.antes, caso.significados.map((s, j) => ({ etiqueta: s, valor: sola[j], color: COLORES.vector, detalle: `coseno entre «${caso.palabra}» y «${s}»` })),
      { min: 0, max: 1, lectura: `«${caso.palabra}» sola frente a cada significado · entre el más y el menos parecido hay solo ${fijo(rango, 2)}` });
    f.antes.append(h('p', { class: 'secundario' }, conGlosario(rango < 0.1
      ? `Las barras casi empatan: sin contexto, el vector de «${caso.palabra}» queda **a medio camino** entre sus significados.`
      : `Una barra destaca un poco: sin contexto, el modelo se inclina por el significado **más frecuente** en lo que leyó («${caso.significados[sola.indexOf(Math.max(...sola))]}»).`)));
    // LO DEL MEDIO
    f.medio.append(
      h('div', { class: 'pila', style: { gap: '6px' } }, caso.contextos.map((c) => chipsFrase(c, caso.palabra))),
      leyenda(null, [{ color: COLORES.consulta, etiqueta: `la palabra que buscas: «${caso.palabra}»` }, { color: COLORES.texto2, etiqueta: 'palabras vecinas (le dan contexto)' }]),
      h('p', {}, conGlosario(`El modelo no lee «${caso.palabra}» aislada: en cada capa, cada [[token]] mira a los demás ([[atencion|atención]]) y toma información de ellos. Palabras como ${caso.pistas.slice(0, 2).map((w) => `«${w}»`).join(' o ')} tiran de «${caso.palabra}» hacia significados distintos. Al final, todos los tokens se resumen en **un solo vector** de 1024 números ([[pooling]]).`)));
    // DESPUÉS
    const grupos = h('div', { class: 'sim-grupos' });
    f.despues.append(grupos);
    let aciertos = 0;
    caso.contextos.forEach((c, i) => {
      const fila = m[i + 1];
      const gana = fila.indexOf(Math.max(...fila));
      if (gana === i) aciertos += 1;
      const caja = h('div', { class: 'sim-grupo' },
        h('div', { class: 'sim-grupo-tit' }, `«${c}»`, ' ', gana === i ? sp('vr', '✔ elige el significado correcto') : sp('vn', `✖ sigue ganando «${caso.significados[gana]}»`)));
      barras(caja, caso.significados.map((s, j) => ({
        etiqueta: s, valor: fila[j], color: j === gana ? COLORES.top : COLORES.vector,
        detalle: `${fijo(fila[j])} (sola: ${fijo(sola[j])}, cambio ${conSigno(fila[j] - sola[j], 3)})`,
      })), { min: 0, max: 1, lectura: null });
      caja.append(h('div', { class: 'mono secundario', style: { fontSize: '12px' } }, `con «${caso.significados[i]}»: ${fijo(sola[i])} sola → ${fijo(fila[i])} en la frase (${conSigno(fila[i] - sola[i], 3)})`));
      grupos.append(caja);
    });
    f.despues.append(
      leyenda(null, [{ color: COLORES.top, etiqueta: 'significado que gana' }, { color: COLORES.vector, etiqueta: 'los demás significados' }]),
      lectura('barra verde = el significado al que más se parece esa frase · pasa el ratón para ver el cambio frente a la palabra sola'),
      h('div', { class: 'caja-info' }, conGlosario(`**Resultado:** ${aciertos} de ${caso.contextos.length} frases eligen su significado. ${aciertos < caso.contextos.length ? 'Cuando una falla, el contexto sí empujó (mira el cambio), pero no lo bastante para vencer al significado dominante. ' : ''}**Consejo:** en [[rag|RAG]], una consulta de una sola palabra («${caso.palabra}») es ambigua; con una frase («${caso.contextos[0]}») el vector apunta a lo que de verdad buscas.`)));
  }
  cargar();

  // 🔎 Profundizar · otros modelos
  p.cuerpo.append(profundizar('¿todos los modelos lo distinguen igual de bien?', (cuerpo) => {
    cuerpo.append(h('p', {}, conGlosario('Los modelos antiguos como word2vec (2013) daban **un único vector por palabra**, fuera cual fuera la frase: «cola» era siempre el mismo punto. Los modelos **contextuales** (BERT en 2018, [[bge-m3]] hoy) recalculan cada [[token]] mirando a sus vecinos. Pero no todos lo hacen igual de bien en español. Mide la palabra elegida arriba con tres modelos:')));
    const zonaM = h('div');
    const btn = h('button', { class: 'btn btn-chico btn-primario', type: 'button' }, '▶ Medir con bge-m3, nomic-embed-text y all-minilm');
    cuerpo.append(h('div', { class: 'fila' }, btn), zonaM);
    btn.onclick = async () => {
      const caso = PALABRAS[actual];
      btn.disabled = true;
      cargando(zonaM, 'Midiendo con tres modelos (la primera vez Ollama tiene que cargarlos)…');
      try {
        const r = await post('/api/similitud/cruce', { filas: [caso.palabra, ...caso.contextos], columnas: caso.significados, modelos: MODELOS }, { senal: ctx.senal });
        vaciar(zonaM);
        const t = h('table', { class: 'tabla' },
          h('thead', {}, h('tr', {}, h('th', {}, 'modelo'), caso.contextos.map((c) => h('th', {}, `«${c}»`)), h('th', { class: 'num' }, 'aciertos'))),
          h('tbody', {}, r.resultados.map((res) => {
            let ok = 0;
            const celdas = caso.contextos.map((_, i) => {
              const fila = res.matriz[i + 1];
              const gana = fila.indexOf(Math.max(...fila));
              if (gana === i) ok += 1;
              return h('td', {}, gana === i ? sp('vr', '✔ ') : sp('vn', '✖ '), caso.significados[gana], h('div', { class: 'mono secundario', style: { fontSize: '11px' } }, fila.map((v) => fijo(v, 2)).join(' · ')));
            });
            return h('tr', {}, h('td', { class: 'mono' }, `${res.modelo} (${res.dimensiones})`), celdas, h('td', { class: 'num' }, sp(ok === caso.contextos.length ? 'vr' : 'vn', `${ok}/${caso.contextos.length}`)));
          })));
        zonaM.append(h('div', { class: 'tabla-envoltura' }, t),
          lectura(`cada celda: el significado que gana para esa frase y debajo los cosenos con ${caso.significados.map((s) => `«${s}»`).join(' · ')}`),
          h('p', { class: 'secundario' }, conGlosario('nomic-embed-text y all-minilm se entrenaron sobre todo con inglés (y nomic espera prefijos como «search_query: », que aquí no usamos). Por eso, en español, pueden no mover la palabra hacia el significado correcto: elegir el modelo importa tanto como la fórmula.')));
      } catch (e) {
        if (e?.name !== 'AbortError') mostrarError(zonaM, e, { reintentar: () => btn.click() });
      } finally { btn.disabled = false; }
    };
  }));
  return p;
}

// =====================================================================================
// PANEL 06 · LO QUE UN VECTOR NO DISTINGUE
// =====================================================================================
const BATERIA = [
  { tipo: 'distinto', que: 'orden invertido', a: 'El perro mordió al hombre', b: 'El hombre mordió al perro' },
  { tipo: 'distinto', que: 'orden invertido', a: 'Ana le debe dinero a Luis', b: 'Luis le debe dinero a Ana' },
  { tipo: 'distinto', que: 'comparativo', a: 'El latte es más caro que el capuccino', b: 'El latte es más barato que el capuccino' },
  { tipo: 'distinto', que: 'negación', a: 'El Alfajor Lunar contiene gluten', b: 'El Alfajor Lunar no contiene gluten' },
  { tipo: 'distinto', que: 'precio', a: 'El Café Aurora cuesta $3.900', b: 'El Café Aurora cuesta $9.300' },
  { tipo: 'distinto', que: 'código', a: 'La Vesta 3000 muestra el error E-47', b: 'La Vesta 3000 muestra el error E-74' },
  { tipo: 'distinto', que: 'fecha', a: 'Abrimos el 3 de mayo', b: 'Abrimos el 5 de marzo' },
  { tipo: 'igual', que: 'paráfrasis', a: 'El perro mordió al hombre', b: 'Un perro atacó a un señor a mordiscos' },
  { tipo: 'igual', que: 'paráfrasis', a: 'La cafetería abre a las 7:00', b: 'Abrimos a las siete de la mañana' },
  { tipo: 'otro', que: 'otro tema', a: 'El perro mordió al hombre', b: 'La cafetería abre a las 7:00' },
];
const COLOR_TIPO = { distinto: COLORES.error, igual: COLORES.top, otro: COLORES.texto2 };
const NOMBRE_TIPO = { distinto: 'significan algo distinto', igual: 'significan lo mismo', otro: 'otro tema' };

/** Palabras de una frase con el número de su posición en la frase A: así se ve que B usa las mismas, en otro orden. */
function chipsNumerados(frase, posiciones) {
  return h('div', { class: 'sim-chips' }, frase.split(/\s+/).map((w) => {
    const k = w.toLowerCase();
    return h('span', { class: 'sim-chip' }, w, posiciones[k] ? h('sup', { class: 'sim-chip-n' }, posiciones[k]) : null);
  }));
}

export function panelLimites(rejilla, ctx, { numero, irAParte2 }) {
  const p = panel({
    numero, titulo: 'Lo que un vector no distingue', acento: 'error',
    queVes: 'Diez parejas de frases. Siete **dicen cosas distintas** pero usan casi las mismas palabras (orden invertido, «más caro / más barato», un «no», un precio, un código, una fecha); dos **dicen lo mismo** con otras palabras; una es de **otro tema**. ¿Las distingue el [[coseno]]?',
    ayuda: 'El modelo resume toda la frase en un solo [[vector]] ([[pooling]]). Ese resumen guarda muy bien **de qué se habla** y bastante mal los detalles finos: quién hace qué, el sentido de un comparativo, una negación, cifras y códigos. Por eso [[rag|RAG]] combina la [[busqueda-semantica|búsqueda semántica]] con [[bm25|BM25]], [[reranking]] y [[filtro|filtros]].',
  });
  rejilla.append(p);
  const zona = h('div');
  p.cuerpo.append(zona);

  async function cargar() {
    cargando(zona, 'Midiendo las 10 parejas con bge-m3…');
    p.ponerEstado('vivo');
    try {
      const r = await post('/api/similitud/pares', { pares: BATERIA.map(({ a, b }) => ({ a, b })) }, { senal: ctx.senal });
      p.ponerEstado(null);
      pintar(r.pares.map((x) => x.coseno));
    } catch (e) {
      if (e?.name === 'AbortError') return;
      p.ponerEstado('ERROR', 'error');
      mostrarError(zona, e, { reintentar: cargar, vaciarAntes: true });
    }
  }

  function pintar(cs) {
    vaciar(zona);
    const inv = cs[0];
    const para = cs[7];
    const correcta = Math.abs(inv - para) < 0.01 ? 2 : inv > para ? 1 : 0;
    const resultado = h('div', { class: 'oculto' });
    prediccion(zona, {
      pregunta: '¿Qué pareja crees que dará el coseno **más alto**?',
      opciones: ['«El perro mordió al hombre» / «Un perro atacó a un señor a mordiscos» (significan lo mismo)', '«El perro mordió al hombre» / «El hombre mordió al perro» (significan lo contrario)', 'Empatan'],
      correcta,
      alRevelar: async () => { resultado.classList.remove('oculto'); return cs; },
      explicacion: () => `Orden invertido: **${fijo(inv)}**. Paráfrasis real: **${fijo(para)}**. ${inv > para ? 'Para el modelo, cambiar quién muerde a quién se parece **más** que decir lo mismo con otras palabras.' : 'Aquí la paráfrasis gana, pero por poco.'} Las mismas palabras dan casi el mismo vector. Abajo, por qué, y las otras ocho parejas.`,
    });
    zona.append(resultado);
    const f = fasesVerticales(resultado, ['dos frases con las mismas palabras', 'el modelo lo resume todo en un vector', 'diez parejas ordenadas por coseno']);
    // ANTES
    const posiciones = Object.fromEntries(BATERIA[0].a.toLowerCase().split(/\s+/).map((w, i) => [w, i + 1]));
    f.antes.append(chipsNumerados(BATERIA[0].a, posiciones), chipsNumerados(BATERIA[0].b, posiciones),
      lectura('el número pequeño es la posición de cada palabra en la frase A · B usa las mismas palabras en otro orden'));
    // LO DEL MEDIO
    f.medio.append(h('div', { class: 'sim-pool' },
      h('div', { class: 'sim-pool-col' }, h('div', { class: 'etiqueta' }, 'tokens de A'), chipsNumerados('el perro mordió al hombre', posiciones)),
      h('div', { class: 'sim-pool-flecha' }, '→ mezclar y promediar →'),
      h('div', { class: 'sim-pool-col' }, h('div', { class: 'etiqueta' }, 'un vector para A'), h('div', { class: 'sim-pool-vec va mono' }, '[0.012, −0.045, … 1024]'))),
    h('div', { class: 'sim-pool' },
      h('div', { class: 'sim-pool-col' }, h('div', { class: 'etiqueta' }, 'tokens de B'), chipsNumerados('el hombre mordió al perro', posiciones)),
      h('div', { class: 'sim-pool-flecha' }, '→ mezclar y promediar →'),
      h('div', { class: 'sim-pool-col' }, h('div', { class: 'etiqueta' }, 'un vector para B'), h('div', { class: 'sim-pool-vec vb mono' }, '[0.013, −0.044, … 1024]'))),
    h('p', {}, conGlosario(`El modelo sí ve algo del orden (por eso no da exactamente 1), pero al resumir toda la frase en un vector ([[pooling]]) pesa mucho **qué palabras aparecen** y poco **en qué posición**. Resultado: cos = **${fijo(inv)}**. (Los números del vector de arriba son ilustrativos; los reales los ves en la parte 2.)`)),
    h('div', { class: 'fila' }, h('button', { class: 'btn btn-chico', type: 'button', onclick: () => irAParte2(BATERIA[0].a, BATERIA[0].b) }, '↑ Ver la cuenta real de esta pareja (parte 2)')));
    // DESPUÉS
    const orden = cs.map((c, i) => i).sort((x, y) => cs[y] - cs[x]);
    barras(f.despues, orden.map((i) => ({
      etiqueta: `${BATERIA[i].que}`, valor: cs[i], color: COLOR_TIPO[BATERIA[i].tipo],
      detalle: `«${BATERIA[i].a}» / «${BATERIA[i].b}» → ${fijo(cs[i])} (${NOMBRE_TIPO[BATERIA[i].tipo]})`,
    })), { min: 0, max: 1, lectura: 'ordenadas de mayor a menor coseno · pasa el ratón para ver las dos frases' });
    f.despues.append(leyenda(null, Object.keys(COLOR_TIPO).map((k) => ({ color: COLOR_TIPO[k], etiqueta: NOMBRE_TIPO[k] }))));
    const distintas = cs.filter((_, i) => BATERIA[i].tipo === 'distinto');
    const iguales = cs.filter((_, i) => BATERIA[i].tipo === 'igual');
    const otro = cs[cs.length - 1];
    const porEncima = distintas.filter((c) => c >= Math.min(...iguales)).length;
    f.despues.append(h('div', { class: 'caja-aviso' }, conGlosario(`**${porEncima} de ${distintas.length}** parejas que dicen cosas distintas puntúan igual o más que la paráfrasis menos parecida (${fijo(Math.min(...iguales))}). Las rojas van de ${fijo(Math.min(...distintas))} a ${fijo(Math.max(...distintas))}; «otro tema» se queda en ${fijo(otro)}. El coseno separa muy bien **temas**, pero no **detalles**.`)),
    h('div', { class: 'caja-info' }, conGlosario('**Qué hacer en RAG:** para códigos y cifras exactas, [[bm25|BM25]] o [[busqueda-hibrida|búsqueda híbrida]] (busca «E-47» letra a letra); para el sentido fino, un [[reranking|reranker]] tipo [[cross-encoder]] que lee pregunta y trozo **juntos**; para fechas o categorías, [[filtro|filtros]] por [[metadatos]]. Y siempre, que el [[llm]] lea el trozo completo antes de responder.')));
    // tabla de parejas
    const t = h('table', { class: 'tabla' },
      h('thead', {}, h('tr', {}, h('th', {}, 'qué cambia'), h('th', {}, 'frase A'), h('th', {}, 'frase B'), h('th', { class: 'num' }, 'coseno'))),
      h('tbody', {}, BATERIA.map((x, i) => h('tr', { style: { cursor: 'pointer' }, onclick: () => irAParte2(x.a, x.b), 'data-tip': 'clic: ver la cuenta completa en la parte 2' },
        h('td', {}, sp('', h('span', { class: 'sim-punto', style: { background: COLOR_TIPO[x.tipo] } }), x.que)), h('td', {}, x.a), h('td', {}, x.b), h('td', { class: 'num mono' }, fijo(cs[i]))))));
    f.despues.append(h('div', { class: 'tabla-envoltura' }, t));
  }
  cargar();

  // 🔎 Profundizar · tres modelos
  p.cuerpo.append(profundizar('¿pasa con todos los modelos?', (cuerpo) => {
    cuerpo.append(h('p', {}, conGlosario('Mide las mismas diez parejas con tres modelos. Fíjate en el **orden** dentro de cada columna (no compares números entre modelos: cada uno tiene su escala).')));
    const zonaM = h('div');
    const btn = h('button', { class: 'btn btn-chico btn-primario', type: 'button' }, '▶ Medir con bge-m3, nomic-embed-text y all-minilm');
    cuerpo.append(h('div', { class: 'fila' }, btn), zonaM);
    btn.onclick = async () => {
      btn.disabled = true;
      cargando(zonaM, 'Midiendo con tres modelos…');
      try {
        const r = await post('/api/similitud/pares_modelos', { pares: BATERIA.map(({ a, b }) => ({ a, b })), modelos: MODELOS }, { senal: ctx.senal });
        vaciar(zonaM);
        const t = h('table', { class: 'tabla' },
          h('thead', {}, h('tr', {}, h('th', {}, 'pareja'), r.resultados.map((res) => h('th', { class: 'num' }, `${res.modelo} (${res.dimensiones})`)))),
          h('tbody', {}, BATERIA.map((x, i) => h('tr', {},
            h('td', {}, h('span', { class: 'sim-punto', style: { background: COLOR_TIPO[x.tipo] } }), `${x.que}: «${x.b}»`),
            r.resultados.map((res) => {
              const v = res.cosenos[i];
              return h('td', { class: 'num mono', style: { background: colorCoseno(v), color: Math.pow(Math.max(0, v), 1.3) > 0.55 ? '#04121a' : COLORES.texto } }, fijo(v));
            })))));
        const resumen = r.resultados.map((res) => {
          const inv = res.cosenos[0];
          const par = res.cosenos[7];
          return `**${res.modelo}**: orden invertido ${fijo(inv)} vs paráfrasis ${fijo(par)}`;
        }).join(' · ');
        zonaM.append(h('div', { class: 'tabla-envoltura' }, t), lectura('más verde = coseno más alto'), h('p', {}, conGlosario(`${resumen}. Es un límite de **comprimir una frase en un solo vector**, no un fallo de un modelo concreto.`)));
      } catch (e) {
        if (e?.name !== 'AbortError') mostrarError(zonaM, e, { reintentar: () => btn.click() });
      } finally { btn.disabled = false; }
    };
  }));
  return p;
}
