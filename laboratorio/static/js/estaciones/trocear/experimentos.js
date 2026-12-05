/**
 * Paneles 07 y 08 de la estación #trocear.
 *   07 Dilución (N4.07): «Se admiten perros con correa» + 0, 1, 2, 4, 8, 16 párrafos de relleno →
 *      coseno con «¿Puedo llevar mi perro?», una línea por modelo de embeddings.
 *   08 Tablas (N4.03): la tabla de precios de menu.md en 4 formatos y su score frente a una pregunta de precio.
 * Endpoints: POST /api/trocear_extra/dilucion · /tabla · /responder
 */
import { post } from '../../api.js';
import {
  COLORES, barras, cargando, chip, conGlosario, deslizador, h, lectura, leyenda, mostrarError, panel, segmentado, vaciar,
} from '../../componentes.js';
import { f3, graficoLineas, prediccionViva, profundizar, tresFases } from './util.js';

// bge-m3 (el modelo del curso) va en cian = vectores; los demás en tonos apagados, lejos de los semánticos.
const COLOR_MODELO = { 'bge-m3': COLORES.vector, 'nomic-embed-text': '#cbb79a', 'all-minilm': '#d6a2ad', 'qwen3-embedding:4b': '#a9b4d0' };

// =====================================================================================
// 07 · Dilución
// =====================================================================================
export function panelDilucion(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Dilución: un solo vector para un texto cada vez más largo', acento: 'consulta',
    queVes: 'Una frase sobre perros a la que le voy pegando 1, 2, 4, 8 y 16 párrafos que hablan de **otras cosas**. Cada texto completo se convierte en **un solo** [[vector]]. La curva muestra cuánto se parece cada uno a la pregunta ([[coseno]]), con 4 modelos de [[embedding]].',
    ayuda: 'Un [[embedding]] resume TODO el texto en un solo punto. Si el texto habla de 17 temas, el punto queda "en el medio" de todos y ya no se parece mucho a ninguna pregunta concreta: eso es la [[dilucion|dilución]]. Por eso se trocea aunque [[bge-m3]] acepte hasta 8192 [[token|tokens]]. Ojo con los modelos de ventana corta: [[ollama|Ollama]] **recorta en silencio** lo que no cabe (all-minilm lee solo 256 tokens).',
  });
  rejilla.append(p);
  const base = h('input', { type: 'text', value: 'Se admiten perros con correa.', 'aria-label': 'Frase con la información' });
  const preg = h('input', { type: 'text', class: 'campo-consulta', value: '¿Puedo llevar mi perro?', 'aria-label': 'Pregunta' });
  const op = { posicion: 'inicio' };
  const ctrl = h('div', { class: 'tr-fila-ctrl' },
    h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'La frase que contiene la respuesta'), base),
    h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'La pregunta'), preg));
  const segPos = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Dónde va la frase'));
  ctrl.append(segPos);
  segmentado(segPos, [{ valor: 'inicio', texto: 'AL INICIO', tip: 'La frase y después el relleno' }, { valor: 'final', texto: 'AL FINAL', tip: 'El relleno y la frase al final' }],
    { valor: op.posicion, etiqueta: 'Posición', alCambiar: (v) => { op.posicion = v; } });
  p.cuerpo.append(ctrl);
  const pred = h('div', { style: { marginTop: '14px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '14px' } });
  p.cuerpo.append(pred, res);

  prediccionViva(pred, {
    pregunta: 'La frase de los perros **sigue estando** en el texto; solo le añado párrafos de otros temas. ¿Qué pasa con su parecido a la pregunta (con [[bge-m3]])?',
    opciones: ['Baja: cuanto más relleno, menos se parece', 'Se mantiene: la frase sigue ahí', 'Sube: más texto, más información'],
    textoEspera: 'Embebiendo 6 textos con 4 modelos (la primera vez qwen3-embedding:4b tarda en cargar)…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      p.ponerEstado('vivo');
      const r = await post('/api/trocear_extra/dilucion', { base: base.value.trim() || 'Se admiten perros con correa.', pregunta: preg.value.trim() || '¿Puedo llevar mi perro?', posicion: op.posicion }, { senal: ctx.senal });
      pintar(res, r);
      const bge = r.series.find((s) => s.modelo === 'bge-m3' && s.ok);
      p.ponerEstado(`${r.series.filter((s) => s.ok).length} MODELOS · ${r.rellenos.length} TEXTOS`, 'ok');
      if (!bge) return { correcta: [], explicacion: 'No pude medir con bge-m3 (mira el error en la gráfica).' };
      const c0 = bge.cosenos[0];
      const cN = bge.cosenos[bge.cosenos.length - 1];
      const correcta = cN < c0 - 0.03 ? 0 : cN > c0 + 0.03 ? 2 : 1;
      const minilm = r.series.find((s) => s.modelo === 'all-minilm' && s.ok);
      const recorte = minilm && new Set(minilm.tokens_leidos.slice(-3)).size === 1;
      const expl = h('div', {},
        conGlosario(`Con bge-m3 el coseno pasó de **${f3(c0)}** (la frase sola) a **${f3(cN)}** con ${r.rellenos[r.rellenos.length - 1]} párrafos de relleno (${r.caracteres[r.caracteres.length - 1]} caracteres). La frase no cambió: lo que cambió es que el vector ahora tiene que representar también horarios, precios, máquinas… y queda "a medio camino" entre todos esos temas. Eso es la [[dilucion|dilución]].`),
        h('p', { style: { marginTop: '6px' } }, conGlosario(recorte
          ? `Mira **all-minilm**: a partir de cierto punto la línea se queda **plana**. No es que resista la dilución: solo lee los primeros **${minilm.tokens_leidos[minilm.tokens_leidos.length - 1]} tokens** y el resto lo recorta sin avisar (puntos huecos). Si pones la frase **al final**, la recorta a ella y el modelo ni la ve.`
          : 'Compara las cuatro líneas: todas bajan, cada una a su ritmo. Los números absolutos de cada modelo no se comparan entre sí (cada uno tiene su escala); lo que importa es la forma.')),
        h('p', { style: { marginTop: '6px' } }, conGlosario('Conclusión práctica: **trocear** para que cada [[vector]] hable de una sola cosa. Un trozo de 1 tema le gana a un documento de 17 temas aunque el documento contenga exactamente la misma frase.')));
      return { correcta, explicacion: expl };
    },
  });

  function pintar(cont, r) {
    vaciar(cont);
    const f = tresFases(cont, ['la frase sola', 'le pego párrafos de otros temas', 'el coseno con la pregunta, según el relleno']);
    const bge = r.series.find((s) => s.modelo === 'bge-m3' && s.ok);
    f.antes.append(h('div', { class: 'fila', style: { gap: '8px', alignItems: 'stretch' } },
      h('div', { class: 'tr-detalle-texto', style: { borderLeft: `3px solid ${COLORES.top}`, flex: '1 1 240px' } }, r.base),
      h('div', { class: 'tr-detalle-texto', style: { borderLeft: `3px solid ${COLORES.consulta}`, flex: '1 1 200px' } }, r.pregunta)),
    h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, bge ? `coseno (bge-m3) frase ↔ pregunta = ${f3(bge.cosenos[0])} · ${r.caracteres[0]} caracteres · ${r.tokens_bge[0]} tokens` : ''));
    // MEDIO: deslizador sobre el número de párrafos
    const textoEl = h('div', { class: 'tr-detalle-texto tr-dil-texto' });
    const infoEl = h('div', { class: 'fila', style: { gap: '6px' } });
    const pintarTexto = (idx) => {
      const n = r.rellenos[idx];
      vaciar(textoEl);
      const partes = r.parrafos.slice(0, n).map((x) => h('span', { class: 'tr-relleno', 'data-tip': `Relleno de ${x.fuente}` }, `${x.texto}\n\n`));
      const frase = h('span', { class: 'tr-frase-clave' }, `${r.base}\n\n`);
      if (r.posicion === 'inicio') textoEl.append(frase, ...partes); else textoEl.append(...partes, frase);
      vaciar(infoEl).append(chip(`${n} párrafos de relleno`, ''), chip(`${r.caracteres[idx]} caracteres`, ''), chip(`${r.tokens_bge[idx]} tokens (bge-m3)`, 'vector'),
        ...r.series.filter((s) => s.ok).map((s) => h('span', { class: 'chip', style: { borderColor: COLOR_MODELO[s.modelo] }, 'data-tip': `tokens que leyó ${s.modelo}: ${s.tokens_leidos[idx]}` }, `${s.modelo}: ${f3(s.cosenos[idx])}`)));
    };
    deslizador(f.medio, { etiqueta: 'Párrafos de relleno', min: 0, max: r.rellenos.length - 1, paso: 1, valor: r.rellenos.length - 1, formato: (i) => `${r.rellenos[i]} párrafos`, alCambiar: pintarTexto });
    f.medio.append(infoEl, textoEl, leyenda(h('div'), [{ color: COLORES.top, etiqueta: 'la frase con la respuesta' }, { color: COLORES.texto3, etiqueta: 'relleno (otros temas)' }]));
    pintarTexto(r.rellenos.length - 1);
    // DESPUÉS: una línea por modelo
    const ok = r.series.filter((s) => s.ok);
    graficoLineas(f.despues, {
      xs: r.rellenos, ejeX: 'párrafos de relleno pegados a la frase', ejeY: 'coseno con la pregunta',
      series: ok.map((s) => ({
        nombre: s.modelo, color: COLOR_MODELO[s.modelo], grosor: s.modelo === 'bge-m3' ? 3 : 1.8, valores: s.cosenos,
        notas: s.tokens_leidos.map((t, i) => (i > 0 && t != null && t === s.tokens_leidos[i - 1] ? `✂ recortado: solo leyó ${t} tokens de ${r.tokens_bge[i]}+` : null)),
      })),
    });
    const ley = h('div');
    leyenda(ley, [...ok.map((s) => ({ color: COLOR_MODELO[s.modelo], etiqueta: `${s.modelo} (${s.dimensiones} dims) · cae ${f3(s.caida)}` })), { color: COLORES.fondo, etiqueta: '○ hueco = el modelo recortó el texto', forma: 'circulo' }]);
    f.despues.append(ley, lectura('línea que baja = el vector se diluye · cada modelo tiene su propia escala: compara la FORMA, no la altura'));
    for (const s of r.series.filter((x) => !x.ok)) f.despues.append(h('div', { class: 'caja-error' }, `${s.modelo}: ${s.error} · ${s.como_arreglar || ''}`));
    // profundizar
    cont.append(profundizar('¿por qué baja? el vector es casi un promedio', (cuerpo) => {
      cuerpo.append(h('p', {}, conGlosario('Por dentro, el modelo calcula un vector para cada [[token]] (mirando a los demás con [[atencion|atención]]) y luego los **junta** en uno solo ([[pooling]]: bge-m3 usa el vector del primer token, otros hacen el promedio). Sea como sea, el resultado tiene que "hablar" de todo el texto. Si 9 de cada 10 tokens son de otros temas, la dirección del vector se mueve hacia esos temas.')),
        h('p', {}, conGlosario('Analogía: una foto de grupo. Si en la foto estás tú solo, cualquiera te reconoce. Si estás tú con 16 personas más, la foto ya no "se parece" a ti, aunque sigas saliendo en ella.')),
        h('p', { class: 'secundario' }, conGlosario('Prueba a cambiar **Dónde va la frase** a «al final» y repite: con all-minilm el coseno se desploma en cuanto el texto pasa de 256 tokens, porque la frase queda en la parte recortada. Con [[bge-m3]] (ventana de 8192) no pasa: la caída es solo dilución.')));
    }));
  }
}

// =====================================================================================
// 08 · Tablas en 4 formatos
// =====================================================================================
export function panelTablas(rejilla, ctx, { numero }) {
  const p = panel({
    numero, titulo: 'Tablas: la misma tabla en 4 formatos', acento: 'consulta',
    queVes: 'La tabla de precios de «Cafés clásicos» (menu.md) escrita de 4 maneras. Cada versión se convierte en [[vector]] y se compara con una pregunta de precio ([[coseno]]).',
    ayuda: 'Una tabla mal extraída (p. ej. de un PDF) queda **aplanada**: «Bebida Precio Espresso $1.800 Americano $2.200…». Se pierde qué precio va con qué bebida. Opciones: dejarla en Markdown, escribir cada fila como frase («Bebida: Cortado · Precio: $2.300.») o guardar **un trozo por fila** repitiendo el encabezado. Ver [[chunking]] y [[encabezado-contextual]].',
  });
  rejilla.append(p);
  const filas = ['Espresso', 'Americano', 'Cortado', 'Capuccino', 'Latte', 'Flat white'];
  const op = { fila: 2 };
  const selFila = h('select', { 'aria-label': 'Bebida preguntada' }, filas.map((f, i) => h('option', { value: i, selected: i === op.fila }, `¿Cuánto cuesta un ${f.toLowerCase()}?`)));
  selFila.addEventListener('change', () => { op.fila = Number(selFila.value); });
  p.cuerpo.append(h('div', { class: 'tr-fila-ctrl tr-fila-ctrl-1' }, h('label', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'Pregunta de precio'), selFila)));
  const pred = h('div', { style: { marginTop: '14px' } });
  const res = h('div', { class: 'pila', style: { marginTop: '14px' } });
  p.cuerpo.append(pred, res);
  const NOMBRES = ['Aplanada', 'Markdown', 'Fila como frase', 'Un trozo por fila + encabezado'];

  prediccionViva(pred, {
    pregunta: 'Pregunto el precio de UNA bebida. ¿Con qué formato el trozo se parece **más** a la pregunta?',
    opciones: [...NOMBRES, 'Casi igual en todos (diferencia menor que 0.03)'],
    textoEspera: 'Embebiendo la tabla en 4 formatos…',
    alReiniciar: () => vaciar(res),
    resolver: async () => {
      p.ponerEstado('vivo');
      const r = await post('/api/trocear_extra/tabla', { fila: op.fila }, { senal: ctx.senal });
      pintar(res, r);
      p.ponerEstado(`4 FORMATOS · ${Math.round(r.ms)} ms`, 'ok');
      const s = r.formatos.map((f) => f.score);
      const max = Math.max(...s);
      const rango = max - Math.min(...s);
      const correcta = rango < 0.03 ? 4 : s.indexOf(max);
      const fpf = r.formatos[3];
      const expl = h('div', {},
        conGlosario(`Scores: ${r.formatos.map((f) => `${f.nombre} **${f3(f.score)}**`).join(' · ')} (diferencia máxima ${f3(rango)}). `),
        conGlosario(rango < 0.03 ? 'El formato casi no mueve el score: los cuatro textos dicen lo mismo con otras marcas. ' : 'Aquí el formato sí movió el score. '),
        h('p', { style: { marginTop: '6px' } }, conGlosario(`Lo importante está en otro lado: en los tres primeros formatos **toda la tabla es un solo trozo**, así que la búsqueda devuelve la misma tabla para cualquier bebida y el [[llm|LLM]] tiene que encontrar la fila. En «un trozo por fila», el trozo de **${r.filas[r.fila][0]}** quedó en el puesto **${fpf.rango_fila} de ${fpf.scores_filas.length}** entre las filas: la búsqueda ya señala la fila exacta, y el trozo lleva el precio pegado a su bebida (${fpf.tokens} tokens en vez de ${r.formatos[1].tokens}).`)),
        h('p', { class: 'secundario', style: { marginTop: '6px' } }, conGlosario('¿Y la versión aplanada? Abre «🔎 Profundizar» y mira si [[gemma3|gemma3:4b]] es capaz de leer el precio correcto en cada formato.')));
      return { correcta, explicacion: expl };
    },
  });

  function pintar(cont, r) {
    vaciar(cont);
    const f = tresFases(cont, ['la tabla original (menu.md)', 'elige el formato de tabla', `score frente a «${r.pregunta}»`]);
    const md = r.formatos.find((x) => x.id === 'markdown');
    f.antes.append(h('pre', { class: 'tr-prompt' }, md.texto), h('div', { class: 'secundario', style: { fontSize: '12.5px' } }, `${r.titulo} › ${r.seccion} · ${r.filas.length} filas`));
    const ver = h('div', { class: 'pila' });
    const segEl = h('div');
    f.medio.append(segEl, ver);
    const mostrar = (id) => {
      const x = r.formatos.find((y) => y.id === id);
      vaciar(ver).append(
        h('p', { class: 'secundario', style: { fontSize: '12.5px' } }, x.explica),
        h('pre', { class: 'tr-prompt' }, x.texto),
        h('div', { class: 'fila', style: { gap: '6px' } }, chip(`${x.caracteres} caracteres`, ''), chip(`${x.tokens} tokens`, 'vector'), chip(`coseno ${f3(x.score)}`, 'top'),
          x.contiene_precio ? chip(`contiene ${r.filas[r.fila][1]}`, 'top') : chip(`no contiene ${r.filas[r.fila][1]}`, 'error')));
      if (id === 'por_fila') {
        const z = h('div', { class: 'caja-info' }, h('div', { class: 'etiqueta', style: { marginBottom: '6px' } }, 'Los 6 trozos-fila frente a la pregunta'));
        barras(z, r.filas.map((fila, i) => ({ etiqueta: fila[0], valor: x.scores_filas[i], color: i === r.fila ? COLORES.top : COLORES.texto3, detalle: i === r.fila ? '← la fila preguntada' : '' })), { max: 1, lectura: 'barra verde más larga = la búsqueda encuentra la fila correcta' });
        ver.append(z);
      }
    };
    segmentado(segEl, r.formatos.map((x) => ({ valor: x.id, texto: x.nombre.toUpperCase(), tip: x.explica })), { valor: 'plana', etiqueta: 'Formato de tabla', alCambiar: mostrar });
    mostrar('plana');
    barras(f.despues, r.formatos.map((x) => ({ etiqueta: x.nombre, valor: x.score, color: COLORES.top, detalle: `${x.tokens} tokens` })), { max: 1, lectura: 'barra más larga = ese formato se parece más a la pregunta' });
    // profundizar: ¿y el LLM?
    cont.append(profundizar('¿el LLM lee bien el precio en cada formato?', (cuerpo) => {
      cuerpo.append(h('p', { class: 'secundario' }, conGlosario(`Le paso a [[gemma3|gemma3:4b]] cada formato como único contexto (mismo [[system-prompt|prompt de sistema]] que la estación RAG) y le pregunto «${r.pregunta}». Correcto = la respuesta contiene ${r.filas[r.fila][1]}.`)));
      const zona = h('div');
      const boton = h('button', { class: 'btn btn-llm btn-chico', onclick: correr }, '▶ Preguntar a gemma3:4b (4 respuestas)');
      cuerpo.append(boton, zona);
      async function correr() {
        boton.disabled = true;
        cargando(zona, 'gemma3:4b está respondiendo 4 veces…');
        try {
          const contextos = Object.fromEntries(r.formatos.map((x) => [x.nombre, [{ fuente: 'menu.md', seccion: r.seccion, texto: x.texto }]]));
          const a = await post('/api/trocear_extra/responder', { pregunta: r.pregunta, contextos }, { senal: ctx.senal });
          vaciar(zona).append(h('div', { class: 'tr-ctx-cols tr-ctx-cols-4' }, Object.entries(a.respuestas).map(([nombre, x]) => {
            const bien = x.respuesta.includes(r.filas[r.fila][1]);
            return h('div', { class: 'tr-ctx-col', style: { borderTopColor: COLORES.llm } },
              h('div', { class: 'etiqueta' }, nombre),
              h('div', { class: 'tr-detalle-texto' }, x.respuesta),
              h('div', { class: 'fila', style: { gap: '6px' } }, chip(bien ? `✔ dice ${r.filas[r.fila][1]}` : '✖ no da el precio correcto', bien ? 'top' : 'error'), chip(`${(x.ms / 1000).toFixed(1)} s · ${x.tokens_prompt} tokens leídos`, '')));
          })), lectura('verde = respuesta con la cifra exacta · con una tabla tan pequeña un LLM suele acertar incluso aplanada; con tablas grandes, el formato pesa mucho más'));
        } catch (e) {
          if (e.name !== 'AbortError') mostrarError(zona, e, { reintentar: correr });
        } finally {
          boton.disabled = false;
        }
      }
    }));
  }
}
