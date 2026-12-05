/**
 * Estación #inicio — PANEL DE CONTROL.
 * Estado de servicios con semáforos, preparar datos de práctica, diagrama del flujo RAG y mapa de estaciones.
 */
import { post } from '../api.js';
import { COLORES, chip, conGlosario, h, leyenda, panel, toast, vaciar } from '../componentes.js';
import { ESTACIONES, NIVELES } from '../catalogo.js';

let desuscribir = [];

// ------------------------------------------------------------------ semáforos
function filaSemaforo({ estado, nombre, detalle, arreglo, lat }) {
  return h('div', { class: 'semaforo' },
    h('span', { class: `punto ${estado}` }),
    h('span', { class: 'nombre' }, nombre),
    h('span', { class: 'lat' }, lat || ''),
    detalle ? h('span', { class: 'detalle' }, conGlosario(detalle)) : null,
    arreglo ? h('span', { class: 'arreglo' }, '➜ Cómo arreglarlo: ', arreglo) : null);
}

function pintarSemaforos(caja, e) {
  vaciar(caja);
  if (e === undefined) {
    caja.append(h('div', { class: 'cargando' }, h('span', { class: 'girador' }), 'Comprobando servicios…'));
    return;
  }
  if (!e) {
    caja.append(filaSemaforo({ estado: 'mal', nombre: 'Servidor del laboratorio', detalle: 'No responde.', arreglo: 'Vuelve a abrir INICIAR.bat (o ejecuta .\\iniciar.ps1).' }));
    return;
  }
  const o = e.servicios.ollama;
  const q = e.servicios.qdrant;
  caja.append(filaSemaforo({
    estado: o.ok ? 'ok' : 'mal', nombre: 'Ollama · IA local', lat: o.ok ? `${Math.round(o.ms)} ms` : '',
    detalle: o.ok ? `Responde en ${o.url}. Aquí corren el modelo de [[embedding|embeddings]] y el [[llm|LLM]].` : o.mensaje,
    arreglo: o.ok ? '' : o.como_arreglar,
  }));
  for (const m of e.modelos.requeridos) {
    caja.append(filaSemaforo({
      estado: !o.ok ? '' : m.instalado ? 'ok' : 'mal',
      nombre: `Modelo ${m.para} · ${m.nombre}`,
      detalle: m.para === 'embeddings'
        ? 'Convierte texto en un [[vector]] de 1024 números.'
        : 'Redacta las respuestas a partir del [[prompt]].',
      arreglo: o.ok && !m.instalado ? `Ejecuta en una terminal: ${m.como_arreglar}` : '',
    }));
  }
  caja.append(filaSemaforo({
    estado: q.ok ? 'ok' : 'mal', nombre: 'Qdrant · base vectorial', lat: q.ok ? `${Math.round(q.ms)} ms` : '',
    detalle: q.ok ? `Responde en ${q.url} (${e.colecciones.length} colecciones). Panel propio: ${q.url}/dashboard` : q.mensaje,
    arreglo: q.ok ? '' : q.como_arreglar,
  }));
  const lab = e.coleccion_lab;
  caja.append(filaSemaforo({
    estado: lab.existe ? 'ok' : 'aviso', nombre: `Datos de práctica · ${lab.nombre}`,
    detalle: lab.existe ? `${lab.puntos} trozos de los documentos de Nébula Café, listos para buscar.` : 'Todavía no existen. Sin ellos, las estaciones de búsqueda y RAG no tienen qué buscar.',
    arreglo: lab.existe ? '' : 'Pulsa "Preparar datos de práctica" aquí al lado.',
  }));
  const tk = e.tokenizador || {};
  caja.append(filaSemaforo({
    estado: tk.estado === 'listo' ? 'ok' : tk.estado === 'descargando' ? 'aviso' : tk.estado === 'fallo' ? 'mal' : '',
    nombre: 'Tokenizador de bge-m3',
    detalle: tk.estado === 'listo' ? 'Listo: verás los [[token|tokens]] reales del modelo.'
      : tk.estado === 'descargando' ? `Descargándose (${(tk.bytes / 1e6).toFixed(1)} de ${(tk.total / 1e6 || 17).toFixed(0)} MB, solo la primera vez).`
        : tk.estado === 'fallo' ? (tk.aviso || 'No se pudo descargar.') : 'Se carga la primera vez que lo uses.',
  }));
}

// ------------------------------------------------------------------ preparar datos
function panelPreparar(ctx) {
  const p = panel({
    numero: 2, titulo: 'Datos de práctica', acento: 'top',
    queVes: 'El botón que mete los documentos de Nébula Café en Qdrant para que tengas algo que buscar.',
    ayuda: 'Por dentro hace lo mismo que harás a mano en el nivel 4: lee los 6 documentos, los corta en [[chunk|trozos]] de ~600 caracteres, calcula el [[embedding]] de cada trozo con [[bge-m3]] y los guarda en la [[coleccion|colección]] **lab_nebula** de [[qdrant|Qdrant]]. Si ya existen, no repite el trabajo.',
  });
  const pasos = ['Leer los 6 documentos', 'Cortarlos en trozos', 'Calcular un vector por trozo', 'Guardar en Qdrant (lab_nebula)'];
  const listaPasos = h('ol', { class: 'secundario', style: { margin: '0 0 12px', paddingLeft: '20px' } }, pasos.map((t) => h('li', {}, t)));
  const barra = h('div', { class: 'progreso' }, h('div', { class: 'progreso-relleno' }));
  const estado = h('div', { class: 'etiqueta', style: { marginTop: '8px', minHeight: '1.4em' } }, '');
  const btn = h('button', { class: 'btn btn-primario' }, '▶ Preparar datos de práctica');
  const btnForzar = h('button', { class: 'btn btn-fantasma', 'data-tip': 'Borra lab_nebula y la vuelve a crear desde cero' }, '↻ Rehacer desde cero');
  p.cuerpo.append(h('p', {}, 'Antes de buscar hay que ', h('strong', {}, 'indexar'), ': convertir cada trozo de texto en un vector y guardarlo. Son 4 pasos:'), listaPasos,
    h('div', { class: 'fila', style: { marginBottom: '12px' } }, btn, btnForzar), barra, estado);

  async function preparar(forzar) {
    btn.disabled = true; btnForzar.disabled = true;
    p.ponerEstado('vivo');
    barra.classList.add('indeterminado');
    const relleno = barra.firstElementChild;
    relleno.style.width = '';
    const items = [...listaPasos.children];
    let i = 0;
    const marcar = () => {
      items.forEach((li, j) => { li.style.color = j < i ? COLORES.top : j === i ? COLORES.vector : ''; li.style.fontWeight = j === i ? '600' : ''; });
      estado.textContent = i < pasos.length ? `${pasos[i]}…` : '';
    };
    marcar();
    const t = setInterval(() => { if (i < pasos.length - 1) { i++; marcar(); } }, 900);
    try {
      const r = await post('/api/coleccion/preparar', { forzar }, { senal: ctx.senal });
      clearInterval(t);
      i = pasos.length; marcar();
      barra.classList.remove('indeterminado');
      relleno.style.width = '100%';
      estado.textContent = `✔ ${r.mensaje} · ${r.trozos} trozos · ${(r.ms / 1000).toFixed(1)} s`;
      estado.style.color = COLORES.top;
      p.ponerEstado('LISTO', 'ok');
      toast(r.creada ? `Datos listos: ${r.trozos} trozos en ${r.coleccion}` : 'Los datos ya estaban listos', { tipo: 'ok' });
      ctx.refrescarEstado();
    } catch (e) {
      clearInterval(t);
      barra.classList.remove('indeterminado');
      relleno.style.width = '0';
      estado.textContent = `✖ ${e.message}`;
      estado.style.color = COLORES.error;
      p.ponerEstado('ERROR', 'error');
    } finally {
      btn.disabled = false; btnForzar.disabled = false;
    }
  }
  btn.onclick = () => preparar(false);
  btnForzar.onclick = () => preparar(true);
  return p;
}

// ------------------------------------------------------------------ diagrama del flujo RAG
function diagramaRag(ctx) {
  const W = 1240;
  const H = 440;
  const svg = h('svg:svg', { viewBox: `0 0 ${W} ${H}`, class: 'diagrama-rag', role: 'img', 'aria-label': 'Diagrama del flujo RAG: ingesta y consulta' });
  const defs = h('svg:defs');
  for (const [id, color] of Object.entries({ fv: COLORES.vector, fc: COLORES.consulta, ft: COLORES.top, fl: COLORES.llm, fg: COLORES.texto2 })) {
    defs.append(h('svg:marker', { id: `flecha-${id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' },
      h('svg:path', { d: 'M0,0 L10,5 L0,10 z', fill: color })));
  }
  svg.append(defs);

  // carriles
  const carril = (y, alto, titulo, sub) => {
    svg.append(h('svg:rect', { x: 10, y, width: W - 20, height: alto, rx: 6, fill: 'rgba(17,24,39,0.6)', stroke: COLORES.borde, 'stroke-dasharray': '4 4' }));
    svg.append(h('svg:text', { x: 24, y: y + 20, class: 't-mono', 'font-size': 12, fill: COLORES.texto2, 'letter-spacing': '1.5' }, titulo));
    svg.append(h('svg:text', { x: 24, y: y + 36, 'font-size': 12, fill: COLORES.texto3 }, sub));
  };
  carril(14, 170, 'A · INGESTA', 'se hace una vez (o cuando cambian los documentos)');
  carril(200, 226, 'B · CONSULTA', 'se hace en cada pregunta');

  const flecha = (d, color, marcador, animada = true) => svg.append(h('svg:path', { d, fill: 'none', stroke: color, 'stroke-width': 2, class: animada ? 'flujo' : '', 'marker-end': `url(#flecha-${marcador})` }));
  const caja = (x, y, w, alto, color, titulo, sub, estacion, numero) => {
    const g = h('svg:g', { class: 'caja', tabindex: 0, role: 'link', 'aria-label': `${titulo}: ir a la estación` });
    g.append(h('svg:rect', { x, y, width: w, height: alto, rx: 6, fill: '#0b111d', stroke: color, 'stroke-width': 1.5 }));
    g.append(h('svg:text', { x: x + 12, y: y + 22, class: 't-mono', 'font-size': 11, fill: color, 'letter-spacing': '1' }, numero));
    g.append(h('svg:text', { x: x + 12, y: y + 42, 'font-size': 15, 'font-weight': 600 }, titulo));
    g.append(h('svg:text', { x: x + 12, y: y + 60, 'font-size': 12, fill: COLORES.texto2 }, sub));
    const est = ESTACIONES.find((e) => e.id === estacion);
    if (est) g.append(h('svg:text', { x: x + w - 10, y: y + alto - 9, 'text-anchor': 'end', class: 't-mono', 'font-size': 10, fill: COLORES.texto3 }, `${est.icono} ${est.corto} →`));
    const ir = () => ctx.navegar(estacion);
    g.addEventListener('click', ir);
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); ir(); } });
    svg.append(g);
  };

  const bw = 170;
  const bh = 84;
  // A · ingesta
  caja(30, 70, bw, bh, COLORES.texto2, 'Documentos', '6 archivos .md', 'trocear', 'A1');
  caja(250, 70, bw, bh, COLORES.texto2, 'Trocear', 'chunks de ~600 car.', 'trocear', 'A2');
  caja(470, 70, bw, bh, COLORES.vector, 'Embeddings', 'texto → 1024 números', 'texto-vector', 'A3');
  flecha('M200,112 L246,112', COLORES.texto2, 'fg');
  flecha('M420,112 L466,112', COLORES.texto2, 'fg');
  flecha('M640,112 L716,112', COLORES.vector, 'fv');
  // Qdrant (une los dos carriles)
  caja(720, 70, 190, 300, COLORES.vector, 'Qdrant', 'base vectorial', 'qdrant', 'BD');
  svg.append(h('svg:text', { x: 732, y: 170, 'font-size': 12, fill: COLORES.texto2 }, 'guarda: vector +'));
  svg.append(h('svg:text', { x: 732, y: 186, 'font-size': 12, fill: COLORES.texto2 }, 'texto + fuente'));
  svg.append(h('svg:text', { x: 732, y: 214, 'font-size': 12, fill: COLORES.texto2 }, 'busca por'));
  svg.append(h('svg:text', { x: 732, y: 230, 'font-size': 12, fill: COLORES.texto2 }, 'similitud coseno'));
  // B · consulta
  caja(30, 260, bw, bh, COLORES.consulta, 'Tu pregunta', '"¿horario del local?"', 'texto-vector', 'B1');
  caja(250, 260, bw, bh, COLORES.vector, 'Embedding', 'pregunta → vector', 'similitud', 'B2');
  caja(470, 260, bw, bh, COLORES.top, 'Buscar top-k', 'los k más parecidos', 'mapa', 'B3');
  flecha('M200,302 L246,302', COLORES.consulta, 'fc');
  flecha('M420,302 L466,302', COLORES.vector, 'fv');
  flecha('M640,302 L716,302', COLORES.top, 'ft');
  caja(950, 70, 130, bh, COLORES.top, 'Prompt', 'pregunta + trozos', 'rag', 'B4');
  caja(950, 200, 130, bh, COLORES.llm, 'LLM', 'gemma3:4b', 'rag', 'B5');
  caja(950, 330, 270, 84, COLORES.llm, 'Respuesta con citas', '"Abrimos a las 7:00 [1]"', 'rag', 'B6');
  caja(1100, 70, 120, bh, COLORES.consulta, '+ pregunta', 'va al prompt', 'rag', 'B1');
  flecha('M910,150 C930,150 930,112 946,112', COLORES.top, 'ft');
  flecha('M1100,112 L1084,112', COLORES.consulta, 'fc', false);
  flecha('M1015,154 L1015,196', COLORES.top, 'ft');
  flecha('M1015,284 L1015,326', COLORES.llm, 'fl');
  svg.append(h('svg:text', { x: 926, y: 66, 'font-size': 11, fill: COLORES.texto3, class: 't-mono' }, 'top-k →'));
  return svg;
}

// ------------------------------------------------------------------ estación
export default {
  id: 'inicio',
  titulo: 'Panel de control',
  icono: '⌂',

  async montar(contenedor, ctx) {
    contenedor.append(h('div', { class: 'estacion-cab' },
      h('div', {},
        h('h1', {}, h('span', { class: 'icono' }, '⌂'), 'Panel de control'),
        h('p', { class: 'subtitulo' }, conGlosario('Aquí compruebas que todo funciona y eliges qué explorar. Cada estación muestra un paso de [[rag|RAG]] en vivo: qué entra, qué pasa en medio y qué sale. Las palabras subrayadas abren el glosario.'))),
      h('span', { class: 'etiqueta-nivel' }, 'Nivel 0 · Preparación')));

    const rejilla = h('div', { class: 'rejilla' });
    contenedor.append(rejilla);

    // 01 · estado
    const pEstado = panel({
      numero: 1, titulo: 'Estado de los servicios',
      queVes: 'Un semáforo por cada pieza que necesita el laboratorio. Verde = funciona; rojo = falta algo (y te digo cómo arreglarlo).',
      ayuda: 'Se actualiza solo cada 10 segundos. **[[ollama|Ollama]]** ejecuta los [[modelo|modelos]] de IA en tu PC; **[[qdrant|Qdrant]]** es la [[base-de-datos-vectorial|base de datos de vectores]] y corre dentro de [[docker|Docker]].',
      clase: 'col-7',
    });
    const semaforos = h('div', { class: 'semaforos' });
    const btnRefrescar = h('button', { class: 'btn btn-chico', onclick: () => ctx.refrescarEstado() }, '↻ Comprobar ahora');
    pEstado.cuerpo.append(semaforos, h('div', { class: 'fila', style: { marginTop: '10px' } }, btnRefrescar,
      h('span', { class: 'secundario', style: { fontSize: '12.5px' } }, '¿Todo en rojo? Cierra esta ventana y haz doble clic en INICIAR.bat: arranca todo por ti.')));
    pintarSemaforos(semaforos, ctx.estado());
    ctx.alEstado((e) => {
      pintarSemaforos(semaforos, e);
      pEstado.ponerEstado(e?.listo ? 'TODO LISTO' : 'REVISAR', e?.listo ? 'ok' : 'error');
    });
    rejilla.append(pEstado);

    // 02 · preparar
    const pPreparar = panelPreparar(ctx);
    pPreparar.classList.add('col-5');
    rejilla.append(pPreparar);

    // 03 · flujo RAG
    const pFlujo = panel({
      numero: 3, titulo: 'El flujo RAG completo', acento: 'consulta',
      queVes: 'Las dos mitades de un sistema RAG. Arriba, la **ingesta**: preparar los documentos una vez. Abajo, la **consulta**: lo que pasa cada vez que preguntas. Haz clic en cualquier caja para ir a su estación.',
      ayuda: '[[rag|RAG]] = Retrieval-Augmented Generation: primero **recupera** los trozos útiles (búsqueda por [[coseno|similitud]]) y luego el [[llm|LLM]] **genera** la respuesta usando solo esos trozos. Así responde sobre documentos que nunca vio al entrenarse.',
    });
    pFlujo.cuerpo.append(diagramaRag(ctx));
    leyenda(pFlujo.cuerpo, [
      { color: COLORES.vector, etiqueta: 'vectores / embeddings' },
      { color: COLORES.consulta, etiqueta: 'tu pregunta' },
      { color: COLORES.top, etiqueta: 'resultados top-k' },
      { color: COLORES.llm, etiqueta: 'LLM / generación' },
      { color: COLORES.texto2, etiqueta: 'texto normal' },
    ]).style.marginTop = '10px';
    rejilla.append(pFlujo);

    // 04 · mapa de estaciones
    const pMapa = panel({
      numero: 4, titulo: 'Mapa de estaciones',
      queVes: `Las ${ESTACIONES.filter((x) => !['inicio', 'glosario'].includes(x.id)).length} estaciones del laboratorio, qué aprendes en cada una y en qué nivel del curso la usarás.`,
      clase: 'col-8',
    });
    const mapa = h('div', { class: 'mapa-estaciones' });
    for (const e of ESTACIONES.filter((x) => !['inicio', 'glosario'].includes(x.id))) {
      mapa.append(h('a', { class: 'tarjeta-estacion', href: `#${e.id}` },
        h('span', { class: 'te-cab' }, h('span', { class: 'te-icono' }, e.icono), e.titulo),
        h('span', { class: 'te-texto' }, e.aprendes),
        h('span', { class: 'fila', style: { gap: '4px' } },
          e.id === 'progreso' || e.id === 'comparar-modelos' ? chip('todos los niveles', 'vector') : e.niveles.map((n) => chip(`nivel ${n}`, 'vector')))));
    }
    pMapa.cuerpo.append(mapa);
    rejilla.append(pMapa);

    // 05 · ruta por niveles
    const pRuta = panel({
      numero: 5, titulo: 'Tu ruta por niveles',
      queVes: 'Qué estación acompaña a cada nivel del curso. Termina el examen de un nivel (90 %) para pasar al siguiente.',
      clase: 'col-4',
    });
    const usos = {
      0: [['inicio', 'comprobar el entorno']],
      1: [['rag', 'compara la respuesta sin [[rag|RAG]]: el [[llm|LLM]] no conoce Nébula Café']],
      2: [['texto-vector', 'del texto al [[vector]]'], ['similitud', 'el [[coseno]]']],
      3: [['mapa', 'buscar por significado'], ['qdrant', 'la base por dentro']],
      4: [['trocear', 'cortar documentos'], ['rag', 'tu primer RAG']],
      5: [['mapa', '[[busqueda-hibrida|modo híbrido]] ([[bm25|BM25]] + vectores)'], ['rag', 'comparar modos']],
      6: [['rag', 'todo junto en tu app'], ['progreso', 'cierra el curso']],
    };
    const ruta = h('div', { class: 'pila' });
    for (const nv of NIVELES) {
      ruta.append(h('div', { class: 'semaforo', style: { gridTemplateColumns: '28px 1fr' } },
        h('span', { class: 'mono', style: { color: COLORES.vector, fontWeight: 700 } }, String(nv.n)),
        h('span', {}, h('strong', {}, nv.titulo), h('br'),
          (usos[nv.n] || []).map(([id, txt], i) => {
            const params = id === 'mapa' && nv.n === 5 ? '?modo=hibrido' : '';
            return h('span', { class: 'secundario', style: { fontSize: '12.5px' } }, i ? ' · ' : '',
              h('a', { href: `#${id}${params}` }, ESTACIONES.find((e) => e.id === id)?.corto || id), ': ', conGlosario(txt));
          }))));
    }
    pRuta.cuerpo.append(ruta);
    rejilla.append(pRuta);
  },

  desmontar() {
    desuscribir.forEach((f) => f());
    desuscribir = [];
  },
};
