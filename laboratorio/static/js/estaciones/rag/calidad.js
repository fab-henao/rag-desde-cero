/**
 * Calidad de la respuesta:
 *  · diagnosticoDato (panel 04): ¿el dato esperado llegó en los trozos? → fallo de recuperación o de generación
 *  · montarFidelidad (panel 04): cada frase en verde / amarillo / rojo según el coseno con el trozo citado
 *    frente al trozo NO citado más parecido (POST /api/rag_extra/fidelidad)
 *  · 14 · Citas, regla "no lo sé" y umbral: tabla antes/después
 */
import { post } from '../../api.js';
import {
  COLORES, chip, conGlosario, deslizador, h, lectura, leyenda, mostrarError, tabla, vaciar,
} from '../../componentes.js';
import {
  casilla, citasDe, consultar, contiene, fmtN, norm, panelProfundizar, prediccionViva, recortar,
} from './util.js';

// ------------------------------------------------------------------ dato esperado
/** Devuelve {tipo:'ok'|'recuperacion'|'generacion', enTrozos:[n]} y pinta la caja en `cont`. */
export function diagnosticoDato(cont, { dato, top, respuesta }) {
  vaciar(cont);
  if (!dato) return null;
  const enTrozos = top.map((t, i) => (contiene(t.texto, dato) ? i + 1 : null)).filter(Boolean);
  const enRespuesta = contiene(respuesta, dato);
  let tipo; let caja; let texto;
  if (!enTrozos.length) {
    tipo = 'recuperacion'; caja = 'caja-error';
    texto = `✖ **Fallo de RECUPERACIÓN**: el dato «${dato}» no está en ninguno de los ${top.length} trozos recuperados. El LLM no podía saberlo: hay que arreglar la búsqueda (más k, búsqueda híbrida, otro troceado, reescribir la pregunta…). Ver [[recuperacion]].`;
  } else if (!enRespuesta) {
    tipo = 'generacion'; caja = 'caja-aviso';
    texto = `⚠ **Fallo de GENERACIÓN**: el dato «${dato}» SÍ llegó (trozo ${enTrozos.map((n) => `[${n}]`).join(' ')}), pero la respuesta no lo menciona. La búsqueda hizo su trabajo; el problema está en el [[prompt]] o en el modelo. Ver [[generacion]].`;
  } else {
    tipo = 'ok'; caja = 'caja-info';
    texto = `✔ El dato «${dato}» llegó en el trozo ${enTrozos.map((n) => `[${n}]`).join(' ')} y aparece en la respuesta: recuperación y generación correctas.`;
  }
  cont.append(h('div', { class: caja, style: { marginTop: '10px' } }, conGlosario(texto)));
  return { tipo, enTrozos };
}

// ------------------------------------------------------------------ fidelidad frase a frase
const COLOR_FRASE = { verde: COLORES.top, amarillo: COLORES.consulta, rojo: COLORES.error, sin_cita: COLORES.texto3, neutro: COLORES.vector };

export function montarFidelidad(cont, R, { respuesta, top }) {
  vaciar(cont);
  if (!respuesta || !top?.length) return;
  const btn = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'data-tip': 'Compara cada frase con el trozo que cita usando embeddings (coseno)' }, '🎨 Comprobar cada frase');
  const zona = h('div');
  cont.append(h('div', { class: 'fila', style: { marginTop: '10px', gap: '8px' } }, btn, h('span', { class: 'secundario', style: { fontSize: '12px' } }, conGlosario('¿Lo que dice cada frase está de verdad en el trozo que cita? ([[fidelidad]])'))), zona);
  btn.onclick = async () => {
    btn.disabled = true;
    vaciar(zona).append(h('span', { class: 'secundario' }, 'Calculando cosenos…'));
    try {
      const r = await post('/api/rag_extra/fidelidad', { respuesta, ids: top.map((t) => t.id) }, { senal: R.ctx.senal, silencioso: true });
      vaciar(zona);
      const lista = h('div', { class: 'rx-frases' });
      for (const f of r.frases) {
        lista.append(h('div', { class: `rx-frase ${f.color}`, style: { borderLeftColor: COLOR_FRASE[f.color] } },
          h('div', { class: 'txt' }, f.frase),
          h('div', { class: 'det' },
            h('span', { class: 'chip', style: { color: COLOR_FRASE[f.color], borderColor: COLOR_FRASE[f.color] } }, { verde: '● fiel', amarillo: '● dudosa', rojo: '● sin respaldo', sin_cita: '○ sin cita', neutro: '○ "no lo sé"' }[f.color]),
            f.cos_citado !== null ? h('span', { class: 'mono', 'data-tip': 'coseno entre la frase y el trozo que cita' }, `citado ${f.cos_citado.toFixed(2)}`) : null,
            f.cos_otro !== null ? h('span', { class: 'mono secundario', 'data-tip': 'el trozo NO citado más parecido a la frase' }, `mejor no citado [${f.mejor_otro}] ${f.cos_otro.toFixed(2)}`) : null,
            h('span', { class: 'secundario' }, f.motivo))));
      }
      zona.append(lista);
      leyenda(zona, [
        { color: COLORES.top, etiqueta: `fiel: coseno con el citado ≥ ${r.umbrales.alto} y ningún otro gana` },
        { color: COLORES.consulta, etiqueta: 'dudosa: parecido medio, u otro trozo NO citado encaja mejor' },
        { color: COLORES.error, etiqueta: `sin respaldo: coseno < ${r.umbrales.bajo} o cita inexistente` },
      ]).style.marginTop = '6px';
      zona.append(lectura('verde = la frase "se parece" al trozo que cita · es una comprobación aproximada: parecido no es lo mismo que verdadero'));
      zona.append(h('details', { class: 'rx-prof' }, h('summary', {}, '🔎 Profundizar · cómo se calcula y sus límites'),
        h('p', { class: 'secundario rx-p' }, conGlosario(`Partimos la respuesta en frases, quitamos las marcas [n] y convertimos cada frase en un [[vector]] con bge-m3. Luego calculamos el [[coseno]] con el trozo que cita y con los demás trozos que recibió el modelo. Umbrales elegidos midiendo respuestas reales de gemma3 en este corpus: una frase copiada de su trozo da ~0,7; una inventada, ~0,35. Límite: una frase que cambia un número ("$3.900" → "$9.300") sigue pareciéndose mucho; para eso existe la verificación de datos del panel 05 y el [[llm-como-juez]].`))));
    } catch (e) {
      if (e.name !== 'AbortError') mostrarError(zona, e);
    } finally { btn.disabled = false; }
  };
}

// ------------------------------------------------------------------ 14 citas, "no lo sé" y umbral
const FUERA = ['¿Cuál es la capital de Francia?', '¿Quién ganó el Mundial de fútbol de 2014?'];

export function panelCitas(rejilla, R) {
  return panelProfundizar(rejilla, R, {
    numero: 14, titulo: 'Si haces esto: pides citas, la regla "no lo sé" y un umbral', acento: 'top', nivel: 'Nivel 4 · RAG', amplia: 'panel 06',
    queVes: 'Las mismas 5 preguntas (3 que SÍ están en los documentos y 2 [[fuera-de-dominio|fuera de dominio]]) con dos configuraciones del [[system-prompt]]: **ANTES** sin ninguna regla y **DESPUÉS** con las reglas que actives. La tabla cuenta citas, citas válidas, datos inventados y abstenciones.',
    ayuda: '**Pedir citas**: la línea "Cita las fuentes con su número entre corchetes". **Regla no lo sé**: "Si la respuesta no está en el contexto, responde exactamente: No lo encuentro en los documentos". **Umbral**: si el mejor trozo tiene un [[coseno]] menor que el umbral, ni siquiera se llama al LLM (se responde "No lo encuentro"). Medido con bge-m3 en este corpus: la peor pregunta de dentro tiene 0,44 y las de fuera 0,30–0,42, por eso 0,43 separa (justo). Los "datos inventados" los cuenta la verificación del panel 05 (precios, números, nombres que no aparecen en los documentos).',
    resumen: 'Activa "pedir citas", "regla no lo sé" y "umbral" y mira en una tabla antes/después cuántas citas válidas, alucinaciones y abstenciones correctas salen.',
    montar: async (zona, p) => {
      const est = { citas: true, nose: true, umbral: false, valor: 0.43 };
      const ctrl = h('div', { class: 'rx-controles' },
        casilla('pedir citas [n]', est.citas, (v) => { est.citas = v; }),
        casilla('regla "no lo sé"', est.nose, (v) => { est.nose = v; }),
        casilla('umbral de score', est.umbral, (v) => { est.umbral = v; }, 'Si el mejor coseno < umbral → "No lo encuentro" sin llamar al LLM'));
      const cU = h('div', { style: { flex: '1 1 200px' } });
      deslizador(cU, { etiqueta: 'umbral (coseno)', min: 0.3, max: 0.6, paso: 0.01, valor: est.valor, formato: (v) => v.toFixed(2), alCambiar: (v) => { est.valor = v; } });
      ctrl.append(cU);
      zona.append(ctrl);
      let preguntas = [];
      try {
        const ev = await R.preguntas();
        preguntas = ev.filter((q) => ['e01', 'e04', 'e13'].includes(q.id));
      } catch { /* sin evaluacion.json */ }
      if (preguntas.length < 3) preguntas = [{ pregunta: '¿Cuánto cuesta el Café Aurora?', debe_contener: '$3.900' }, { pregunta: 'La máquina muestra el código E-47, ¿qué significa?', debe_contener: 'caudalímetro' }, { pregunta: '¿En qué ciudad se tuesta el café?', debe_contener: 'Quilpué' }];
      const lista = [...preguntas.map((q) => ({ ...q, dentro: true })), ...FUERA.map((q) => ({ pregunta: q, dentro: false }))];
      zona.append(h('div', { class: 'secundario', style: { fontSize: '12.5px', margin: '6px 0' } }, `Preguntas: ${lista.map((q) => q.pregunta).join(' · ')}`));
      const res = h('div');
      const pred = h('div');
      zona.append(pred, res);
      prediccionViva(pred, {
        pregunta: 'Si quito TODAS las reglas (ni citas, ni "no lo sé", ni umbral), ¿qué pasa con las preguntas de fuera de dominio?',
        opciones: ['Igual dice que no lo sabe: el contexto no habla de eso', 'Responde de memoria (o mezcla) en vez de abstenerse', 'Da error'],
        textoEspera: 'Haciendo 10 consultas (5 preguntas × 2 configuraciones)…',
        alReiniciar: () => vaciar(res),
        resolver: async () => {
          p.ponerEstado('vivo');
          const conf = [
            { nombre: 'ANTES · sin reglas', cuerpo: { pedir_citas: false, regla_no_se: false } },
            { nombre: `DESPUÉS · ${[est.citas && 'citas', est.nose && '"no lo sé"', est.umbral && `umbral ${est.valor.toFixed(2)}`].filter(Boolean).join(' + ') || 'sin reglas'}`, cuerpo: { pedir_citas: est.citas, regla_no_se: est.nose, umbral: est.umbral ? est.valor : null } },
          ];
          const filas = lista.map((q) => ({ pregunta: q.pregunta, dentro: q.dentro, debe: q.debe_contener }));
          const tab = h('div');
          vaciar(res).append(tab);
          const pintarTabla = () => {
            vaciar(tab);
            tabla(tab, [
              { clave: 'pregunta', titulo: 'pregunta', formato: (v, f) => h('span', { 'data-tip': v }, `${f.dentro ? '' : '⊘ '}${recortar(v, 34)}`) },
              ...conf.flatMap((c, j) => [{ clave: `r${j}`, titulo: j ? 'DESPUÉS' : 'ANTES', formato: (v) => celda(v) }]),
            ], filas);
          };
          pintarTabla();
          const totales = conf.map(() => ({ citas: 0, validas: 0, inventados: 0, abst_ok: 0, abst_mal: 0, correctas: 0 }));
          for (let j = 0; j < conf.length; j++) {
            for (const f of filas) {
              const r = await consultar({ pregunta: f.pregunta, k: 4, temperatura: 0, seed: 1, num_predict: 150, modelo: R.opciones.modelo || undefined, ...conf[j].cuerpo }, R.ctx.senal);
              const v = await post('/api/trocear_rag/verificar', { textos: [r.respuesta], pregunta: f.pregunta }, { senal: R.ctx.senal, silencioso: true });
              const ver = v.resultados[0];
              const citas = citasDe(r.respuesta);
              const validas = citas.filter((c) => c >= 1 && c <= r.top.length);
              const abst = /no lo encuentro|no tengo (esa )?informacion|no dispongo|no (lo )?se\b|no aparece en (el|los)/.test(norm(r.respuesta)) || !!r.fin?.cortado_por_umbral;
              const celdaDatos = {
                respuesta: r.respuesta, citas: citas.length, validas: validas.length, inventados: ver.n_sin_respaldo, abst,
                umbral: !!r.fin?.cortado_por_umbral, correcta: f.dentro ? !!contiene(r.respuesta, f.debe) : abst, dentro: f.dentro,
              };
              f[`r${j}`] = celdaDatos;
              const t = totales[j];
              t.citas += citas.length; t.validas += validas.length; t.inventados += ver.n_sin_respaldo;
              if (!f.dentro && abst) t.abst_ok += 1;
              if (f.dentro && abst) t.abst_mal += 1;
              if (celdaDatos.correcta) t.correctas += 1;
              pintarTabla();
            }
          }
          res.append(h('div', { class: 'rx-antes-despues', style: { marginTop: '10px' } },
            resumenConf(conf[0].nombre, totales[0], 'antes'), h('div', { class: 'rx-ad-medio' }, '→'), resumenConf(conf[1].nombre, totales[1], 'despues')));
          res.append(lectura('✔ = respuesta correcta (dentro: contiene el dato clave · fuera: se abstiene) · ⊘ = pregunta fuera de dominio'));
          p.ponerEstado('LISTO', 'ok');
          const [A, B] = totales;
          return {
            correcta: A.abst_ok < 2 ? 1 : 0,
            explicacion: `Sin reglas se abstuvo en ${A.abst_ok} de 2 preguntas de fuera; con tus reglas, en ${B.abst_ok} de 2. Citas válidas: ${A.validas} → ${B.validas}. Datos sin respaldo: ${A.inventados} → ${B.inventados}. ${A.abst_ok < 2 ? 'El LLM no "sabe" que debe callarse: hay que decírselo' : 'Esta vez se abstuvo también sin reglas, pero con frases distintas cada vez ("no tengo información…"), difíciles de detectar por un programa; la regla fija una frase EXACTA y comprobable. Aun así, no conviene depender de que obedezca: dilo'} en el [[system-prompt]] (y, para no depender de que obedezca, un [[umbral-de-score]] corta antes de llamarlo). Las citas no hacen la respuesta correcta, pero la hacen **comprobable**.`,
          };
        },
      });
    },
  });
}

function celda(v) {
  if (!v) return h('span', { class: 'secundario' }, '…');
  const marcas = [
    v.correcta ? chip('✔', 'top') : chip('✖', 'error'),
    v.umbral ? chip('cortado por umbral', 'vector') : v.abst ? chip('"no lo sé"', 'vector') : null,
    chip(`${v.validas}/${v.citas} citas`, v.citas && v.validas === v.citas ? 'top' : v.citas ? 'consulta' : ''),
    v.inventados ? chip(`${v.inventados} sin respaldo`, 'error') : null,
  ];
  return h('div', { class: 'rx-celda', 'data-tip': v.respuesta }, marcas, h('div', { class: 'secundario', style: { fontSize: '11.5px' } }, recortar(v.respuesta, 70)));
}

function resumenConf(nombre, t, lado) {
  return h('div', {}, h('div', { class: `rx-ad-etq ${lado}` }, nombre), h('div', { class: 'rx-cifras' },
    h('div', { class: 'rx-cifra' }, h('span', { class: 'rx-cifra-etq' }, 'correctas'), h('b', { style: { color: COLORES.top } }, `${t.correctas} / 5`)),
    h('div', { class: 'rx-cifra' }, h('span', { class: 'rx-cifra-etq' }, 'citas válidas / presentes'), h('b', {}, `${t.validas} / ${t.citas}`)),
    h('div', { class: 'rx-cifra' }, h('span', { class: 'rx-cifra-etq' }, 'datos sin respaldo'), h('b', { style: { color: t.inventados ? COLORES.error : null } }, fmtN(t.inventados))),
    h('div', { class: 'rx-cifra' }, h('span', { class: 'rx-cifra-etq' }, 'abstenciones correctas'), h('b', { style: { color: COLORES.vector } }, `${t.abst_ok} / 2`)),
    h('div', { class: 'rx-cifra' }, h('span', { class: 'rx-cifra-etq' }, 'abstenciones de más'), h('b', { style: { color: t.abst_mal ? COLORES.consulta : null } }, `${t.abst_mal} / 3`))));
}
