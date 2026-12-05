/**
 * Zona "🔎 Profundizar" de la estación #rag: paneles 08–21 (experimentos opcionales).
 * Cada panel se monta solo cuando lo abres: no pesa ni llama al servidor si no lo usas.
 */
import { conGlosario, h } from '../../componentes.js';
import { panelConversacion, panelInyeccion, panelPosicion, panelRouter } from './avanzado.js';
import { panelMedir, panelRerank, panelTransformar } from './buscador.js';
import { panelCitas } from './calidad.js';
import { panelCosto, panelFrioCpu, panelLargo } from './rendimiento.js';
import { panelPlantillas, panelTodoCorpus, panelVentanaCorta } from './ventana.js';

export function montarProfundizar(rejilla, R) {
  rejilla.append(h('div', { class: 'rx-seccion', id: 'rag-profundizar' },
    h('div', { class: 'rx-seccion-titulo' }, '🔎 PROFUNDIZAR · experimentos opcionales'),
    h('p', {}, conGlosario('No los necesitas para seguir el curso: el camino principal son los paneles 01–07. Cada experimento amplía uno de ellos, se abre con su botón, te pide una predicción y mide con los modelos reales (los números cambian según tu PC y lo que esté cargado en memoria).')),
    h('div', { class: 'rx-indice' },
      h('span', {}, h('b', {}, 'Rendimiento: '), '08 frío / CPU · 09 costo · 10 prompt largo'),
      h('span', {}, h('b', {}, 'Ventana y prompt: '), '11 ventana corta · 12 todo el corpus · 13 plantillas · 14 citas y "no lo sé"'),
      h('span', {}, h('b', {}, 'Búsqueda: '), '15 medir · 16 transformar · 17 reranking · 18 posición'),
      h('span', {}, h('b', {}, 'Producción: '), '19 conversación · 20 inyección · 21 router'))));
  panelFrioCpu(rejilla, R);
  panelCosto(rejilla, R);
  panelLargo(rejilla, R);
  panelVentanaCorta(rejilla, R);
  panelTodoCorpus(rejilla, R);
  panelPlantillas(rejilla, R);
  panelCitas(rejilla, R);
  panelMedir(rejilla, R);
  panelTransformar(rejilla, R);
  panelRerank(rejilla, R);
  panelPosicion(rejilla, R);
  panelConversacion(rejilla, R);
  panelInyeccion(rejilla, R);
  panelRouter(rejilla, R);
}
