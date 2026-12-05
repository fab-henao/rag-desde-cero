/**
 * Zona "🔎 Profundizar" de la estación #mapa: paneles 09–17 (experimentos opcionales).
 * Cada panel se monta solo cuando lo abres, así que no pesa ni consulta al servidor si no lo usas.
 */
import { conGlosario, h } from '../../componentes.js';
import { panelBm25, panelTipeo } from './bm25.js';
import { panelContrastivo } from './contrastivo.js';
import { panelDuplicados } from './duplicados.js';
import { panelFusion } from './fusion.js';
import { panelGrupos } from './grupos.js';
import { panelHubs } from './hubs.js';
import { panelMmr } from './mmr.js';
import { panelProyecciones } from './proyecciones.js';

export { enlaceProfundizar } from './util.js';

export function montarProfundizar(rejilla, M) {
  rejilla.append(h('div', { class: 'mx-seccion', id: 'mapa-profundizar' },
    h('div', { class: 'mx-seccion-titulo' }, '🔎 PROFUNDIZAR · experimentos opcionales'),
    h('p', {}, conGlosario('No los necesitas para seguir el curso: el camino principal son los paneles 01–08. Cada experimento amplía uno de ellos y se abre con su botón. Todos predicen primero, miden con los datos reales de Nébula Café y enseñan el antes → lo del medio → el después.'))));
  panelContrastivo(rejilla, M);
  panelProyecciones(rejilla, M);
  panelGrupos(rejilla, M);
  panelDuplicados(rejilla, M);
  panelMmr(rejilla, M);
  panelBm25(rejilla, M);
  panelTipeo(rejilla, M);
  panelFusion(rejilla, M);
  panelHubs(rejilla, M);
}
