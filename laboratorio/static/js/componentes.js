/**
 * componentes.js — librería visual compartida del Laboratorio RAG.
 *
 * Importa SIEMPRE desde aquí (la implementación vive en js/comp/*.js):
 *
 *   import { panel, barcodeVector, dispersion, COLORES, colorFuente } from '../componentes.js';
 *
 * Índice (firma completa y ejemplo en el JSDoc de cada función y en laboratorio/CONTRATO.md):
 *
 *  BASE (comp/base.js)
 *   COLORES, PALETA_FUENTES, colorFuente(i|nombre, fuentes?), alfa(hex, a)
 *   movimientoReducido(), esperar(ms, senal?), suavizado
 *   h(etiqueta, attrs, ...hijos), aNodo(x), vaciar(el)
 *   conGlosario(texto)  → [[id]] / [[id|texto]] / **negrita** / `código`
 *   markdown(md)
 *   terminoGlosario(id, texto), abrirGlosario(id)
 *   mostrarTooltip(x, y, contenido), ocultarTooltip()   (y atributo data-tip="…" en cualquier elemento)
 *   panel({numero, titulo, queVes, ayuda, estado, acento, clase, sinRelleno})
 *   lectura(texto), leyenda(contenedor, items), leyendaSemantica(contenedor, claves?)
 *   chip(texto, tipo), cargando(contenedor, texto), mostrarError(contenedor, err, {reintentar})
 *   formatear(n, decimales, {signo}), segmentado(...), deslizador(...), tabla(...), crearLienzo(...)
 *
 *  GRÁFICOS (comp/graficos.js)
 *   barcodeVector(contenedor, vector, {alto, resaltar, escala, color, lectura})
 *   heatmapVector(contenedor, vector, {columnas: 32, escala, lectura})
 *   barras(contenedor, datos[{etiqueta, valor, color, detalle}], {max, min, formato, animar, alClic})
 *   medidor(contenedor, valor, {min: -1, max: 1, etiqueta, zonas})
 *   chipsTokens(contenedor, tokens, {mostrarId, alPasar, alClic})
 *
 *  DISPERSIÓN (comp/dispersion.js)
 *   dispersion(contenedor, puntos[{x, y, color, etiqueta, id}], {cuadrantes, ejes, alPasar, alClic, alto})
 *
 *  PEDAGOGÍA (comp/pedagogia.js)
 *   tuberia(contenedor, pasos[{id, titulo, detalle, color}])  → activar / completar / error / omitir / reiniciar
 *   prediccion(contenedor, {pregunta, opciones, correcta, explicacion, alRevelar})
 *   experimento(contenedor, {siHaces, opciones, correcta, explicacion, ejecutar})
 *   antesDespues(contenedor, {antes, despues, etiquetas})
 *   antesMedioDespues(contenedor, {antes, medio, despues})
 *   animadorPasos(contenedor, {pasos[{titulo, explicacion, ejecutar, duracion}]})
 */
export * from './comp/base.js';
export * from './comp/graficos.js';
export * from './comp/dispersion.js';
export * from './comp/pedagogia.js';
export { toast, toastError } from './api.js';
