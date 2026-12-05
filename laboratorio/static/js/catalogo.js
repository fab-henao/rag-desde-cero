/**
 * Catálogo de estaciones del laboratorio (fuente única para la barra de navegación,
 * el router y el mapa del Panel de control).
 *
 * Cada estación vive en js/estaciones/<id>.js y exporta:
 *   export default { id, titulo, icono, montar(contenedor, ctx), desmontar() }
 */

/** @typedef {{id:string, titulo:string, corto:string, icono:string, niveles:number[], aprendes:string, enNav:boolean}} Estacion */

/** @type {Estacion[]} */
export const ESTACIONES = [
  {
    id: 'inicio', titulo: 'Panel de control', corto: 'Inicio', icono: '⌂', niveles: [0], enNav: true,
    aprendes: 'Comprueba que Ollama y Qdrant funcionan, prepara los datos de práctica y mira el mapa del laboratorio.',
  },
  {
    id: 'texto-vector', titulo: 'Del texto al vector', corto: 'Texto → vector', icono: '⌬', niveles: [2], enNav: true,
    aprendes: 'Cómo "hola" se convierte en tokens, en 1024 números y en una fila de Qdrant; y por qué no hay un descifrado exacto del vector al texto, pero sí fuga de información.',
  },
  {
    id: 'similitud', titulo: '¿Qué tan parecidos?', corto: 'Similitud', icono: '∠', niveles: [2], enNav: true,
    aprendes: 'Arrastra dos flechas y mira nacer el coseno; luego la misma cuenta con 1024 dimensiones.',
  },
  {
    id: 'mapa', titulo: 'Mapa del significado', corto: 'Mapa', icono: '⊹', niveles: [3, 5], enNav: true,
    aprendes: 'Todos los trozos en 2D por cuadrantes; tu pregunta vuela al mapa y se iluminan los más cercanos. En el nivel 5, modo híbrido.',
  },
  {
    id: 'trocear', titulo: 'Cortar documentos', corto: 'Trocear', icono: '✂', niveles: [4], enNav: true,
    aprendes: 'Deslizadores de tamaño y solapamiento con los trozos pintados sobre el documento.',
  },
  {
    id: 'rag', titulo: 'RAG en vivo', corto: 'RAG', icono: '⇶', niveles: [4, 5], enNav: true,
    aprendes: 'La tubería completa animada, el prompt exacto que recibe el LLM y la respuesta con y sin RAG.',
  },
  {
    id: 'comparar-modelos', titulo: 'Comparar modelos y dimensiones', corto: 'Modelos', icono: '⚖', niveles: [0, 1, 2, 3, 4, 5, 6], enNav: true,
    aprendes: '384 vs 768 vs 1024 vs 2560: qué cambia con más o menos dimensiones (memoria, tiempo, calidad), por qué no se mezclan modelos, Matryoshka y cuantización.',
  },
  {
    id: 'qdrant', titulo: 'Dentro de Qdrant', corto: 'Qdrant', icono: '▦', niveles: [3], enNav: true,
    aprendes: 'La base de datos como tabla, inserciones en vivo y por qué HNSW busca tan rápido.',
  },
  {
    id: 'progreso', titulo: 'Mi progreso', corto: 'Progreso', icono: '◔', niveles: [0, 1, 2, 3, 4, 5, 6], enNav: true,
    aprendes: 'Tus notas, gráficos de evolución, quizzes y exámenes en el navegador.',
  },
  {
    id: 'glosario', titulo: 'Glosario', corto: 'Glosario', icono: '❖', niveles: [0, 1, 2, 3, 4, 5, 6], enNav: true,
    aprendes: 'Cada término en cuatro capas: en una frase, analogía, de dónde sale y profundizar.',
  },
];

/** Niveles del curso (para etiquetas y el mapa). */
export const NIVELES = [
  { n: 0, titulo: 'Preparación' },
  { n: 1, titulo: 'Fundamentos' },
  { n: 2, titulo: 'Embeddings' },
  { n: 3, titulo: 'Bases vectoriales' },
  { n: 4, titulo: 'Primer RAG' },
  { n: 5, titulo: 'RAG avanzado' },
  { n: 6, titulo: 'Proyecto final' },
];

/** @param {string} id */
export function estacionPorId(id) {
  return ESTACIONES.find((e) => e.id === id) || null;
}
