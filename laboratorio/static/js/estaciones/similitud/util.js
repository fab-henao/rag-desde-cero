/**
 * Utilidades compartidas por la estación #similitud y sus submódulos (similitud/*.js).
 * No dependen del estado de la estación: solo formatean números, animan y crean bloques repetidos.
 */
import { conGlosario, h, movimientoReducido } from '../../componentes.js';

export const MENOS = '−';

/** Número sin ceros sobrantes y con signo menos tipográfico: 3 → "3", −0.5 → "−0.5". */
export function limpio(x, d = 3) {
  const r = +(+x).toFixed(d);
  return (r < 0 ? MENOS : '') + String(Math.abs(r));
}
/** Número con decimales fijos: 0.6 → "0.600". */
export function fijo(x, d = 3) {
  const t = Math.abs(x).toFixed(d);
  return (x < 0 && +t !== 0 ? MENOS : '') + t;
}
/** Con signo + explícito: 0.12 → "+0.1200". */
export function conSigno(x, d = 4) {
  const t = fijo(x, d);
  return x > 0 && +Math.abs(x).toFixed(d) !== 0 ? `+${t}` : t;
}
export const sp = (clase, ...hijos) => h('span', { class: clase }, ...hijos);

/** Anima de 0 a 1 en `ms` (cancelable). Con movimiento reducido salta al final. */
export function animar(ms, senal, alPaso, curva = (t) => t) {
  if (movimientoReducido() || ms <= 0) { alPaso(1); return Promise.resolve(); }
  return new Promise((resolver, rechazar) => {
    const t0 = performance.now();
    const cuadro = (t) => {
      if (senal?.aborted) { rechazar(new DOMException('Cancelado', 'AbortError')); return; }
      const k = Math.min(1, (t - t0) / ms);
      alPaso(curva(k));
      if (k < 1) requestAnimationFrame(cuadro); else resolver();
    };
    requestAnimationFrame(cuadro);
  });
}

/** Bloque plegable «🔎 Profundizar · …». `alAbrir` se llama la primera vez que se abre (carga perezosa). */
export function profundizar(titulo, alAbrir) {
  const cuerpo = h('div', { class: 'cuerpo' });
  const el = h('details', { class: 'sim-detalles sim-profundizar' }, h('summary', {}, `🔎 Profundizar · ${titulo}`), cuerpo);
  let abierto = false;
  el.addEventListener('toggle', () => {
    if (el.open && !abierto) { abierto = true; alAbrir?.(cuerpo); }
  });
  el.cuerpo = cuerpo;
  return el;
}

/** Fases verticales 1 · ANTES → 2 · LO DEL MEDIO → 3 · DESPUÉS (como en la parte 2), para contenidos anchos. */
export function fasesVerticales(contenedor, titulos) {
  const fases = titulos.map((t, i) => {
    const etq = ['ANTES', 'LO DEL MEDIO', 'DESPUÉS'][i];
    const cuerpo = h('div', { class: 'sim-fase-cuerpo' });
    const el = h('div', { class: 'sim-fase' }, h('span', { class: 'tiempo-etq' }, h('b', {}, `${i + 1} · `), `${etq} · `, conGlosario(t)), cuerpo);
    contenedor.append(el);
    return cuerpo;
  });
  return { antes: fases[0], medio: fases[1], despues: fases[2] };
}

/** Lleva un panel a la vista. */
export function irAPanel(el) {
  el?.scrollIntoView({ behavior: movimientoReducido() ? 'auto' : 'smooth', block: 'start' });
}

/** Color de fondo para un coseno de 0 a 1 en una tabla (oscuro → verde). */
export function colorCoseno(v) {
  const t = Math.pow(Math.max(0, Math.min(1, v)), 1.3);
  const a = [11, 17, 29];
  const b = [61, 220, 132];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
}
