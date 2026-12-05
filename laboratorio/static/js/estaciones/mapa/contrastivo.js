/**
 * Panel 09 · Así aprende un modelo de embeddings: aprendizaje contrastivo (N2.15).
 * Mini entrenamiento en el navegador: 12 palabras (6 pares de sinónimos), un "modelo" diminuto
 * (24 perillas + 2 de sesgo) que convierte la huella de cada palabra en una flecha 2D, pérdida InfoNCE
 * con temperatura y optimizador Adam. Todo se calcula aquí, paso a paso; nada viene precocinado.
 */
import {
  COLORES, alfa, animadorPasos, antesMedioDespues, barras, conGlosario, crearLienzo, formatear, h,
  movimientoReducido, prediccion, segmentado, vaciar,
} from '../../componentes.js';
import { azarSemilla, caja, cifra, panelProfundizar } from './util.js';

const PALABRAS = ['perro', 'can', 'gato', 'minino', 'coche', 'auto', 'casa', 'hogar', 'feliz', 'contento', 'rápido', 'veloz'];
const POS = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10];
const N = 12;
const D = 12;       // números de la "huella" de cada palabra
const PASOS = 200;
const FOTOS = [0, 20, 100, 200];
const TEMPERATURAS = [0.05, 0.1, 0.2, 0.5, 1];

/** Entrena y devuelve la trayectoria completa (estado tras 0, 1, …, 200 pasos). */
export function entrenar({ tau = 0.5, negativos = true, semilla = 1, lr = 0.05 } = {}) {
  const { azar, gauss } = azarSemilla(semilla);
  const X = Array.from({ length: N }, () => Array.from({ length: D }, () => azar()));
  const W = Array.from({ length: 2 }, () => Array.from({ length: D }, () => gauss() * 0.5));
  const b = [0, 0];
  const mW = W.map((f) => f.map(() => 0)); const vW = W.map((f) => f.map(() => 0));
  const mb = [0, 0]; const vb = [0, 0];
  const estados = [];
  for (let t = 0; t <= PASOS; t++) {
    // adelante: z = W·x + b ; u = z / |z|
    const Z = X.map((x) => [0, 1].map((r) => b[r] + W[r].reduce((s, w, j) => s + w * x[j], 0)));
    const nz = Z.map((z) => Math.hypot(z[0], z[1]) || 1e-9);
    const U = Z.map((z, i) => [z[0] / nz[i], z[1] / nz[i]]);
    const C = U.map((a) => U.map((c) => a[0] * c[0] + a[1] * c[1]));
    // pérdida InfoNCE y gradiente respecto de u
    const G = U.map(() => [0, 0]);
    let perdida = 0;
    const pesos = [];
    for (let i = 0; i < N; i++) {
      const p = POS[i];
      if (negativos) {
        let mx = -Infinity;
        for (let j = 0; j < N; j++) if (j !== i) mx = Math.max(mx, C[i][j] / tau);
        let suma = 0;
        const e = [];
        for (let j = 0; j < N; j++) { e[j] = j === i ? 0 : Math.exp(C[i][j] / tau - mx); suma += e[j]; }
        perdida += -C[i][p] / tau + mx + Math.log(suma);
        const P = e.map((v) => v / suma);
        pesos.push(P);
        for (let j = 0; j < N; j++) {
          if (j === i) continue;
          const c = P[j] - (j === p ? 1 : 0);
          G[i][0] += (c * U[j][0]) / tau; G[i][1] += (c * U[j][1]) / tau;
          G[j][0] += (c * U[i][0]) / tau; G[j][1] += (c * U[i][1]) / tau;
        }
      } else {
        perdida += -C[i][p] / tau;
        pesos.push(PALABRAS.map((_, j) => (j === p ? 1 : 0)));
        G[i][0] += -U[p][0] / tau; G[i][1] += -U[p][1] / tau;
        G[p][0] += -U[i][0] / tau; G[p][1] += -U[i][1] / tau;
      }
    }
    perdida /= N;
    let cp = 0; let cn = 0; let nn = 0; let dificil = 0;
    for (let i = 0; i < N; i++) {
      cp += C[i][POS[i]];
      let mejor = -Infinity;
      for (let j = 0; j < N; j++) if (j !== i && j !== POS[i]) { cn += C[i][j]; nn++; mejor = Math.max(mejor, C[i][j]); }
      dificil += mejor;
    }
    estados.push({ U, C, perdida, pesos, cosPar: cp / N, cosOtros: cn / nn, cosDificil: dificil / N });
    if (t === PASOS) break;
    // atrás: a través de la normalización y la capa lineal
    const gW = [new Array(D).fill(0), new Array(D).fill(0)];
    const gb = [0, 0];
    for (let i = 0; i < N; i++) {
      const gi = [G[i][0] / N, G[i][1] / N];
      const pr = gi[0] * U[i][0] + gi[1] * U[i][1];
      const gz = [(gi[0] - pr * U[i][0]) / nz[i], (gi[1] - pr * U[i][1]) / nz[i]];
      for (let r = 0; r < 2; r++) { gb[r] += gz[r]; for (let j = 0; j < D; j++) gW[r][j] += gz[r] * X[i][j]; }
    }
    const paso = (par, g, m, v) => {
      m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g;
      const mh = m / (1 - 0.9 ** (t + 1)); const vh = v / (1 - 0.999 ** (t + 1));
      return [par - (lr * mh) / (Math.sqrt(vh) + 1e-8), m, v];
    };
    for (let r = 0; r < 2; r++) {
      for (let j = 0; j < D; j++) [W[r][j], mW[r][j], vW[r][j]] = paso(W[r][j], gW[r][j], mW[r][j], vW[r][j]);
      [b[r], mb[r], vb[r]] = paso(b[r], gb[r], mb[r], vb[r]);
    }
  }
  return estados;
}

function dibujar(g, w, alto, est, sel, tau, negativos) {
  const mono = '"Cascadia Mono", Consolas, monospace';
  g.fillStyle = '#080c15';
  g.fillRect(0, 0, w, alto);
  const cx = w / 2; const cy = alto / 2 + 4;
  const R = Math.min(w, alto) / 2 - 46;
  g.strokeStyle = COLORES.borde2; g.lineWidth = 1;
  g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.stroke();
  g.strokeStyle = 'rgba(43,58,85,0.5)';
  g.beginPath(); g.moveTo(cx - R - 10, cy); g.lineTo(cx + R + 10, cy); g.moveTo(cx, cy - R - 10); g.lineTo(cx, cy + R + 10); g.stroke();
  const P = (u) => [cx + u[0] * R, cy - u[1] * R];
  // líneas de cada palabra a su sinónimo (verde si ya están juntas)
  for (let i = 0; i < N; i += 2) {
    const [x1, y1] = P(est.U[i]); const [x2, y2] = P(est.U[i + 1]);
    const c = est.C[i][i + 1];
    g.strokeStyle = c > 0.9 ? alfa(COLORES.top, 0.9) : alfa(COLORES.texto2, 0.55);
    g.setLineDash(c > 0.9 ? [] : [4, 4]);
    g.lineWidth = c > 0.9 ? 2 : 1;
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
  }
  g.setLineDash([]);
  // empujes de la palabra elegida (grosor ∝ peso de cada negativo)
  if (sel !== null && negativos) {
    const [sx, sy] = P(est.U[sel]);
    est.pesos[sel].forEach((pw, j) => {
      if (j === sel || j === POS[sel] || pw < 0.01) return;
      const [x, y] = P(est.U[j]);
      g.strokeStyle = alfa(COLORES.consulta, Math.min(0.9, 0.15 + pw * 1.6));
      g.lineWidth = 0.5 + pw * 8;
      g.beginPath(); g.moveTo(sx, sy); g.lineTo(x, y); g.stroke();
    });
  }
  // flechas desde el centro y palabras
  g.font = `12px ${mono}`;
  for (let i = 0; i < N; i++) {
    const [x, y] = P(est.U[i]);
    const elegido = i === sel; const par = sel !== null && i === POS[sel];
    const color = elegido ? COLORES.consulta : par ? COLORES.top : COLORES.vector;
    g.strokeStyle = alfa(color, elegido || par ? 0.9 : 0.35); g.lineWidth = elegido || par ? 2 : 1;
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
    g.fillStyle = color;
    g.beginPath(); g.arc(x, y, elegido ? 6.5 : 5, 0, Math.PI * 2); g.fill();
    const ang = Math.atan2(est.U[i][1], est.U[i][0]);
    const lx = cx + Math.cos(ang) * (R + 14 + (i % 2) * 14); const ly = cy - Math.sin(ang) * (R + 14 + (i % 2) * 14);
    g.textAlign = Math.cos(ang) > 0.2 ? 'left' : Math.cos(ang) < -0.2 ? 'right' : 'center';
    g.fillStyle = elegido ? COLORES.consulta : par ? COLORES.top : COLORES.texto;
    g.fillText(PALABRAS[i], lx, ly + 4);
  }
  g.textAlign = 'left';
  g.fillStyle = COLORES.texto2;
  g.font = `10px ${mono}`;
  g.fillText(`temperatura τ = ${tau} · negativos: ${negativos ? 'sí' : 'NO'}`, 8, 14);
}

export function panelContrastivo(rejilla, M) {
  return panelProfundizar(rejilla, M, {
    numero: 9, titulo: 'Así aprende un modelo de embeddings', nivel: 'nivel 2', amplia: 'panel 01 (por qué lo parecido queda cerca)',
    queVes: 'Un modelo de [[embedding|embeddings]] en miniatura entrenándose delante de ti: 12 palabras que empiezan como flechas al azar y, paso a paso, se acercan a su sinónimo y se alejan de las demás. Es el [[aprendizaje-contrastivo|aprendizaje contrastivo]].',
    ayuda: 'Cada palabra entra como una «huella» de 12 números al azar (el modelo no sabe español). El modelo tiene 26 perillas (una matriz 2×12 y 2 de sesgo) que convierten la huella en una flecha 2D de largo 1 (como [[bge-m3]] normaliza sus vectores, aquí viven sobre un círculo). En cada paso se calcula la pérdida **InfoNCE** para cada palabra: `−log( e^(cos(palabra, sinónimo)/τ) / Σ e^(cos(palabra, otra)/τ) )`. El numerador premia estar cerca del sinónimo (par **positivo**); el denominador castiga estar cerca de las otras 10 (**negativos**). Después se giran las perillas un poquito en la dirección que baja la pérdida (descenso de gradiente con el optimizador Adam, tasa 0,05). Los modelos reales hacen lo mismo con millones de pares (pregunta ↔ respuesta, frase ↔ traducción) y 1024 dimensiones.',
    resumen: '¿Por qué «perro» y «can» acaban cerca en el mapa? Porque **alguien entrenó al modelo para eso**. Aquí ves un entrenamiento completo de 200 pasos, con mandos para la temperatura y un interruptor para quitar los negativos.',
    montar: (zona, p) => montar(zona, p, M),
  });
}

function montar(zona, p, M) {
  const S = { tau: 0.5, negativos: true, semilla: 1, paso: 0, sel: 0, tray: null };
  const recalcular = () => { S.tray = entrenar({ tau: S.tau, negativos: S.negativos, semilla: S.semilla }); };
  recalcular();
  const actual = () => S.tray[Math.round(S.paso)];

  // ---------- predicción primero
  const contPred = h('div');
  const contExp = h('div', { class: 'mx-oculto-hasta-predecir' });
  zona.append(contPred, contExp);
  prediccion(contPred, {
    titulo: 'Antes de entrenar: ¿qué crees?',
    pregunta: 'Si **quitas los negativos** (solo le pides «acerca cada palabra a su sinónimo», sin alejarla de las demás), ¿qué pasa tras 200 pasos?',
    opciones: ['Los pares se juntan y los grupos quedan repartidos por el círculo', 'Todas las palabras acaban en el mismo sitio: el modelo «colapsa»', 'No aprende nada: las flechas se quedan donde estaban'],
    correcta: 1,
    alRevelar: () => {
      const sin = entrenar({ tau: S.tau, negativos: false, semilla: S.semilla });
      const con = entrenar({ tau: S.tau, negativos: true, semilla: S.semilla });
      contExp.classList.remove('mx-oculto-hasta-predecir');
      return { sin: sin[PASOS], con: con[PASOS] };
    },
    explicacion: (_e, _a, r) => conGlosario(`Medido ahora mismo con τ = ${S.tau}: **sin negativos**, el coseno medio entre palabras que NO son sinónimas sube a **${formatear(r.sin.cosOtros, 2)}** (1 = todas en el mismo punto): la forma más fácil de que cada par quede junto es mandar **todo** al mismo sitio, y como las 26 perillas son compartidas por todas las palabras, eso es justo lo que aprende. **Con negativos** ese coseno se queda en **${formatear(r.con.cosOtros, 2)}** y los sinónimos siguen juntos (${formatear(r.con.cosPar, 2)}). Por eso los negativos son imprescindibles: sin «esto NO se parece», un modelo de embeddings no sirve para buscar. Pruébalo abajo con el interruptor.`),
  });

  // ---------- ANTES → LO DEL MEDIO → DESPUÉS
  const fases = antesMedioDespues(contExp, { etiquetas: ['ANTES · paso 0', 'LO DEL MEDIO · 200 pasos de entrenamiento', 'DESPUÉS · paso 200'] });
  const pintarFases = () => {
    const a = S.tray[0]; const d = S.tray[PASOS];
    vaciar(fases.antes).append(h('div', {}, conGlosario(`Flechas al azar. cos(perro, can) = **${formatear(a.C[0][1], 2)}**; cos(perro, coche) = ${formatear(a.C[0][4], 2)}.`)),
      h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '4px' } }, `sinónimos: ${formatear(a.cosPar, 2)} · resto: ${formatear(a.cosOtros, 2)}`));
    vaciar(fases.medio).append(conGlosario(`En cada paso: 1) se calcula la pérdida InfoNCE (premio por estar cerca del sinónimo, castigo por estar cerca de los negativos, todo dividido por la temperatura τ = ${S.tau}); 2) se giran las 26 perillas un poquito para bajarla. ${S.negativos ? '' : '⚠ Ahora mismo **sin negativos**.'}`));
    vaciar(fases.despues).append(h('div', {}, conGlosario(`cos(perro, can) = **${formatear(d.C[0][1], 2)}**; cos(perro, coche) = ${formatear(d.C[0][4], 2)}.`)),
      h('div', { class: 'secundario', style: { fontSize: '12px', marginTop: '4px' } }, `sinónimos: ${formatear(d.cosPar, 2)} · resto: ${formatear(d.cosOtros, 2)}`));
  };

  // ---------- controles
  const controles = h('div', { class: 'mx-controles' });
  contExp.append(controles);
  const cTau = h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'temperatura τ'));
  const segTau = segmentado(cTau, TEMPERATURAS.map((t) => ({ valor: String(t), texto: String(t).replace('.', ','), tip: t <= 0.1 ? 'baja: empuja casi solo al negativo más parecido' : t >= 1 ? 'alta: empuja a todos los negativos casi por igual' : '' })),
    { valor: String(S.tau), alCambiar: (v) => { S.tau = +v; recalcular(); refrescar(); }, etiqueta: 'Temperatura' });
  const btnNeg = h('button', { class: 'btn btn-chico activo', type: 'button', 'aria-pressed': 'true' }, 'NEGATIVOS: SÍ');
  btnNeg.onclick = () => {
    S.negativos = !S.negativos;
    btnNeg.textContent = S.negativos ? 'NEGATIVOS: SÍ' : 'NEGATIVOS: NO';
    btnNeg.classList.toggle('activo', S.negativos);
    btnNeg.setAttribute('aria-pressed', String(S.negativos));
    recalcular(); refrescar();
  };
  const btnSemilla = h('button', { class: 'btn btn-chico btn-fantasma', type: 'button', 'data-tip': 'Otras huellas y otras perillas iniciales al azar' }, '↻ OTRA SEMILLA');
  const etqSemilla = h('span', { class: 'mono secundario', style: { fontSize: '11px' } }, `semilla ${S.semilla}`);
  btnSemilla.onclick = () => { S.semilla = (S.semilla % 50) + 1; etqSemilla.textContent = `semilla ${S.semilla}`; recalcular(); refrescar(); };
  const selPal = h('select', { 'aria-label': 'Palabra a observar' }, PALABRAS.map((w, i) => h('option', { value: i }, w)));
  selPal.onchange = () => { S.sel = +selPal.value; refrescar(); };
  controles.append(cTau, h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'interruptor'), btnNeg),
    h('div', { class: 'pila', style: { gap: '4px' } }, h('span', { class: 'etiqueta' }, 'observar la palabra'), selPal),
    h('div', { class: 'pila', style: { gap: '4px' } }, etqSemilla, btnSemilla));

  // ---------- lienzo + métricas + empujes
  const grid = h('div', { class: 'mx-grid-2' });
  contExp.append(grid);
  const izq = h('div', { class: 'pila' });
  const der = h('div', { class: 'pila' });
  grid.append(izq, der);
  const lienzo = crearLienzo(izq, { alto: 380, dibujar: (g, w, alto) => dibujar(g, w, alto, actual(), S.sel, S.tau, S.negativos) });
  M.limpiezas.push(() => lienzo.destruir());
  const etqPaso = h('div', { class: 'mono', style: { fontSize: '12px', color: COLORES.texto2 } });
  izq.append(etqPaso, h('div', { class: 'leyenda' },
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra circulo', style: { background: COLORES.vector } }), conGlosario('palabra = [[vector]] de largo 1')),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra circulo', style: { background: COLORES.consulta } }), 'palabra observada'),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra circulo', style: { background: COLORES.top } }), 'su sinónimo (positivo)'),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.top } }), 'par ya junto (coseno > 0,9)'),
    h('span', { class: 'leyenda-item' }, h('span', { class: 'leyenda-muestra linea', style: { background: COLORES.consulta } }), 'empuje a un negativo (grosor = fuerza)')));
  izq.append(h('p', { class: 'lectura' }, 'ángulo pequeño entre dos flechas = coseno alto = «se parecen» para el modelo'));

  const cajaAnim = caja('Las 4 fotos del entrenamiento (clic en una para saltar)');
  izq.append(cajaAnim);
  let raf = 0;
  const irAPaso = (destino, { velocidad = 1, duracion = 1300 } = {}) => new Promise((resolver) => {
    cancelAnimationFrame(raf);
    const desde = S.paso; const t0 = performance.now();
    const dur = movimientoReducido() ? 0 : duracion / velocidad;
    const fin = () => { S.paso = destino; refrescar(); resolver(); };
    if (!dur || desde === destino) { fin(); return; }
    let hecho = false;
    const cuadro = (t) => {
      if (hecho) return;
      if (!M.vivo()) { hecho = true; resolver(); return; }
      const k = Math.min(1, (t - t0) / dur);
      S.paso = desde + (destino - desde) * k;
      refrescar(false);
      if (k < 1) raf = requestAnimationFrame(cuadro); else { hecho = true; fin(); }
    };
    raf = requestAnimationFrame(cuadro);
    setTimeout(() => { if (!hecho) { hecho = true; cancelAnimationFrame(raf); fin(); } }, dur + 600);
  });
  M.limpiezas.push(() => cancelAnimationFrame(raf));
  const anim = animadorPasos(cajaAnim.cuerpo, {
    pasos: FOTOS.map((n, i) => ({
      titulo: n === 0 ? 'Paso 0 · al azar' : `Paso ${n}`,
      duracion: 900,
      explicacion: () => {
        const e = S.tray[n];
        const txt = [
          'Las perillas empiezan al azar: las flechas apuntan a cualquier parte y los sinónimos no tienen por qué estar cerca.',
          'Tras 20 pasos ya se nota la tendencia: cada par se acerca' + (S.negativos ? ' y los grupos empiezan a repartirse.' : '… y todo se va amontonando.'),
          'A los 100 pasos los pares suelen estar juntos' + (S.negativos ? '; los negativos empujan para repartir los grupos por el círculo.' : ': sin negativos, nada impide que todo se junte.'),
          'Final del entrenamiento.',
        ][i];
        return conGlosario(`${txt} Pérdida = **${formatear(e.perdida, 3)}** · sinónimos ${formatear(e.cosPar, 2)} · resto ${formatear(e.cosOtros, 2)}.`);
      },
      ejecutar: ({ velocidad }) => irAPaso(n, { velocidad, duracion: i === 0 ? 500 : 1400 }),
    })),
  });
  M.limpiezas.push(() => anim.destruir());

  const metricas = h('div', { class: 'mx-cifras' });
  der.append(metricas);
  const cajaPesos = caja('¿A quién empuja «perro»? (peso de cada otra palabra en la pérdida)');
  der.append(cajaPesos);
  const grafPesos = barras(cajaPesos.cuerpo, [], { max: 1, formato: (v) => `${Math.round(v * 100)} %`, animar: false });
  cajaPesos.append(h('p', { class: 'lectura' }, 'barra más larga = esa palabra recibe más «castigo» si está cerca · verde = el sinónimo'));

  // segunda predicción: temperatura
  const contPred2 = h('div', { style: { marginTop: '10px' } });
  der.append(contPred2);
  prediccion(contPred2, {
    titulo: 'La temperatura: ¿qué crees?',
    pregunta: 'Con temperatura muy baja (**τ = 0,05**), ¿cómo reparte su empuje la palabra observada entre sus 10 negativos?',
    opciones: ['A todos por igual', 'Casi todo al negativo más parecido (el «difícil»)', 'A ninguno'],
    correcta: 1,
    alRevelar: () => { S.tau = 0.05; segTau.poner('0.05'); recalcular(); refrescar(); return negativosOrdenados(actual(), S.sel); },
    explicacion: (_e, _a, r) => conGlosario(`Medido en el paso ${Math.round(S.paso)}: con τ = 0,05 el negativo más parecido a «${PALABRAS[S.sel]}» («${PALABRAS[r[0].j]}») se lleva el **${Math.round(r[0].peso * 100)} %** del empuje entre los negativos; con τ = 1 se lleva el ${Math.round(negativosOrdenados(entrenar({ tau: 1, negativos: true, semilla: S.semilla })[Math.round(S.paso)], S.sel)[0].peso * 100)} %. Dividir por un número pequeño exagera las diferencias antes del exponencial: la temperatura baja concentra el aprendizaje en los **negativos difíciles** (los que más se parecen sin serlo), que son los que enseñan los matices. Ojo: en este mini-mundo de 2D, con τ = 0,05 el entrenamiento a veces se atasca y deja grupos pegados (mira «resto» en las cifras); los modelos reales usan τ ≈ 0,01–0,05 porque en 1024 dimensiones hay sitio de sobra.`),
  });

  function negativosOrdenados(est, sel) {
    const negs = est.pesos[sel].map((peso, j) => ({ j, peso })).filter((x) => x.j !== sel && x.j !== POS[sel]);
    const suma = negs.reduce((s, x) => s + x.peso, 0) || 1;
    return negs.map((x) => ({ ...x, peso: x.peso / suma })).sort((a, b) => b.peso - a.peso);
  }

  function refrescar(todo = true) {
    const e = actual();
    lienzo.redibujar();
    etqPaso.textContent = `paso ${Math.round(S.paso)} de ${PASOS} · pérdida ${formatear(e.perdida, 3)}`;
    vaciar(metricas).append(
      cifra('cos medio con su sinónimo', formatear(e.cosPar, 2), { color: COLORES.top, tip: '1 = cada palabra apunta igual que su sinónimo' }),
      cifra('cos medio con el resto', formatear(e.cosOtros, 2), { color: e.cosOtros > 0.6 ? COLORES.error : COLORES.texto, tip: 'Cerca de 1 = todo amontonado (colapso). Repartido por el círculo ≈ −0,2' }),
      cifra('cos con el negativo más parecido', formatear(e.cosDificil, 2), { tip: 'El negativo «difícil»: el más cercano sin ser sinónimo' }),
    );
    cajaPesos.querySelector('.mapa-caja-titulo span').textContent = `¿A quién empuja «${PALABRAS[S.sel]}»? (peso de cada otra palabra en la pérdida)`;
    grafPesos.actualizar(e.pesos[S.sel].map((v, j) => ({ j, v })).filter((x) => x.j !== S.sel).sort((a, b) => b.v - a.v)
      .map((x) => ({ etiqueta: PALABRAS[x.j], valor: x.v, color: x.j === POS[S.sel] ? COLORES.top : COLORES.texto2 })));
    if (todo) pintarFases();
  }
  refrescar();
  p.ponerEstado(null);
}
