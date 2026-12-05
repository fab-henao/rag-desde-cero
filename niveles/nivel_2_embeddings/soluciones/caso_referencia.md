# Respuesta de referencia · Caso práctico del nivel 2

## 1. Lectura de la matriz de similitud

- **Diagonal = 1.00**: cada mensaje comparado consigo mismo forma un ángulo de 0°, y el coseno de 0° es 1.
- **Simétrica**: la similitud coseno no depende del orden, `cos(A, B) = cos(B, A)`, porque el producto punto es conmutativo. Por eso M2-M4 y M4-M2 valen ambos 0.82.
- **Par distinto más parecido**: **M5-M6 con 0.92**.
- **Par menos parecido**: **M3-M5 con 0.23** (un turista que pregunta por su perro en inglés y un código de error de la máquina: temas que no tienen nada que ver).
- Los pares sin relación quedan entre 0.23 y 0.43: con `bge-m3` lo "no relacionado" no da 0, sino valores medios. Lo que importa es comparar unos valores con otros, no leerlos como porcentajes.

## 2. Anomalías detectadas y su causa

**a) M1-M3 = 0.78: el acierto (sinónimos y otro idioma).**
"¿Se puede ir con mascotas al local?" y "Can I bring my dog to the café?" no comparten casi ninguna palabra, ni siquiera el idioma, y aun así son el tercer par más parecido. `bge-m3` es **multilingüe**: ubica "mascotas" y "dog" en la misma zona del mapa de significados. Es justo lo que necesita la Mesa Nébula con turistas. Con `nomic-embed-text` el mismo par baja a **0.45**, por debajo de M1-M4 (0.53), que no tiene nada que ver. El modelo del prototipo no sirve para preguntas en inglés contra documentos en español.

**b) M2-M4 = 0.82: la negación engaña.**
"Quiero mi latte con leche de avena" y "No quiero leche de avena en mi latte" piden cosas **opuestas**, pero comparten casi todas las palabras y el mismo tema (latte, leche de avena). El embedding resume **de qué se habla**, no si se afirma o se niega, y la palabra "no" mueve muy poco el vector. Con `nomic-embed-text` es peor todavía: 0.92. Consecuencia: el cliente que pide **sin** leche de avena podría recibir la respuesta para quien la pide (y el recargo de $400 adicionales que indica el menú).

**c) M5-M6 = 0.92: el falso parecido por código.**
E-47 y E-74 son casi idénticos para el modelo: la frase es la misma y solo cambia el orden de dos dígitos. Pero E-47 es "Fallo del caudalímetro del grupo 2" y **E-74 ni siquiera existe** en el manual de la Vesta 3000. Los embeddings no comparan caracteres exactos y pesan poco los números y códigos. Consecuencia: un barista que escribe mal el código recibiría con total "seguridad" las instrucciones del E-47, y uno que escribe E-47 podría recibir las de otro error (en las pruebas del nivel, buscar "La máquina muestra E-47" devolvió primero la línea del E-34). En una máquina con un error de presión (E-34: no usarla hasta que la revise un técnico) esto es un riesgo real.

## 3. Elección del modelo de embeddings

**Elijo la opción A: `bge-m3` en local con Ollama.**

- **Idiomas**: es multilingüe. La Evidencia 1 lo demuestra con M1-M3 = 0.78, frente a 0.45 de `nomic-embed-text`. Español, inglés y portugués son requisitos.
- **RAM**: unos 1,2 GB caben de sobra en 8 GB y corre en CPU (los mensajes son cortos, así que calcular un embedding por consulta es rápido).
- **Privacidad y costo**: corre en local y cuesta $0, así que cumple que los datos del equipo no salgan de la empresa.
- **Memoria de los vectores**: 2.000 textos × 1024 dimensiones × 4 bytes = **8.192.000 bytes ≈ 8,2 MB**. Es nada. Con `nomic-embed-text` serían 2.000 × 768 × 4 = 6.144.000 bytes ≈ 6,1 MB. La diferencia de dimensiones no justifica perder calidad.

Comparación con las otras opciones:

- **B (`nomic-embed-text`)**: es más liviano, pero falla en lo esencial (multilingüe) y exagera la negación (M2-M4 = 0.92).
- **C (API en la nube)**: es multilingüe y tiene más dimensiones, pero viola dos restricciones: los datos salen de la empresa y el presupuesto es $0.
- **D (mini 384)**: ahorra unos 0,7 GB que no hacen falta, a cambio de encontrar el documento correcto 7 de cada 10 veces frente a 9 de cada 10. No vale la pena con 8 GB disponibles.

## 4. Plan de migración y riesgos

1. **Recalcular TODOS los embeddings** de los 2.000 textos con `bge-m3`. No se pueden mezclar vectores de modelos distintos: cada modelo tiene su propio mapa y sus coordenadas no significan lo mismo.
2. **Si solo cambio el modelo de las consultas**: el vector de la pregunta (1024 números) no se puede comparar con los guardados (768). Da error de dimensiones o, si las dimensiones coincidieran por casualidad, resultados sin sentido sin avisar. Recortar los vectores de `bge-m3` a 768 para que "encajen" es justamente ese caso silencioso: en la lección 3 la misma frase en ambos modelos da coseno ≈ 0 y la búsqueda acierta al nivel del azar. Hay que crear un índice nuevo de 1024 dimensiones y borrar el viejo cuando el nuevo funcione.
3. **Guardar qué modelo generó cada índice** (nombre y dimensiones) para que nunca se mezclen por accidente.
4. **Mitigar las limitaciones**:
   - *Códigos exactos (E-47, NB-2207)*: detectar con una expresión regular los patrones tipo `E-\d\d` y buscarlos por coincidencia exacta o por palabras clave antes que (o junto con) la búsqueda semántica. Es la "búsqueda híbrida" del nivel 5. Si el código no existe (E-74), responder "ese código no está en el manual" en vez de mostrar el más parecido.
   - *Negación*: no confiar solo en el primer resultado. Entregar los 3-4 trozos más parecidos a un LLM que lea el texto completo y razone sobre el "no" (nivel 4). Redactar los documentos de forma explícita ("Sin cafeína: chocolate caliente, té de hierbas...") también ayuda.
   - *Umbral*: si la mejor similitud es baja, avisar que no hay una respuesta clara.
   - *Consultas de una palabra ("Constelación")*: el modelo la arma con piezas (`Con` + `stel` + `ación`) y la acerca a la astronomía; el margen con un texto de estrellas es chico. Pedir más contexto, añadirlo automáticamente ("app de turnos Constelación") o buscar por palabra exacta (nivel 5).
   - *Prefijos*: si alguna vez se compara con `nomic-embed-text`, usar `search_query: ` / `search_document: `; sin ellos la comparación es injusta (aunque en la Evidencia 2 no cambian la conclusión).
5. **Medir la mejora**: armar un set de 20-30 preguntas de prueba con su documento correcto (como `datos/evaluacion.json`), incluyendo preguntas en inglés y portugués, con negación y con códigos. Medir qué porcentaje de veces el documento correcto queda **primero** (o entre los 3 primeros) con `nomic-embed-text` y con `bge-m3`. Solo se migra si el número mejora, y se repite la medición cada vez que se cambie algo.
