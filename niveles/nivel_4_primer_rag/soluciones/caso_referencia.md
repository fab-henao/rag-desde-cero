# Solución de referencia · Caso práctico del nivel 4

> Respuesta modelo. No es la única forma de responder bien: lo importante es usar
> el criterio "¿el dato correcto llegó al LLM?", apoyarse en evidencia de las trazas
> y proponer cambios conectados con cada fallo.

## Diagnóstico por traza

| Traza | Clasificación | Evidencia |
|---|---|---|
| 1 · E-47 | **Fallo de recuperación** (por el chunking) | El trozo [1] termina en `**E-47**: Fallo del caudalímet` y empieza con el final de la explicación de **E-34** ("avisa a la persona encargada; no la uses hasta que la revise un técnico"). La parte que dice qué hacer ("Puedes seguir trabajando solo con el grupo 1 y debes llamar al servicio técnico") quedó en otro trozo, en el puesto 3 (0.43), fuera del top-2. El LLM nunca recibió la instrucción correcta y "pegó" la de E-34, que sí estaba en el mismo trozo. *Para corregir:* también es válido señalar un componente secundario de generación (el modelo atribuyó a E-47 la instrucción de E-34, empujado por el prompt permisivo), siempre que la clasificación principal sea recuperación: arreglar solo el prompt no haría aparecer "grupo 1" en la respuesta. |
| 2 · Tiempo de extracción | **Fallo de generación** | El dato correcto llegó en el trozo [1] (score 0.65): "Tiempo de extracción: entre 27 y 30 segundos". Aun así la respuesta dice "25 a 30 segundos": el modelo usó su conocimiento general de barista (la regla típica de 25-30 s) en vez del contexto. El consejo "muele más fino" tampoco estaba en el contexto (el trozo se corta en "Si la extracción dura menos d"). |
| 3 · Teléfono de Técnica Andes | **Fallo de generación** (alucinación) | La recuperación hizo lo mejor posible: el trozo [1] (0.69) es justamente "Servicio técnico". Pero el teléfono **no existe** en ningún documento, y Orión inventó "+56 2 2345 6789". Debió responder que no lo encuentra. Detalle extra: el trozo [2] se corta en "de 8:00 a" y la respuesta completa "20:00"; el horario real es ese, pero el modelo lo completó sin tenerlo en el contexto (otra señal de que rellena). |
| 4 · Limpieza profunda | **Fallo de recuperación** | La respuesta es fiel a los dos trozos recibidos, pero incompleta: el dato clave para esta pregunta ("Una vez al mes se descalcifica la caldera") quedó en el puesto 4 (0.55), fuera del top-2. Ese trozo no tiene el título "Limpieza semanal" ni el nombre de la máquina porque el corte cada 120 caracteres lo separó de su sección. Consecuencia real: nadie descalcificó y dos locales se bloquearon con E-58. |
| 5 · Código de cliente | **Sin fallo** | El trozo [1] (0.64) contiene "código de cliente NB-2207" y la respuesta lo usa bien, junto con el número de serie (trozo [2]). Sirve como caso de control para verificar que los cambios no rompan lo que funciona. |

## Causas raíz

1. **Chunking cada 120 caracteres sin solapamiento ni encabezado** (trazas 1 y 4,
   y empeora la 2 y la 3).
   - Corta a mitad de palabra y separa un código de error de su explicación (E-47).
   - Mezcla en un mismo trozo el final de un tema con el inicio de otro (E-34 + E-47).
   - Deja frases huérfanas sin su sección: "Una vez al mes se descalcifica..." no
     dice que es parte de la limpieza ni de qué máquina, así que su embedding se
     parece menos a "limpieza profunda de la máquina".
2. **k = 2 es muy poco para trozos tan chicos** (trazas 1 y 4): la información
   necesaria quedó en los puestos 3 y 4. Con trozos de 120 caracteres, una
   respuesta completa casi nunca cabe en 2 trozos.
3. **Prompt permisivo** (trazas 2 y 3): "Usa el contexto para ayudar al usuario"
   no prohíbe usar conocimiento propio ni obliga a decir "no lo encuentro". El
   modelo interpreta "ayudar" como "responder algo siempre".
4. **Temperatura 0.8** (trazas 2 y 3): favorece respuestas "creativas", justo lo
   contrario de lo que se quiere con datos exactos.
5. **Contexto sin numerar y sin fuente**: el modelo no puede citar y nadie puede
   verificar de dónde salió "+56 2 2345 6789" (no salió de ningún lado).
6. **Sin umbral de score**: no afecta a estas trazas (todas son del tema), pero
   Orión respondería cualquier pregunta fuera de dominio.

## Cambios propuestos

En orden de prioridad (primero lo que arregla más fallos con menos esfuerzo):

1. **Rehacer el chunking** (arregla trazas 1 y 4): trocear por **secciones
   Markdown**, agrupar párrafos hasta ~600 caracteres, **solapamiento** de ~100 y
   **encabezado contextual** ("Manual de la máquina espresso Vesta 3000 — Códigos de
   error"). Es lo que hace `comun.trocear_documentos(docs, tamano=600, solapamiento=100)`.
   Con esto, la sección "Limpieza semanal" (195 caracteres) queda en un solo trozo
   que incluye la descalcificación mensual, y cada código de error queda junto a su
   explicación. Re-indexar en una colección nueva.
2. **Prompt estricto** (arregla trazas 2 y 3): "Responde SOLO con la información
   del CONTEXTO. Si la respuesta no está, responde exactamente: 'No lo encuentro en
   los documentos.' Copia las cifras tal como aparecen. Cita las fuentes con [n]."
3. **Temperatura baja** (0.1-0.2) (trazas 2 y 3): respuestas estables y pegadas al contexto.
4. **Contexto numerado con fuente y sección** (`[1] (fuente: maquina_vesta_3000.md ›
   Servicio técnico)`) y mostrar las fuentes citadas al barista: permite verificar
   y detectar citas inválidas o respuestas sin cita.
5. **Subir k a 3-5** según el nuevo tamaño de trozo (trazas 1 y 4 como respaldo):
   con trozos de ~600 caracteres, k = 4 suele bastar sin llenar el prompt de ruido.
6. **Umbral de score** (~0.40 con bge-m3, medido con preguntas reales) para
   responder "no lo encuentro" sin llamar al LLM cuando la pregunta es de otro tema.
7. (Opcional) Si el modelo chico sigue mezclando cifras tras los cambios 2-3,
   probar un modelo más grande o una verificación posterior: comprobar que cada
   número de la respuesta aparece en el contexto.

## Cómo verificarías la mejora

1. **Convertir las 5 trazas en un mini set de prueba**, con el hecho esperado en
   el trozo y en la respuesta:
   - T1: trozo con "caudalímetro" y "grupo 1"; respuesta con "grupo 1" y "servicio técnico" (y **sin** "apaga la máquina").
   - T2: trozo con "27 y 30"; respuesta con "27" y "30".
   - T3: respuesta con "No lo encuentro" (y sin ningún número de teléfono).
   - T4: trozo con "descalcifica"; respuesta que mencione la descalcificación mensual.
   - T5: respuesta con "NB-2207" (no debe empeorar).
2. **Revisar primero la recuperación**: para cada pregunta, ¿el dato aparece en
   los top-k trozos? (como `diagnosticar` de la lección 5). Si no aparece, el
   problema sigue en el chunking/k, no en el prompt.
3. **Después revisar la generación**: con la recuperación ya bien, ¿la respuesta
   contiene el hecho correcto y cita un trozo que lo contiene?
4. **Repetir cada pregunta 3 veces** para ver que el resultado es estable (con
   temperatura baja debería serlo).
5. **Agregar preguntas nuevas** del set `datos/evaluacion.json` (por ejemplo E-58 y
   los gramos del espresso) y una fuera de dominio, para no "sobreajustar" a estas 5.
6. Comparar antes/después en una tabla (aciertos de recuperación y de respuesta).
   En el nivel 5 esto se automatiza con métricas.
