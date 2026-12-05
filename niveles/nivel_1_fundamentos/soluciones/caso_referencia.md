# Solución de referencia · Caso práctico del nivel 1

> Hay más de una respuesta aceptable si está bien justificada. Lo importante es razonar con los conceptos
> del nivel: conocimiento privado y congelado, ventana de contexto, tokens, estilo frente a datos,
> alucinaciones y costo de reentrenar.

## Empresa 1: Soporte Técnica Andes

**Solución: RAG.**

- **Conocimiento privado y cambiante:** los manuales y boletines son internos y se actualizan cada semana.
  Ningún modelo los vio al entrenarse, y aunque los hubiera visto, su conocimiento está **congelado** en la
  fecha de corte. Sin documentos, el modelo **alucina**: en nuestras pruebas, gemma3:4b inventó que E-47 era un
  "problema de presión" cuando el manual dice "fallo del caudalímetro del grupo 2".
- **Cálculo de tokens:** 1.200 páginas × 450 tokens ≈ **540.000 tokens**. No caben en la ventana de 4.096
  (serían ~132 ventanas) y tampoco en la máxima de 131.072 (≈ 4,1 veces). "Meter todo en el prompt" es
  imposible.
- **Fuentes:** como un error puede dañar una máquina, necesitan saber de qué manual sale cada respuesta. RAG
  pega el fragmento recuperado en el prompt y puede **citar la fuente**; el fine-tuning no deja rastro.
- **Ventaja:** cuando llega un boletín nuevo basta con agregarlo a los documentos; el asistente lo usa al
  instante, sin reentrenar.
- **Desventaja:** hay que construir y mantener la búsqueda (embeddings y base vectorial, niveles 2 y 3). Si
  recupera el manual equivocado, la respuesta será mala aunque el modelo sea bueno.
- **Por qué descarto las otras:** prompt largo → no cabe (540.000 tokens); fine-tuning → habría que
  reentrenar cada semana, es caro, no cita fuentes y el modelo puede seguir inventando códigos.
- **Temperatura:** baja (0 a 0,2), porque se responden datos técnicos que deben ser estables.

## Empresa 2: Voz de marca de Nébula Café

**Solución: fine-tuning** (con un buen mensaje de sistema como complemento).

- El problema es de **estilo**, no de datos: el "CÓMO" escribir (frases cortas, metáforas astronómicas, firma
  fija). El fine-tuning es justamente para enseñar estilo y formato a partir de muchos ejemplos, y tienen
  **3.000 publicaciones** de calidad: material ideal para entrenar.
- Ya probaron con el mensaje de sistema y el modelo "se olvida"; el fine-tuning fija el estilo dentro del
  modelo y permite **prompts más cortos** (menos tokens por cada una de las 200 piezas al mes).
- **Ventaja:** estilo consistente sin repetir largas instrucciones en cada llamada.
- **Desventaja:** requiere preparar los datos y entrenar (tiempo y algo de cómputo); si la marca cambia de tono,
  hay que reentrenar. Además, el modelo afinado puede inventar datos de productos: por eso el equipo revisa y
  pega precios y fechas.
- **Por qué descarto las otras:** RAG trae información (el QUÉ), pero aquí los datos no son el problema;
  pegar decenas de ejemplos en cada prompt ("prompt largo con ejemplos") podría funcionar como prueba rápida,
  pero gasta muchos tokens en cada pieza y llena la ventana. Una alternativa razonable para empezar barato es
  ese prompt con 5-10 ejemplos, y pasar a fine-tuning si no alcanza.
- **Temperatura:** media (0,7 a 0,9): queremos creatividad y variedad, pero sin textos disparatados.

## Empresa 3: Trivia Cósmica

**Solución: ninguna de las tres "pesadas": basta un buen prompt al modelo** (con mensaje de sistema que fije el
formato: pregunta, 4 opciones, respuesta correcta).

- Es **conocimiento general y estable** (geografía, historia antigua, ciencias básicas): el modelo ya lo
  aprendió y no cambia con el tiempo, así que no hay problema de conocimiento privado ni congelado.
- No tienen documentos propios: no hay nada que recuperar, así que **RAG no aporta**. El fine-tuning sería caro
  para un equipo de una persona y no resuelve ningún problema real.
- **Ventaja:** lo más simple y barato; funciona desde el primer día.
- **Desventaja:** el modelo puede **alucinar** alguna respuesta (sobre todo con modelos pequeños como
  gemma3:4b), así que conviene verificar.
- **Temperatura:** media-alta (0,8 a 1,0) para que las preguntas sean **variadas** entre partidas, sabiendo que
  más temperatura también aumenta el riesgo de errores. Una opción es generar con temperatura alta y luego
  verificar la respuesta con una segunda llamada a temperatura 0.

## Tabla resumen

| Empresa | Problema principal | Solución | Temperatura | Por qué no las otras |
|---|---|---|---|---|
| Técnica Andes | Datos privados que cambian cada semana; ~540.000 tokens; hay que citar fuentes | **RAG** | Baja (0–0,2) | No cabe en el prompt; reentrenar cada semana es caro y no cita fuentes |
| Marketing Nébula Café | Estilo de marca consistente | **Fine-tuning** (+ system prompt) | Media (0,7–0,9) | RAG trae datos, no estilo; muchos ejemplos en cada prompt gastan tokens |
| Trivia Cósmica | Cultura general estable y variada | **Prompt simple** (sin RAG ni fine-tuning) | Media-alta (0,8–1,0) | No hay documentos que recuperar ni estilo especial que entrenar |

## Riesgos y cómo los mitigarías

1. **Alucinaciones** (sobre todo en Técnica Andes y Trivia): mensaje de sistema que obligue a responder *solo*
   con el contexto y a decir "No lo encuentro en los documentos" si no está; temperatura baja para datos;
   pedir que cite la fuente para poder verificar.
2. **Documentos desactualizados** (Técnica Andes): un proceso para cargar cada boletín semanal y retirar las
   versiones viejas; mostrar la fecha del documento en la respuesta.
3. **Contexto lleno**: no pegar documentos enteros sino solo los fragmentos útiles (lo que haremos con chunking
   en el nivel 4) y reservar tokens para la respuesta.
4. **Recuperar el documento equivocado** (Técnica Andes): medir la calidad de la búsqueda con un set de preguntas
   de prueba, como `datos/evaluacion.json` (nivel 5).
5. **Datos sensibles**: los manuales y datos de clientes (como el código NB-2207) se quedan en local gracias a
   Ollama; no enviarlos a servicios externos sin permiso.
6. **Estilo que se desvía** (marketing): revisión humana antes de publicar y un set de ejemplos para comprobar
   que el modelo afinado mantiene la firma y el tono.
