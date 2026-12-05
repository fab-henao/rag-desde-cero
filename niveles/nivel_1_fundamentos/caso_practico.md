# Caso práctico · Nivel 1 · ¿Prompt largo, fine-tuning o RAG?

## El escenario

Te llamas **Valentina** y acabas de entrar como consultora de IA en una pequeña agencia de Valparaíso. Tu jefa,
**Inés Carvajal** (sí, la cofundadora de Nébula Café, que ahora también invierte en otras empresas), te pasa
tres clientes que quieren "ponerle IA" a su negocio. Los tres usarían un modelo local como `gemma3:4b`
(ventana máxima de 131.072 tokens, aunque Ollama lo carga por defecto con 4.096 para ahorrar memoria).

Tu trabajo: para cada empresa, **decidir** qué solución conviene (meter todo en el prompt, fine-tuning o RAG,
o incluso ninguna de ellas) y **justificarlo** con lo que aprendiste en este nivel.

## Las tres empresas

### Empresa 1 · Técnica Andes (servicio técnico de máquinas espresso)

- Dan soporte a 40 cafeterías, entre ellas Nébula Café (código de cliente **NB-2207**).
- Tienen **1.200 páginas** de manuales técnicos de 15 modelos de máquinas, como la Vesta 3000.
- Los fabricantes publican **boletines y correcciones cada semana** (nuevos códigos de error, piezas
  reemplazadas, procedimientos actualizados).
- Quieren un asistente para sus técnicos que responda cosas como *"¿Qué significa el error E-47 en la Vesta
  3000?"* y que diga **de qué manual sacó la respuesta**, porque un error puede dañar una máquina.
- Dato: una página de manual tiene en promedio ~450 tokens.

### Empresa 2 · Nébula Café, área de marketing

- Quieren que la IA escriba publicaciones para redes sociales y correos **con la voz de la marca**: frases
  cortas, cálidas, siempre con alguna metáfora astronómica y la firma "Nos vemos bajo las estrellas ✨".
- Tienen **3.000 publicaciones antiguas** escritas a mano por su equipo, todas con ese estilo.
- Probaron describir el estilo en el mensaje de sistema, pero en muchas respuestas el modelo "se olvida" y
  vuelve a sonar genérico.
- Los datos de los productos casi no importan: la IA solo redacta; el equipo revisa y pega precios y fechas.
- Publican unas 200 piezas al mes, así que quieren prompts cortos y rápidos.

### Empresa 3 · Trivia Cósmica (app de juegos de preguntas)

- Una app que genera preguntas de **cultura general** (geografía, historia antigua, ciencias básicas) para
  partidas entre amigos: *"¿Cuál es el planeta más grande del sistema solar?"*.
- No tienen documentos propios; todo es conocimiento público y estable.
- Quieren que cada partida tenga preguntas **distintas y variadas**, y que la respuesta correcta sea
  verificable.
- Presupuesto muy bajo y un solo programador.

## Tareas

1. Para **cada empresa**, elige la solución principal (prompt largo, fine-tuning, RAG, o "ninguna: basta un
   buen prompt") y justifícala con al menos **dos conceptos** del nivel (conocimiento congelado o privado,
   ventana de contexto, tokens, alucinaciones, estilo frente a datos, temperatura, costo de reentrenar...).
2. Para cada empresa, menciona **una ventaja y una desventaja** de la solución que elegiste y explica por qué
   **descartas** las otras.
3. Para Técnica Andes, haz el cálculo: ¿cuántos tokens ocuparían todos sus manuales? ¿Caben en la ventana
   de 4.096 tokens? ¿Y en la máxima de 131.072?
4. Indica qué **temperatura** usarías en cada caso y por qué.
5. Arma una **tabla resumen** con las tres empresas.
6. Señala al menos **dos riesgos** (por ejemplo alucinaciones, documentos desactualizados, contexto lleno,
   datos sensibles) y cómo los mitigarías.

## Entregables

Responde en `niveles/nivel_1_fundamentos/respuestas/caso.md` (se crea con `uv run curso caso 1`), usando
exactamente estos encabezados:

- `## Empresa 1: Soporte Técnica Andes`
- `## Empresa 2: Voz de marca de Nébula Café`
- `## Empresa 3: Trivia Cósmica`
- `## Tabla resumen`
- `## Riesgos y cómo los mitigarías`

No hace falta escribir código: es un caso de **decisión**. Unas 300 a 600 palabras en total es suficiente.

## Rúbrica (12 puntos)

| Criterio | Qué se evalúa | Máx. |
|---|---|---|
| **Elección de la solución** | 1 punto por empresa: solución adecuada (o alternativa razonable y bien defendida) **y** temperatura coherente con lo que se pide. | 3 |
| **Justificación con conceptos** | 1 punto por empresa si usas al menos **dos** conceptos del nivel bien aplicados (conocimiento privado/congelado, ventana, tokens, estilo vs. datos, alucinaciones, costo de reentrenar), en vez de opiniones vagas. +1 punto por el cálculo correcto de tokens de Técnica Andes. | 4 |
| **Ventajas y desventajas** | 1 punto por empresa: al menos una ventaja y una desventaja reales, y por qué descartas las otras opciones. | 3 |
| **Riesgos y mitigación** | 1 punto por cada riesgo concreto con una mitigación concreta (system prompt, citar fuentes, temperatura baja, actualizar documentos...), hasta 2. | 2 |

Cuando termines:

- `uv run curso caso 1 --evaluar` → la IA local corrige tu respuesta con esta rúbrica.
- O `uv run curso caso 1 --autoevaluar` → ves la solución de referencia y te pones el puntaje tú, con honestidad.
