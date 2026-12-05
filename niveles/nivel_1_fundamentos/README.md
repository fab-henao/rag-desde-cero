# Nivel 1 · Fundamentos: LLMs, tokens y por qué existe RAG

## En este nivel

Antes de construir un sistema RAG necesitas entender a la "pieza que habla": el modelo de lenguaje (LLM). En este nivel casi no hay código difícil; la meta es que tengas **una idea clara y correcta** de cómo funciona por dentro y de por qué, solo, no basta.

Al terminar sabrás:

- Qué es un **modelo**, qué significa **entrenarlo** y qué es la **inferencia** (lo único que haremos en el curso).
- Explicar qué es un LLM y por qué decimos que **predice el siguiente token**.
- Qué es un **token** y qué es la **ventana de contexto** (y medirlos con Ollama).
- Qué significan **4B** y **8B** y cuánta memoria ocupa un modelo.
- Qué hace la **temperatura** (y sus primas: `seed`, `top_k` y `top_p`).
- La diferencia entre **mensaje de sistema** y **mensaje de usuario**.
- Qué es una **alucinación** y por qué un LLM no sabe nada de Nébula Café.
- Las tres soluciones posibles (**prompt largo, fine-tuning y RAG**) y cuándo usar cada una.
- Qué significa **Recuperar → Aumentar → Generar**.

---

## Teoría en 10 minutos

### 0. ¿Qué es un modelo y qué es entrenar?

Un **modelo** es una función: le entra algo (un texto) y le sale algo (el siguiente token, o un vector). Por dentro tiene muchísimas **perillas**: números llamados **parámetros** o **pesos**, que deciden cómo se transforma la entrada en la salida. Al principio están puestas al azar y el modelo dice tonterías.

**Entrenar** es ajustar esas perillas con ejemplos, siempre con el mismo ciclo:

```
   ┌──────────────┐    ┌──────────────────┐    ┌───────────────────────────┐
   │ 1. PREDECIR  │──► │ 2. MEDIR EL ERROR│──► │ 3. GIRAR CADA PERILLA un  │
   │ con un       │    │ ¿cuánto se alejó │    │ poquito hacia donde el    │
   │ ejemplo      │    │ de lo correcto?  │    │ error baja                │
   └──────────────┘    └──────────────────┘    └─────────────┬─────────────┘
          ▲                                                  │
          └──────────── 4. REPETIR (millones de veces) ◄─────┘
```

**Inferencia** es **usar** el modelo ya entrenado, con las perillas quietas. Es lo único que haremos en todo el curso: Ollama descarga los pesos **congelados**. Cuando le pegas un documento a `gemma3:4b`, el modelo **no aprende nada** (no se mueve ni una perilla): solo lo lee para esa respuesta y lo olvida.

¿Cuántas perillas tienen los modelos de esta máquina? (Lo dice `ollama show <modelo>`.)

```
  all-minilm ............      23 millones      (embeddings)
  nomic-embed-text ......     137 millones      (embeddings)
  bge-m3 ................     567 millones      (embeddings)
  gemma3:4b ............. 3.900 millones ≈ 4B  (LLM, el que conversa)
  llama3.1:8b ........... 8.000 millones = 8B  (LLM)
```

En la lección 1 entrenarás un "modelo" de **2 perillas** (una recta `y = a·x + b`) con 50 pasos y verás cómo baja el error. `gemma3:4b` es lo mismo... con 3.900 millones de perillas, ajustadas con unos 4 billones (4 × 10¹²) de tokens de texto.

#### 🔎 Profundizar: ¿de dónde sale todo esto?

- **1958, el perceptrón.** Frank Rosenblatt construyó una máquina con "neuronas" cuyos pesos se ajustaban solos con ejemplos: si se equivocaba, cada peso se corregía un poco. Es el abuelo directo de las redes neuronales actuales.
- **1959, "aprendizaje automático".** Arthur Samuel (IBM) acuñó el término *machine learning* en un artículo sobre un programa que aprendía a jugar damas jugando contra sí mismo, sin que nadie le programara las jugadas.
- **La receta para girar perillas** se llama **descenso de gradiente**: `perilla_nueva = perilla − η × pendiente_del_error`. La *pendiente* (gradiente) dice hacia dónde sube el error; restarla es ir "cuesta abajo". `η` (eta, la *tasa de aprendizaje*) es el tamaño del paso: muy chica → aprende lento; muy grande → se pasa de largo. La idea matemática es de Cauchy (1847); la forma de calcular la pendiente en redes de muchas capas (*backpropagation*) la popularizaron Rumelhart, Hinton y Williams en 1986.
- Glosario: `uv run curso glosario modelo` · `uv run curso glosario parametros`.

### 1. Un LLM es un autocompletado gigante

¿Has visto cómo el teclado del celular te sugiere la siguiente palabra? Escribes "buenos" y te propone "días". Un **LLM** (*Large Language Model*, modelo de lenguaje grande) hace exactamente eso, pero entrenado con muchísimo texto y con una "memoria" de lo que va escrito mucho más larga.

```
   Texto que entra                         El modelo calcula probabilidades
  ┌───────────────────────────┐            para el siguiente trozo de texto
  │ "El espresso se prepara   │   ──►      con  ........ 41 %
  │  con 18 g de café ..."    │            a    ........ 22 %
  └───────────────────────────┘            y    ........  9 %
                                           ...
   Elige uno ("con"), lo pega al final y vuelve a empezar. Así, token a token.
```

Una respuesta larga no se "piensa" de una vez: se genera **un token a la vez**, y cada token nuevo se agrega a la entrada para predecir el siguiente. (En la lección 1 lo verás crecer: con `num_predict = 1` el modelo escribe 1 token, " Santiago"; con 5, " Santiago de Chile."; con 50, un párrafo entero que empieza igual.) Por eso un LLM escribe con fluidez... pero eso no garantiza que lo que escribe sea **verdad**. Solo garantiza que *suena probable*.

¿Y por qué entonces "responde" preguntas? Porque las apps de chat envuelven tu mensaje en una **plantilla** ("aquí habla el usuario... ahora responde el asistente") y la continuación más probable de eso es una respuesta. Si le das el texto **sin plantilla** (Ollama lo llama modo `raw`, "crudo"), el modelo simplemente **continúa** lo que escribiste. Lo verás en la lección 1.

### 2. Tokens: las piezas del texto

El modelo no lee letras ni palabras completas: lee **tokens**, que son pedazos de texto. Una palabra común puede ser un solo token; una palabra rara o larga se parte en varios.

```
  "Nébula Café tuesta su grano en Quilpué"
   ──────┬──────────────────────────────────
         ▼  (el tokenizador lo corta, más o menos así)
  [N][é][bula][ Café][ tu][esta][ su][ grano][ en][ Quil][pu][é]
```

Regla práctica: **1 token ≈ 4 caracteres**. En los documentos de Nébula Café hay unos **1,6 tokens por palabra** (1.829 palabras → 2.914 tokens con `gemma3:4b`). En la lección 2 lo medirás de verdad con Ollama. Cada modelo tiene su propio tokenizador, así que el mismo texto puede dar números distintos en modelos distintos.

¿Por qué importan? Porque **todo se mide en tokens**: cuánto texto cabe, cuánto tarda y, en servicios de pago, cuánto cuesta.

#### 🔎 Profundizar: ¿de dónde salen los tokens?

Nadie escribe a mano la lista de tokens. El tokenizador la **aprende** de un montón de texto, antes de entrenar el modelo:

- **BPE** (*Byte Pair Encoding*). Lo inventó Philip Gage en **1994** para **comprimir archivos**: buscaba el par de caracteres que más se repetía y lo reemplazaba por un símbolo nuevo, una y otra vez. En **2016**, Rico Sennrich y su equipo lo reutilizaron para traducción automática: empezar con letras sueltas, fusionar el par más frecuente ("c"+"a" → "ca", "ca"+"fé" → "café"...) y repetir hasta tener, por ejemplo, 128.000 piezas. Las palabras frecuentes terminan siendo **una** pieza; las raras quedan partidas en varias.
- **WordPiece** (Google, 2012; lo usa BERT). Parecido, pero elige la fusión que más mejora la probabilidad del texto, no la más frecuente.
- **SentencePiece** (Google, 2018). Trabaja sobre el texto crudo, tratando el espacio como un carácter más (por eso a veces ves tokens como `▁café`). Así sirve igual para idiomas sin espacios, como el japonés.

Cada familia de modelos trae su propio vocabulario: `gemma3:4b` usa SentencePiece con unas 262.000 piezas; `llama3.1:8b`, un BPE de unas 128.000. Medido en esta máquina (lección 2):

```
  frase                                                  gemma3:4b       llama3.1:8b
                                                         tokens car/tok  tokens car/tok
  "Cada persona tiene 15 días hábiles de vacaciones..."    14     4,0      16     3,5
  "Each person has 15 working days of vacation..."         13     4,1      12     4,4
  "murciélago"                                              4     2,5       4     2,5
  "Indica el código de cliente NB-2207."                   12     3,0      11     3,3
  "Café para llevar ☕🚀"                                    6     3,2      10     1,9
```

El vocabulario más grande y multilingüe de gemma3 trata mejor el español y los emojis; llama3.1 sale más barato en inglés. Más detalle (con un BPE resuelto a mano): `uv run curso glosario tokenizador`.

### 3. La ventana de contexto: la mesa de trabajo

La **ventana de contexto** es la cantidad máxima de tokens que el modelo puede "ver" a la vez: tus instrucciones + la conversación + los documentos que pegues + la respuesta que va escribiendo.

```
  Ventana de contexto (ej.: 4.096 tokens)
  ┌──────────────────────────────────────────────────────────────┐
  │ sistema │ documentos pegados │ pregunta │ respuesta ... │ libre│
  └──────────────────────────────────────────────────────────────┘
   Si te pasas, lo que no cabe se recorta y el modelo NO lo ve.
```

Ojo con dos números distintos: el **máximo que soporta el modelo** (en `gemma3:4b`, 131.072 tokens) y la **ventana que Ollama usa de verdad** al cargarlo, llamada `num_ctx` (en este curso, 4.096 por defecto, para ahorrar memoria). Si lo que envías supera `num_ctx`, Ollama recorta una parte **sin avisarte** y el modelo responde sin haberla leído. Puedes pedir una ventana más grande con `options={"num_ctx": 8192}`, a cambio de usar más memoria.

**¿Qué se recorta? Justo lo que más te importa.** Ollama se queda con el **final** del texto (donde está la pregunta) y tira el **principio**... que es donde va el mensaje de sistema. En la lección 2 lo medirás: un mensaje de sistema que dice *"Termina SIEMPRE tu respuesta con la palabra NEBULA"* + 5.880 tokens de relleno con los documentos:

```
  num_ctx │ tokens que leyó de verdad │ ¿terminó con NEBULA? │ VRAM (ollama ps)
  ────────┼───────────────────────────┼──────────────────────┼─────────────────
   2.048  │  1.027  (perdió el 83 %)  │  no                  │ 2,87 GB
   4.096  │  2.051  (perdió el 65 %)  │  no                  │ 2,88 GB
   8.192  │  5.880  (todo)            │  sí ✅               │ 3,03 GB
```

Fíjate en dos detalles: al pasarse, Ollama no se queda con la ventana llena sino con **más o menos la mitad** (para dejar sitio a la respuesta), y **no avisa** de nada: la única pista es que `prompt_eval_count` es menor que lo que enviaste.

**¿Por qué una ventana más grande gasta más memoria?** Por cada token que entra en la ventana, el modelo guarda unas notas de trabajo para no recalcularlas al escribir el siguiente token: la **caché KV** (de *Key* y *Value*, claves y valores de la atención). Ollama reserva esa caché según `num_ctx`, así que ventana más grande → más VRAM (la memoria de la tarjeta de video). En `gemma3:4b` el aumento es pequeño (2,87 → 3,03 GB), porque la mayoría de sus capas solo miran los últimos 1.024 tokens; en `llama3.1:8b`, que mira toda la ventana en todas sus capas, pasar de 4.096 a 8.192 subió la VRAM de 5,27 a 5,93 GB.

Piensa en una mesa: puedes tener encima solo unas cuantas hojas. Si quieres consultar 2.000 manuales, no caben todos en la mesa; tendrás que elegir **las hojas útiles** para cada pregunta. (Esa idea es el corazón de RAG.)

### ¿Qué significan 4B y 8B? El tamaño de un modelo

La **B** es de *billion* en inglés, que en español son **mil millones**. `gemma3:4b` tiene unos 4.000 millones de parámetros (las perillas de la sección 0) y `llama3.1:8b`, 8.000 millones.

Cada parámetro es un número guardado con cierta cantidad de **bits**. De ahí sale una fórmula muy útil:

```
   GB  ≈  parámetros × bits por parámetro / 8          (8 bits = 1 byte)

   gemma3:4b en 16 bits:  4.000.000.000 × 16 / 8 = 8.000.000.000 bytes ≈ 8 GB
   gemma3:4b en  4 bits:  4.000.000.000 ×  4 / 8 = 2.000.000.000 bytes ≈ 2 GB
   llama3.1:8b en 4 bits: 8.000.000.000 ×  4 / 8                       ≈ 4 GB
```

Guardar cada número con menos bits se llama **cuantización** (Ollama los trae en `Q4_K_M`, unos 4 bits). Es como guardar una foto en JPG: ocupa 4 veces menos y se nota poco. La fórmula da el **mínimo**; lo real es algo más, porque `Q4_K_M` guarda algunas partes con 6 bits, `gemma3` trae además una parte para ver imágenes, y en la tarjeta se suma la caché KV:

```
                 parámetros   fórmula (4 bits)   archivo (ollama list)   VRAM cargado (ollama ps)
  gemma3:4b        3,9 B         ≈ 2,0 GB              3,4 GB                  2,9 GB
  llama3.1:8b      8,0 B         ≈ 4,0 GB              4,9 GB                  5,3 GB
  bge-m3           0,57 B     ≈ 1,1 GB (16 bits)       1,2 GB                    —
```

Más parámetros suelen dar mejores respuestas y seguir mejor las instrucciones, pero ocupan más memoria y escriben más lento: en esta máquina `gemma3:4b` escribe unos **80 tokens/s** y `llama3.1:8b` unos **40**. En la lección 2 lo compruebas con `ollama show` y `ollama ps`.

#### 🔎 Profundizar: leer y escribir (prefill vs. decode)

Un LLM trabaja en dos fases muy distintas, y Ollama mide cada una por separado:

```
  FASE 1 · LEER (prefill)                    FASE 2 · ESCRIBIR (decode)
  todo el prompt de una vez, en paralelo     un token por vez; cada uno necesita
  → prompt_eval_count / prompt_eval_duration   pasar por TODO el modelo otra vez
                                             → eval_count / eval_duration
  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ (rápido por token)    ▓ ▓ ▓ ▓ ▓ ▓ ▓ (lento por token)
  ├──────────────────┤
   tiempo hasta el primer token (TTFT) ≈ carga del modelo + prefill
```

Medido con `gemma3:4b` (lección 3, con `stream=True`):

```
  tokens del prompt   prefill (s)   1er token (s)   escritura (tokens/s)
         185             0,10           0,12              ~60-80
         865             0,26           0,28              ~80
       2.628             0,69           0,79              ~80
       5.224             1,34           1,46              ~80
```

- Leer va a unos **3.900 tokens/s**; escribir, a unos **80 tokens/s**: leer un token es ~50 veces más barato que escribirlo. Al leer, la GPU procesa miles de tokens en un solo lote; al escribir, tiene que recorrer todos los pesos para sacar **un** token.
- Un prompt más largo **retrasa el primer token** (crece el prefill), pero cambia mucho menos la velocidad de escritura (baja un poco con prompts muy largos: entre ~60 y ~85 tokens/s según la ejecución).
- Por eso en RAG conviene pegar **solo los trozos útiles**: cada token de contexto que sobra se paga en espera antes de ver la primera palabra.
- `eval_duration` y `prompt_eval_duration` vienen en nanosegundos: divide entre 10⁹ para tener segundos. Glosario: `uv run curso glosario tokens-por-segundo`.

### 4. Temperatura: ¿el más probable o un poco de sorpresa?

En cada paso el modelo tiene una lista de candidatos con probabilidades. La **temperatura** decide cómo elige:

```
  temperatura 0    → casi siempre el más probable   → respuestas estables, repetibles
  temperatura 0,7  → a veces elige otros candidatos → más variedad
  temperatura 1,5  → se arriesga mucho              → creativo... o disparatado
```

Para responder sobre datos (precios, políticas, códigos de error) usa temperatura **baja**. Para inventar nombres o lluvia de ideas, súbela. Ojo: la temperatura baja **no** evita que el modelo invente; solo hace que invente siempre lo mismo.

Hay tres perillas más que verás en `options={...}` de Ollama:

```
  seed  (semilla)  → fija el "dado": misma pregunta + misma seed + misma temperatura
                     = misma respuesta, aunque la temperatura sea alta. Sirve para repetir experimentos.
  top_k            → solo deja competir a los k candidatos más probables (top_k = 1 → siempre el primero).
  top_p            → solo deja competir a los candidatos más probables hasta sumar p (top_p = 0,5 → la
                     "mitad de arriba" de la probabilidad). Recorta las rarezas sin perder toda la variedad.
```

Medido con `gemma3:4b`, pidiendo 5 veces una frase para la pizarra de una cafetería astronómica (lo que es azar puede variar en tu ejecución):

```
  configuración                     frases distintas de 5
  temperatura 0                              1
  temperatura 0,7                            4
  temperatura 1,2                           4-5
  temperatura 0,7 + seed 42                  1
  temperatura 1,2 + seed 42                  1    (otra frase, pero siempre la misma)
  temperatura 1,2 + top_p 0,5                2
  temperatura 1,2 + top_k 1                  1
```

Ojo: `seed` hace la respuesta **repetible**, no **correcta**; y es repetible en tu máquina y con tu versión de Ollama (otro equipo puede dar otra frase con la misma seed). Si no indicas nada, `gemma3:4b` trae de fábrica `temperature 1`, `top_k 64` y `top_p 0.95` (míralo con `ollama show gemma3:4b`); las funciones de `comun` fijan la temperatura por ti.

#### 🔎 Profundizar: de puntajes a probabilidades (softmax)

En cada paso, la red no produce probabilidades directamente: produce un **logit** por cada token de su vocabulario (en `gemma3:4b`, ¡262.000 logits!). Un logit es un **puntaje crudo**: cualquier número, positivo o negativo; más alto = más le gusta ese token. Para convertir puntajes en probabilidades (positivas y que sumen 1) se usa la función **softmax**, y ahí entra la temperatura `T`:

```
            e^(z_i / T)
   p_i = ─────────────────        z_i = logit del token i,  e ≈ 2,718,  Σ = suma sobre todos los tokens
          Σ_j  e^(z_j / T)
```

**Ejemplo resuelto.** Texto: *"El café está muy..."*. Cinco candidatos con sus logits, a `T = 1`:

```
  candidato   logit z   e^z     p = e^z / 13,124
  caliente      2,0    7,389        0,563   (56 %)
  rico          1,0    2,718        0,207
  amargo        0,5    1,649        0,126
  frío          0,0    1,000        0,076
  azul         -1,0    0,368        0,028   (3 %)
                      ──────       ──────
              suma =  13,124        1,000
```

Si cambias la temperatura, cambia todo el reparto (los mismos logits):

```
               caliente   rico   amargo   frío   azul
  T = 0,5        83 %     11 %     4 %     2 %    0,2 %   ← dividir por 0,5 AGRANDA las diferencias
  T = 1          56 %     21 %    13 %     8 %    3 %
  T = 2          38 %     23 %    18 %    14 %    8 %     ← dividir por 2 las ACHICA: "azul" sube
```

Con `T = 0` habría que dividir por cero, así que Ollama simplemente toma el de mayor logit (*greedy*, "codicioso"). En la lección 1 lo graficarás y sortearás 1.000 tokens para ver que las frecuencias se parecen a estas probabilidades.

**¿De dónde sale?** La fórmula viene de la física: Ludwig Boltzmann (1868) describió así cuántas partículas de un gas ocupan cada nivel de energía, y ahí `T` **es** literalmente la temperatura (más calor → las partículas se reparten más). John Bridle le puso el nombre *softmax* en 1990: es un "máximo suave", que en vez de elegir solo al ganador le da a cada uno una parte.

#### 🔎 Profundizar: top_k y top_p, ¿quién los inventó y en qué orden se aplican?

- **top_k** se popularizó con Fan, Lewis y Dauphin (2018), generando cuentos: cortar a los k mejores evita que salgan tokens absurdos.
- **top_p** (*nucleus sampling*, "muestreo del núcleo") lo propusieron Holtzman y colegas en 2019 (*"The Curious Case of Neural Text Degeneration"*). Su idea: un k fijo es tonto, porque a veces hay 2 candidatos razonables y a veces 200. Con top_p el corte se adapta: ordena los candidatos de mayor a menor y se queda con los primeros cuya probabilidad acumulada llega a p.
- Ejemplo con la tabla de `T = 1`: con `top_p = 0,7` se quedan *caliente* (56 %) y *rico* (56 + 21 = 77 % ≥ 70 %); los demás quedan fuera y las dos supervivientes se re-normalizan (73 % y 27 %).
- Se aplican en cadena. En el motor actual de Ollama (el que usa `gemma3`) el orden es: `top_k` → temperatura + softmax → `top_p` → sorteo (con la `seed` como dado). Consecuencia: con temperatura alta las probabilidades se aplanan y `top_p` deja pasar **más** candidatos; con temperatura baja, menos. Otros motores (como llama.cpp) usan otro orden, así que el mismo número no da exactamente el mismo efecto en todos lados.

### 5. Roles: sistema, usuario y asistente

Cuando hablas con un LLM por código, envías una **lista de mensajes**, cada uno con un rol:

```python
[
  {"role": "system",    "content": "Eres el asistente de Nébula Café. Responde breve."},
  {"role": "user",      "content": "¿Cuánto cuesta el Café Aurora?"},
  {"role": "assistant", "content": "..."}   # (las respuestas anteriores del modelo, si hay)
]
```

- **system** (mensaje de sistema): las reglas del juego. Quién es, cómo debe responder, qué no debe hacer. Va primero.
- **user** (usuario): la pregunta o el pedido concreto.
- **assistant** (asistente): lo que el modelo respondió antes (sirve para conversaciones de varios turnos).

El modelo no tiene memoria entre llamadas: **si quieres que recuerde algo, tienes que volver a enviarlo** en la lista de mensajes. En la lección 1 lo pruebas: dices tu nombre en una llamada y en la siguiente preguntas "¿cómo me llamo?". Sin reenviar el historial, el modelo lee unos 20 tokens y contesta que no puede saberlo; reenviándolo, lee unos 90 y acierta.

**Lo que de verdad le llega al modelo es UN solo texto.** El modelo solo sabe continuar texto (sección 1), así que Ollama convierte tu lista de mensajes en texto usando la **plantilla de chat** (*template*) de cada modelo, con tokens especiales que marcan quién habla. Para `gemma3:4b` queda así:

```
<start_of_turn>user
Eres el asistente de Nébula Café. Responde breve.<end_of_turn>
<start_of_turn>user
¿Cuánto cuesta el Café Aurora?<end_of_turn>
<start_of_turn>model
                    ← aquí el modelo "continúa": lo más probable es una respuesta
```

Curiosidad: `gemma3` no tiene un rol de sistema propio; su plantilla lo envía como otro turno de `user`. `llama3.1:8b`, en cambio, usa `<|start_header_id|>system<|end_header_id|>`. Míralo tú: `ollama show gemma3:4b --template` (lo imprimes en la lección 1).

### 6. Los tres problemas de un LLM solo

**a) Alucinaciones.** Como su trabajo es producir texto probable, si no sabe la respuesta... igual produce algo que suena bien. Pregúntale a un modelo por el precio del Café Aurora y te dará un número con total seguridad, pero inventado (el real es **$3.900**, según `menu.md`).

**b) Conocimiento congelado.** El modelo aprendió con textos hasta una **fecha de corte**. Lo que pasó después no lo sabe: si Nébula Café cambia sus precios mañana, el modelo no se entera.

**c) Conocimiento privado.** Aunque fuera recién entrenado, nunca vio tus documentos internos: el manual de la máquina Vesta 3000, el código de cliente NB-2207 o la política de vacaciones (15 días hábiles al año). Eso no está en internet.

### 7. Tres soluciones

```
 ┌─────────────────────┬────────────────────────────┬────────────────────────────────┐
 │ Solución            │ Ventajas                   │ Desventajas                    │
 ├─────────────────────┼────────────────────────────┼────────────────────────────────┤
 │ 1. Meter todo en el │ Facilísimo, sin infraestr. │ No escala: la ventana se llena,│
 │    prompt           │ Sirve con pocos documentos │ es lento y caro en tokens; el  │
 │                     │                            │ modelo se distrae con tanto    │
 ├─────────────────────┼────────────────────────────┼────────────────────────────────┤
 │ 2. Fine-tuning      │ Enseña ESTILO, formato y   │ Caro y lento de rehacer; si los│
 │    (reentrenar)     │ tono; prompts más cortos   │ datos cambian hay que entrenar │
 │                     │                            │ otra vez; no cita fuentes y    │
 │                     │                            │ puede seguir inventando datos  │
 ├─────────────────────┼────────────────────────────┼────────────────────────────────┤
 │ 3. RAG              │ Datos frescos y privados;  │ Hay que construir la búsqueda; │
 │                     │ actualizas un documento y  │ si recupera mal, responde mal  │
 │                     │ listo; puede citar fuentes │                                │
 └─────────────────────┴────────────────────────────┴────────────────────────────────┘
```

Regla corta: **fine-tuning para el CÓMO (estilo), RAG para el QUÉ (datos)**.

Dos matices importantes:

- Para el estilo, **prueba primero con instrucciones en el mensaje de sistema** (y quizás unos pocos ejemplos). Es gratis e inmediato. El fine-tuning se justifica cuando eso no alcanza (por ejemplo, el modelo "se olvida" del tono) y tienes cientos o miles de ejemplos.
- Se pueden **combinar**: un mismo asistente puede usar RAG para los datos y un mensaje de sistema (o un modelo afinado) para el tono.

**Tabla de decisión: 6 escenarios típicos**

```
 ┌──────────────────────────────────┬──────────────────────────┬─────────────────────────────────────────┐
 │ Escenario                        │ Opción                   │ Motivo                                  │
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ Manual de soporte que cambia     │ RAG                      │ Basta con reemplazar el documento;      │
 │ cada semana                      │                          │ reentrenar cada semana es caro y lento  │
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ Que escriba con el tono de la    │ Mensaje de sistema con   │ Es ESTILO (el cómo), no datos. Si con   │
 │ marca                            │ ejemplos → fine-tuning   │ instrucciones no basta y hay cientos de │
 │                                  │ si no alcanza            │ ejemplos, se afina                      │
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ 6 documentos cortos (~2.900      │ Prompt largo (pegarlos)  │ Caben en la ventana y no hay que        │
 │ tokens en total)                 │ sirve para empezar       │ construir nada; cada pregunta paga los  │
 │                                  │                          │ ~2.900 tokens                           │
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ 6.000 documentos                 │ RAG                      │ ≈ 2,9 millones de tokens: unas 22 veces │
 │                                  │                          │ el máximo del modelo (131.072). No caben│
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ Cada respuesta debe citar su     │ RAG                      │ Sabes de qué trozo salió cada dato;     │
 │ fuente                           │                          │ un modelo afinado no puede citar        │
 ├──────────────────────────────────┼──────────────────────────┼─────────────────────────────────────────┤
 │ Sin internet (datos que no       │ Modelo local (Ollama) +  │ El LLM no busca en internet: los datos  │
 │ pueden salir de la empresa)      │ RAG local (como este     │ se los da RAG, y todo corre en tu PC;   │
 │                                  │ curso)                   │ nada sale de la máquina                 │
 └──────────────────────────────────┴──────────────────────────┴─────────────────────────────────────────┘
```

### 8. RAG = Recuperar → Aumentar → Generar

Piensa en un **examen a libro abierto**. No te aprendes todo el libro de memoria: cuando llega una pregunta, buscas la página correcta, la lees y respondes con tus palabras.

```
   Pregunta: "¿Qué significa el error E-47?"
        │
        ▼
  ┌─────────────┐   busca en tus documentos     ┌────────────────────────────┐
  │ 1. RECUPERAR│ ────────────────────────────► │ maquina_vesta_3000.md      │
  └─────────────┘                               │ "E-47: Fallo del caudalí-  │
        │                                       │  metro del grupo 2..."     │
        ▼                                       └────────────────────────────┘
  ┌─────────────┐   pega ese texto en el prompt
  │ 2. AUMENTAR │   "CONTEXTO: ... PREGUNTA: ..."
  └─────────────┘
        │
        ▼
  ┌─────────────┐   el LLM responde usando el contexto
  │ 3. GENERAR  │   "Es un fallo del caudalímetro del grupo 2: sigue con el grupo 1
  └─────────────┘    y llama al servicio técnico."
```

En la lección 3 harás los pasos 2 y 3 **a mano** (tú eliges el documento) y armarás una tabla con 5 preguntas de Nébula Café: sin documento, `gemma3:4b` acierta como mucho alguna por casualidad leyendo ~20 tokens; con el documento pegado acierta las 5, leyendo entre 300 y 700 tokens. Ese es el precio de RAG: **más tokens de entrada a cambio de respuestas correctas**. Descubrirás que elegir el documento a mano no escala: **la R de RAG es lo que automatizaremos**. Y verás que la forma más ingenua de automatizarlo, elegir el documento que comparte más **palabras** con la pregunta, falla con los sinónimos: "contraseña de internet" no se parece en nada, letra por letra, a "la clave del wifi", aunque signifiquen lo mismo. Si la R trae el documento equivocado, la G no puede salvarte: el modelo inventará o dirá que no lo encuentra. Para eso necesitamos dos herramientas nuevas: los **embeddings** (nivel 2) y las **bases de datos vectoriales** (nivel 3).

---

## Conceptos clave

| Concepto | En una frase |
|---|---|
| **LLM** | Modelo entrenado para predecir el siguiente token de un texto. |
| **Token** | Pedazo de texto que procesa el modelo (≈ 4 caracteres en español). |
| **Tokenizador** | La "tijera" que corta el texto en tokens; cada modelo tiene la suya. |
| **Ventana de contexto** | Máximo de tokens que el modelo ve a la vez (entrada + respuesta). |
| **Temperatura** | Cuánto se arriesga al elegir el siguiente token (0 = estable, alta = variado). |
| **Mensaje de sistema** | Instrucciones generales: rol, reglas y formato. |
| **Mensaje de usuario** | La pregunta o pedido concreto. |
| **Alucinación** | Respuesta que suena convincente pero es falsa o inventada. |
| **Fecha de corte** | Hasta cuándo llegan los datos con que se entrenó el modelo. |
| **Fine-tuning** | Reentrenar un poco el modelo con ejemplos propios (sirve sobre todo para estilo). |
| **RAG** | *Retrieval-Augmented Generation*: Recuperar información, Aumentar el prompt, Generar la respuesta. |
| **prompt_eval_count / eval_count** | Lo que Ollama informa: tokens que leyó (entrada) y tokens que escribió (salida). |
| **Modelo / parámetros (pesos)** | Una función con millones de "perillas" numéricas que deciden su salida. |
| **Entrenamiento** | Ajustar las perillas con ejemplos: predecir, medir el error, corregir, repetir. |
| **Inferencia** | Usar un modelo ya entrenado, con las perillas congeladas. Es lo que hace Ollama (y todo el curso). |
| **4B / 8B** | 4.000 / 8.000 millones de parámetros. Memoria mínima ≈ parámetros × bits / 8. |
| **Cuantización** | Guardar cada parámetro con menos bits (p. ej. 4 en vez de 16) para que ocupe menos. |
| **Logit** | Puntaje crudo que la red da a cada token candidato, antes de convertirlo en probabilidad. |
| **Softmax** | La fórmula que convierte logits en probabilidades: p_i = e^(z_i/T) / Σ e^(z_j/T). |
| **seed (semilla)** | Fija el sorteo: misma pregunta + misma seed + mismas opciones = misma respuesta. |
| **top_k / top_p** | Recortan los candidatos antes de sortear: los k mejores / los mejores hasta sumar p. |
| **num_predict** | Máximo de tokens que el modelo puede escribir en una respuesta. |
| **Plantilla de chat** | Cómo Ollama convierte la lista de mensajes en un único texto con marcas especiales. |
| **Caché KV** | Notas que el modelo guarda de cada token de la ventana; por eso un `num_ctx` mayor usa más VRAM. |
| **Prefill / decode** | Leer el prompt (rápido, en paralelo) / escribir la respuesta (un token por vez). |

## Errores comunes

- **"El LLM busca en internet / en una base de datos."** No. Solo genera texto a partir de lo que aprendió y de lo que tú le pones en el prompt.
- **"Si lo dice con tanta seguridad y detalle (¡hasta con un enlace!), debe ser cierto."** La fluidez solo indica que el texto es *probable*. El modelo no comprueba hechos.
- **"Con temperatura 0 no alucina."** Falso. Con temperatura 0 alucina de forma *repetible*.
- **"1 palabra = 1 token."** No. En español suele haber más tokens que palabras.
- **"El modelo recuerda lo que le dije en la llamada anterior."** No tiene memoria: hay que reenviar la conversación.
- **"Fine-tuning es la forma de que aprenda mis documentos."** Sirve para estilo y formato; para datos que cambian, RAG es más barato, fresco y verificable.
- **"Si cabe todo en el prompt, RAG no sirve."** Con 6 documentos cabe; con 6.000, no. Y aunque quepa, cuesta más tiempo y tokens.
- **"Cuando le paso un documento, el modelo lo aprende."** No: solo lo lee para esa respuesta (inferencia). Sus pesos no cambian; en la siguiente llamada ya no lo tiene.
- **"Con `seed` fija la respuesta es correcta."** La seed solo la hace repetible. Una alucinación con seed 42 es una alucinación repetible.
- **"Si el prompt no cabe, Ollama me avisará."** No avisa: recorta el principio (a menudo el mensaje de sistema). Compara `prompt_eval_count` con lo que enviaste.
- **"4B significa 4 GB."** No: son 4.000 millones de parámetros. Los GB dependen de los bits por parámetro (≈ 2 GB en 4 bits, ≈ 8 GB en 16 bits).

## 🧪 Míralo en el laboratorio

Arranca el laboratorio (doble clic en `INICIAR.bat`, o `uv run laboratorio` en la terminal) y abre estas estaciones en el navegador. Algunas son de niveles siguientes: aquí las usas como "avance" para ver en vivo lo que este nivel explica.

| Estación | Experimento | Qué observar |
|---|---|---|
| [RAG en vivo](http://localhost:8000/#rag) | Escribe *"La máquina muestra el código E-47, ¿qué significa?"* y mira el panel **5 · Antes / después: sin RAG vs con RAG**. | Sin RAG, el modelo inventa con seguridad; con RAG, cita `maquina_vesta_3000.md` y dice "caudalímetro". Es la sección 6 y 8 de esta teoría en directo. |
| [RAG en vivo](http://localhost:8000/#rag) | En el panel **2 · La tubería** haz clic en el paso *LLM*; luego en el panel **3** lee el prompt completo. | Los tokens de prompt que leyó, el **tiempo hasta el primer token** (prefill) y los **tokens/s** (decode). En el panel 3 ves la plantilla "sistema + CONTEXTO + PREGUNTA": el paso **Aumentar**. |
| [RAG en vivo](http://localhost:8000/#rag) | Panel **7 · Si haces esto: cambias la temperatura**: usa la pregunta abierta que trae y compara temperatura baja y alta. | Con temperatura baja, respuestas casi iguales; con alta, cambian las palabras. Con datos (precios) la temperatura alta no ayuda. |
| [Del texto al vector](http://localhost:8000/#texto-vector) | Escribe *"murciélago"*, luego *"NB-2207"* y luego una frase con ☕. | El primer paso muestra los **tokens** en que se corta el texto (con el tokenizador de `bge-m3`, distinto al de `gemma3`): palabras raras y códigos se parten en varios pedazos. |
| [Trocear](http://localhost:8000/#trocear) | Mira el panel **3 · Longitud de cada trozo** con el tamaño por defecto y luego con uno mucho mayor. | Avance del nivel 4: para no llenar la ventana de contexto, los documentos se cortan en trozos (aquí medidos en caracteres; divide entre ~4 para estimar tokens) y solo se pegan los útiles. |
| [Mapa](http://localhost:8000/#mapa) | Pregunta *"¿Dónde encuentro la contraseña de internet?"* y abre el panel **6 · Tres formas de buscar**. | La búsqueda por palabras (BM25) tropieza con los sinónimos igual que el buscador ingenuo de la lección 3; la vectorial encuentra "la clave del wifi". |
| [Similitud](http://localhost:8000/#similitud) | En el panel **5 · Matriz de similitud** edita dos frases: *"¿Dónde encuentro la contraseña de internet?"* y *"La clave del wifi viene en el ticket"*, y recalcula. | Avance del nivel 2: dos frases sin palabras en común pueden estar "cerca" en significado. |
| [Qdrant](http://localhost:8000/#qdrant) | Recorre el panel **1 · La colección como una tabla**. | Avance del nivel 3: ahí viven los trozos que la R de RAG recupera. Solo míralo; aún no hace falta entenderlo. |
| [Comparar modelos](http://localhost:8000/#comparar-modelos) | (Estación en construcción: si aún no aparece, vuelve más tarde.) Compara `all-minilm` (384 dims), `nomic-embed-text` (768), `bge-m3` (1024) y `qwen3-embedding:4b` (2560). | Comprueba la fórmula **GB ≈ parámetros × bits / 8**: más parámetros → más memoria y menos velocidad; la cuantización baja la memoria. |
| [Progreso](http://localhost:8000/#progreso) | Tras el quiz, mira el panel **5 · Aciertos por tema** y el **4 · Diagnóstico: antes vs después**. | Qué temas (temperatura, tokens, contexto, modelos...) tienes que repasar antes del examen (necesitas 90 %). |

## Tu ruta en este nivel

1. Lee esta teoría: `uv run curso leer 1`
2. Haz las lecciones (ábrelas en VS Code y ejecútalas celda a celda):
   - `niveles/nivel_1_fundamentos/lecciones/01_que_es_un_llm.py`
   - `niveles/nivel_1_fundamentos/lecciones/02_tokens_y_contexto.py`
   - `niveles/nivel_1_fundamentos/lecciones/03_rag_a_mano.py`
3. Practica con el quiz: `uv run curso quiz 1`
4. Resuelve los ejercicios: `uv run curso ejercicios 1` y corrige con `uv run curso ejercicio 1.1` (luego 1.2 y 1.3)
5. Haz el caso práctico: `uv run curso caso 1`
6. Rinde el examen: `uv run curso examen 1`

## Para saber más

- Documentación de la API de Ollama (chat, generate, opciones como `temperature` y `num_ctx`): https://github.com/ollama/ollama/blob/main/docs/api.md
- Ficha del modelo Gemma 3 en Ollama: https://ollama.com/library/gemma3
- Artículo original de RAG (Lewis et al., 2020): https://arxiv.org/abs/2005.11401
- 🔎 Opcional: *top_p* / nucleus sampling (Holtzman et al., 2019): https://arxiv.org/abs/1904.09751
- 🔎 Opcional: BPE para palabras raras (Sennrich et al., 2016): https://arxiv.org/abs/1508.07909
