# Nivel 0 · Preparación del laboratorio

¡Bienvenido/a! Antes de cocinar hay que conocer la cocina. En este nivel no vas a aprender
"inteligencia artificial" todavía: vas a dejar **listo y entendido** el laboratorio donde la
construirás. Es el nivel más sencillo del curso, y también el que más dolores de cabeza te
va a ahorrar después.

## En este nivel

Al terminar sabrás:

- Explicar con palabras sencillas **qué vas a construir** en el curso y qué hace cada pieza.
- Moverte en **PowerShell** lo justo para no perderte.
- Qué es **uv** y un **entorno virtual** (`.venv`), y por qué escribimos `uv run ...`.
- Qué son **imagen, contenedor, puerto y volumen** en Docker, y usar `docker compose up/down/ps/logs`.
- Qué es una **IA local**, usar `ollama pull/list/run/ps` y hablarle a su API (puerto 11434) desde Python.
- Medir la **velocidad** del modelo en tokens por segundo (y por qué se mide varias veces y se da la mediana).
- Saber qué viaja por la red con una IA **local** frente a una en la **nube**, y qué corre en la GPU y qué en la CPU.
- Calcular **cuánto ocupa un vector** (1024 × 4 = 4096 bytes) y no confundir **KB con KiB**.
- Reconocer el **digest** de un modelo y por qué la dimensión (1024) es un dato **del modelo**.
- Ejecutar las lecciones **celda a celda** en VS Code con el intérprete correcto.
- **Diagnosticar y arreglar** los problemas típicos (puerto ocupado, Docker apagado, modelo
  no descargado, intérprete equivocado, OneDrive y `.venv`).

## Teoría en 10 minutos

### 1. Qué vas a construir al final del curso

Nébula Café es una cadena de cafeterías **ficticia** con documentos internos: la carta, el manual
de la máquina espresso Vesta 3000, las políticas del equipo... Ninguna IA del mundo los conoce.
Al final del curso tendrás un **chat que responde preguntas sobre esos documentos**, citando de
dónde sacó cada dato, y todo corriendo en tu computador.

Por ejemplo, una barista pregunta: *"La máquina muestra E-47, ¿qué hago?"* y el asistente
responde: *"Es un fallo del caudalímetro del grupo 2: puedes seguir con el grupo 1 y debes
llamar al servicio técnico [manual Vesta 3000]"*.

Así se reparte el trabajo:

```
   Tú: "La máquina muestra E-47, ¿qué hago?"
    │
    ▼
 ┌──────────────────┐ 1. ¿qué trozos de los documentos   ┌──────────────────────┐
 │  Tu programa     │    hablan de esto?                 │  Qdrant              │
 │  (Python, .venv) │ ─────────────────────────────────▶ │  base de datos       │
 │                  │ ◀───────────────────────────────── │  vectorial           │
 └──────────────────┘    trozos del manual Vesta 3000    │  Docker · :6333      │
    │                                                    └──────────────────────┘
    │ 2. pregunta + trozos encontrados
    ▼
 ┌──────────────────────────────┐
 │  Ollama  (nativo · :11434)   │   bge-m3     → convierte texto en números
 │  la IA local                 │   gemma3:4b  → redacta la respuesta
 └──────────────────────────────┘
    │ 3. respuesta con su fuente
    ▼
   "Fallo del caudalímetro del grupo 2... [maquina_vesta_3000.md]"
```

Esa técnica se llama **RAG** (lo explicamos en el nivel 1 y lo construyes en el nivel 4).
Hoy solo necesitas que las tres cajas existan y se hablen.

### 2. La terminal (PowerShell) sin miedo

La terminal es una forma de darle órdenes al computador escribiendo. En VS Code se abre con
**Ctrl+ñ** en teclado español, **Ctrl+`** en teclado inglés (o con el menú *Terminal → New Terminal*). Solo necesitas esto:

| Quiero... | Escribo |
|---|---|
| saber en qué carpeta estoy | `pwd` |
| ver qué hay en la carpeta | `ls` (o `dir`) |
| entrar a una carpeta | `cd niveles` · volver atrás: `cd ..` |
| limpiar la pantalla | `cls` |
| repetir un comando anterior | flecha **↑** |
| autocompletar un nombre | **Tab** |
| cortar algo que se quedó corriendo | **Ctrl+C** |

Casi todos los comandos del curso se escriben **en la carpeta raíz del proyecto**
(la que contiene `pyproject.toml` y `docker-compose.yml`).

### 3. uv y el entorno virtual: la caja de herramientas propia

Imagina que cada proyecto es un taller. Si todos compartieran una única caja de herramientas,
cambiar una llave para un proyecto rompería otro. Un **entorno virtual** es una caja **propia**
para cada proyecto: aquí vive en la carpeta `.venv`.

**uv** es el encargado de esa caja:

```
 pyproject.toml + uv.lock          uv sync           .venv/
 (lista de lo que se necesita) ───────────────▶  (Python 3.12 + ollama, qdrant-client,
                                                   numpy, matplotlib, rich...)

 uv run python archivo.py   →  ejecuta archivo.py usando el Python de .venv
 uv run curso quiz 0        →  ejecuta el tutor del curso, también desde .venv
```

No necesitas "activar" nada: `uv run` siempre usa la caja correcta.

### 4. Docker en lenguaje llano

Qdrant (la base de datos) corre dentro de **Docker**. Piénsalo con la cocina de Nébula Café:

| Docker | Analogía | En el curso |
|---|---|---|
| **Imagen** | la receta del Café Aurora: fija, se puede copiar | `qdrant/qdrant:latest` |
| **Contenedor** | una taza preparada con esa receta, funcionando ahora | el contenedor `qdrant` |
| **Puerto** | la ventanilla numerada por donde entregan el pedido | `6333:6333` (PC:contenedor) |
| **Volumen** | la despensa: los datos quedan aunque tires la taza | `qdrant_data` |

```
  Tu PC                                    Docker Desktop
  ───────                                  ────────────────────────────────────
  Python ──▶ localhost:6333 ══ puerto ══▶  [ contenedor qdrant ] ──▶ (volumen qdrant_data)
  Navegador ─▶ localhost:6333/dashboard        creado desde la imagen qdrant/qdrant
```

El archivo `docker-compose.yml` describe todo eso para que no tengas que recordarlo. Comandos:

| Comando | Qué hace |
|---|---|
| `docker compose up -d` | crea y arranca los servicios **en segundo plano** (`-d`) |
| `docker compose ps` | ¿qué está corriendo? (estado y puertos) |
| `docker compose logs qdrant` | lo que Qdrant escribió (`-f` para seguirlo en vivo) |
| `docker compose stop` / `start` | pausar y reanudar |
| `docker compose down` | detiene y **borra contenedores**; los volúmenes (tus datos) se quedan |
| `docker ps` | (sin `compose`) **todos** los contenedores en marcha en tu PC, también los de otros proyectos |
| `docker stop <nombre>` | detiene un contenedor cualquiera por su nombre (columna NAMES de `docker ps`) |

En `docker compose ps` fíjate en la columna de estado: **Up / running** = funcionando bien.
Si ves **Restarting** (se cae y se vuelve a levantar una y otra vez) o **Exited** (se detuvo),
el contenedor tiene un problema: `docker compose logs qdrant` te muestra el mensaje de error.

> Docker Desktop tiene que estar **abierto** (con *Engine running*) para que cualquier comando
> `docker` funcione.

### 5. Ollama: una IA que vive en tu computador

**Ollama** es como un restaurante dentro de tu PC. Los **modelos** son los cocineros:

| Comando | Analogía | Qué hace |
|---|---|---|
| `ollama pull gemma3:4b` | contratar a un cocinero | descarga el modelo (una sola vez) |
| `ollama list` | ver la plantilla | modelos descargados en el disco |
| `ollama run gemma3:4b` | conversar con él en la barra | chat en la terminal (`/bye` para salir) |
| `ollama ps` | ¿quién está cocinando ahora? | modelos cargados en memoria (y si van en la GPU) |

Usamos dos modelos: **`bge-m3`** convierte texto en números (embeddings, nivel 2) y
**`gemma3:4b`** redacta respuestas (el LLM, nivel 1).

Los nombres tienen **etiqueta**: `gemma3:4b` = modelo `gemma3`, versión de 4 mil millones de
*parámetros* (los números internos que el modelo aprendió: más parámetros suele significar más
capacidad, pero también más memoria y más lentitud). Si no escribes etiqueta, se asume `:latest`,
así que `bge-m3` = `bge-m3:latest`. Pero `gemma3` (= `gemma3:latest`) **no** es lo mismo que
`gemma3:4b`, ni `gemma3:1b` (más pequeño) es lo mismo que `gemma3:4b`.

**¿Por qué Ollama no va dentro de Docker, como Qdrant?** Porque un modelo de lenguaje necesita
la **tarjeta gráfica (GPU)** para ir rápido, y instalado directamente en Windows ("nativo") Ollama
la usa sin intermediarios. Desde dentro de Docker, en Windows, usar la GPU es complicado (y con
GPU AMD, casi imposible). Qdrant, en cambio, no necesita GPU, así que Docker le va perfecto.

Ollama atiende en una **API** en `http://localhost:11434`. Una API es una ventanilla: tu código
envía una petición HTTP (un "pedido" por la red, aunque sea dentro de tu propio PC) con datos en
**JSON** (texto con la misma forma que un diccionario de Python) y Ollama contesta también con JSON:

```
  POST http://localhost:11434/api/chat
  {"model": "gemma3:4b", "messages": [{"role": "user", "content": "Hola"}], "stream": false}
        │
        ▼
  {"message": {"content": "¡Hola! ¿En qué te ayudo?"},
   "eval_count": 9,                 ← tokens generados
   "eval_duration": 105000000,      ← nanosegundos generando
   "load_duration": 0, ...}         ← tiempo en cargar el modelo (alto solo la 1.ª vez)
```

**Velocidad** = `eval_count ÷ (eval_duration ÷ 1.000.000.000)` tokens por segundo.
Un *token* es un trocito de texto; lo verás a fondo en el nivel 1.

**El modelo se queda "en la barra" un rato (`keep_alive`).** Tras responder, Ollama deja el modelo
cargado en memoria **5 minutos** por defecto. Por eso la **primera** llamada del día es lenta (tiene que
cargarlo: segundos) y las siguientes son rápidas (milisegundos). Si tu asistente tarda 15 s en la primera
pregunta, **no es culpa de Qdrant**: es Ollama cargando los modelos "en frío".

**La columna ID de `ollama list`: el *digest*.** Además del nombre (`bge-m3:latest`), cada modelo tiene
una huella única de 64 caracteres (un *hash* SHA-256 de sus archivos); `ollama list` muestra los 12
primeros (`790764642607`). La **etiqueta** `:latest` es un apodo que puede cambiar de dueño: si un día
haces `ollama pull bge-m3` y hay versión nueva, el nombre es el mismo pero el **digest cambia**, y los
vectores nuevos ya no son comparables con los que guardaste. Regla: **si cambia el digest del modelo de
embeddings, re-indexa**. La lección 0.1 guarda una foto de los digest en `salidas/digests.json` (la
usarás en el nivel 6).

**¿Dónde se hace cada cuenta? CPU, GPU, RAM y VRAM.**

```
  ┌────────────────────── Tu PC (la máquina del curso) ──────────────────────┐
  │ CPU (el procesador)                    GPU (tarjeta gráfica)             │
  │ + RAM: 32 GB, memoria normal  ◀──────▶ + VRAM: 16 GB, memoria propia     │
  │                                                                          │
  │ • Qdrant (en Docker)  ~130 MiB         • gemma3:4b  ~2,9 GB              │
  │ • tu programa Python                   • bge-m3     ~0,7 GB              │
  │ • el laboratorio web                     (Ollama sube aquí los modelos)  │
  └──────────────────────────────────────────────────────────────────────────┘
```

- Los **modelos de Ollama** (el LLM y el de embeddings) hacen millones de multiplicaciones a la vez:
  eso es justo lo que una **GPU** hace bien, así que Ollama los carga en su memoria propia, la **VRAM**.
- **Qdrant** trabaja en la **CPU** con la **RAM** (guarda y compara vectores ya hechos; no necesita GPU).
- **¿Y si un modelo no cabe en la VRAM?** Ollama lo reparte: unas capas en la GPU y otras en la CPU.
  Funciona, pero mucho más lento; `ollama ps` lo delata en la columna PROCESSOR (`100% GPU` es lo ideal;
  `48%/52% CPU/GPU` significa reparto). En la máquina del curso, llama3.1:8b mitad y mitad escribió
  16,7 tokens/s frente a 58 tokens/s entero en la GPU.

**¿Por qué una IA local? Local frente a nube:**

| | IA local (Ollama, este curso) | IA en la nube (un servicio por internet) |
|---|---|---|
| Dónde se hace el cálculo | en tu GPU/CPU | en los servidores de la empresa |
| Qué viaja por la red | nada sale de tu PC (solo `127.0.0.1`) | tu pregunta, tus documentos (los trozos) y la respuesta |
| Costo por token | 0 (pagas la luz y el equipo) | se paga por cada token leído y escrito |
| Latencia de red | ~0 ms (embedding en caliente ≈ 15-25 ms en total) | el viaje de ida y vuelta: decenas o cientos de ms |
| Sin internet | funciona igual | no funciona |
| Tamaño de modelo | el que quepa en tu VRAM (aquí 4-8 mil millones de parámetros) | modelos mucho más grandes |

En resumen: tus documentos no salen de tu computador, no pagas por pregunta y, una vez descargados los
modelos, funciona sin internet; a cambio, usas modelos más pequeños.

### 6. Unidades de memoria: bits, bytes, KB y KiB

Vas a guardar miles de vectores, así que conviene saber contar lo que ocupan:

- **bit** = un 0 o un 1 · **byte (B)** = 8 bits.
- Cada número de un vector se guarda como **`float32`**: 32 bits = **4 bytes**.
- Un vector de `bge-m3` (1024 números) = **1024 × 4 = 4096 B**. Uno de `nomic-embed-text` (768) = **768 × 4 = 3072 B**.

| Unidad | Vale | Ojo |
|---|---|---|
| **KB** (kilobyte) | **1000** bytes | la del sistema internacional (discos, `ollama list`, Linux) |
| **KiB** (kibibyte) | **1024** bytes | potencias de 2 (`docker stats` usa MiB y GiB) |
| MB · MiB · GB · GiB | 1000² · 1024² · 1000³ · 1024³ | lo mismo, un escalón más arriba |

**La trampa de Windows:** el Explorador cuenta en KiB pero lo escribe **"KB"**. 1000 vectores de bge-m3
guardados con `np.save` pesan 4.096.128 bytes (4.096.000 de números + 128 de cabecera del archivo):
eso son **4.096 KB** o **4.000 KiB**, y Windows te dirá unos "4.000 KB". Ninguno miente: son unidades
distintas con nombres parecidos. Lo compruebas en la lección 0.4.

### 7. Las lecciones por celdas en VS Code

Las lecciones son archivos `.py` divididos en **celdas** con la marca `# %%`
(`# %% [markdown]` es una celda de texto). Para usarlas:

1. Instala las extensiones **Python** y **Jupyter** (de Microsoft) en VS Code.
2. Abre la carpeta del proyecto (*File → Open Folder*).
3. **Ctrl+Shift+P → "Python: Select Interpreter"** → elige `.venv\Scripts\python.exe`.
4. Abre una lección y pulsa **Run Cell** encima de la celda (o **Shift+Enter**). La primera vez,
   si te pregunta el *kernel*, elige también el de `.venv`.

```
  # %% [markdown]          ← celda de texto (explicación)
  # ## 1. Hola, IA local
  # %%                     ← celda de código: Run Cell | Run Below
  print("¡hola!")
```

Si prefieres la terminal: `uv run python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py`.

### 8. Solución de problemas típicos

| Síntoma (lo que ves) | Causa | Arreglo |
|---|---|---|
| `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified` | Docker Desktop cerrado | Ábrelo y espera *Engine running* |
| `[WinError 10061] ... denegó expresamente dicha conexión` en `localhost:6333` | Qdrant no corre | `docker compose up -d` y `docker compose ps` |
| `Bind for 0.0.0.0:6333 failed: port is already allocated` | otro programa/contenedor usa el 6333 | `docker ps`, luego `docker stop <nombre>` y repite `up -d` |
| el contenedor intruso vuelve a aparecer cada vez que abres Docker Desktop | tiene **reinicio automático** activado | `docker update --restart=no <nombre>` (o bórralo con `docker rm <nombre>` si ya no lo usas) |
| `docker compose ps` muestra `qdrant` en **Restarting** o **Exited** | Qdrant arranca y se cae | `docker compose logs qdrant` y lee las últimas líneas |
| `Failed to connect to Ollama...` | Ollama apagado | abre la app Ollama (menú Inicio) |
| `model 'gemma3:4b' not found (status code: 404)` | modelo no descargado | `ollama pull gemma3:4b` |
| `ollama serve` → `bind: Only one usage of each socket address...` | ¡Ollama **ya** está corriendo! | nada; no hace falta `ollama serve` |
| `ModuleNotFoundError: No module named 'ollama'` en VS Code | intérprete equivocado | *Select Interpreter* → `.venv` |
| `uv sync` → `Acceso denegado. (os error 5)` en `.venv` | OneDrive o un kernel bloquea archivos | cierra kernels, pausa OneDrive, repite; si persiste, borra `.venv` y `uv sync` |
| `uv run ...` → `...curso.exe ... está siendo utilizado por otro proceso (os error 32)` | otra terminal tiene `uv run curso` abierto mientras uv quiere actualizar `.venv` | cierra el otro comando (o espera a que termine) y repite |
| cada llamada a Ollama desde Python tarda **~2 s de más**, aunque el modelo responda rápido | `localhost` tiene dos direcciones: `::1` (IPv6, la nueva) y `127.0.0.1` (IPv4, la clásica). Python prueba primero `::1`, Ollama solo escucha en `127.0.0.1`, y Windows tarda ~2 s en rendirse y probar la otra | en tu `.env` pon `OLLAMA_URL=http://127.0.0.1:11434` |

**Sobre OneDrive:** el proyecto puede vivir en OneDrive, pero la sincronización a veces bloquea
archivos de `.venv` mientras `uv` los reemplaza. Marca la carpeta como *"Mantener siempre en este
dispositivo"* y pausa la sincronización si `uv sync` falla. Los datos de Qdrant van en un volumen de
Docker, **fuera** de OneDrive, a propósito.

## 🔎 Profundizar (opcional)

*Nada de esta sección hace falta para aprobar el camino principal: es para cuando quieras abrir el capó.
Cada bloque tiene su celda opcional en las lecciones (activa la variable indicada con `True`).*

### 🔎 La ficha del modelo (`ollama show`)

`ollama show bge-m3` y `ollama show nomic-embed-text` muestran la ficha técnica. En la máquina del curso:

| | bge-m3 | nomic-embed-text | all-minilm | qwen3-embedding:4b |
|---|---|---|---|---|
| arquitectura | bert | nomic-bert | bert | qwen3 |
| parámetros | 566,70 M | 137 M | 23 M | 4,0 B |
| **embedding length** (dimensiones) | **1024** | **768** | **384** | **2560** |
| context length (tokens que lee de una vez) | 8192 | 2048 | 512 | 40960 |
| cuantización | F16 | F16 | F16 | Q4_K_M |
| licencia | MIT | Apache 2.0 | Apache 2.0 | Apache 2.0 |
| prefijos (de su ficha web, no de `ollama show`) | ninguno | `search_query: ` / `search_document: ` | ninguno | instrucción en la pregunta |

La **dimensión es un dato del modelo**: la fijaron sus autores al construirlo y entrenarlo. Al llamarlo no
la eliges: bge-m3 siempre calcula 1024 números (la lección 0.4 lo confirma con `len(comun.embed(["hola"])[0])`
para cada modelo). Ollama tiene un parámetro `dimensions`, pero solo **recorta** el vector (se queda con
los primeros N números y lo re-escala); no lo alarga ni calcula otro. *(Lección 0.4, sección 2.)*

### 🔎 El modelo en disco: parámetros × bytes por peso

`tamaño ≈ parámetros × bytes por peso`, y los bytes por peso los fija la **cuantización** de los pesos
(F16 = 2 bytes; Q4_K_M ≈ 0,5-0,6 bytes). Medido con `ollama show`, `ollama list` y `/api/ps`:

| Modelo | Parámetros | Cuantización | Estimado | En disco (`ollama list`) | Bytes/peso reales | En la GPU (`/api/ps`) |
|---|---|---|---|---|---|---|
| bge-m3 | 0,567 B | F16 | 1,13 GB | 1,16 GB | 2,04 | 0,66 GB* |
| nomic-embed-text | 0,137 B | F16 | 0,27 GB | 0,27 GB | 2,01 | 0,32 GB |
| gemma3:4b | 3,88 B | Q4_K_M | 2,33 GB | 3,35 GB** | 0,86 | 2,9-3,0 GB |
| llama3.1:8b | 8,03 B | Q4_K_M | 4,82 GB | 4,92 GB | 0,61 | 5,3 GB |

\* su tabla de vocabulario (250.002 tokens × 1024 × 2 B ≈ 0,51 GB) se queda en la RAM. ** incluye un
"proyector" de visión de 420 M de parámetros en F16 (≈ 0,84 GB). En la GPU se suma además memoria de
trabajo para el contexto (la *KV cache*), por eso llama3.1:8b ocupa más ahí que en disco.

**No confundir:** cuantizar los **pesos del modelo** (lo de esta tabla: cambia cómo *piensa* el modelo)
no es lo mismo que cuantizar los **vectores en Qdrant** (guardar cada número del vector con menos bytes
para que la colección ocupe menos; lo verás más adelante). *(Lección 0.4, `🔎 el modelo en disco`.)*

### 🔎 GPU frente a CPU (`num_gpu`)

La opción `num_gpu` dice cuántas capas del modelo subir a la GPU (por defecto, todas las que quepan;
`num_gpu=0` = solo CPU). Medido en la máquina del curso (Ryzen 5 7600X + Radeon RX 9060 XT 16 GB):

| Modelo | Mide | GPU | Mitad y mitad | Solo CPU |
|---|---|---|---|---|
| gemma3:4b | tokens/s escribiendo | 75-86 | — | 19-21 |
| llama3.1:8b | tokens/s escribiendo | 54-58 | 16,7 (`ollama ps`: 50 % GPU) | 10-12 |
| bge-m3 | textos/s (lotes de 32) | 62-89 | — | 31-33 |

*(Lección 0.4, `MEDIR_CPU_GPU = True`.)*

### 🔎 En frío frente a en caliente (`load_duration` y `keep_alive`)

| Haces… | `load_duration` medido |
|---|---|
| 1.ª llamada tras `ollama stop` (en frío) | bge-m3: 3,7-14 s · gemma3:4b: 6-15 s · llama3.1:8b: ~10-17 s |
| 2.ª llamada (en caliente) | ~0,003 s |
| llamada con `keep_alive=0` | el modelo desaparece de `ollama ps` en < 3 s |
| llamada con `keep_alive="30m"` | `ollama ps` → UNTIL dentro de 30 minutos |

Las cifras en frío varían porque, si otros programas usan Ollama a la vez, la carga espera su turno.
Por la misma razón, para medir tiempos se hace **calentamiento**, se repite **muchas veces** y se informa
la **mediana** (una sola llamada rara de 6 s arrastra la media, no la mediana). *(Lección 0.2, sección 7
y `MEDIR_FRIO_CALIENTE = True`.)*

### 🔎 ¿Cuándo sobreviven tus datos de Qdrant?

Medido con un Qdrant de prueba aparte (puerto 6341, `docker/compose_persistencia.yml`), partiendo de
1 colección con 3 puntos:

| Operación | Después: colecciones · puntos |
|---|---|
| `docker compose restart` | 1 · 3 ✅ |
| `docker compose down` → `up -d` | 1 · 3 ✅ (el volumen sigue) |
| `docker compose down -v` → `up -d` | **0 · 0** ❌ (`-v` borra los volúmenes) |
| `docker run -p 6340:6333 qdrant/qdrant` **sin volumen**, borrar y recrear | **0 · 0** ❌ |

`docker stats` mostró ~130 MiB de RAM para el Qdrant del curso y ~65 MiB para uno vacío.
*(Lección 0.3, `PROBAR_PERSISTENCIA = True`.)*

## 🧪 Míralo en el laboratorio

Arranca el laboratorio (doble clic en `INICIAR.bat`, o `uv run laboratorio` en la terminal) y abre estas
estaciones en el navegador. Varias son de niveles siguientes: aquí las usas como "avance" para ver en vivo
lo que este nivel explica.

| Estación | Qué haces | Qué observar |
|---|---|---|
| [Panel de control](http://localhost:8000/#inicio) | mira los semáforos con todo encendido; luego `docker compose stop qdrant` y recarga | el semáforo de Qdrant se pone en rojo: es la misma comprobación que la lección 0.1 |
| [Texto → vector](http://localhost:8000/#texto-vector) | sección 01, abre "Ver la petición REAL a Ollama" | el mismo `POST /api/embed` de la lección 0.2: JSON de ida, 1024 números de vuelta |
| [Similitud](http://localhost:8000/#similitud) | parte 2, compara dos frases cualquiera | los 1024 números de cada vector, multiplicados posición a posición (lo que pesan: 4096 B cada uno) |
| [Mapa](http://localhost:8000/#mapa) | busca "la máquina muestra E-47" | la búsqueda tarda milisegundos: Qdrant no es el cuello de botella; la 1.ª consulta lenta es la carga del modelo |
| [Trocear](http://localhost:8000/#trocear) | cambia el tamaño de los trozos | cuántos trozos (y por tanto vectores de 4096 B) salen de un documento |
| [RAG en vivo](http://localhost:8000/#rag) | haz la misma pregunta dos veces y mira "¿dónde se fue el tiempo?" | la 1.ª vez pesa la carga en frío; la 2.ª casi todo es el LLM escribiendo |
| [Dentro de Qdrant](http://localhost:8000/#qdrant) | sección 04: inserta y borra un punto | la API REST real (PUT/DELETE) de la lección 0.3 |
| [Comparar modelos](http://localhost:8000/#comparar-modelos) *(en construcción)* | compara bge-m3 (1024), nomic (768), all-minilm (384) y qwen3-embedding (2560) | dimensiones = dato de cada modelo; memoria (dims × 4 B), velocidad, recorte (`dimensions`) y cuantización |
| [Mi progreso](http://localhost:8000/#progreso) | haz el quiz del nivel 0 en el navegador | las preguntas nuevas sobre KB/KiB, digest, keep_alive y mediana |

## Conceptos clave

- **Terminal / PowerShell:** ventana donde das órdenes escribiendo comandos.
- **uv:** herramienta que instala Python y las librerías del proyecto, y ejecuta comandos con ellas.
- **Entorno virtual (`.venv`):** Python + librerías propias de un proyecto, aisladas del resto.
- **Docker:** programa que ejecuta aplicaciones empaquetadas en contenedores.
- **Imagen:** la receta (plantilla fija) de un contenedor.
- **Contenedor:** una aplicación en marcha creada desde una imagen.
- **Puerto:** número de "ventanilla" por donde un programa atiende (`11434` Ollama, `6333` Qdrant).
- **Volumen:** almacenamiento que sobrevive aunque borres el contenedor.
- **Ollama:** programa que ejecuta modelos de IA en tu computador y los ofrece por una API.
- **Modelo / etiqueta:** el "cerebro" descargado; la etiqueta (`:4b`, `:latest`) indica la variante.
- **API:** "ventanilla" a la que un programa le hace peticiones (HTTP + JSON).
- **localhost:** tu propio computador.
- **Tokens por segundo:** velocidad a la que el modelo escribe (`eval_count / segundos`).
- **Celda (`# %%`):** bloque de una lección que ejecutas por separado en VS Code.
- **keep_alive:** cuánto tiempo deja Ollama un modelo cargado tras usarlo (5 min por defecto).
- **Digest:** huella única (SHA-256) de los archivos de un modelo; la columna ID de `ollama list`. Si cambia, re-indexa.
- **GPU / VRAM:** la tarjeta gráfica y su memoria propia; ahí corren los modelos de Ollama. Qdrant usa CPU y RAM.
- **float32:** forma de guardar un número decimal en 4 bytes. Un vector de 1024 = 4096 bytes.
- **KB / KiB:** 1000 bytes / 1024 bytes. Windows muestra KiB con el nombre "KB".
- **Dimensión (embedding length):** cuántos números tiene cada vector; la fija el modelo (bge-m3 = 1024).
- **Cuantización (de pesos):** guardar los pesos del modelo con menos bytes (F16 = 2, Q4_K_M ≈ 0,6).
- **Mediana / p95:** el valor del medio de muchas mediciones / el valor que no supera el 95 % de ellas.

## Errores comunes

- **Usar `python archivo.py` en vez de `uv run python archivo.py`:** puede arrancar otro Python sin las
  librerías del curso → `ModuleNotFoundError`.
- **Olvidar abrir Docker Desktop** antes de `docker compose up -d`.
- **Creer que `docker compose down` borra tus datos:** no lo hace (solo con `-v`).
- **Usar `docker compose down -v` "para limpiar":** borra los volúmenes, es decir, **todas tus colecciones**.
- **Cambiar `MODELO_EMBEDDINGS` sin re-indexar:** los vectores viejos (de otro modelo) y los nuevos no son
  comparables; la búsqueda se rompe (o Qdrant da error si cambian las dimensiones).
- **Medir la velocidad con una sola llamada:** la primera incluye la carga del modelo; repite y usa la mediana.
- **Culpar a Qdrant de la primera consulta lenta:** casi siempre es Ollama cargando el modelo en frío.
- **Escribir el nombre del modelo "a fuego"** en el código: usa `comun.config.MODELO_LLM`, así
  puedes cambiar de modelo desde `.env` sin tocar el código.
- **Confundir `gemma3` con `gemma3:4b`:** son etiquetas distintas → modelos distintos.
- **Ejecutar `ollama serve` "por si acaso":** en Windows la app ya lo hace; el error de puerto ocupado
  solo confirma que Ollama está funcionando.
- **Olvidar que los tiempos de Ollama vienen en nanosegundos:** divide entre 1.000.000.000.
- **Ejecutar comandos desde otra carpeta:** `docker compose` necesita estar donde está `docker-compose.yml`.

## Tu ruta en este nivel

1. **Lee** esta teoría: `uv run curso leer 0`
2. **Haz las lecciones** en VS Code, celda a celda:
   - `lecciones/01_verificar_entorno.py` — comprueba todo y arregla lo que falte.
   - `lecciones/02_hola_ia_local.py` — tu primer chat con la IA local y su velocidad.
   - `lecciones/03_docker_y_qdrant.py` — Docker y la API de Qdrant.
   - `lecciones/04_cuanto_pesa.py` — cuánto ocupa un vector (bytes, KB, KiB) y la ficha de cada modelo.
3. **Practica** con el quiz: `uv run curso quiz 0`
4. **Resuelve los ejercicios:** `uv run curso ejercicios 0` (corrige con `uv run curso ejercicio 0.1`)
5. **Haz el caso práctico:** `uv run curso caso 0` — *"Tu compañera no logra arrancar el laboratorio"*.
6. **Aprueba el examen:** `uv run curso examen 0` (necesitas 90 %: así desbloqueas el nivel 1) y gana la insignia
   **Mecánico/a del laboratorio**.

## Para saber más

- Documentación de uv: <https://docs.astral.sh/uv/>
- Docker Compose (inicio rápido): <https://docs.docker.com/compose/gettingstarted/>
- API de Ollama: <https://github.com/ollama/ollama/blob/main/docs/api.md>
- Qdrant, inicio rápido: <https://qdrant.tech/documentation/quickstart/>
