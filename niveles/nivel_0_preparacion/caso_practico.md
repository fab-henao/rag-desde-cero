# Caso práctico · Tu compañera no logra arrancar el laboratorio

## El escenario

**Valentina Rojas** trabaja en el equipo de innovación de **Nébula Café**. Quiere preparar el
asistente que ayudará a las baristas con el *Manual de la máquina espresso Vesta 3000*
(por ejemplo, para saber qué hacer ante el código **E-47**, "fallo del caudalímetro del grupo 2").
Instaló todo siguiendo el curso en su notebook con Windows 11, pero esta mañana nada funciona.
Te escribe por chat: *"Me rindo, ¿me ayudas? Te paso todo lo que me sale."*

Tu misión: hacer de **mecánico/a del laboratorio**. Lee las evidencias, descubre qué pasa en cada
caso y arma un plan para que Valentina quede trabajando.

## Las evidencias

**Síntoma A.** Ejecutó `uv run python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py`:

```
✅ Python 3.12.14
✅ Usando el Python del entorno .venv del proyecto
✅ Librerías del curso instaladas
✅ Ollama responde en http://localhost:11434 (versión 0.34.4)
✅ Modelo de embeddings 'bge-m3' descargado
❌ Modelo de lenguaje (LLM) 'gemma3:4b' descargado
   👉 Cómo arreglarlo: En PowerShell: `ollama pull gemma3:4b` (descarga una sola vez; luego queda en tu disco).
❌ Qdrant no responde en http://localhost:6333
```

Y su `ollama list` muestra:

```
NAME             ID              SIZE      MODIFIED
gemma3:1b        8648f39daa8f    815 MB    2 weeks ago
bge-m3:latest    790764642607    1.2 GB    2 weeks ago
```

> **Para leer la tabla:** NAME es la etiqueta; **ID** son los 12 primeros caracteres del *digest* (la
> huella SHA-256 del archivo del modelo; ver README §5). El `790764642607` de bge-m3 es el mismo que en
> la máquina del curso: Valentina tiene exactamente el mismo bge-m3, así que ahí no hay problema.
> SIZE va en GB/MB de 1000 (README §6).

Valentina comenta: *"¡Pero si yo descargué gemma3!"*

**Síntoma B.** Intentó arrancar Qdrant con `docker compose up -d`:

```
unable to get image 'qdrant/qdrant:latest': error during connect: Get "http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine/v1.47/images/qdrant/qdrant:latest/json": open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

**Síntoma C.** Abrió Docker Desktop, esperó un minuto y repitió `docker compose up -d`:

```
Error response from daemon: driver failed programming external connectivity on endpoint qdrant: Bind for 0.0.0.0:6333 failed: port is already allocated
```

Por curiosidad ejecutó `docker ps`. Valentina recuerda que hace meses siguió otro tutorial de Qdrant,
pero no ha vuelto a usarlo:

```
CONTAINER ID   IMAGE                  STATUS              PORTS                              NAMES
a81c3f0e2d11   qdrant/qdrant:v1.9.0   Up About a minute   0.0.0.0:6333->6333/tcp, 6334/tcp   qdrant-tutorial-viejo
```

**Síntoma D.** En VS Code abrió la lección 02 y al ejecutar la primera celda obtuvo:

```
ModuleNotFoundError: No module named 'ollama'
```

Arriba a la derecha, el kernel elegido dice:
`Python 3.13.1 (C:\Users\valen\AppData\Local\Microsoft\WindowsApps\python.exe)`

**Síntoma E.** Pensando que "algo se rompió", ejecutó `uv sync` con VS Code abierto:

```
error: failed to remove file `C:\Users\valen\OneDrive\Documentos\rag-desde-cero\.venv\Lib\site-packages\numpy\_core\_multiarray_umath.cp312-win_amd64.pyd`: Acceso denegado. (os error 5)
```

**Síntoma F.** Por último, leyó en un foro que había que "arrancar Ollama a mano" y escribió `ollama serve`:

```
Error: listen tcp 127.0.0.1:11434: bind: Only one usage of each socket address (protocol/network address/port) is normally permitted.
```

Ahora cree que también Ollama está roto.

## Tus tareas

1. **Diagnostica cada síntoma (A a F).** Para cada uno: ¿qué significa el mensaje y cuál es la
   causa? Ojo: no todos los síntomas son un problema, y alguno puede tener dos causas posibles o
   dos soluciones válidas.
2. **Arma un plan de arreglo en orden.** Escribe los pasos concretos (comandos exactos o clics)
   en el orden en que Valentina debería hacerlos. Explica por qué ese orden.
3. **Indica cómo comprobar** que cada problema quedó resuelto: qué comando ejecutar y qué
   resultado esperar.
4. **Escribe un mensaje breve para Valentina** (5-10 líneas), amable y sin jerga innecesaria,
   que le explique qué pasaba y le deje al menos **dos hábitos** para que no le vuelva a ocurrir.

## Entregables

Responde en `niveles/nivel_0_preparacion/respuestas/caso.md` (lo crea `uv run curso caso 0`)
usando estos encabezados:

- **Diagnóstico de cada síntoma**
- **Plan de arreglo en orden**
- **Cómo comprobar que quedó resuelto**
- **Mensaje para Valentina**

## Cómo se evalúa (rúbrica, 11 puntos)

| Criterio | Puntos | Qué se mira |
|---|---|---|
| Diagnóstico | 4 | Acierta la causa de los 6 síntomas, incluido que F **no** es un fallo, y lo justifica con el mensaje de error. |
| Plan en orden | 3 | Pasos concretos (comandos/clics) y en un orden lógico: Docker Desktop → puerto ocupado → levantar Qdrant; modelo, intérprete y `.venv` resueltos sin mezclar causas. |
| Verificación | 2 | Para cada arreglo, un comando o resultado esperado concreto (`docker compose ps`, `ollama list`, lección 01 todo en ✅...). |
| Prevención y comunicación | 2 | Mensaje claro y amable, con al menos dos hábitos preventivos. |

Cuando termines:

- `uv run curso caso 0 --evaluar` → la IA local corrige tu respuesta con la rúbrica.
- `uv run curso caso 0 --autoevaluar` → ves la respuesta de referencia y te puntúas tú.

**Pista general:** relee la tabla "Solución de problemas típicos" del README y fíjate en las
palabras clave de cada error: *pipe*, *port is already allocated*, *not found*, *ModuleNotFoundError*,
*Acceso denegado*, *Only one usage*.
