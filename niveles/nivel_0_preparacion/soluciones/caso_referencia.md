# Respuesta de referencia · Caso práctico del nivel 0

## Diagnóstico de cada síntoma

**A. Falta `gemma3:4b` y Qdrant no responde.**
- Modelo: Valentina tiene `gemma3:1b`, no `gemma3:4b`. En Ollama la **etiqueta** forma parte del
  nombre: `gemma3:1b` (mil millones de parámetros) y `gemma3:4b` (cuatro mil millones) son modelos
  distintos. Por eso el verificador dice que falta. Hay dos soluciones válidas: descargar el modelo
  del curso (`ollama pull gemma3:4b`, recomendado) o, si su equipo es muy justo de memoria, cambiar
  `MODELO_LLM=gemma3:1b` en `.env` aceptando respuestas de menor calidad.
- Qdrant: "no responde" en el 6333 es la consecuencia de los síntomas B y C (no hay contenedor de
  Qdrant del curso corriendo). No es un problema aparte.
- Lo bueno: Python, `.venv`, librerías, Ollama y `bge-m3` están bien. Eso descarta reinstalar nada.

**B. `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`.**
El comando `docker` no encuentra el "tubo" (*pipe*) por el que habla con el motor de Docker:
**Docker Desktop está cerrado** (o todavía arrancando). Sin el motor no se puede descargar la imagen
ni crear contenedores.

**C. `Bind for 0.0.0.0:6333 failed: port is already allocated`.**
Docker ya funciona, pero el **puerto 6333 está ocupado**. `docker ps` muestra al culpable: un
contenedor viejo, `qdrant-tutorial-viejo` (imagen `qdrant/qdrant:v1.9.0`), de aquel tutorial antiguo.
Lleva "Up About a minute": arrancó **solo** en cuanto se abrió Docker Desktop (tiene una política de
reinicio automático) y se quedó con el 6333 antes que el Qdrant del curso. Dos programas no pueden
atender la misma "ventanilla". Detalle: aunque ese contenedor responda en el 6333, no es el Qdrant
del curso (versión antigua, sin el volumen `qdrant_data`), así que hay que liberarlo.

**D. `ModuleNotFoundError: No module named 'ollama'` en VS Code.**
La librería `ollama` está instalada en `.venv` (la lección 01 por terminal dijo "Librerías del curso
instaladas"), pero VS Code está ejecutando la celda con **otro Python**: el 3.13.1 de Microsoft Store
(`WindowsApps\python.exe`), que no tiene las librerías del curso. Intérprete/kernel equivocado.

**E. `uv sync` → `Acceso denegado. (os error 5)` en un `.pyd` de numpy dentro de `.venv`.**
Otro programa tiene **bloqueado** ese archivo mientras `uv` intenta reemplazarlo: un kernel de Python
abierto en VS Code (que cargó numpy) y/o la sincronización de **OneDrive** (el proyecto está en
`C:\Users\valen\OneDrive\...`). Además, `uv sync` no era necesario: el entorno estaba bien.

**F. `ollama serve` → `bind: Only one usage of each socket address...` en el 11434.**
**No es un fallo.** El puerto 11434 está ocupado... por el propio Ollama, que la app de Windows ya
arrancó (el síntoma A lo confirma: "Ollama responde en http://localhost:11434"). No hay que ejecutar
`ollama serve`.

## Plan de arreglo en orden

1. **No tocar Ollama.** Cerrar esa terminal de `ollama serve` (o Ctrl+C). Ollama ya funciona (F).
2. **Docker Desktop:** abrirlo desde el menú Inicio y esperar a que indique *Engine running* (B).
   Va primero porque sin el motor de Docker ningún otro paso de Qdrant puede funcionar.
3. **Liberar el puerto 6333 (C):**
   ```
   docker ps                              # confirmar quién usa el 6333
   docker stop qdrant-tutorial-viejo      # detenerlo
   docker update --restart=no qdrant-tutorial-viejo   # opcional: que no vuelva a arrancar solo
   ```
   (Si ya no lo necesita, `docker rm qdrant-tutorial-viejo`.) Va antes del paso 4 porque, si no,
   `up -d` vuelve a fallar con el mismo error.
4. **Levantar el Qdrant del curso**, en la carpeta del proyecto: `docker compose up -d`.
5. **Modelo (A):** `ollama pull gemma3:4b` (unos 3,3 GB, una sola vez). Alternativa: poner
   `MODELO_LLM=gemma3:1b` en `.env`.
6. **VS Code (D):** Ctrl+Shift+P → *Python: Select Interpreter* → `.venv\Scripts\python.exe`, y en
   el selector de kernel (arriba a la derecha) elegir también el de `.venv`. Reiniciar el kernel.
7. **`.venv` (E):** en realidad no hace falta `uv sync`. Si quiere repetirlo por seguridad: cerrar
   los kernels/ventanas de VS Code que usan el proyecto, pausar OneDrive, ejecutar `uv sync` y
   reanudar OneDrive. Si siguiera fallando: borrar `.venv` y `uv sync` de nuevo, o mover el
   proyecto fuera de OneDrive (por ejemplo `C:\proyectos\rag-desde-cero`).

Los pasos 5, 6 y 7 son independientes de Docker y podrían hacerse en paralelo, pero conviene
resolver primero lo que bloquea (Docker → puerto → Qdrant).

## Cómo comprobar que quedó resuelto

| Arreglo | Comprobación | Resultado esperado |
|---|---|---|
| Ollama (F) | `ollama list` o abrir `http://localhost:11434/api/version` | lista de modelos / `{"version": ...}` |
| Docker Desktop (B) | `docker ps` | una tabla (aunque vacía), sin el error del *pipe* |
| Puerto (C) | `docker ps` | `qdrant-tutorial-viejo` ya no aparece usando `0.0.0.0:6333` |
| Qdrant (C) | `docker compose ps` y `http://localhost:6333/dashboard` | `qdrant` en estado *running/Up*; el panel abre |
| Modelo (A) | `ollama list` | aparece `gemma3:4b` |
| VS Code (D) | ejecutar la primera celda de la lección 02 | sin `ModuleNotFoundError`; kernel `.venv` |
| `.venv` (E) | `uv sync` | termina sin "Acceso denegado" |
| Todo junto | `uv run python niveles/nivel_0_preparacion/lecciones/01_verificar_entorno.py` | `7 de 7 comprobaciones OK` |

## Mensaje para Valentina

> ¡Hola, Vale! Buenas noticias: no rompiste nada 🙂. Tenías varias cosas pequeñas encadenadas:
> Docker Desktop estaba cerrado, y cuando lo abriste, un Qdrant viejo de otro tutorial ocupaba el
> puerto 6333 (lo detuvimos y arrancamos el del curso). Tu modelo era `gemma3:1b` y el curso usa
> `gemma3:4b`: el número después de los dos puntos cuenta, son modelos distintos. VS Code usaba otro
> Python (el de Microsoft Store); ahora usa el de `.venv`. Y el error de `ollama serve` solo
> significaba que Ollama **ya** estaba funcionando.
>
> Para que no vuelva a pasar:
> 1. Cada mañana: abre Docker Desktop, `docker compose up -d` y corre la lección 01. Si todo sale ✅, a trabajar.
> 2. En VS Code, revisa que el kernel diga `.venv` antes de ejecutar celdas.
> 3. Lee el error buscando palabras clave (*pipe*, *port is already allocated*, *not found*) antes de reinstalar nada.
> 4. Si vas a hacer `uv sync`, cierra los kernels de VS Code y pausa OneDrive un momento.
