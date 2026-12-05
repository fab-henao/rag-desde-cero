# Guía de autoría de niveles

Especificación que siguen todos los niveles del curso. Si quieres añadir un nivel propio, copia esta estructura.

## Público y tono

- Alumno: persona que sabe programar un poco en Python pero **no sabe nada** de IA, embeddings, bases vectoriales ni RAG.
- Español neutro latinoamericano, tuteo ("tú"). Frases cortas. Cada concepto nuevo: **intuición/analogía → ejemplo concreto → código → por qué importa**.
- Progresión estricta: un nivel solo usa conceptos de niveles anteriores. Los primeros niveles son muy sencillos; la dificultad sube de a poco.
- Datos de práctica: la empresa ficticia **Nébula Café** (`datos/documentos/*.md`) y el set de evaluación `datos/evaluacion.json`. Un LLM no la conoce, así que demuestra muy bien el valor de RAG.

## Entorno real

- Windows 11, PowerShell, `uv` (Python 3.12, entorno en `.venv`), VS Code.
- Ollama nativo en `http://localhost:11434` (GPU AMD). Modelos: `bge-m3` (embeddings, 1024 dims, multilingüe), `gemma3:4b` (LLM). También existen `nomic-embed-text` y `llama3.1:8b` en esta máquina, pero no los des por hechos en el material: si una lección los usa, debe comprobar que están y saltarse esa parte con un aviso si no.
- Qdrant en Docker en `http://localhost:6333` (panel: `/dashboard`).
- Ejecutar algo: `uv run python ruta/al/archivo.py` · motor del curso: `uv run curso ...`.

## Librería `comun/` (versión de referencia, ya existe — léela antes de escribir)

- `comun.config`: `OLLAMA_URL, QDRANT_URL, MODELO_EMBEDDINGS, MODELO_LLM, COLECCION, DIR_DOCUMENTOS, ARCHIVO_EVALUACION, RAIZ`.
- `comun.llm`: `embed(textos) -> np.ndarray (n, d)`, `chat(mensajes, temperatura=0.2, stream=False)`, `preguntar(pregunta, sistema=None)`, `modelos_instalados()`, `cliente_ollama`.
- `comun.vectores`: `similitud_coseno, normalizar, matriz_similitud, top_k`.
- `comun.texto`: `cargar_documentos, leer_pdf, trocear, trocear_markdown, trocear_documentos, tokenizar`.
- `comun.base_vectorial`: `cliente_qdrant, crear_coleccion, indexar(trozos, coleccion, recrear), buscar(pregunta, k, coleccion, fuente), todos_los_trozos, buscar_bm25, fusion_rrf, buscar_hibrido`.
- `comun.rag`: `SISTEMA_RAG, formatear_contexto, construir_mensajes, responder(pregunta, trozos, stream)`.
- Todo se puede importar desde `comun` directamente (`from comun import embed, buscar`).

Regla pedagógica: en el nivel donde se **enseña** un concepto, la lección lo implementa a mano primero (p. ej. el nivel 2 escribe su propia `similitud_coseno`) y al final dice "esto ya está en `comun`, lo usaremos así en adelante". Los niveles posteriores importan de `comun`.

**Colecciones de Qdrant:** cada nivel usa SOLO colecciones con su prefijo (`n3_...`, `n4_...`, `n5_...`, `n6_...`) para no pisarse con otros niveles. La colección por defecto `nebula_cafe` es de la app final.

## Estructura de un nivel

```
niveles/nivel_N_slug/
  nivel.json
  README.md                 # teoría del nivel (lo muestra `uv run curso leer N`)
  lecciones/01_xxx.py ...   # lecciones interactivas por celdas (# %%)
  preguntas.json            # banco de preguntas: quiz, examen y diagnóstico
  ejercicios/ej_N_k_xxx.py  # archivos que edita el alumno (con TODO)
  pruebas/test_ej_N_k.py    # corrector automático
  soluciones/ej_N_k_xxx.py  # solución de referencia
  soluciones/caso_referencia.md
  caso_practico.md
```

### nivel.json

```json
{
  "nivel": 2,
  "slug": "nivel_2_embeddings",
  "titulo": "Embeddings: el significado como números",
  "descripcion": "Una o dos frases.",
  "insignia": "Cartógrafo/a de significados",
  "horas_estimadas": 4,
  "requiere": ["ollama"],
  "objetivos": ["Al terminar sabrás ...", "..."],
  "lecciones": [{"archivo": "lecciones/01_vectores_sin_miedo.py", "titulo": "Vectores sin miedo", "minutos": 30}],
  "ejercicios": [{
    "id": "2.1", "titulo": "Similitud coseno a mano", "descripcion": "Qué hay que hacer, en una frase.",
    "archivo": "ejercicios/ej_2_1_similitud.py", "prueba": "pruebas/test_ej_2_1.py",
    "solucion": "soluciones/ej_2_1_similitud.py", "puntos": 10, "obligatorio": true,
    "pistas": ["pista suave", "pista más concreta", "casi la respuesta"]
  }],
  "caso": {
    "archivo": "caso_practico.md", "referencia": "soluciones/caso_referencia.md",
    "entregables": ["Encabezado 1 de la respuesta", "Encabezado 2"],
    "rubrica": [{"criterio": "Nombre corto", "descripcion": "Qué se evalúa", "max": 3}]
  },
  "examen": {"num_preguntas": 10, "minutos": 20, "aprobado": 0.9}
}
```

### README.md (teoría)

Secciones: `# Nivel N · Título` · "En este nivel" (objetivos) · "Teoría en 10 minutos" (con analogías y diagramas ASCII en bloques de código; nada de Mermaid) · "Conceptos clave" (glosario breve) · "Errores comunes" · "Tu ruta en este nivel" (leer → lecciones → `curso quiz N` → `curso ejercicios N` → `curso caso N` → `curso examen N`) · "Para saber más" (2-4 enlaces oficiales opcionales).

### Lecciones (`lecciones/NN_nombre.py`)

- Formato de celdas de VS Code: `# %% [markdown]` para texto (cada línea empieza con `# `) y `# %%` para código.
- Primera celda: título, objetivo, tiempo estimado, qué necesitas encendido.
- Ejecutables de principio a fin y sin intervención: `uv run python niveles/.../lecciones/01_x.py` (el validador las corre con `MPLBACKEND=Agg` y `CURSO_NO_INTERACTIVO=1`). Nada de `input()`.
- Gráficos con matplotlib + `plt.show()`; además guárdalos en `salidas/` (`comun.config.DIR_SALIDAS`, créala con `mkdir(exist_ok=True)`).
- Imprime resultados con explicaciones (`print("Similitud perro/gato:", ...)`), no solo números.
- Al final: celda "🧪 Experimenta" (2-4 cambios concretos para probar) y "✅ Autoevaluación rápida" (2-3 preguntas abiertas con respuestas al final en un comentario plegado).
- Cada lección < 3 min de ejecución. Pocas llamadas al LLM, `temperatura` baja.
- Comprueba servicios al inicio si los necesitas y da un mensaje claro de cómo arreglarlo.

### Banco de preguntas (`preguntas.json`)

```json
{"nivel": 2, "preguntas": [
  {"id": "n2-q01", "tipo": "opcion_multiple", "uso": ["quiz"], "tema": "similitud", "dificultad": 1,
   "pregunta": "Texto (admite **markdown**)", "codigo": "opcional: código a leer",
   "opciones": ["...", "...", "...", "..."], "correcta": 2,
   "explicacion": "Por qué es correcta y por qué las otras no."}
]}
```

Tipos: `opcion_multiple` (`opciones`, `correcta`: índice) · `verdadero_falso` (`correcta`: bool) · `multiple_respuesta` (`opciones`, `correctas`: [índices]) · `numerica` (`respuesta`, `tolerancia`) · `ordenar` (`elementos` en el orden correcto, 3-7) · `completar` (`respuestas_aceptadas`: variantes aceptadas).

Cantidades por nivel: **≥ 18 de quiz** (ids `nN-qNN`), **≥ 14 de examen** (ids `nN-eNN`), **exactamente 3 de diagnóstico** (ids `nN-d1..d3`). Una pregunta tiene un solo uso. Las de examen no son paráfrasis de las del quiz.

Calidad: distractores plausibles (errores típicos reales), nada de "todas las anteriores", mezcla de tipos (≥ 4 tipos distintos), preguntas de leer código ("¿qué imprime?") y mini-escenarios ("Tu RAG responde X, ¿qué falla?"). Dificultad: quiz ≈ 40 % ★, 40 % ★★, 20 % ★★★; examen con más ★★/★★★. La explicación enseña. Verifica cada respuesta numérica calculándola.

### Ejercicios

- Archivo del alumno: docstring con el enunciado y ejemplos; funciones con type hints y docstring; cuerpo `raise NotImplementedError("TODO: ...")`. Puede incluir funciones de apoyo ya hechas.
- Pruebas: `REQUIERE = []` (o `["ollama"]`, `["qdrant"]`); funciones `def test_descripcion_en_espanol(m):` donde `m` es el módulo del alumno; `assert condición, "mensaje que oriente sin dar la solución"`. 3-6 pruebas, deterministas. Si usan el LLM, comprueban hechos clave (sin distinguir mayúsculas) y no frases exactas.
- Preferir ejercicios que no necesiten servicios (funciones puras, vectores inventados); al menos uno por nivel (desde el 2) usa la IA real.
- Corregir: `uv run curso ejercicio 2.1` · validar la solución: `uv run curso ejercicio 2.1 --solucion`.

### Caso práctico

`caso_practico.md`: escenario realista (personaje, empresa, problema), datos o evidencias, tareas numeradas, entregables (coinciden con `caso.entregables`) y la rúbrica explicada. `soluciones/caso_referencia.md`: respuesta modelo completa. 3-5 criterios de 2-4 puntos. El alumno responde en `respuestas/caso.md` y lo corrige la IA local (`--evaluar`) o se autoevalúa.

## Validación obligatoria

```
uv run curso validar N              # estructura, preguntas, ejercicios (solución pasa, plantilla no)
uv run curso validar N --lecciones  # además ejecuta todas las lecciones
```

Un nivel está terminado solo cuando ambos comandos dan **OK** sin errores.
