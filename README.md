# RAG desde cero · curso práctico en local, por niveles

> Aprende **embeddings**, **bases de datos vectoriales** y **RAG** (Retrieval-Augmented Generation) partiendo de cero, con IA **100 % local** en tu PC: sin APIs de pago, sin enviar tus datos a nadie y midiendo tu progreso con quizzes, exámenes, ejercicios autocorregidos y casos prácticos.

Al terminar habrás construido un **chat con tus propios documentos** que funciona sin internet.

**Para quién es:** cualquier persona que hable español y quiera entender RAG de verdad, no solo copiar código. No hace falta saber de IA; basta con saber Python básico (o tener ganas de aprenderlo por el camino).

**Qué lo hace distinto:**

- 🧪 **Laboratorio visual** en el navegador: ves cada paso (texto → tokens → vector → búsqueda → respuesta) en vivo.
- 📏 **Todo se mide**: hit@k, MRR, latencia, memoria… en *tu* máquina, no en benchmarks ajenos.
- 🎯 **Aprendizaje con evaluación real**: cada nivel se desbloquea al sacar 90 % en el examen.
- 📚 **Glosario de 227 términos** explicado en cuatro capas: una frase, una analogía, de dónde sale y la matemática con un ejemplo resuelto.
- 🏢 **Datos ficticios** (Nébula Café, una empresa inventada) para que ningún modelo "se sepa" las respuestas y RAG sea imprescindible.

## Inicio rápido

Requisitos: [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com/download), [uv](https://docs.astral.sh/uv/getting-started/installation/) y (recomendado) [VS Code](https://code.visualstudio.com/) con las extensiones **Python** y **Jupyter**. Una GPU ayuda pero no es obligatoria; con 8 GB de RAM libres los modelos por defecto funcionan.

```powershell
git clone https://github.com/fab-henao/rag-desde-cero.git
```

```powershell
cd rag-desde-cero
```

**En Windows:** haz doble clic en `INICIAR.bat` y listo (ver abajo qué hace).
**En macOS / Linux:** sigue la [puesta en marcha manual](#puesta-en-marcha-manual-una-sola-vez); los comandos son los mismos salvo `Copy-Item` → `cp`.

## Los 7 niveles

| Nivel | Qué aprendes | Horas | Insignia |
|---|---|---|---|
| 0 · Preparación del laboratorio | Docker, Ollama, uv y VS Code funcionando; tu primera charla con una IA local | 3 | Mecánico/a del laboratorio |
| 1 · Fundamentos | Qué es un LLM, tokens, contexto, alucinaciones y por qué existe RAG | 4 | Aprendiz de IA |
| 2 · Embeddings | Cómo el significado se convierte en números; similitud coseno; visualizar vectores | 6 | Cartógrafo/a de significados |
| 3 · Bases vectoriales | Búsqueda semántica, tu propia mini base vectorial y Qdrant (filtros, payload, HNSW) | 7 | Guardián/a de vectores |
| 4 · Tu primer RAG | Chunking, indexar, recuperar, generar con citas y decir "no lo sé" | 7 | Constructor/a de RAG |
| 5 · RAG avanzado | Medir (hit@k, MRR), búsqueda híbrida BM25 + RRF, reranking, LLM como juez | 9 | Ingeniero/a de RAG |
| 6 · Proyecto final | App de chat con memoria, subida de documentos e ingesta incremental | 10 | Maestro/a RAG |

Ritmo sugerido: 1 hora al día → unas 6-7 semanas (unas 46 horas en total). Los niveles van de lo más sencillo a lo más complejo; el siguiente nivel se desbloquea solo cuando sacas **90 % o más** en el examen.

## Arranque con un solo clic

Solo Windows: haz doble clic en **`INICIAR.bat`** (o ejecuta `.\iniciar.ps1`). El script abre Docker y Ollama si están cerrados, descarga los modelos que falten, arranca Qdrant, instala las librerías y abre el **Laboratorio visual** en http://localhost:8000.

Para apagar todo: `.\detener.ps1` (no borra tus datos).

## El laboratorio visual

Una web local donde ves cada paso en vivo, con predicciones del tipo "¿qué crees que pasará?" y un glosario que explica cada término en cuatro capas: en una frase, analogía, de dónde sale y profundizar.

| Estación | Qué ves |
|---|---|
| Panel de control | Estado de Ollama, Qdrant y los modelos (con cómo arreglar cada fallo) y el mapa del flujo RAG |
| Del texto al vector | Cómo "hola" se convierte en tokens, en 1024 números y en una fila de Qdrant; y por qué no hay descifrado exacto del vector al texto, aunque sí fuga de información |
| ¿Qué tan parecidos? | Arrastra dos flechas y mira nacer el coseno; luego la misma cuenta con 1024 dimensiones |
| Mapa del significado | Todos los trozos en 2D por cuadrantes; tu pregunta vuela al mapa y se iluminan los más cercanos; vectorial vs BM25 vs híbrida |
| Cortar documentos | Deslizadores de tamaño y solapamiento con los trozos pintados sobre el documento |
| RAG en vivo | La tubería completa animada, el prompt que recibe el LLM y la respuesta con y sin RAG |
| Comparar modelos | 384 vs 768 vs 1024 vs 2560 dimensiones medidos en tu PC: calidad (hit@k, MRR), memoria, velocidad, por qué no se mezclan modelos, prefijos, recorte Matryoshka, cuantización y la maldición de la dimensionalidad |
| Dentro de Qdrant | La base de datos como tabla, inserciones en vivo y por qué HNSW busca tan rápido |
| Mi progreso | Notas, gráficos de evolución, quizzes, exámenes y ejercicios en el navegador |
| Glosario | Los 227 términos del curso, con buscador; cada palabra subrayada del laboratorio abre su ficha |

## Cómo se mide tu aprendizaje

| Herramienta | Comando | Para qué |
|---|---|---|
| Diagnóstico | `uv run curso diagnostico` | 21 preguntas de todo el curso. Hazlo **al empezar** y **al terminar** para ver tu mejora |
| Quiz | `uv run curso quiz N` | Práctica con corrección y explicación inmediata |
| Ejercicios | `uv run curso ejercicio N.k` | Programas una función y un corrector automático la prueba |
| Pistas | `uv run curso pista N.k` | Ayudas graduales (quedan registradas) |
| Caso práctico | `uv run curso caso N --evaluar` | Problema realista; lo corrige tu IA local con una rúbrica |
| Examen | `uv run curso examen N` | Sin feedback hasta el final; aprobar con 90 % desbloquea el siguiente nivel |
| Glosario | `uv run curso glosario coseno` | Qué es, analogía, de dónde sale y la matemática con un ejemplo resuelto |
| Repaso | `uv run curso repaso` | Te vuelve a preguntar lo que fallaste hasta que lo domines |
| Progreso | `uv run curso` / `uv run curso informe` | Tabla de notas y siguiente paso / informe HTML con tu historial |

Nota de cada nivel = 15 % quiz + 35 % ejercicios + 20 % caso + 30 % examen.

## Puesta en marcha manual (una sola vez)

1. Descarga los modelos de IA local:

```powershell
ollama pull bge-m3
```

```powershell
ollama pull gemma3:4b
```

Opcionales, para la estación **Comparar modelos** y algunas lecciones (si faltan, esas partes lo avisan y siguen):

```powershell
ollama pull all-minilm
```

```powershell
ollama pull nomic-embed-text
```

```powershell
ollama pull qwen3-embedding:4b
```

```powershell
ollama pull llama3.1:8b
```

2. Arranca Qdrant (la base de datos vectorial) con Docker Desktop abierto:

```powershell
docker compose up -d
```

3. Instala las librerías de Python y crea tu configuración:

```powershell
uv sync
```

```powershell
Copy-Item .env.example .env
```

(En macOS / Linux: `cp .env.example .env`.)

4. Comprueba que todo está listo y mira tu punto de partida:

```powershell
uv run curso
```

## Tu rutina en cada nivel

1. `uv run curso leer N` — teoría en 10 minutos.
2. Abre `niveles/nivel_N_.../lecciones/` en VS Code y ejecuta celda a celda con **Run Cell** (elige el intérprete `.venv`).
3. `uv run curso quiz N` — hasta sacar 80 % o más.
4. `uv run curso ejercicios N` — edita cada archivo, completa los TODO y corrige con `uv run curso ejercicio N.k`.
5. `uv run curso caso N` — escribe tu respuesta en `respuestas/caso.md` y corrígela con `--evaluar`.
6. `uv run curso examen N` — 90 % para aprobar y desbloquear el siguiente nivel.

Todo lo anterior (salvo editar los ejercicios en VS Code) también se puede hacer desde la estación **Mi progreso** del laboratorio.

## Programas que usa el curso

| Programa | Para qué | Dónde corre |
|---|---|---|
| **Ollama** | Ejecutar modelos de IA (LLM y embeddings) en tu PC | Nativo en tu sistema (aprovecha tu GPU) |
| **bge-m3** | Convierte texto en vectores de 1024 números; bueno en español | Dentro de Ollama |
| **gemma3:4b** | LLM que redacta las respuestas | Dentro de Ollama |
| **all-minilm** (384), **nomic-embed-text** (768), **qwen3-embedding:4b** (2560) | Otros modelos de embeddings para comparar dimensiones (opcionales) | Dentro de Ollama |
| **llama3.1:8b** | LLM más grande para comparar con gemma3:4b (opcional) | Dentro de Ollama |
| **Laboratorio visual** | Web local con las estaciones interactivas (FastAPI) | `uv run laboratorio` → http://localhost:8000 |
| **Qdrant** | Base de datos vectorial con panel web en http://localhost:6333/dashboard | Docker |
| **Open WebUI** (opcional) | Chat tipo ChatGPT con tus modelos: `docker compose --profile extra up -d` → http://localhost:3000 | Docker |
| **Python + uv** | Lecciones, ejercicios y la app | `.venv` del proyecto |
| **Streamlit** | Interfaz web de la app final | `uv run streamlit run app/app.py` |

¿Tienes 16 GB de VRAM? Prueba un LLM más grande cambiando `MODELO_LLM` en `.env` (por ejemplo `gemma3:12b` o `qwen2.5:7b`).

## Estructura

```
INICIAR.bat / iniciar.ps1   Enciende todo y abre el laboratorio
detener.ps1                 Apaga el laboratorio y Qdrant (sin borrar datos)
datos/documentos/           Documentos de Nébula Café, una empresa ficticia (ningún modelo la conoce)
datos/evaluacion.json       Preguntas con respuesta conocida para medir tu RAG
datos/glosario.json         Los 227 términos (frase, analogía, de dónde sale, profundizar, código)
niveles/                    Un directorio por nivel: teoría, lecciones, preguntas, ejercicios y caso
laboratorio/                Laboratorio visual: servidor (api/) y estaciones web (static/)
comun/                      Librería de referencia (lo que vas construyendo, en versión limpia)
curso/                      Motor del curso: quizzes, exámenes, corrector, glosario, progreso
app/                        App final de chat con tus documentos (Streamlit)
docs/                       Documentación (ver abajo)
salidas/                    Gráficos y archivos que generan las lecciones
progreso.json               Tu progreso (se crea al empezar; lo comparten la terminal y el laboratorio)
```

## Documentación

| Documento | Para qué |
|---|---|
| `niveles/nivel_N_*/README.md` | La teoría de cada nivel, con secciones "🔎 Profundizar" y "🧪 Míralo en el laboratorio" (también con `uv run curso leer N`) |
| `docs/MAPA_DE_CONCEPTOS.md` | Los 198 conceptos del curso por nivel: qué debes entender, el experimento antes/después y dónde se enseña cada uno |
| `docs/COBERTURA.md` | Qué conceptos se enseñan, evalúan, practican, visualizan y definen, y lo que queda parcial |
| `docs/plan_interactivo.html` | El plan visual del curso (también publicado como página) |
| `laboratorio/CONTRATO.md` | Cómo está hecho el laboratorio y cómo añadir una estación propia |
| `docs/GUIA_AUTORIA.md` | Cómo está hecho cada nivel (por si quieres crear los tuyos) |
| `uv run laboratorio` → http://localhost:8000/api/docs | La API del laboratorio, documentada y probable desde el navegador |

## Problemas frecuentes

- **"No se puede conectar a Ollama"**: abre la app Ollama (icono junto al reloj) o ejecuta `ollama serve`.
- **"Connection refused" en el puerto 6333**: abre Docker Desktop y ejecuta `docker compose up -d`.
- **"model not found"**: falta descargar el modelo con `ollama pull <modelo>`.
- **"os error 32 … está siendo utilizado por otro proceso" al usar `uv run`**: hay otro comando del curso abierto (por ejemplo el laboratorio). Ciérralo o usa `uv run --no-sync curso ...`.
- **Todo va lento, ~2 s por cada llamada a la IA**: revisa que `.env` diga `OLLAMA_URL=http://127.0.0.1:11434` y no `localhost` (en Windows, `localhost` prueba primero IPv6 y Ollama solo escucha en IPv4).
- **La primera respuesta del LLM tarda varios segundos**: es la carga del modelo en la GPU; las siguientes son rápidas.
- **OneDrive / Dropbox y `.venv`**: si el proyecto está dentro de una carpeta sincronizada y la sincronización da problemas con miles de archivos de `.venv`, pausa la sincronización mientras instalas o mueve el proyecto a una carpeta no sincronizada (por ejemplo `C:\proyectos`).

## Contribuir

¿Encontraste un error, una explicación confusa o quieres añadir una estación al laboratorio o un nivel nuevo? Abre un *issue* o un *pull request*. Antes de crear contenido, lee `docs/GUIA_AUTORIA.md` y `laboratorio/CONTRATO.md`.

## Licencia

[MIT](LICENSE): úsalo, modifícalo y compártelo libremente, también en clases y talleres.
