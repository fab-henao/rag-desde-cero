# %% [markdown]
# # Lección 6 · Paso 3 (Streamlit): barra lateral, subir archivos y memoria
#
# **Objetivo:** completar el chat RAG con todo lo de las lecciones 2 y 3:
#
# - **Barra lateral** con parámetros: k, búsqueda híbrida, reformular sí/no, borrar historial.
# - **Subir archivos** propios (.md, .txt, .pdf) con **ingesta incremental**.
# - **Reformulación** de preguntas de seguimiento antes de buscar.
# - **Registro** de cada consulta (tiempos por etapa) y botones **👍/👎** (lo explica la lección 11).
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM) y Qdrant.
#
# ```
# uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/06_paso3_barra_lateral.py
# ```
#
# Colección: `n6_app` (la misma del paso 2).

# %% [markdown]
# ## Reutilizar en vez de copiar
#
# Las funciones que escribiste a mano en las lecciones 2 y 3 están juntas y pulidas en
# `app/logica.py` (sin nada de Streamlit, para poder probarlas con `python`):
#
# | Función | Qué hace | Dónde lo aprendiste |
# |---|---|---|
# | `reformular(historial, pregunta)` | Pregunta autónoma con el LLM | Lección 2 |
# | `leer_archivo_subido(nombre, bytes)` | md/txt/pdf → documento | Lección 3 |
# | `ingestar(documentos, coleccion)` | Ingesta incremental con hash | Lección 3 |
# | `recuperar(pregunta, k, hibrida, coleccion)` | Semántica o híbrida | Nivel 5 |
# | `responder_stream(pregunta, trozos)` | Respuesta en streaming | Nivel 4 + lección 5 |
#
# Esta separación **lógica / interfaz** es una buena práctica: la interfaz solo dibuja y llama funciones.
#
# ```
#  ┌──────────── app (Streamlit) ────────────┐       ┌──────── logica.py ────────┐
#  │ sidebar: k, híbrida, subir, borrar      │──────▶│ ingestar()                │
#  │ chat_input → chat_message → write_stream│──────▶│ reformular() recuperar()  │
#  └─────────────────────────────────────────┘       │ responder_stream()        │
#                                                    └────────────┬──────────────┘
#                                                                 ▼
#                                                          comun (Ollama + Qdrant)
# ```

# %%
import sys
import time

import streamlit as st
from streamlit import runtime

from comun.config import MODELO_EMBEDDINGS, MODELO_LLM, RAIZ

sys.path.insert(0, str(RAIZ / "app"))
sys.path.insert(0, str(RAIZ / "niveles" / "nivel_6_proyecto_final" / "observabilidad"))
import logica  # noqa: E402  (app/logica.py)
import registro  # noqa: E402  (observabilidad/registro.py: registro JSONL de la lección 11)

COLECCION_APP = "n6_app"


def mensaje_resumen(resumen: dict) -> str:
    """Texto amigable con el resultado de una ingesta."""
    return (f"Nuevos: {len(resumen['nuevos'])} · Cambiados: {len(resumen['cambiados'])} · "
            f"Sin cambios: {len(resumen['sin_cambios'])} · Trozos indexados: {resumen['trozos']}")


# %%
def barra_lateral() -> dict:
    """Dibuja la barra lateral y devuelve la configuración elegida."""
    with st.sidebar:
        st.header("⚙️ Configuración")
        k = st.slider("Trozos a recuperar (k)", 1, 10, 4)
        hibrida = st.toggle("Búsqueda híbrida", value=False, help="Semántica + palabras clave (BM25) con RRF")
        reformular = st.toggle("Reformular preguntas de seguimiento", value=True)

        st.divider()
        st.subheader("📚 Documentos")
        st.caption(f"Trozos en `{COLECCION_APP}`: {logica.contar_trozos(COLECCION_APP)}")
        if st.button("Indexar datos/documentos"):
            with st.spinner("Indexando solo lo nuevo o cambiado..."):
                st.success(mensaje_resumen(logica.ingestar_carpeta(coleccion=COLECCION_APP)))

        archivos = st.file_uploader("Sube .md, .txt o .pdf", type=["md", "txt", "pdf"], accept_multiple_files=True)
        if archivos and st.button("Indexar archivos subidos"):
            documentos = []
            for archivo in archivos:
                try:
                    documentos.append(logica.leer_archivo_subido(archivo.name, archivo.getvalue()))
                except ValueError as e:
                    st.warning(str(e))
            if documentos:
                with st.spinner("Indexando..."):
                    st.success(mensaje_resumen(logica.ingestar(documentos, COLECCION_APP)))

        st.divider()
        if st.button("🧹 Borrar historial"):
            st.session_state.historial = []
            st.rerun()
    return {"k": k, "hibrida": hibrida, "reformular": reformular}


def mostrar_fuentes(m: dict) -> None:
    if not m.get("fuentes"):
        return
    with st.expander(f"📎 Fuentes ({len(m['fuentes'])})"):
        if m.get("autonoma"):
            st.caption(f"Pregunta buscada: _{m['autonoma']}_")
        for i, t in enumerate(m["fuentes"], start=1):
            st.markdown(f"**{logica.describir_fuente(t, i, m.get('hibrida', False))}**")
            st.caption(logica.vista_previa(t))


def botones_feedback(m: dict) -> None:
    """👍/👎 debajo de cada respuesta. El voto se guarda en el registro JSONL (lección 11)."""
    if not m.get("id_registro"):
        return
    clave = f"fb_{m['id_registro']}"
    st.feedback("thumbs", key=clave,
                on_change=lambda: registro.guardar_feedback(m["id_registro"], st.session_state[clave]))


def registrar_consulta(pregunta: str, autonoma: str, trozos: list[dict], latencias: dict) -> str:
    """Una línea JSONL por consulta: qué se preguntó, qué se buscó, qué se encontró y cuánto tardó cada etapa."""
    return registro.registrar({
        "pregunta": pregunta, "autonoma": autonoma,
        "ids": [t.get("id") for t in trozos], "scores": [round(float(t["score"]), 4) for t in trozos],
        "latencias": {k: round(v, 4) for k, v in latencias.items()},
        "modelo_llm": MODELO_LLM, "modelo_emb": MODELO_EMBEDDINGS, "coleccion": COLECCION_APP,
    })


def main():
    st.set_page_config(page_title="Paso 3 · Chat completo", page_icon="🧭")
    st.title("🧭 Paso 3: chat con memoria y tus archivos")
    config = barra_lateral()

    if "historial" not in st.session_state:
        st.session_state.historial = []
    if logica.contar_trozos(COLECCION_APP) == 0:
        st.info("Colección vacía: pulsa **Indexar datos/documentos** en la barra lateral.")

    for m in st.session_state.historial:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            mostrar_fuentes(m)
            botones_feedback(m)

    if pregunta := st.chat_input("Pregunta (prueba una de seguimiento: '¿y cuánto cuesta?')"):
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            latencias = {}
            with st.spinner("Pensando..."):
                t0 = time.perf_counter()
                historial = logica.historial_para_llm(st.session_state.historial)
                autonoma = logica.reformular(historial, pregunta) if config["reformular"] else pregunta
                latencias["reformular"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                trozos = logica.recuperar(autonoma, config["k"], config["hibrida"], COLECCION_APP)
                latencias["buscar"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            respuesta = st.write_stream(logica.responder_stream(autonoma, trozos))
            latencias["generar"] = time.perf_counter() - t0
            latencias["total"] = sum(latencias.values())
            nuevo = {"role": "assistant", "content": respuesta, "fuentes": trozos, "hibrida": config["hibrida"],
                     "autonoma": autonoma if autonoma != pregunta else None,
                     "id_registro": registrar_consulta(pregunta, autonoma, trozos, latencias)}
            mostrar_fuentes(nuevo)
            botones_feedback(nuevo)
        st.session_state.historial += [{"role": "user", "content": pregunta}, nuevo]


# %%
if runtime.exists():
    main()
elif __name__ == "__main__":
    print("Esta lección es una app de Streamlit. Ejecútala con:")
    print("  uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/06_paso3_barra_lateral.py\n")
    doc = logica.leer_archivo_subido("notas.txt", "Mi primera nota.\n\nOtra idea.".encode("utf-8"))
    print("Prueba de leer_archivo_subido:", doc)
    print("Prueba de mensaje_resumen:", mensaje_resumen({"nuevos": ["a.md"], "cambiados": [], "sin_cambios": ["b.md"],
                                                         "trozos": 3}))
    print("\nLa versión final y completa (con selector de modelo, estado de servicios y tiempos) es:")
    print("  uv run streamlit run app/app.py")

# %% [markdown]
# ## 🧪 Experimenta (en el navegador)
#
# 0. Pulsa **Indexar datos/documentos**. Si ya hiciste el paso 2, verás "Cambiados: 6": esa colección se
#    indexó sin `hash_doc`, así que la ingesta incremental no puede saber si cambiaron y los re-indexa
#    (borrando antes sus trozos). Púlsalo otra vez: ahora debería decir "Sin cambios: 6" y tardar casi nada.
# 1. Haz "¿Cuánto cuesta el Café Aurora?" y luego "¿Y qué ingredientes lleva?" con **reformular** encendido y apagado. Compara las fuentes.
# 2. Pregunta "¿Qué hago con el error E-47?" con y sin **búsqueda híbrida**. Mira cómo cambian los scores (¡RRF tiene otra escala!).
# 3. Escribe un `.txt` con 3 o 4 datos tuyos (por ejemplo, el horario de tu gimnasio), súbelo y pregúntale. Luego pulsa otra vez "Indexar archivos subidos": debería decir "Sin cambios: 1".
# 4. Edita ese `.txt`, vuelve a subirlo e indexar: ahora debería decir "Cambiados: 1".
# 5. Vota 👍 o 👎 algunas respuestas y abre `salidas/n6_registro.jsonl`: cada consulta es una línea con sus
#    tiempos por etapa, y cada voto otra línea `{"tipo": "feedback", ...}`. La lección 11 te enseña a leerlo
#    (p50, p95 y las peores consultas).
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué ventaja tiene que la lógica viva en `app/logica.py` y no dentro del script de Streamlit?
# 2. ¿Qué parámetro de la barra lateral cambiarías si las respuestas tienen el dato pero mezclado con mucha información irrelevante?
# 3. ¿Por qué al subir el mismo archivo dos veces no se duplican los trozos?
#
# <details><summary>Respuestas</summary>
#
# 1. Se puede probar sin navegador (con python o pruebas automáticas), se reutiliza en otras interfaces y el script de la interfaz queda corto y legible.
# 2. Bajar k: menos trozos en el contexto = menos ruido para el modelo pequeño (vigilando que el trozo correcto siga entrando).
# 3. Porque el hash del contenido es igual al guardado (sin cambios: ni se re-indexa) y, aunque se re-indexara, los ids estables harían que el upsert sobrescriba en vez de duplicar.
#
# </details>
