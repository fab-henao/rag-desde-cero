"""App de referencia: chat con tus documentos (RAG 100 % local).

Arráncala con:
    uv run streamlit run app/app.py

Arquitectura (la explica el nivel 6):
    INGESTA (offline, al pulsar "Indexar" o subir archivos)
        archivos -> texto -> trozos -> embeddings (bge-m3) -> Qdrant   (incremental, con hash)
    CONSULTA (online, en cada mensaje)
        pregunta + historial -> pregunta autónoma -> búsqueda (semántica o híbrida)
        -> prompt con contexto -> LLM en streaming -> respuesta + fuentes con score

Toda la lógica está en app/logica.py (se puede probar sin Streamlit).
"""
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import logica  # noqa: E402
from comun import COLECCION, DIR_DOCUMENTOS, MODELO_EMBEDDINGS, MODELO_LLM  # noqa: E402

st.set_page_config(page_title="Chat con tus documentos", page_icon="🔭", layout="centered")


@st.cache_data(ttl=30, show_spinner=False)
def servicios() -> dict:
    return logica.estado_servicios()


# ------------------------------------------------------------------ estado de la sesión
if "historial" not in st.session_state:
    st.session_state.historial = []  # [{"role", "content", "fuentes"?, "pregunta_autonoma"?, "segundos"?}]

# ------------------------------------------------------------------ barra lateral
estado = servicios()
with st.sidebar:
    st.header("⚙️ Configuración")
    coleccion = st.text_input("Colección de Qdrant", value=COLECCION)
    k = st.slider("Trozos a recuperar (k)", min_value=1, max_value=10, value=4)
    hibrida = st.toggle("Búsqueda híbrida (semántica + palabras clave)", value=False,
                        help="Ayuda con códigos, nombres propios y números exactos (ej. E-47, NB-2207).")
    reformular = st.toggle("Reformular preguntas de seguimiento", value=True,
                           help="Convierte '¿y cuánto cuesta?' en una pregunta que se entiende sola.")
    pistas_embeddings = ("embed", "bge", "minilm", "e5-")  # modelos de embeddings: no sirven para redactar
    modelos_llm = [m for m in estado["modelos"] if not any(p in m for p in pistas_embeddings)] or [MODELO_LLM]
    por_defecto = next((i for i, m in enumerate(modelos_llm) if m.removesuffix(":latest") == MODELO_LLM), 0)
    modelo = st.selectbox("Modelo que redacta (LLM)", modelos_llm, index=por_defecto)
    st.caption(f"Embeddings: `{MODELO_EMBEDDINGS}` (no lo cambies sin re-indexar todo).")

    st.divider()
    st.subheader("📚 Documentos")
    st.caption(f"Trozos en `{coleccion}`: **{logica.contar_trozos(coleccion) if estado['qdrant'] else '—'}**")
    if st.button("Indexar datos/documentos", width="stretch", disabled=not estado["qdrant"]):
        with st.spinner("Indexando (solo lo nuevo o cambiado)..."):
            resumen = logica.ingestar_carpeta(DIR_DOCUMENTOS, coleccion)
        st.success(f"Nuevos: {len(resumen['nuevos'])} · Cambiados: {len(resumen['cambiados'])} · "
                   f"Sin cambios: {len(resumen['sin_cambios'])} · Trozos indexados: {resumen['trozos']}")

    subidos = st.file_uploader("Sube tus archivos (.md, .txt, .pdf)", type=["md", "txt", "pdf"],
                               accept_multiple_files=True)
    if subidos and st.button("Indexar archivos subidos", width="stretch", disabled=not estado["qdrant"]):
        documentos, errores = [], []
        for archivo in subidos:
            try:
                documentos.append(logica.leer_archivo_subido(archivo.name, archivo.getvalue()))
            except ValueError as e:
                errores.append(str(e))
        for e in errores:
            st.warning(e)
        if documentos:
            with st.spinner(f"Indexando {len(documentos)} archivo(s)..."):
                resumen = logica.ingestar(documentos, coleccion)
            st.success(f"Nuevos: {len(resumen['nuevos'])} · Cambiados: {len(resumen['cambiados'])} · "
                       f"Sin cambios: {len(resumen['sin_cambios'])} · Trozos indexados: {resumen['trozos']}")

    st.divider()
    if st.button("🧹 Borrar historial", width="stretch"):
        st.session_state.historial = []
        st.rerun()
    st.caption("🔒 Todo corre en tu equipo: Ollama + Qdrant. Ningún dato sale de tu PC.")

# ------------------------------------------------------------------ cuerpo principal
st.title("🔭 Chat con tus documentos")

if not estado["ollama"] or not estado["qdrant"]:
    faltan = [n for n in ("ollama", "qdrant") if not estado[n]]
    st.error(f"No encuentro: {', '.join(faltan)}. Abre Ollama y ejecuta `docker compose up -d`, "
             "luego recarga la página.")
    st.stop()
if not estado["modelo_llm_ok"]:
    st.warning(f"No veo el modelo `{MODELO_LLM}` en Ollama. Descárgalo con `ollama pull {MODELO_LLM}` "
               "o elige otro en la barra lateral.")
if logica.contar_trozos(coleccion) == 0:
    st.info("La colección está vacía. Pulsa **Indexar datos/documentos** en la barra lateral para empezar.")


def mostrar_fuentes(mensaje: dict) -> None:
    fuentes = mensaje.get("fuentes") or []
    if not fuentes:
        return
    with st.expander(f"📎 Fuentes ({len(fuentes)})"):
        if mensaje.get("pregunta_autonoma"):
            st.caption(f"Pregunta buscada: _{mensaje['pregunta_autonoma']}_")
        for i, t in enumerate(fuentes, start=1):
            st.markdown(f"**{logica.describir_fuente(t, i, mensaje.get('hibrida', False))}**")
            st.caption(logica.vista_previa(t))
        if mensaje.get("segundos"):
            st.caption(f"⏱️ {mensaje['segundos']:.1f} s")


for mensaje in st.session_state.historial:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])
        mostrar_fuentes(mensaje)

if pregunta := st.chat_input("Pregunta algo sobre tus documentos..."):
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        inicio = time.perf_counter()
        historial_llm = logica.historial_para_llm(st.session_state.historial)
        with st.spinner("Pensando..."):
            autonoma = logica.reformular(historial_llm, pregunta, modelo=modelo) if reformular else pregunta
            trozos = logica.recuperar(autonoma, k=k, hibrida=hibrida, coleccion=coleccion)
        respuesta = st.write_stream(logica.responder_stream(autonoma, trozos, modelo=modelo))
        nuevo = {
            "role": "assistant",
            "content": respuesta if isinstance(respuesta, str) else str(respuesta),
            "fuentes": trozos,
            "hibrida": hibrida,
            "pregunta_autonoma": autonoma if autonoma != pregunta else None,
            "segundos": time.perf_counter() - inicio,
        }
        mostrar_fuentes(nuevo)

    st.session_state.historial.append({"role": "user", "content": pregunta})
    st.session_state.historial.append(nuevo)
