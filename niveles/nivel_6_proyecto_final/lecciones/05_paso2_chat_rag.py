# %% [markdown]
# # Lección 5 · Paso 2 (Streamlit): RAG en streaming con fuentes
#
# **Objetivo:** convertir el chat del paso 1 en un chat **RAG**: cada pregunta busca trozos
# en Qdrant, responde en streaming con esos trozos como contexto y muestra las **fuentes con su score**.
#
# **Tiempo estimado:** 45 minutos.
#
# **Necesitas encendido:** Ollama (`bge-m3` + LLM) y Qdrant.
#
# ```
# uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/05_paso2_chat_rag.py
# ```
#
# Colección: `n6_app` (se indexa sola la primera vez).

# %% [markdown]
# ## ¿Qué cambia respecto al paso 1?
#
# ```
#  Paso 1:  pregunta ───────────────────────────────▶ LLM ─▶ respuesta
#  Paso 2:  pregunta ─▶ buscar(k) ─▶ prompt con contexto ─▶ LLM ─▶ respuesta + 📎 fuentes
# ```
#
# Usamos `comun.buscar` y `comun.responder(..., stream=True)`, que ya conoces del nivel 4.
# Novedades de Streamlit:
#
# - `@st.cache_resource`: ejecuta una función **una sola vez** aunque el script se re-ejecute
#   (perfecto para "asegurar que la colección esté indexada").
# - `st.expander`: sección plegable para las fuentes.

# %%
import streamlit as st
from streamlit import runtime

from comun import buscar, cargar_documentos, cliente_qdrant, indexar, responder, trocear_documentos

COLECCION_APP = "n6_app"
K = 4


def describir_fuente(trozo: dict, posicion: int) -> str:
    """'[1] menu.md › Bebidas de autor (score 0.712)'"""
    return f"[{posicion}] {trozo['fuente']} › {trozo.get('seccion', '')} (score {trozo['score']:.3f})"


def asegurar_coleccion(coleccion: str = COLECCION_APP) -> int:
    """Indexa el corpus de Nébula Café si la colección no existe o está vacía. Devuelve cuántos trozos tiene."""
    qc = cliente_qdrant()
    if not qc.collection_exists(coleccion) or qc.count(coleccion).count == 0:
        indexar(trocear_documentos(cargar_documentos()), coleccion)
    return qc.count(coleccion).count


def mostrar_fuentes(trozos: list[dict]) -> None:
    with st.expander(f"📎 Fuentes ({len(trozos)})"):
        for i, t in enumerate(trozos, start=1):
            st.markdown(f"**{describir_fuente(t, i)}**")
            st.caption(t["texto"][:250] + "…")


# %%
def main():
    st.set_page_config(page_title="Paso 2 · Chat RAG", page_icon="📎")
    st.title("📎 Paso 2: chat RAG con fuentes")

    n_trozos = st.cache_resource(asegurar_coleccion)()  # solo se ejecuta la primera vez
    st.caption(f"Colección `{COLECCION_APP}` con {n_trozos} trozos · k = {K}")

    if "historial" not in st.session_state:
        st.session_state.historial = []  # ahora cada mensaje del asistente guarda también sus fuentes

    for m in st.session_state.historial:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("fuentes"):
                mostrar_fuentes(m["fuentes"])

    if pregunta := st.chat_input("Pregunta algo sobre Nébula Café..."):
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            with st.spinner("Buscando en los documentos..."):
                trozos = buscar(pregunta, k=K, coleccion=COLECCION_APP)
            respuesta = st.write_stream(responder(pregunta, trozos, stream=True, temperatura=0.1))
            mostrar_fuentes(trozos)
        st.session_state.historial.append({"role": "user", "content": pregunta})
        st.session_state.historial.append({"role": "assistant", "content": respuesta, "fuentes": trozos})


# %%
if runtime.exists():
    main()
elif __name__ == "__main__":
    print("Esta lección es una app de Streamlit. Ejecútala con:")
    print("  uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/05_paso2_chat_rag.py\n")
    ejemplo = {"fuente": "menu.md", "seccion": "Bebidas de autor", "score": 0.7123, "texto": "..."}
    print("Prueba de describir_fuente:", describir_fuente(ejemplo, 1))
    assert describir_fuente(ejemplo, 1) == "[1] menu.md › Bebidas de autor (score 0.712)"
    print("✅ Funciones auxiliares OK.")

# %% [markdown]
# ## 🧪 Experimenta (en el navegador)
#
# 1. Pregunta "¿Cuánto cuesta el Café Aurora?" y abre las fuentes: ¿el trozo [1] es el del menú?
# 2. Ahora pregunta "¿Y qué ingredientes lleva?". Mira las fuentes: ¿salió el trozo correcto? Este chat **no reformula** (lo arreglamos en el paso 3).
# 3. Pregunta algo fuera del tema ("¿Cuál es la capital de Francia?"). ¿Responde "No lo encuentro en los documentos."? ¿Qué score tiene la mejor fuente comparado con una pregunta del tema?
# 4. Cambia `K = 4` por `K = 1` y por `K = 8`. ¿Mejora o empeora? ¿Cambia la velocidad?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Para qué sirve `@st.cache_resource` (o `st.cache_resource(funcion)`) en esta app?
# 2. ¿Por qué guardamos las fuentes dentro de cada mensaje del historial?
# 3. ¿Qué significa un score de 0,71 aquí?
#
# <details><summary>Respuestas</summary>
#
# 1. Para que la comprobación/indexación de la colección se haga una sola vez y no en cada re-ejecución del script (cada mensaje).
# 2. Porque el script se re-ejecuta y hay que redibujar todo: si no guardamos las fuentes, desaparecerían de los mensajes anteriores.
# 3. Es la similitud coseno entre el embedding de la pregunta y el del trozo (búsqueda semántica): cuanto más cerca de 1, más parecido el significado.
#
# </details>
