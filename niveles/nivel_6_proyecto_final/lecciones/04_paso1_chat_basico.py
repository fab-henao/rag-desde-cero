# %% [markdown]
# # Lección 4 · Paso 1 (Streamlit): un chat que recuerda
#
# **Objetivo:** construir tu primera interfaz de chat con Streamlit y entender
# `st.chat_input`, `st.chat_message`, `st.session_state` y `st.write_stream`.
# Todavía **sin RAG**: el LLM conversa solo con lo que sabe (y verás que no conoce Nébula Café).
#
# **Tiempo estimado:** 30 minutos.
#
# **Necesitas encendido:** Ollama con el LLM del curso.
#
# **Cómo se ejecuta** (es una app web, no un script normal):
#
# ```
# uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/04_paso1_chat_basico.py
# ```
#
# Se abre el navegador en http://localhost:8501. Para detenerla: `Ctrl + C` en la terminal.
# Si lo ejecutas con `uv run python`, solo verás un resumen y una prueba de las funciones auxiliares.

# %% [markdown]
# ## La regla de oro de Streamlit
#
# Cada interacción **re-ejecuta todo el script** de arriba abajo. Una variable normal
# se "olvida" en cada vuelta; `st.session_state` **no**. Por eso el historial vive ahí.
#
# ```
#  1ª vez:   session_state.historial = []          → dibuja título y caja de chat
#  "hola":   re-ejecuta todo → redibuja historial  → agrega "hola" y la respuesta
#  "¿y tú?": re-ejecuta todo → redibuja 2 mensajes → agrega los nuevos
# ```

# %%
import streamlit as st
from streamlit import runtime

from comun import MODELO_LLM, chat

SISTEMA = "Eres un asistente amable. Responde en español, en pocas frases."


def agregar_mensaje(historial: list[dict], rol: str, texto: str) -> list[dict]:
    """Agrega un mensaje al historial y lo devuelve (función pura, fácil de probar)."""
    historial.append({"role": rol, "content": texto})
    return historial


def mensajes_para_llm(historial: list[dict], sistema: str = SISTEMA, max_mensajes: int = 10) -> list[dict]:
    """El LLM no tiene memoria propia: en CADA llamada le mandamos el system + los últimos mensajes."""
    return [{"role": "system", "content": sistema}] + historial[-max_mensajes:]


# %% [markdown]
# ## La app
#
# Todo lo de Streamlit va dentro de `main()`. Al final del archivo decidimos:
# si lo está ejecutando Streamlit → `main()`; si es `python` → solo un resumen.


# %%
def main():
    st.set_page_config(page_title="Paso 1 · Chat que recuerda", page_icon="💬")
    st.title("💬 Paso 1: un chat que recuerda")
    st.caption(f"LLM local: `{MODELO_LLM}` · Sin RAG todavía: pregúntale por Nébula Café y mira qué pasa.")

    # 1) La memoria: se crea solo la primera vez.
    if "historial" not in st.session_state:
        st.session_state.historial = []

    # 2) Redibujamos toda la conversación anterior (porque el script se re-ejecutó).
    for m in st.session_state.historial:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # 3) Caja de texto. Devuelve None hasta que la persona escribe y pulsa Enter.
    if pregunta := st.chat_input("Escribe un mensaje..."):
        with st.chat_message("user"):
            st.markdown(pregunta)
        agregar_mensaje(st.session_state.historial, "user", pregunta)

        # 4) Respuesta en streaming: write_stream va mostrando el texto y devuelve el texto completo.
        with st.chat_message("assistant"):
            generador = chat(mensajes_para_llm(st.session_state.historial), temperatura=0.3, stream=True)
            respuesta = st.write_stream(generador)
        agregar_mensaje(st.session_state.historial, "assistant", respuesta)

    with st.sidebar:
        st.metric("Mensajes en memoria", len(st.session_state.historial))
        if st.button("🧹 Borrar historial"):
            st.session_state.historial = []
            st.rerun()


# %%
if runtime.exists():
    main()
elif __name__ == "__main__":
    print("Esta lección es una app de Streamlit. Ejecútala con:")
    print("  uv run streamlit run niveles/nivel_6_proyecto_final/lecciones/04_paso1_chat_basico.py\n")
    h = agregar_mensaje([], "user", "Hola, me llamo Ana")
    agregar_mensaje(h, "assistant", "¡Hola, Ana!")
    agregar_mensaje(h, "user", "¿Cómo me llamo?")
    mensajes = mensajes_para_llm(h)
    print("Prueba de mensajes_para_llm → lo que recibiría el LLM en la 2ª pregunta:")
    for m in mensajes:
        print(f"  {m['role']:>9}: {m['content']}")
    assert mensajes[0]["role"] == "system" and len(mensajes) == 4
    print("\n✅ Las funciones auxiliares funcionan. Ahora ábrela con streamlit run.")

# %% [markdown]
# ## 🧪 Experimenta (en el navegador)
#
# 1. Dile tu nombre y luego pregunta "¿cómo me llamo?". Funciona porque en cada llamada le reenviamos los últimos mensajes del historial.
# 2. Pregunta "¿Cuánto cuesta el Café Aurora?". El modelo no lo sabe (o inventa): ese es el hueco que llena RAG en el paso 2.
# 3. Cambia `max_mensajes=10` por `max_mensajes=1` en `mensajes_para_llm`: ¿sigue recordando tu nombre?
# 4. Comenta el `if "historial" not in st.session_state` y usa `historial = []`: ¿qué pasa al enviar el segundo mensaje?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué el historial tiene que estar en `st.session_state` y no en una variable normal?
# 2. ¿El LLM "recuerda" la conversación por sí mismo?
# 3. ¿Qué devuelve `st.write_stream` y para qué lo usamos?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque Streamlit re-ejecuta el script completo en cada interacción; las variables normales se reinician y session_state sobrevive.
# 2. No. El modelo no guarda estado entre llamadas: la "memoria" es que nosotros le reenviamos los mensajes anteriores en cada llamada.
# 3. Muestra el texto a medida que llega del generador y al final devuelve el texto completo, que guardamos en el historial.
#
# </details>
