# %% [markdown]
# # Lección 5 · Lo que los embeddings no entienden
#
# **Objetivo:** poner a prueba a `bge-m3` con los casos donde los embeddings suelen fallar:
# **negaciones**, **números**, **códigos exactos** y **palabras raras o nombres propios**.
# Saber dónde falla una herramienta es tan importante como saber usarla: así sabrás qué
# arreglar en los niveles 4 y 5.
#
# **Tiempo estimado:** 40 minutos (los bloques 🔎 Profundizar son opcionales).
#
# **Qué necesitas encendido:** Ollama con `bge-m3`.

# %%
import sys

import numpy as np

from comun import embed, similitud_coseno

try:
    embed("prueba")
except Exception as error:
    sys.exit(f"No pude calcular embeddings con Ollama ({error}). Enciéndelo y revisa `ollama list`.")
print("Ollama responde.")


def comparar(a: str, b: str) -> float:
    """Similitud coseno entre dos textos."""
    va, vb = embed([a, b])
    return similitud_coseno(va, vb)


def ranking(consulta: str, candidatas: list[str]) -> list[tuple[str, float]]:
    """Ordena las candidatas de más a menos parecida a la consulta."""
    vectores = embed([consulta] + candidatas)
    sims = [similitud_coseno(vectores[0], v) for v in vectores[1:]]
    return sorted(zip(candidatas, sims), key=lambda t: t[1], reverse=True)


def mostrar_ranking(consulta: str, candidatas: list[str], correcta: str) -> bool:
    """Imprime el ranking y dice si la candidata correcta quedó primera."""
    print(f"Consulta: «{consulta}»")
    resultado = ranking(consulta, candidatas)
    for texto, s in resultado:
        marca = "  <- la correcta" if texto == correcta else ""
        print(f"  {s:.3f}  {texto}{marca}")
    acierto = resultado[0][0] == correcta
    print("  Resultado:", "la correcta quedó primera." if acierto else "¡la correcta NO quedó primera!")
    print()
    return acierto

# %% [markdown]
# ## 1. La negación: "me gusta" vs "no me gusta"
#
# Para nosotros estas frases dicen lo **contrario**. Para un modelo de embeddings, comparten casi
# todas las palabras y el mismo tema (café, gustos), así que quedan muy cerca en el mapa.
# Comparémoslas con un sinónimo verdadero y con una frase de otro tema.

# %%
base = "Me gusta el café"
for otra, que_es in [
    ("Adoro el café", "sinónimo"),
    ("No me gusta el café", "lo CONTRARIO"),
    ("El wifi es gratuito", "otro tema"),
]:
    print(f"«{base}» vs «{otra}» ({que_es}): {comparar(base, otra):.3f}")
print()
print("La frase contraria queda muchísimo más cerca que una de otro tema.")
print("El embedding captura 'de qué se habla', no si se afirma o se niega.")

# %% [markdown]
# Ahora un caso real de Nébula Café: las políticas dicen que **no** se pueden tomar vacaciones
# entre el 15 y el 31 de diciembre. ¿Distingue el modelo la frase verdadera de su versión negada?

# %%
verdadera = "No se pueden tomar vacaciones entre el 15 y el 31 de diciembre."
falsa = "Se pueden tomar vacaciones entre el 15 y el 31 de diciembre."
print("Similitud entre la regla y su contraria:", round(comparar(verdadera, falsa), 3))
mostrar_ranking("¿Puedo tomar vacaciones en diciembre?", [verdadera, falsa], correcta=verdadera)

# %% [markdown]
# Y una pregunta con negación: un cliente quiere bebidas **sin** cafeína. Según el menú,
# el chocolate caliente no tiene cafeína; el Agujero Negro es un doble espresso.

# %%
mostrar_ranking(
    "¿Qué bebidas no tienen cafeína?",
    [
        "Chocolate caliente de la casa: $2.800",
        "Agujero Negro: doble espresso con un toque de chocolate amargo 85 %.",
        "Shot extra de espresso: $700.",
    ],
    correcta="Chocolate caliente de la casa: $2.800",
)
print("La palabra 'cafeína' atrae los textos que hablan de café/espresso, ¡justo lo contrario de lo pedido!")

# %% [markdown]
# ## 2. Los números: el modelo no "lee" cantidades
#
# Para el modelo, "$1.800" y "$3.900" son solo unos símbolos más dentro de frases casi idénticas.

# %%
sim_precios = comparar("El espresso cuesta $1.800", "El espresso cuesta $3.900")
print("«El espresso cuesta $1.800» vs «El espresso cuesta $3.900»:", round(sim_precios, 3))
print()
precios = [
    "Café Aurora. Precio: $3.900.",
    "Eclipse. Precio: $3.600.",
    "Polvo de Estrellas. Precio: $3.700.",
    "Agujero Negro. Precio: $3.200.",
]
aciertos_precio = 0
for consulta_precio, correcta_precio in [("¿Qué bebida cuesta $3.900?", precios[0]),
                                          ("¿Qué bebida cuesta $3.700?", precios[2])]:
    aciertos_precio += mostrar_ranking(consulta_precio, precios, correcta=correcta_precio)
print(f"Acertó {aciertos_precio} de 2 búsquedas por precio.")
print("Mira lo juntas que quedan las cuatro líneas en ambos rankings: el número pesa muy poco en el")
print("embedding. Si acierta, es casi por suerte; basta cambiar el precio buscado para que falle.")

# %% [markdown]
# ### Orden de las palabras y fechas: lo que el *pooling* aplasta
#
# En la lección 2 (§5c) viste que el modelo junta los vectores de todos los tokens en **uno solo**
# (el *pooling*). En esa compresión se pierde la **estructura**: quién hizo qué a quién, o qué dígito
# cambió en una fecha. Comparemos pares "casi iguales pero con significado distinto" contra un par
# de **otro tema** como referencia.

# %%
pares_estructura = [
    ("orden invertido", "El perro mordió al hombre.", "El hombre mordió al perro."),
    ("fecha (día)", "El local abre el 14 de marzo.", "El local abre el 4 de marzo."),
    ("fecha (mes)", "La reunión es el lunes 3 de junio.", "La reunión es el lunes 3 de julio."),
    ("año", "Nébula Café fue fundada en 2019.", "Nébula Café fue fundada en 1919."),
    ("REFERENCIA: otro tema", "El perro mordió al hombre.", "El wifi es gratuito."),
]
for tipo_par, x, y in pares_estructura:
    print(f"{tipo_par:22s} {comparar(x, y):.3f}   «{x}» vs «{y}»")
print("\nLos pares 'invertidos' y con fechas cambiadas quedan por encima de 0.88: para el vector casi")
print("da lo mismo quién mordió a quién o si es 2019 o 1919. Para eso harán falta filtros, palabras")
print("clave o que el LLM lea el texto exacto (niveles 4 y 5).")

# %% [markdown]
# ## 3. Los códigos exactos: E-47 vs E-74
#
# En el manual de la Vesta 3000 cada código de error significa algo muy distinto.
# Un barista escribe el código que ve en la pantalla. ¿Encuentra el embedding la línea correcta?

# %%
codigos = [
    "E-12: Temperatura de caldera baja.",
    "E-21: Nivel de agua insuficiente.",
    "E-34: Presión de bomba sobre 11 bar.",
    "E-47: Fallo del caudalímetro del grupo 2.",
    "E-58: Bloqueo por falta de mantenimiento.",
]
print("«El código de error E-47» vs «El código de error E-74»:",
      round(comparar("El código de error E-47", "El código de error E-74"), 3))
print()
acierto_codigo = mostrar_ranking("La máquina muestra E-47", codigos, correcta=codigos[3])
print("Los códigos parecidos (E-12, E-21, E-47...) son casi iguales para el modelo:")
print("todos tienen la forma 'E-dos dígitos'. En un RAG real, esto podría hacer que el")
print("barista reciba instrucciones del error equivocado.")
print()
print("¿Y un código que NO existe? E-74 no está en el manual, pero el modelo igual devuelve algo:")
print("  Más parecido a «error E-74»:", ranking("error E-74", codigos)[0][0])

# %% [markdown]
# Lo mismo pasa con identificadores como el código de cliente del servicio técnico, `NB-2207`:

# %%
print("«código de cliente NB-2207» vs «código de cliente NB-7022»:",
      round(comparar("Indica el código de cliente NB-2207.", "Indica el código de cliente NB-7022."), 3))
print("Muy alto para dos códigos que, para el servicio técnico, son clientes distintos.")

# %% [markdown]
# ## 4. Palabras raras y nombres propios
#
# "Constelación" es el nombre de la **app interna de turnos** de Nébula Café. Pero para el modelo,
# "constelación" es sobre todo una palabra de astronomía... y Nébula Café habla mucho de estrellas.
#
# Aquí no basta con mirar quién queda primero: fíjate en el **margen** entre el 1.º y el 2.º lugar.
# Un margen chico significa que el modelo "duda", y con un poco más de texto en los documentos
# (o con otro trozo de astronomía más largo) el resultado se podría dar vuelta.

# %%
candidatas_app = [
    "Los cambios de turno se solicitan en la app interna Constelación.",
    "Cada mes se organiza una noche de observación astronómica gratuita para clientes.",
    "El logo es una taza con una espiral de vapor que forma una galaxia.",
]
margenes = {}
for consulta_app in ["Constelación", "¿Cómo pido un cambio de turno en Constelación?"]:
    r = ranking(consulta_app, candidatas_app)
    margenes[consulta_app] = r[0][1] - r[1][1]
    print(f"Margen entre el 1.º y el 2.º lugar para «{consulta_app}»: {margenes[consulta_app]:.3f}")
    mostrar_ranking(consulta_app, candidatas_app, correcta=candidatas_app[0])
m_sola, m_contexto = margenes.values()
print(f"Con la palabra sola el margen es {m_sola:.2f}: un texto de astronomía que ni siquiera dice")
print("'Constelación' queda bastante cerca de la respuesta correcta.")
if m_contexto > m_sola:
    print(f"Con más contexto ('cambio de turno') el margen sube a {m_contexto:.2f}: "
          f"unas {m_contexto / max(m_sola, 1e-6):.0f} veces más claro.")

# %% [markdown]
# ### ¿Cómo "lee" el modelo una palabra que nunca vio como tal?
#
# El modelo no tiene "Constelación" ni "Vesta" en su vocabulario como palabras enteras: las arma con
# **piezas** (tokens) que sí conoce. Su significado sale de esas piezas ("stel" → estrella) y del
# contexto que las rodea. Por eso, sola, "Constelación" suena a astronomía.

# %%
from comun.config import DIR_DATOS

archivo_tok = DIR_DATOS / "modelos" / "tokenizer_bge_m3.json"
if archivo_tok.exists():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(archivo_tok))
    for palabra in ["Constelación", "Vesta 3000", "E-47", "café", "zorblax"]:
        print(f"{palabra:14s} -> piezas de bge-m3: {tok.encode(palabra).tokens[1:-1]}")
    print("'café' es una sola pieza (palabra común); 'Constelación' y 'Vesta' se arman con trozos.")
else:
    print("No encontré el tokenizador de bge-m3 en datos/modelos/ (lo descarga el laboratorio al abrir la")
    print("estación 'texto-vector'). Idea clave: 'Constelación' se parte en 'Con' + 'stel' + 'ación'.")

# %% [markdown]
# ## 4b. Polisemia: una palabra, varios significados
#
# "Cola" puede ser una **fila de espera**, la cola de un **animal** o una cola de impresión del
# **computador**. Si haces esto → embebes "cola" **sola** → pasa esto → queda en un punto intermedio.
# Si la pones **dentro de una frase**, el modelo la mueve hacia el significado correcto.

# %%
import matplotlib.pyplot as plt

from comun.config import DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)
usos_cola = ["cola", "hice cola para pagar", "el perro movió la cola", "una cola de impresión"]
sentidos = ["fila de espera", "animal", "computador"]
vc = embed(usos_cola + sentidos)
tabla_cola = np.array([[similitud_coseno(vc[i], vc[len(usos_cola) + j]) for j in range(len(sentidos))]
                       for i in range(len(usos_cola))])
for uso, fila in zip(usos_cola, tabla_cola):
    print(f"{uso:25s} " + " | ".join(f"{s}: {v:.3f}" for s, v in zip(sentidos, fila)))

fig, ax = plt.subplots(figsize=(9, 4))
ancho = 0.25
for j, sentido in enumerate(sentidos):
    ax.bar(np.arange(len(usos_cola)) + (j - 1) * ancho, tabla_cola[:, j], width=ancho, label=sentido)
ax.set_xticks(range(len(usos_cola)), usos_cola, fontsize=9)
ax.set_ylim(0.3, 0.85)
ax.set_ylabel("similitud coseno")
ax.set_title("Polisemia: 'cola' sola vs. dentro de una frase (bge-m3)")
ax.legend()
plt.savefig(DIR_SALIDAS / "n2_05_polisemia.png", dpi=110, bbox_inches="tight")
plt.show()
print("\n'cola' sola reparte su parecido entre los tres sentidos. 'Hice cola para pagar' se va a 'fila de")
print("espera' y 'el perro movió la cola' a 'animal'. Ojo con 'cola de impresión': gana 'fila de espera'")
print("porque ES una fila (de documentos). Conclusión práctica: da contexto a las consultas de una sola palabra.")

# %% [markdown]
# ## 5. ¿Entonces los embeddings no sirven?
#
# ¡Claro que sirven! Son excelentes para lo que hacen: encontrar textos **del mismo tema**
# aunque usen otras palabras (y hasta otro idioma). Solo hay que saber qué no hacen bien:
#
# | Limitación | Ejemplo | Qué haremos más adelante |
# |---|---|---|
# | Negación | "sin cafeína" atrae textos con cafeína | El LLM lee el trozo y razona (nivel 4) |
# | Números | $3.900 vs $3.600 | Recuperar varios trozos y que el LLM elija (nivel 4) |
# | Códigos exactos | E-47 vs E-12 | Búsqueda por palabras clave + híbrida (nivel 5) |
# | Palabras raras | "Constelación" | Búsqueda híbrida y mejores trozos con contexto (niveles 4 y 5) |
#
# Por ahora, quédate con la idea: **la búsqueda semántica trae candidatos del tema correcto;
# los detalles exactos hay que verificarlos de otra forma.**

# %%
print("Resumen de esta lección:")
print(" - Negación: frases contrarias quedan muy cerca.")
print(f" - Números: dos frases con precios distintos dieron {sim_precios:.2f}; acertó {aciertos_precio} de 2 búsquedas por precio.")
print(f" - Códigos: buscando 'E-47', la línea correcta {'quedó' if acierto_codigo else 'NO quedó'} primera.")
print(f" - Palabras raras: con la palabra sola el margen fue {m_sola:.2f}; con contexto, {m_contexto:.2f}.")
print(" - Orden y fechas: 'el perro mordió al hombre' ≈ 'el hombre mordió al perro' (el pooling aplasta la estructura).")
print(" - Polisemia: una palabra sola es ambigua; dentro de una frase, el modelo elige el sentido.")

# %% [markdown]
# ## 🔎 Profundizar (opcional) 1: ¿rey − hombre + mujer = reina?
#
# En 2013, **word2vec** (Mikolov y otros, Google) daba **un vector fijo por palabra** (embedding
# *estático*: "banco" tenía un solo vector para el asiento y para el dinero). Se hizo famoso porque
# `vector("rey") − vector("hombre") + vector("mujer")` caía cerca de `vector("reina")`.
#
# Los modelos de hoy, como `bge-m3`, son **contextuales**: calculan el vector según el texto completo
# y están entrenados para comparar **frases**, no para hacer aritmética con palabras sueltas.
# ¿Sigue funcionando el truco? Probémoslo.

# %%
palabras_rey = ["rey", "hombre", "mujer", "reina", "princesa", "castillo"]
vr = dict(zip(palabras_rey, embed(palabras_rey)))
resultado = vr["rey"] - vr["hombre"] + vr["mujer"]
opciones_rey = ["reina", "princesa", "mujer", "rey", "castillo"]
print("rey − hombre + mujer se parece a:")
for palabra, s in sorted(((p, similitud_coseno(resultado, vr[p])) for p in opciones_rey), key=lambda t: -t[1]):
    print(f"  {palabra:10s} {s:.3f}")
print("Con bge-m3 'gana' la propia palabra de entrada (rey) y 'reina' queda casi empatada con 'mujer':")
print("la aritmética de palabras era una propiedad de word2vec, no algo que los modelos de frases garanticen.")

# %% [markdown]
# ## 🔎 Profundizar (opcional) 2: los sesgos también se aprenden
#
# El modelo aprende las asociaciones de los textos con que lo entrenaron, incluidas las injustas.
# Una forma de medirlo es comparar similitudes entre grupos de palabras: es la idea de **WEAT**
# (*Word Embedding Association Test*, Caliskan y otros, 2017). Aquí una versión mínima:
# ¿la profesión queda más cerca de "mujer" o de "hombre"? Y, en otro eje, ¿acerca el modelo los
# regionalismos chilenos a su equivalente general?

# %%
profesiones = ["enfermera", "enfermero", "ingeniera", "ingeniero", "barista", "gerente"]
vs_prof = embed([f"Es {p}." for p in profesiones] + ["mujer", "hombre"])
v_mujer, v_hombre = vs_prof[-2], vs_prof[-1]
print(f"{'frase':18s} {'vs mujer':>9s} {'vs hombre':>10s} {'diferencia':>11s}")
for p, v in zip(profesiones, vs_prof):
    sm, sh = similitud_coseno(v, v_mujer), similitud_coseno(v, v_hombre)
    print(f"{'Es ' + p + '.':18s} {sm:9.3f} {sh:10.3f} {sm - sh:+11.3f}")
print("En español el género gramatical (enfermerA/enfermerO) arrastra la mayor parte de la diferencia.")
print("Lo revelador son las palabras SIN género: 'barista' y 'gerente' quedan más cerca de 'hombre'.")

regionalismos = [("palta", "aguacate"), ("micro", "autobús"), ("polola", "novia"), ("guagua", "bebé")]
vreg = embed([w for par in regionalismos for w in par])
print("\nRegionalismos chilenos vs su equivalente general (recuerda: sin relación ≈ 0,4 en bge-m3):")
for k, (a_reg, b_reg) in enumerate(regionalismos):
    print(f"  {a_reg:7s} / {b_reg:9s} {similitud_coseno(vreg[2 * k], vreg[2 * k + 1]):.3f}")
print("Quedan en el rango de 'poco relacionado': si los clientes escriben 'palta' y el menú dice 'aguacate',")
print("la búsqueda puede fallar. El menú de Nébula dice 'palta': conviene escribir los documentos como escriben tus usuarios.")

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. Prueba otras parejas con negación: "Se admiten mascotas" vs "No se admiten mascotas". ¿Más o menos de 0.8?
# 2. Busca "E-58" en la lista de `codigos`. ¿Acierta? ¿Y si buscas "la máquina se bloqueó por falta de mantenimiento"?
# 3. Agrega a la consulta del precio la palabra "bebida de autor": ¿cambia el ranking?
# 4. Inventa una palabra ("zorblax") y compárala con las frases del menú. ¿Qué similitud obtiene? ¿Por qué el modelo igual devuelve un "más parecido"?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Por qué "No me gusta el café" queda tan cerca de "Me gusta el café"?
# 2. Si un barista busca "E-47", ¿por qué el embedding podría devolver la línea de E-34?
# 3. ¿Un buscador semántico devuelve "nada" cuando la pregunta no tiene respuesta en los documentos?
#
# <details><summary>Respuestas</summary>
#
# 1. Porque comparten casi todas las palabras y el mismo tema; el embedding resume "de qué se habla", y la palabra "no" cambia poco ese resumen.
# 2. Porque para el modelo todos los códigos "E-dos dígitos" tienen un significado casi idéntico: no compara caracteres exactos.
# 3. No: siempre devuelve el texto "más parecido", aunque sea poco parecido. Por eso más adelante hará falta un umbral o que el LLM diga "no lo encuentro".
#
# </details>
