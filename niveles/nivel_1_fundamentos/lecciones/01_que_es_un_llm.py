# %% [markdown]
# # Lección 1 · Qué es un LLM: autocompletado con esteroides
#
# **Objetivo:** entender, con experimentos, que un LLM (modelo de lenguaje grande) solo hace una cosa:
# **predecir el siguiente token**. De ahí salen sus superpoderes (escribe con fluidez) y sus problemas
# (inventa con total seguridad cuando no sabe).
#
# **Tiempo estimado:** 55 minutos (más los bloques opcionales 🔎).
#
# **Qué necesitas encendido:** Ollama (la app de Windows) con el modelo de lenguaje del curso descargado
# (por defecto `gemma3:4b`; se configura en `.env` como `MODELO_LLM`).
#
# Ejecuta cada celda con **Run Cell** (o `Shift+Enter`) y lee lo que imprime antes de pasar a la siguiente.

# %%
# Comprobamos que Ollama está encendido y que el modelo de lenguaje está descargado.
import sys

from comun.config import MODELO_LLM, OLLAMA_URL
from comun.llm import chat, cliente_ollama, modelos_instalados

try:
    instalados = modelos_instalados()
except Exception as error:
    print(f"❌ No pude conectar con Ollama en {OLLAMA_URL} ({error}).")
    print("   Abre la aplicación de Ollama (o ejecuta `ollama serve`) y vuelve a correr esta celda.")
    sys.exit(1)

nombres = set(instalados) | {m.removesuffix(":latest") for m in instalados}
if MODELO_LLM not in nombres:
    print(f"❌ El modelo '{MODELO_LLM}' no está descargado. Modelos que tienes: {instalados}")
    print(f"   Descárgalo con:  ollama pull {MODELO_LLM}")
    sys.exit(1)

print(f"✅ Ollama responde y el modelo '{MODELO_LLM}' está listo.")

# %% [markdown]
# ## 1. Autocompletar con estadística (sin IA)
#
# Antes de usar el modelo de verdad, construyamos un "mini modelo de lenguaje" de juguete con Python puro.
# La idea: leer los documentos de Nébula Café y contar **qué palabra suele venir después de cada palabra**.
# Con esos conteos podemos "predecir la siguiente palabra", como el teclado del celular.
#
# Un LLM real hace algo parecido, pero:
# - con **tokens** (pedazos de palabra) en vez de palabras,
# - mirando **todo** el texto anterior (no solo la última palabra),
# - y aprendiendo de miles de millones de textos con una red neuronal, no con un simple conteo.

# %%
import re
from collections import Counter, defaultdict

from comun import cargar_documentos

documentos = cargar_documentos()
texto_completo = " ".join(d["texto"] for d in documentos).lower()
palabras = re.findall(r"[a-záéíóúñü0-9$.]+", texto_completo)

siguientes: dict[str, Counter] = defaultdict(Counter)
for actual, siguiente in zip(palabras, palabras[1:]):
    siguientes[actual][siguiente] += 1


def candidatos(palabra: str, n: int = 3) -> list[tuple[str, float]]:
    """Las n palabras que más veces aparecen después de `palabra`, con su probabilidad."""
    conteo = siguientes[palabra]
    total = sum(conteo.values())
    return [(p, c / total) for p, c in conteo.most_common(n)]


print(f"Aprendí de {len(palabras)} palabras de {len(documentos)} documentos.\n")
for palabra in ["café", "leche", "máquina"]:
    opciones = ", ".join(f"'{p}' ({prob:.0%})" for p, prob in candidatos(palabra))
    print(f"Después de '{palabra}' suele venir: {opciones}")

# %% [markdown]
# Ahora generemos texto: empezamos con una palabra, elegimos la siguiente más probable, la agregamos
# y repetimos. **Esto es exactamente el bucle que hace un LLM**, solo que el nuestro es muy tonto.

# %%
def generar(inicio: str, pasos: int = 8) -> str:
    frase = [inicio]
    for _ in range(pasos):
        opciones = candidatos(frase[-1], n=1)
        if not opciones:
            break
        frase.append(opciones[0][0])
    return " ".join(frase)


for inicio in ["la", "leche", "el"]:
    print(f"Empezando con '{inicio}': {generar(inicio)}")

print("\nSuena a español 'de a ratos', pero no entiende nada: solo repite lo más frecuente.")
print("Un LLM hace lo mismo con muchísima más información y por eso suena tan natural.")

# %% [markdown]
# ## 1b. ¿Qué significa "entrenar"? Girar perillas hasta que el error baje
#
# Nuestro mini-modelo "aprendió" **contando**. Las redes neuronales aprenden de otra forma: tienen
# **perillas** (parámetros o pesos) y las van girando de a poco hasta que sus predicciones se parecen a los
# ejemplos. Hagámoslo con el modelo más chico posible: una recta `y = a·x + b`, con **2 perillas** (`a` y `b`).
#
# Datos: 6 puntos de un local de Nébula Café. `x` = horas desde que abrió; `y` = cafés vendidos hasta esa
# hora (en decenas). Empezamos con las perillas en 0 y repetimos 50 veces el ciclo de entrenamiento:
#
# ```
#   1. PREDECIR      pred = a·x + b
#   2. MEDIR ERROR   error = promedio de (pred − y)²       ← "error cuadrático medio"
#   3. AJUSTAR       a = a − 0,005 · pendiente_a   ;   b = b − 0,005 · pendiente_b
#   4. REPETIR
# ```
#
# La **pendiente** (gradiente) dice hacia dónde sube el error si giras esa perilla; restarla es ir cuesta
# abajo. `0,005` es la **tasa de aprendizaje**: el tamaño de cada paso. Esta receta se llama
# **descenso de gradiente**.

# %%
import matplotlib.pyplot as plt
import numpy as np

from comun.config import DIR_SALIDAS

x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([3.2, 4.8, 7.1, 9.2, 10.9, 13.1])

a, b = 0.0, 0.0          # las 2 perillas, empiezan "en cero" (el modelo no sabe nada)
tasa = 0.005             # tasa de aprendizaje: cuánto se gira cada perilla por paso
historial = []           # (paso, a, b, error)
for paso in range(51):
    prediccion = a * x + b                                   # 1. predecir
    error = np.mean((prediccion - y) ** 2)                   # 2. medir el error
    historial.append((paso, a, b, error))
    pendiente_a = 2 * np.mean((prediccion - y) * x)          # 3. ¿hacia dónde sube el error?
    pendiente_b = 2 * np.mean(prediccion - y)
    a -= tasa * pendiente_a                                  #    ...y giramos al revés
    b -= tasa * pendiente_b

print(f"{'paso':>4} {'a':>6} {'b':>6} {'error':>8}")
for paso, a_i, b_i, err in historial:
    if paso in (0, 1, 2, 5, 10, 20, 50):
        print(f"{paso:>4} {a_i:>6.2f} {b_i:>6.2f} {err:>8.2f}")

DIR_SALIDAS.mkdir(exist_ok=True)
fig, (izq, der) = plt.subplots(1, 2, figsize=(11, 4))
izq.scatter(x, y, color="black", zorder=3, label="datos reales")
for paso, color in [(0, "#b03a2e"), (5, "#c9a227"), (50, "#2b4c7e")]:
    _, a_i, b_i, err = historial[paso]
    izq.plot(x, a_i * x + b_i, color=color, label=f"paso {paso}: y = {a_i:.2f}·x + {b_i:.2f}")
izq.set_xlabel("horas desde que abrió (x)")
izq.set_ylabel("cafés vendidos, en decenas (y)")
izq.set_title("La recta se acomoda paso a paso")
izq.legend(fontsize=8)
der.plot([h[0] for h in historial], [h[3] for h in historial], color="#2b4c7e", marker=".")
der.set_xlabel("paso de entrenamiento")
der.set_ylabel("error (promedio de errores²)")
der.set_title("Curva del error: baja rápido y luego se aplana")
fig.tight_layout()
ruta = DIR_SALIDAS / "n1_entrenar_recta.png"
fig.savefig(ruta, dpi=120)
print(f"\nGráfico guardado en {ruta}")
plt.show()

# Comparamos tus 2 perillas con las del LLM del curso (lo dice Ollama, sin cargar el modelo).
detalles = cliente_ollama.show(MODELO_LLM).details
print(f"\nTu recta tiene 2 parámetros. {MODELO_LLM} tiene {detalles.parameter_size} "
      f"(B = mil millones), guardados con cuantización {detalles.quantization_level}.")
print("Alguien ya los entrenó por nosotros. En este curso NUNCA entrenamos: solo usamos el modelo")
print("con las perillas congeladas. A eso se le llama INFERENCIA.")

# %% [markdown]
# **Qué observar:** en el paso 0 la recta está tirada en el suelo (error ≈ 76); en el paso 5 ya se acerca
# (error ≈ 13); en el paso 50 pasa casi por todos los puntos (error ≈ 0,07). Entrenar **es eso**, pero
# con miles de millones de perillas y billones de tokens de texto, durante semanas, en miles de GPUs.
#
# ### 🔎 Profundizar: ¿de dónde salen las fórmulas de la pendiente?
#
# El error es `E = promedio((a·x + b − y)²)`. Derivando (regla de la cadena):
# `∂E/∂a = 2·promedio((a·x + b − y)·x)` y `∂E/∂b = 2·promedio(a·x + b − y)`. Son las dos líneas
# `pendiente_a` y `pendiente_b` del código. En un LLM se calculan las mismas derivadas para cada uno de
# sus miles de millones de parámetros a la vez (*backpropagation*, 1986). Prueba en "Experimenta" qué
# pasa con una tasa de aprendizaje de `0.05`: los primeros pasos se pasan de largo.

# %% [markdown]
# ## 2. El LLM de verdad también "solo continúa el texto"
#
# Le pasamos al modelo un texto **sin pregunta**, en modo `raw` (crudo: sin el formato de chat).
# Verás que no "responde": simplemente **continúa** el texto con lo que le parece más probable.

# %%
inicio_texto = "Receta para preparar un espresso: usa 18 gramos de café molido y agua a una temperatura de"
r = cliente_ollama.generate(
    model=MODELO_LLM,
    prompt=inicio_texto,
    raw=True,  # sin plantilla de chat: el modelo solo continúa el texto
    options={"temperature": 0, "num_predict": 20},  # num_predict = máximo de tokens a generar
)
print("Texto inicial :", inicio_texto)
print("El modelo sigue:", r.response.strip())
print(f"\n(Generó {r.eval_count} tokens, uno por uno.)")

# %% [markdown]
# ### Míralo crecer token a token (`num_predict`)
#
# `num_predict` es el **máximo de tokens que el modelo puede escribir**. Pedimos la continuación de 3 frases
# con temperatura 0 y `num_predict` = 1, 5 y 50. Como con temperatura 0 siempre elige el más probable, la
# respuesta larga **empieza exactamente igual** que la corta: el modelo no "planea" el párrafo, solo va
# agregando tokens al final.

# %%
inicios = [
    "La capital de Chile es",
    "Para preparar un buen capuchino primero",
    "El café de especialidad se caracteriza por",
]
for inicio in inicios:
    print(f"▶ {inicio}...")
    anterior = ""
    for n in [1, 5, 50]:
        r = cliente_ollama.generate(
            model=MODELO_LLM, prompt=inicio, raw=True, options={"temperature": 0, "num_predict": n}
        )
        en_una_linea = " ".join(r.response.split())
        sigue_igual = "sí" if r.response.startswith(anterior) else "no"
        print(f"   num_predict={n:>2} → {r.eval_count:>2} token(s) · ¿empieza como la anterior? {sigue_igual}")
        print(f"      «{en_una_linea[:120]}{'…' if len(en_una_linea) > 120 else ''}»")
        anterior = r.response
    print()

# %% [markdown]
# ## 3. Pregúntale por Nébula Café... y mira cómo inventa
#
# Nébula Café es una empresa **ficticia** creada para este curso. El modelo **nunca** la vio durante su
# entrenamiento. ¿Qué crees que pasará si le preguntamos por el precio de su bebida estrella?
#
# Usamos `chat(mensajes, temperatura)` de la librería `comun`: envía una lista de mensajes con roles
# y devuelve el texto de la respuesta.

# %%
pregunta = "¿Cuánto cuesta el Café Aurora en Nébula Café, la cadena de cafeterías de Valparaíso?"
respuesta = chat([{"role": "user", "content": pregunta}], temperatura=0)
print("Pregunta :", pregunta)
print("Respuesta:", respuesta.strip())

print("\n📄 Lo que dice el documento real (menu.md): 'Café Aurora: ... Precio: $3.900.'")
if "3.900" in respuesta or "3900" in respuesta:
    print("¡Acertó! Pero sería pura casualidad: el modelo no tiene forma de saberlo.")
else:
    print("👉 No coincide: si dio una cifra o una descripción con seguridad, eso es una ALUCINACIÓN.")
    print("   Si dijo que no sabe, bien por él... pero tampoco nos sirve para responder.")

# %% [markdown]
# Probemos con algo todavía más privado: un código de error del manual interno de la máquina espresso.
# El manual dice que **E-47** es un *"Fallo del caudalímetro del grupo 2"*.

# %%
pregunta = "En la máquina espresso Vesta 3000 de Nébula Café, ¿qué significa el código de error E-47?"
respuesta = chat([{"role": "user", "content": pregunta}], temperatura=0)
print("Pregunta :", pregunta)
print("Respuesta:", respuesta.strip()[:600])
print("\n📄 Respuesta real (maquina_vesta_3000.md): fallo del caudalímetro del grupo 2.")
print("   ¿Mencionó el caudalímetro?", "sí" if "caudal" in respuesta.lower() else "no")

# %% [markdown]
# **¿Por qué pasa esto?** Porque el trabajo del modelo es producir texto *probable*, no texto *verdadero*.
# Una respuesta con forma de "el código E-47 indica un problema de presión..." es muy probable como texto,
# aunque sea falsa. A esto le llamamos **alucinación**.
#
# Fíjate en dos causas distintas:
# - **Conocimiento privado**: el manual de la Vesta 3000 nunca estuvo en internet.
# - **Conocimiento congelado**: aunque los precios fueran públicos, el modelo aprendió hasta una
#   *fecha de corte*; si la carta cambió después, no lo sabe.
#
# Pista: si en la respuesta del Café Aurora el modelo mencionó una fecha ("según la información disponible
# a 2023..."), esa fecha suele delatar su fecha de corte. ¡Y fíjate si inventó también un enlace web!
# El modelo no navega por internet: un enlace en su respuesta es texto "probable", no una fuente consultada.

# %% [markdown]
# ## 4. Temperatura: ¿siempre lo mismo o un poco de sorpresa?
#
# En cada paso el modelo tiene varios candidatos para el siguiente token. Con **temperatura 0** casi siempre
# elige el más probable; con temperatura alta se arriesga con candidatos menos probables.
#
# Antes de usar el modelo, miremos **cómo** elige.
#
# ### Puntajes → probabilidades → sorteo
#
# En cada paso la red da un **puntaje crudo** a cada token candidato: se llama **logit** (puede ser
# cualquier número, también negativo). La función **softmax** convierte esos puntajes en probabilidades
# (positivas y que suman 1), y la temperatura `T` decide qué tan "apretadas" quedan:
#
# ```
#   p_i = e^(z_i / T) / Σ_j e^(z_j / T)        (fórmula, ejemplo a mano e historia: README §4, bloque 🔎)
# ```
#
# Inventamos 5 logits para *"El café está muy..."*, calculamos las probabilidades con T = 0,5, 1 y 2, y
# **sorteamos 1.000 tokens** con cada una para comprobar que las frecuencias se parecen a las probabilidades.

# %%
candidatos_cafe = ["caliente", "rico", "amargo", "frío", "azul"]
logits = np.array([2.0, 1.0, 0.5, 0.0, -1.0])


def softmax(z: np.ndarray, temperatura: float) -> np.ndarray:
    """Convierte puntajes (logits) en probabilidades. Dividir por T agranda o achica las diferencias."""
    exponenciales = np.exp(z / temperatura)
    return exponenciales / exponenciales.sum()


rng = np.random.default_rng(42)  # generador de azar con semilla: siempre sortea lo mismo
fig, ejes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
posiciones = np.arange(len(candidatos_cafe))
for eje, temperatura in zip(ejes, [0.5, 1.0, 2.0]):
    probabilidades = softmax(logits, temperatura)
    sorteo = rng.choice(len(candidatos_cafe), size=1000, p=probabilidades)
    frecuencias = np.bincount(sorteo, minlength=len(candidatos_cafe)) / 1000
    eje.bar(posiciones - 0.2, probabilidades, width=0.4, color="#2b4c7e", label="probabilidad (softmax)")
    eje.bar(posiciones + 0.2, frecuencias, width=0.4, color="#c9a227", label="frecuencia en 1.000 sorteos")
    eje.set_xticks(posiciones, candidatos_cafe, rotation=20)
    eje.set_title(f"T = {temperatura}")
    print(f"T = {temperatura}:")
    for nombre, pr, fr in zip(candidatos_cafe, probabilidades, frecuencias):
        print(f"   {nombre:<9} probabilidad {pr:6.1%}   salió {fr:6.1%} de las veces")
ejes[0].set_ylabel("proporción")
ejes[0].legend(fontsize=8)
fig.suptitle("'El café está muy...': la temperatura reparte la probabilidad")
fig.tight_layout()
ruta = DIR_SALIDAS / "n1_softmax_temperatura.png"
fig.savefig(ruta, dpi=120)
print(f"\nGráfico guardado en {ruta}")
plt.show()

# %% [markdown]
# **Qué observar:** con `T = 0,5` "caliente" se lleva el 83 % (casi siempre lo mismo); con `T = 2` hasta
# "azul" sale un 8 % de las veces (más variedad... y más disparates). Las barras amarillas (lo que salió de
# verdad) no son idénticas a las azules: es azar, pero con 1.000 sorteos se parecen mucho. Con `T = 0`
# habría que dividir por cero, así que Ollama toma directamente el de mayor logit.
#
# Ahora con el modelo real: repetimos la misma pregunta creativa 3 veces con cada temperatura.

# %%
pedido = [{
    "role": "user",
    "content": "Escribe una frase corta y original para la pizarra de entrada de una cafetería "
               "con temática de astronomía. Responde SOLO con la frase.",
}]

resultados: dict[float, list[str]] = {}
for temperatura in [0.0, 1.3]:
    resultados[temperatura] = []
    for intento in range(1, 4):
        # Quitamos comillas y espacios de los extremos para no contar como "distintas" dos frases iguales.
        frase = chat(pedido, temperatura=temperatura).strip().splitlines()[0].strip(" \"'“”«»")[:80]
        resultados[temperatura].append(frase)
        print(f"temperatura {temperatura}  intento {intento}: {frase}")
    print()

for temperatura, frases in resultados.items():
    print(f"Con temperatura {temperatura} salieron {len(set(frases))} frase(s) distinta(s) de 3.")
print("(Es aleatorio: si con 1.3 te salió algo repetido, vuelve a ejecutar la celda.)")

print("\nConclusión: temperatura baja = respuestas estables (ideal para datos);")
print("temperatura alta = variedad (ideal para ideas creativas).")

# %% [markdown]
# ### Tres perillas más: `seed`, `top_k` y `top_p`
#
# - `seed` (semilla): fija el "dado" del sorteo. Misma pregunta + misma seed + mismas opciones = misma
#   respuesta, **aunque la temperatura sea alta**. Útil para repetir un experimento.
# - `top_k`: solo compiten los k candidatos más probables (`top_k = 1` → siempre el primero).
# - `top_p` (*nucleus sampling*): solo compiten los más probables hasta sumar p (`top_p = 0,5` → la "mitad
#   de arriba" de la probabilidad). Recorta las rarezas pero deja algo de variedad.
#
# Repetimos 5 veces la misma frase con 7 configuraciones y contamos cuántas respuestas distintas salen.
# Usamos `cliente_ollama.chat` directamente porque `chat` de `comun` solo deja cambiar la temperatura.

# %%
configuraciones = [
    ("temperatura 0", {"temperature": 0}),
    ("temperatura 0.7", {"temperature": 0.7}),
    ("temperatura 1.2", {"temperature": 1.2}),
    ("temperatura 0.7 + seed 42", {"temperature": 0.7, "seed": 42}),
    ("temperatura 1.2 + seed 42", {"temperature": 1.2, "seed": 42}),
    ("temperatura 1.2 + top_p 0.5", {"temperature": 1.2, "top_p": 0.5}),
    ("temperatura 1.2 + top_k 1", {"temperature": 1.2, "top_k": 1}),
]
tabla_muestreo = []
for nombre, opciones in configuraciones:
    frases = []
    for _ in range(5):
        r = cliente_ollama.chat(model=MODELO_LLM, messages=pedido, options={**opciones, "num_predict": 30})
        texto = r.message.content.strip()
        frases.append(texto.splitlines()[0].strip(" \"'“”«»")[:60] if texto else "(vacío)")
    tabla_muestreo.append((nombre, frases))

print(f"{'configuración':<30} {'distintas':>9}  {'de 5':<7} frase más repetida")
for nombre, frases in tabla_muestreo:
    distintas = len(set(frases))
    mas_comun = max(set(frases), key=frases.count)
    print(f"{nombre:<30} {distintas:>9}  {'■' * distintas + '□' * (5 - distintas):<7} {mas_comun[:45]}")

print("\nLas 5 respuestas de dos casos extremos:")
for nombre, frases in (tabla_muestreo[2], tabla_muestreo[4]):
    print(f"  {nombre}:")
    for frase in frases:
        print(f"     · {frase}")
print("\n👉 Con seed fija la temperatura alta sigue eligiendo 'raro'... pero siempre lo MISMO.")
print("   La seed hace la respuesta repetible, no correcta. (En otro PC o versión de Ollama puede salir otra.)")

# %% [markdown]
# **Qué observar:** con temperatura 0, con `seed` o con `top_k = 1` sale **1** frase distinta; con
# temperatura 0,7 o 1,2 sin seed salen varias (en esta máquina, 4 o 5 de 5); con `top_p = 0,5` la variedad baja
# (1 o 2), porque solo quedan los candidatos de arriba. Es aleatorio: tus números pueden variar un poco.
#
# ### 🔎 Profundizar: ¿por qué inventaron `top_p`?
#
# `top_k` corta siempre en el mismo número de candidatos, pero a veces hay 2 opciones razonables y otras 200.
# Holtzman y colegas (2019) propusieron `top_p`: ordenar de mayor a menor probabilidad y quedarse con los
# primeros hasta sumar p. El corte se adapta solo. Con los logits de arriba y `T = 1`, `top_p = 0,7` deja
# "caliente" (56 %) y "rico" (56 + 21 = 77 %) y descarta el resto. Compruébalo:

# %%
probabilidades = softmax(logits, 1.0)
orden = np.argsort(probabilidades)[::-1]          # de mayor a menor
acumulada = np.cumsum(probabilidades[orden])
cuantos = int(np.searchsorted(acumulada, 0.7) + 1)  # cuántos hacen falta para llegar a 0,7
quedan = orden[:cuantos]
renormalizadas = probabilidades[quedan] / probabilidades[quedan].sum()
print("Probabilidad acumulada:", " → ".join(f"{candidatos_cafe[i]} {a:.0%}" for i, a in zip(orden, acumulada)))
print("Con top_p = 0,7 compiten solo:", ", ".join(
    f"{candidatos_cafe[i]} ({p:.0%})" for i, p in zip(quedan, renormalizadas)))

# %% [markdown]
# ⚠️ **Ojo con un error muy común:** bajar la temperatura **no** evita las alucinaciones. En la celda del
# Café Aurora usamos temperatura 0 y aun así el modelo no sabía la respuesta. Con temperatura 0 el modelo
# inventa... siempre lo mismo.

# %% [markdown]
# ## 5. Mensaje de sistema vs. mensaje de usuario
#
# Cuando hablamos con el modelo por código le enviamos una **lista de mensajes con roles**:
#
# - `system`: las reglas del juego (quién eres, cómo respondes, qué no haces). Va primero.
# - `user`: la pregunta concreta.
#
# Probemos un mensaje de sistema que le prohíbe inventar.

# %%
sistema = (
    "Eres el asistente de Nébula Café. Si no tienes información confiable sobre Nébula Café, "
    "responde exactamente: 'No tengo esa información.' No inventes datos."
)
mensajes = [
    {"role": "system", "content": sistema},
    {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
]
respuesta = chat(mensajes, temperatura=0)
print("Mensaje de sistema:", sistema)
print("Respuesta         :", respuesta.strip())

# %% [markdown]
# ### El modelo no tiene memoria: hay que reenviar la conversación
#
# Le decimos un nombre en una llamada y en la siguiente preguntamos "¿cómo me llamo?". Una vez **sin**
# reenviar el historial y otra vez **reenviándolo** (con la respuesta anterior como rol `assistant`).

# %%
primera = [{"role": "user", "content": "Hola, me llamo Camila y mi bebida favorita es el Café Aurora."}]
r1 = cliente_ollama.chat(model=MODELO_LLM, messages=primera, options={"temperature": 0, "num_predict": 60})
seguimiento = {"role": "user", "content": "¿Cómo me llamo y cuál es mi bebida favorita?"}

sin_historial = cliente_ollama.chat(
    model=MODELO_LLM, messages=[seguimiento], options={"temperature": 0, "num_predict": 60}
)
con_historial = cliente_ollama.chat(
    model=MODELO_LLM,
    messages=primera + [{"role": "assistant", "content": r1.message.content}, seguimiento],
    options={"temperature": 0, "num_predict": 60},
)
for etiqueta, r in [("SIN historial", sin_historial), ("CON historial", con_historial)]:
    texto = " ".join(r.message.content.split())
    print(f"{etiqueta}: leyó {r.prompt_eval_count:>3} tokens · ¿dice 'Camila'? "
          f"{'sí ✅' if 'camila' in texto.lower() else 'no ❌'}")
    print(f"   «{texto[:150]}»\n")
print("Mismo modelo, misma pregunta. Solo cambió lo que le ENVIAMOS: el historial va en cada llamada.")

# %% [markdown]
# ### 🔎 Profundizar: la plantilla de chat (lo que el modelo lee de verdad)
#
# El modelo solo sabe continuar texto. Entonces, ¿qué pasa con la lista de mensajes? Ollama la convierte en
# **un único texto** usando la **plantilla** (*template*) de cada modelo, con tokens especiales que marcan
# quién habla. Imprimimos la plantilla real de `gemma3:4b` y de `llama3.1:8b` (equivale a
# `ollama show gemma3:4b --template`; leerla no carga el modelo en memoria).

# %%
for modelo in [MODELO_LLM, "llama3.1:8b"]:
    if modelo not in nombres:
        print(f"(Saltamos {modelo}: no está descargado. Si quieres verlo: ollama pull {modelo})\n")
        continue
    plantilla = cliente_ollama.show(modelo).template or ""
    lineas = plantilla.splitlines()
    print(f"──── Plantilla de {modelo} ({len(lineas)} líneas; mostramos {min(12, len(lineas))}) ────")
    print("\n".join(lineas[:12]))
    print()

# %% [markdown]
# Para `gemma3` la plantilla dice: cada mensaje `system` o `user` se escribe como
# `<start_of_turn>user` + texto + `<end_of_turn>`, y al final se agrega `<start_of_turn>model` para que el
# modelo "continúe" como asistente. (Sí: `gemma3` no tiene un rol de sistema propio.) `llama3.1` usa otras
# marcas: `<|start_header_id|>system<|end_header_id|>`.
#
# **Comprobémoslo:** armamos ese texto **a mano** y se lo damos en modo `raw` (sin plantilla). Si la teoría
# es correcta, el modelo leerá **los mismos tokens** y responderá **lo mismo** que en modo chat.

# %%
mensajes_demo = [
    {"role": "system", "content": "Eres el asistente de Nébula Café. Responde breve."},
    {"role": "user", "content": "¿Cuánto cuesta el Café Aurora?"},
]
via_chat = cliente_ollama.chat(model=MODELO_LLM, messages=mensajes_demo, options={"temperature": 0, "num_predict": 30})

texto_a_mano = "".join(f"<start_of_turn>user\n{m['content']}<end_of_turn>\n" for m in mensajes_demo)
texto_a_mano += "<start_of_turn>model\n"
via_raw = cliente_ollama.generate(
    model=MODELO_LLM, prompt=texto_a_mano, raw=True, options={"temperature": 0, "num_predict": 30}
)
print("Texto armado a mano:\n" + texto_a_mano)
print(f"Modo chat : leyó {via_chat.prompt_eval_count} tokens → {via_chat.message.content.strip()[:80]}")
print(f"Modo raw  : leyó {via_raw.prompt_eval_count} tokens → {via_raw.response.strip()[:80]}")
if MODELO_LLM.startswith("gemma3"):
    iguales = via_chat.prompt_eval_count == via_raw.prompt_eval_count
    print("\n¿Mismos tokens?", "sí ✅: la 'magia' del chat es solo esta plantilla." if iguales else "no (¿cambió la plantilla?)")
else:
    print("\n(Este texto a mano sigue la plantilla de gemma3; con otro MODELO_LLM no tiene por qué coincidir.)")

# %% [markdown]
# Es un avance: el mensaje de sistema puede reducir las invenciones (aunque no siempre lo logra con modelos
# pequeños). Pero fíjate en el problema de fondo: **aunque no invente, sigue sin saber la respuesta**.
#
# Para que responda bien necesita **la información** delante. Eso es lo que haremos en la lección 3
# (RAG a mano). Antes, en la lección 2, veremos cuánta información cabe "delante" del modelo: los tokens
# y la ventana de contexto.

# %% [markdown]
# ## 🧪 Experimenta
#
# 1. En la celda del autocompletado de juguete, cambia las palabras iniciales de `generar` por `"nébula"` o
#    `"cada"`. ¿Se queda dando vueltas en bucles? ¿Por qué crees que pasa?
# 2. En la celda de temperatura, prueba con `0.7` y con `2.0`. ¿A partir de qué valor las frases se vuelven
#    raras o sin sentido?
# 3. Pregunta al modelo (sin contexto) "¿Cuántos días de vacaciones tienen los empleados de Nébula Café?".
#    La respuesta real (politicas_empleados.md) es **15 días hábiles al año**. ¿Acierta o inventa?
# 4. En la celda del mensaje de sistema, quita la frase "No inventes datos." y vuelve a ejecutar. ¿Cambia algo?
# 5. En la celda del entrenamiento, cambia `tasa = 0.005` por `0.05` y luego por `0.0005`. ¿Qué pasa con la
#    curva del error en los primeros pasos? (Muy grande: se pasa de largo; muy chica: aprende lentísimo.)
# 6. En la celda de softmax, cambia el logit de "azul" de `-1.0` a `1.5`. ¿Cuánto sube su probabilidad con T = 1?
# 7. En la tabla de `seed`, cambia `42` por `7`. ¿Sale otra frase? ¿Sigue siendo siempre la misma en los 5 intentos?

# %% [markdown]
# ## ✅ Autoevaluación rápida
#
# 1. Explica con tus palabras por qué un LLM puede dar una respuesta falsa con total seguridad.
# 2. ¿Qué temperatura usarías para un asistente que responde precios de la carta? ¿Y para una lluvia de
#    ideas de nombres? ¿Por qué?
# 3. Si un mensaje de sistema le prohíbe inventar, ¿ya tenemos un asistente útil para Nébula Café?
# 4. Cuando le pegas un documento a `gemma3:4b`, ¿se entrena con él?
# 5. Con `temperature 1.2` y `seed 42` obtienes 5 veces la misma frase. ¿Por qué no es "creatividad cero"?
#
# <details><summary>Respuestas (ábrelas después de pensar)</summary>
#
# 1. Porque su trabajo es predecir el siguiente token más probable según lo que aprendió, no consultar
#    hechos. Si no conoce el dato, igual produce un texto que *suena* probable: una alucinación.
# 2. Precios: temperatura baja (0 a 0,2), para respuestas estables y sin "creatividad". Ideas: más alta
#    (0,8 a 1,3), para obtener variedad.
# 3. No. Como mucho dirá "No tengo esa información". Para responder bien necesita que le demos el documento
#    con el dato (el menú dice $3.900): eso es justamente RAG.
# 4. No. Eso es inferencia: usa sus perillas congeladas para leer el documento y responder. Ningún peso
#    cambia; en la siguiente llamada el documento ya no está.
# 5. Porque el sorteo sigue usando temperatura alta (puede elegir candidatos poco probables); la seed solo
#    fija el "dado", así que el resultado de ese sorteo se repite.
# </details>
