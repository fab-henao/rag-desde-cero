# %% [markdown]
# # Lección 4 · Visualizar embeddings con PCA
#
# **Objetivo:** dibujar en 2D los embeddings de 32 frases de Nébula Café (4 temas) más una consulta,
# ver cómo se agrupan por significado y medir cuánta información se pierde al aplastar 1024 dimensiones en 2.
#
# **Tiempo estimado:** 40 minutos (los bloques 🔎 Profundizar son opcionales).
#
# **Qué necesitas encendido:** Ollama con `bge-m3`.

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from comun import embed, similitud_coseno
from comun.config import DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)
try:
    embed("prueba")
except Exception as error:
    sys.exit(f"No pude calcular embeddings con Ollama ({error}). Enciéndelo y revisa `ollama list`.")
print("Ollama responde.")

# %% [markdown]
# ## 1. Las frases: 4 temas de los documentos de Nébula Café
#
# Escribimos 8 frases por tema, todas basadas en los documentos de `datos/documentos/`.
# A propósito usamos palabras distintas dentro de cada tema, para que el modelo tenga que
# agruparlas por **significado** y no por palabras repetidas.

# %%
temas = {
    "Menú y precios": [
        "El Café Aurora cuesta $3.900.",
        "El espresso vale $1.800.",
        "La leche de avena tiene un costo adicional de $400.",
        "El Eclipse es cold brew con agua tónica y piel de naranja.",
        "El Sándwich Saturno lleva pan de masa madre y queso de cabra.",
        "El desayuno se sirve de lunes a viernes hasta las 11:30.",
        "El Alfajor Lunar contiene gluten y lácteos.",
        "Un latte cuesta $3.000.",
    ],
    "Máquina Vesta 3000": [
        "La extracción del espresso debe durar entre 27 y 30 segundos.",
        "El código E-12 indica temperatura de caldera baja.",
        "Al cierre se hace un retrolavado de ambos grupos.",
        "Si la extracción dura menos de 25 segundos, muele más fino.",
        "La caldera se descalcifica una vez al mes.",
        "El agua debe estar a 93 °C.",
        "El servicio técnico es Técnica Andes.",
        "Los portafiltros se remojan los domingos durante 20 minutos.",
    ],
    "Equipo y turnos": [
        "El turno de mañana va de 7:00 a 15:00.",
        "Cada persona tiene 15 días hábiles de vacaciones al año.",
        "No se pueden tomar vacaciones entre el 15 y el 31 de diciembre.",
        "Al ingresar se entregan 3 delantales azul medianoche.",
        "Hay una bebida gratis por turno trabajado.",
        "Las propinas se reparten los lunes entre todo el equipo.",
        "La capacitación Programa Telescopio dura 3 semanas.",
        "Las licencias médicas se suben a la app Constelación.",
    ],
    "Clientes y servicios": [
        "Se admiten perros y gatos con correa.",
        "El wifi es gratuito y la clave viene en el ticket.",
        "Las reservas son solo para grupos de 6 personas o más.",
        "Por cada $1.000 de compra se acumula 1 órbita.",
        "Se acepta efectivo, tarjetas y pago con el celular.",
        "Cada primer viernes del mes hay una Noche de Estrellas.",
        "Todos los locales tienen enchufes en la barra larga.",
        "Quien trae su propio termo recibe $200 de descuento.",
    ],
}
frases = [f for lista in temas.values() for f in lista]
etiquetas = [tema for tema, lista in temas.items() for _ in lista]
consulta = "¿Cuánto vale un capuccino?"

vectores = embed(frases + [consulta])
print("Matriz de embeddings:", vectores.shape, "->", len(frases), "frases + 1 consulta, 1024 dimensiones cada una")

# %% [markdown]
# ## 2. PCA: la sombra de 1024 dimensiones en 2
#
# PCA busca las direcciones en las que los puntos están más "desparramados" y proyecta todo sobre
# las 2 primeras, como la sombra de un objeto sobre la pared. Entrenamos PCA **solo con las frases**
# y después proyectamos también la consulta.

# %%
pca = PCA(n_components=2, random_state=0)
puntos_2d = pca.fit_transform(vectores[:-1])
consulta_2d = pca.transform(vectores[-1:])[0]

varianza = pca.explained_variance_ratio_
print(f"Componente 1 explica {varianza[0] * 100:.1f} % de la variación")
print(f"Componente 2 explica {varianza[1] * 100:.1f} % de la variación")
print(f"En total, el dibujo conserva {varianza.sum() * 100:.1f} % de la información... ¡y pierde el resto!")

# %%
colores = {"Menú y precios": "tab:orange", "Máquina Vesta 3000": "tab:red",
           "Equipo y turnos": "tab:blue", "Clientes y servicios": "tab:green"}
fig, ax = plt.subplots(figsize=(10, 7.5))
for tema, color in colores.items():
    idx = [i for i, e in enumerate(etiquetas) if e == tema]
    ax.scatter(puntos_2d[idx, 0], puntos_2d[idx, 1], c=color, label=tema, s=60, alpha=0.8)
    for i in idx:
        ax.annotate(frases[i][:26], puntos_2d[i], fontsize=6.5, alpha=0.75, xytext=(3, 3), textcoords="offset points")
ax.scatter(*consulta_2d, marker="*", s=400, c="black", label=f"Consulta: {consulta}")
ax.legend(loc="best", fontsize=8)
ax.set_title(f"Embeddings de bge-m3 proyectados con PCA (se conserva {varianza.sum() * 100:.0f} % de la información)")
ax.set_xlabel("componente principal 1")
ax.set_ylabel("componente principal 2")
ax.grid(alpha=0.3)
plt.savefig(DIR_SALIDAS / "n2_04_pca.png", dpi=110, bbox_inches="tight")
plt.show()
print("Gráfico guardado en salidas/n2_04_pca.png")

# %% [markdown]
# ## 3. ¿Se agrupan por tema?
#
# Una forma numérica de comprobarlo (sin depender del dibujo): para cada tema calculamos la
# similitud promedio **dentro** del tema y la comparamos con la similitud promedio **con otros temas**.
# Esto se calcula en las 1024 dimensiones reales.

# %%
V = vectores[:-1] / np.linalg.norm(vectores[:-1], axis=1, keepdims=True)
S = V @ V.T
etiquetas_np = np.array(etiquetas)
for tema in temas:
    dentro = etiquetas_np == tema
    bloque = S[np.ix_(dentro, dentro)]
    promedio_dentro = (bloque.sum() - np.trace(bloque)) / (dentro.sum() * (dentro.sum() - 1))
    promedio_fuera = S[np.ix_(dentro, ~dentro)].mean()
    print(f"{tema:22s} similitud dentro = {promedio_dentro:.3f} | con otros temas = {promedio_fuera:.3f}")
print()
print("Si 'dentro' es mayor que 'con otros temas', el modelo agrupa por significado. ¡Eso es un mapa de significados!")

# %% [markdown]
# ## 4. Lo que el dibujo esconde: 2D vs. 1024D
#
# Vamos a buscar las 3 frases más parecidas a la consulta de dos maneras:
# con los vectores reales (1024D) y con los puntos del dibujo (2D). Si no coinciden,
# es porque la "sombra" deformó las distancias.

# %%
def top3(consulta_vec, matriz):
    sims = [similitud_coseno(consulta_vec, fila) for fila in matriz]
    orden = np.argsort(sims)[::-1][:3]
    return [(frases[i], sims[i]) for i in orden]


print(f"Consulta: {consulta}\n")
print("Top 3 en 1024 dimensiones (lo que haría un buscador de verdad):")
for frase, s in top3(vectores[-1], vectores[:-1]):
    print(f"  {s:.3f}  {frase}")

centro = puntos_2d.mean(axis=0)  # en 2D medimos el coseno respecto al centro de la nube
print("\nTop 3 en el dibujo 2D:")
for frase, s in top3(consulta_2d - centro, puntos_2d - centro):
    print(f"  {s:.3f}  {frase}")

i, j = frases.index("El Café Aurora cuesta $3.900."), frases.index("El agua debe estar a 93 °C.")
d_real = np.linalg.norm(vectores[i] - vectores[j])  # los mismos vectores con los que se entrenó PCA
d_2d = np.linalg.norm(puntos_2d[i] - puntos_2d[j])
print(f"\nDistancia real (1024D) entre «{frases[i]}» y «{frases[j]}»: {d_real:.3f}")
print(f"Distancia en el dibujo (2D): {d_2d:.3f}  <- la sombra siempre acerca o deja igual, nunca aleja")

# %% [markdown]
# **Conclusión:** PCA es genial para **explorar** (ver grupos, detectar frases fuera de lugar),
# pero las decisiones (qué trozo es el más parecido) siempre se toman con los vectores completos.
#
# ## 🔎 Profundizar (opcional) 1: PCA frente a t-SNE
#
# **PCA** (Karl Pearson, 1901) es **lineal**: una sombra. Siempre da el mismo dibujo y conserva lo
# "grande" (las direcciones de más variación). **t-SNE** (van der Maaten y Hinton, 2008) hace otra cosa:
# intenta que cada punto conserve a sus **vecinos cercanos**, aunque para eso deforme las distancias
# lejanas. Tiene un parámetro, la `perplexity` ("¿a cuántos vecinos miro?"), y cambia con la semilla.
# **UMAP** (2018) es parecido a t-SNE y más rápido. El mapa del laboratorio (estación *mapa*) y el
# panel de Qdrant también son **proyecciones**: ayudan a intuir, nunca a medir.
#
# Medimos qué porcentaje de los **5 vecinos reales** (en 1024D) de cada frase siguen entre sus 5 vecinos
# en el dibujo 2D.

# %%
from sklearn.manifold import TSNE


def vecinos_top5(matriz, usar_coseno: bool) -> np.ndarray:
    if usar_coseno:
        m = matriz / np.linalg.norm(matriz, axis=1, keepdims=True)
        sim = m @ m.T
    else:  # en 2D usamos distancia euclidiana (lo que ve el ojo)
        sim = -np.linalg.norm(matriz[:, None, :] - matriz[None, :, :], axis=2)
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1)[:, :5]


reales = vecinos_top5(vectores[:-1], usar_coseno=True)
proyecciones = {"PCA": puntos_2d}
for perplexity in (5, 30):
    proyecciones[f"t-SNE (perplexity {perplexity})"] = TSNE(
        n_components=2, perplexity=perplexity, random_state=42, init="pca").fit_transform(vectores[:-1])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (nombre_p, pts) in zip(axes, proyecciones.items()):
    en_2d = vecinos_top5(pts, usar_coseno=False)
    conservado = np.mean([len(set(reales[k]) & set(en_2d[k])) / 5 for k in range(len(frases))])
    print(f"{nombre_p:24s} conserva el {conservado * 100:4.1f} % de los 5 vecinos reales de cada frase")
    for tema, color in colores.items():
        idx = [i for i, e in enumerate(etiquetas) if e == tema]
        ax.scatter(pts[idx, 0], pts[idx, 1], c=color, s=35, label=tema)
    ax.set_title(f"{nombre_p}: {conservado * 100:.0f} % de vecinos")
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].legend(fontsize=7)
plt.savefig(DIR_SALIDAS / "n2_04_pca_vs_tsne.png", dpi=110, bbox_inches="tight")
plt.show()

# Un par que en el dibujo PCA se ve pegado pero cuyo coseno real es bajo
d2 = np.linalg.norm(puntos_2d[:, None, :] - puntos_2d[None, :, :], axis=2)
cos_real = S
np.fill_diagonal(d2, np.inf)
candidatos = [(d2[i, j], cos_real[i, j], i, j) for i in range(len(frases)) for j in range(i + 1, len(frases))]
cercanos_2d = sorted(candidatos)[:40]                 # los 40 pares más pegados en el dibujo
_, c_engano, i_e, j_e = min(cercanos_2d, key=lambda t: t[1])  # de ellos, el de coseno real más bajo
print(f"\nEngaño del dibujo: «{frases[i_e]}» y «{frases[j_e]}»")
print(f"  están entre los pares más pegados en PCA, pero su coseno real es solo {c_engano:.3f}")
print(f"  (la mediana de todos los pares es {np.median([c for _, c, _, _ in candidatos]):.3f}).")

# %% [markdown]
# ## 🔎 Profundizar (opcional) 2: ¿cuántas dimensiones se usan de verdad?
#
# Si hacemos PCA con **todas** las componentes posibles, cada una explica un poco de la variación.
# La **varianza explicada acumulada** dice cuánta información guardas si te quedas con las primeras *k*.
# Si unas pocas decenas de componentes ya explican casi todo, los datos "viven" en un espacio mucho más
# chico que 1024: es la **dimensión efectiva**. Por eso comprimir vectores (menos dimensiones o menos
# bytes por número, niveles 3 y 6) funciona sin perder tanto.

# %%
from comun import cargar_documentos

oraciones_pca = []
for doc in cargar_documentos():
    for linea in doc["texto"].replace(". ", ".\n").splitlines():
        linea = linea.strip(" -*#")
        if len(linea) > 30:
            oraciones_pca.append(linea)
Vp = embed(oraciones_pca)
pca_total = PCA().fit(Vp)
acumulada = np.cumsum(pca_total.explained_variance_ratio_)
print(f"{len(oraciones_pca)} frases de Nébula (como máximo hay {len(acumulada)} componentes con ese número de frases):")
for meta in (0.5, 0.8, 0.95):
    k_meta = int(np.searchsorted(acumulada, meta) + 1)
    print(f"  para explicar el {meta * 100:.0f} % de la variación bastan {k_meta} componentes (de 1024 dimensiones)")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(acumulada) + 1), acumulada * 100, lw=2)
for meta in (50, 80, 95):
    ax.axhline(meta, color="gray", ls="--", lw=0.8)
ax.set_xlabel("número de componentes principales")
ax.set_ylabel("% de variación explicada (acumulada)")
ax.set_title("Dimensión efectiva: pocas componentes explican mucho")
ax.grid(alpha=0.3)
plt.savefig(DIR_SALIDAS / "n2_04_varianza_acumulada.png", dpi=110, bbox_inches="tight")
plt.show()
print("Cómo leerlo con honestidad: con N frases no puede haber más de N componentes, así que aquí el techo")
print("es el número de frases, no 1024. Lo interesante es el comienzo de la curva: la mitad de la variación")
print("cabe en unas pocas decenas de direcciones. Con miles de textos la curva se estira, y por eso medir")
print("(no suponer) es la única forma de saber cuánto se puede comprimir sin perder búsquedas.")

# %% [markdown]
#
# ## 🧪 Experimenta
#
# 1. Cambia la consulta por "Se me rompió la cafetera" o "¿Puedo llevar a mi gato?". ¿Cae cerca del grupo que esperas?
# 2. Agrega un quinto tema con 8 frases de `sostenibilidad.md` (origen del café, vasos, residuos). ¿Forma su propio grupo?
# 3. Usa `PCA(n_components=3)` e imprime `explained_variance_ratio_.sum()`. ¿Cuánto sube la información conservada?
# 4. Mueve una frase a un tema equivocado (por ejemplo, "El servicio técnico es Técnica Andes." a Menú). ¿Dónde aparece en el dibujo?
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Qué hace PCA en una frase?
# 2. Si en el dibujo dos puntos se ven pegados, ¿podemos afirmar que las frases son casi iguales?
# 3. ¿Para qué SÍ sirve el dibujo?
#
# <details><summary>Respuestas</summary>
#
# 1. Proyecta los vectores sobre las pocas direcciones (aquí 2) donde los datos varían más, como una sombra.
# 2. No: la proyección pierde información y puede juntar puntos que en 1024D están lejos. Hay que comprobarlo con el coseno real.
# 3. Para explorar: ver si los textos se agrupan por tema, detectar frases raras o mal clasificadas y explicar la idea de "mapa de significados".
#
# </details>
