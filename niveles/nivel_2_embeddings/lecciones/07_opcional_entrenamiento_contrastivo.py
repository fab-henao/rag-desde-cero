# %% [markdown]
# # Lección 7 (🔎 opcional) · Así aprende un modelo de embeddings: entrenamiento contrastivo
#
# **Objetivo:** abrir la "caja negra" del entrenamiento con un modelo de juguete en 2D que entrenas tú
# en segundos. Verás con tus ojos la idea del README: **el modelo aprendió con pares que deben quedar
# cerca; "similar" significa lo que vio como similar en el entrenamiento.**
#
# **Tiempo estimado:** 20 minutos. **Es opcional:** no entra en el camino principal ni en el examen
# obligatorio, pero responde la pregunta "¿y cómo sabe el modelo qué es parecido?".
#
# **Qué necesitas encendido:** nada (solo numpy y matplotlib).
#
# ## La idea en 4 frases
#
# 1. Se juntan **pares positivos**: textos que deben quedar cerca (pregunta y su respuesta, frase y su traducción).
# 2. En cada lote, los demás textos hacen de **negativos**: deben quedar lejos.
# 3. Una **pérdida** (un número que mide "qué tan mal lo está haciendo") llamada **InfoNCE** castiga
#    cuando el positivo no es el más parecido entre todos los candidatos.
# 4. El entrenamiento mueve los pesos del modelo, un poquito cada vez, en la dirección que **baja** la
#    pérdida (descenso de gradiente). Millones de pares después, el mapa de significados está listo.

# %%
import matplotlib.pyplot as plt
import numpy as np

from comun.config import DIR_SALIDAS

DIR_SALIDAS.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. El modelo de juguete
#
# - 12 palabras en 6 **pares de sinónimos**: perro/can, gato/minino, café/espresso, té/infusión,
#   wifi/internet, precio/costo.
# - Cada palabra entra como 10 números (sus "rasgos"); los sinónimos tienen rasgos algo parecidos, pero con ruido.
# - El "modelo" es una matriz de pesos `W` (2 × 11) que convierte esos rasgos en un **vector 2D de largo 1**:
#   un punto sobre un círculo, para poder dibujarlo. `bge-m3` hace lo mismo con 568 millones de pesos
#   y 1024 dimensiones.

# %%
PALABRAS = ["perro", "can", "gato", "minino", "café", "espresso", "té", "infusión", "wifi", "internet", "precio", "costo"]
POSITIVO = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])  # índice del sinónimo de cada palabra

rng = np.random.default_rng(42)  # semilla fija: tú y yo vemos lo mismo (lección 1, §9)
base = rng.normal(size=(6, 10))
RASGOS = np.repeat(base, 2, axis=0) + rng.normal(scale=1.2, size=(12, 10))
RASGOS = np.hstack([RASGOS, np.ones((12, 1))])  # +1 columna fija = "sesgo" del modelo
W_INICIAL = np.hstack([rng.normal(scale=0.5, size=(2, 10)), np.zeros((2, 1))])


def codificar(W: np.ndarray) -> np.ndarray:
    """El 'modelo': rasgos -> vector 2D normalizado (un punto en el círculo)."""
    z = RASGOS @ W.T
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def perdida_infonce(W: np.ndarray, temperatura: float) -> float:
    """Para cada palabra: ¿su sinónimo es el más parecido entre las otras 11? (0 = perfecto)."""
    z = codificar(W)
    s = z @ z.T / temperatura
    np.fill_diagonal(s, -np.inf)                        # una palabra no compite consigo misma
    maximo = s.max(axis=1, keepdims=True)
    log_suma = np.log(np.exp(s - maximo).sum(axis=1)) + maximo[:, 0]
    return float(np.mean(log_suma - s[np.arange(12), POSITIVO]))


def perdida_solo_positivos(W: np.ndarray, temperatura: float) -> float:
    """Versión SIN negativos: solo premia que cada sinónimo quede cerca (−1 = perfecto)."""
    z = codificar(W)
    return float(-np.mean(np.sum(z * z[POSITIVO], axis=1)))


def gradiente(perdida, W: np.ndarray, temperatura: float, h: float = 1e-5) -> np.ndarray:
    """Cuánto sube la pérdida si muevo cada peso un poquito (diferencias finitas, sin cálculo)."""
    g = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        mas, menos = W.copy(), W.copy()
        mas[idx] += h
        menos[idx] -= h
        g[idx] = (perdida(mas, temperatura) - perdida(menos, temperatura)) / (2 * h)
    return g


def medir(W: np.ndarray) -> dict:
    z = codificar(W)
    s = z @ z.T
    np.fill_diagonal(s, -np.inf)
    no_positivo = ~np.eye(12, dtype=bool)
    no_positivo[np.arange(12), POSITIVO] = False
    return {
        "aciertos": float(np.mean(np.argmax(s, axis=1) == POSITIVO)),     # ¿el más cercano es su sinónimo?
        "cos_sinonimos": float(np.mean(np.sum(z * z[POSITIVO], axis=1))),
        "cos_negativos": float(np.mean((z @ z.T)[no_positivo])),
    }


print("Antes de entrenar:", {k: round(v, 3) for k, v in medir(W_INICIAL).items()})

# %% [markdown]
# ## 2. Entrenar 200 pasos con InfoNCE (temperatura 0,05) y sacar 4 fotos
#
# Si haces esto → entrenas → pasa esto → los sinónimos se juntan y los grupos se separan.
# Fotos en los pasos 0, 20, 100 y 200.

# %%
def entrenar(perdida, temperatura: float, tasa: float, pasos: int = 200, fotos=(0, 20, 100, 200)):
    W = W_INICIAL.copy()
    instantaneas = {}
    for paso in range(pasos + 1):
        if paso in fotos:
            instantaneas[paso] = (codificar(W), perdida(W, temperatura), medir(W))
        W = W - tasa * gradiente(perdida, W, temperatura)
    return W, instantaneas


W_baja, fotos_baja = entrenar(perdida_infonce, temperatura=0.05, tasa=0.02)

colores = plt.cm.tab10(np.repeat(np.arange(6), 2))
fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
for ax, (paso, (z, valor, m)) in zip(axes, fotos_baja.items()):
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls="--", color="gray"))
    ax.scatter(z[:, 0], z[:, 1], c=colores, s=60)
    for k, palabra in enumerate(PALABRAS):
        ax.annotate(palabra, z[k], fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"paso {paso} · pérdida {valor:.2f}\naciertos {m['aciertos']:.0%}")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("Entrenamiento contrastivo en 2D (mismo color = sinónimos)")
plt.savefig(DIR_SALIDAS / "n2_07_entrenamiento.png", dpi=110, bbox_inches="tight")
plt.show()
for paso, (_, valor, m) in fotos_baja.items():
    print(f"paso {paso:3d}: pérdida {valor:5.2f} | aciertos {m['aciertos']:4.0%} | "
          f"coseno sinónimos {m['cos_sinonimos']:.3f} | coseno no sinónimos {m['cos_negativos']:+.3f}")

# %% [markdown]
# ## 3. La temperatura: ¿a qué negativos les presta atención?
#
# InfoNCE divide los cosenos por una **temperatura** antes de comparar. Con temperatura **baja**
# (0,05), una pequeña diferencia de coseno se vuelve enorme: el castigo se concentra en los negativos
# **más cercanos** (los "difíciles"). Con temperatura **alta** (1), todos los negativos pesan parecido.
# Entrenamos lo mismo con temperatura 1 y comparamos.

# %%
W_alta, fotos_alta = entrenar(perdida_infonce, temperatura=1.0, tasa=0.3)
for nombre, fotos in [("temperatura 0,05", fotos_baja), ("temperatura 1", fotos_alta)]:
    m = fotos[200][2]
    print(f"{nombre:17s} paso 200 -> aciertos {m['aciertos']:.0%} | sinónimos {m['cos_sinonimos']:.3f} | "
          f"no sinónimos (promedio) {m['cos_negativos']:+.3f}")
print("\nCon temperatura 1 los grupos se reparten parejo por todo el círculo (promedio cerca de −0,2, que es")
print("lo que da un reparto uniforme de 6 grupos). Con 0,05 el modelo solo empuja a los vecinos que")
print("estorban y deja tranquilos a los lejanos (promedio cerca de 0). Los modelos reales usan temperaturas")
print("bajas (≈ 0,01-0,05) y además buscan NEGATIVOS DIFÍCILES a propósito: textos parecidos pero que NO")
print("responden la pregunta. Así aprenden los matices.")

# %% [markdown]
# ## 4. ¿Y si no hay negativos? El atajo del colapso
#
# Si solo premiamos que los sinónimos queden cerca (sin negativos), hay una "solución" tramposa:
# **poner todas las palabras en el mismo punto**. Todos los sinónimos quedan pegados... y el mapa
# no sirve para nada. Comprobémoslo midiendo la pérdida de esa solución tramposa.

# %%
W_pos, fotos_pos = entrenar(perdida_solo_positivos, temperatura=1.0, tasa=0.3)
W_colapso = np.zeros_like(W_INICIAL)
W_colapso[:, -1] = [1.0, 0.0]  # el modelo ignora los rasgos: TODO va al punto (1, 0)
m_col = medir(W_colapso)
print(f"Entrenado SIN negativos   : pérdida {perdida_solo_positivos(W_pos, 1):.4f} | "
      f"no sinónimos {fotos_pos[200][2]['cos_negativos']:+.3f} (nada los separó)")
print(f"Todo en un mismo punto    : pérdida {perdida_solo_positivos(W_colapso, 1):.4f} | "
      f"no sinónimos {m_col['cos_negativos']:+.3f}  <- ¡la mejor pérdida posible!")
print(f"Ese mismo colapso con InfoNCE: pérdida {perdida_infonce(W_colapso, 0.05):.2f} (pésima) "
      f"frente a {perdida_infonce(W_baja, 0.05):.2f} del modelo bien entrenado.")
print("\nSin negativos, colapsar es 'perfecto' para la pérdida. Un modelo grande, con millones de pesos,")
print("encuentra ese atajo y todo termina en un punto. Los negativos son los que obligan a SEPARAR.")

# %% [markdown]
# ## 5. Qué te llevas de esto
#
# - "Parecido" no es una verdad universal: es **lo que los pares de entrenamiento enseñaron** como parecido.
#   Si el modelo vio millones de pares pregunta→respuesta, acerca preguntas a sus respuestas; si nunca vio
#   "palta/aguacate" como pares, no tiene por qué acercarlos (lección 5).
# - La negación falla porque en los pares de entrenamiento "no me gusta X" y "me gusta X" casi nunca
#   aparecen como negativos difíciles.
# - Este es el método de modelos como Sentence-BERT (2019), E5 y bge-m3 (2024), con muchísimos más datos.
#
# ## 🧪 Experimenta
#
# 1. Cambia `scale=1.2` por `scale=3.0` (sinónimos con rasgos más distintos). ¿Llega igual al 100 % de aciertos?
# 2. Junta "perro" con "gato" como pares positivos (cambia `POSITIVO`). ¿Qué grupos se forman?
# 3. Entrena con temperatura 0,05 y `tasa=0.3`. ¿Qué pasa? (Pista: pasos demasiado grandes.)
#
# ## ✅ Autoevaluación rápida
#
# 1. ¿Para qué sirven los negativos en el entrenamiento contrastivo?
# 2. ¿Qué es un negativo difícil?
#
# <details><summary>Respuestas</summary>
#
# 1. Para obligar al modelo a separar lo que no se parece; sin ellos, poner todo en el mismo punto es una solución "perfecta" e inútil.
# 2. Un texto muy parecido al ancla que NO es su par correcto (por ejemplo, "E-12" cuando se busca "E-47"); enseña los matices.
#
# </details>
