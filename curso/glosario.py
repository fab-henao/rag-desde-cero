"""Comando `curso glosario`: el diccionario del curso, del nivel más básico al más avanzado.

    uv run curso glosario              -> lista todos los términos por nivel
    uv run curso glosario coseno       -> explicación en 4 niveles + código + relacionados
    uv run curso glosario "top k"      -> busca por id, nombre o alias (sin tildes ni mayúsculas)
"""
import difflib
import json
import unicodedata

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from comun.config import DIR_DATOS

ARCHIVO_GLOSARIO = DIR_DATOS / "glosario.json"

NOMBRES_NIVEL = {
    0: "Preparación del laboratorio",
    1: "Fundamentos: LLMs, tokens y por qué existe RAG",
    2: "Embeddings: el significado convertido en números",
    3: "Búsqueda semántica y bases de datos vectoriales",
    4: "Tu primer RAG: chunking y pipeline completo",
    5: "RAG avanzado: medir y mejorar",
    6: "Proyecto final",
}
NOMBRES_ESTACION = {
    "inicio": "Inicio (panel de control)",
    "texto-vector": "Texto → Vector",
    "similitud": "Similitud",
    "mapa": "Mapa",
    "trocear": "Trocear",
    "rag": "RAG",
    "comparar-modelos": "Comparar modelos y dimensiones",
    "qdrant": "Qdrant",
    "progreso": "Progreso",
}

console = Console()


def normalizar_texto(texto: str) -> str:
    """Minúsculas, sin tildes y con guiones/espacios unificados: 'Similitud Coseno' == 'similitud-coseno'."""
    texto = unicodedata.normalize("NFD", texto.lower().strip())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return " ".join(texto.replace("-", " ").replace("_", " ").split())


def cargar() -> list[dict]:
    if not ARCHIVO_GLOSARIO.exists():
        raise SystemExit(f"No encuentro el glosario en {ARCHIVO_GLOSARIO}")
    return json.loads(ARCHIVO_GLOSARIO.read_text(encoding="utf-8"))["terminos"]


def _claves(t: dict) -> list[str]:
    return [normalizar_texto(x) for x in [t["id"], t["termino"], *t.get("alias", [])]]


def buscar_termino(consulta: str, terminos: list[dict]) -> tuple[dict | None, list[dict]]:
    """Devuelve (término encontrado o None, sugerencias parecidas)."""
    q = normalizar_texto(consulta)
    for t in terminos:  # 1) coincidencia exacta con id, nombre o alias
        if q in _claves(t):
            return t, []
    parciales = [t for t in terminos if any(q in k or (len(k) > 3 and k in q) for k in _claves(t))]
    if len(parciales) == 1:  # 2) una única coincidencia parcial: es esa
        return parciales[0], []
    # 3) sugerencias: parciales + parecidos por escritura (errores de tipeo)
    indice = {k: t for t in terminos for k in _claves(t)}
    parecidas = difflib.get_close_matches(q, list(indice), n=6, cutoff=0.6)
    sugerencias: list[dict] = []
    for t in parciales + [indice[k] for k in parecidas]:
        if t not in sugerencias:
            sugerencias.append(t)
    return None, sugerencias[:8]


def listar(terminos: list[dict]) -> None:
    console.print(Panel(
        f"[bold]Glosario del curso[/] · {len(terminos)} términos, del más básico al más avanzado.\n"
        "Consulta uno con: [bold]uv run curso glosario <término>[/]  (por ejemplo: coseno, top-k, hnsw)",
        border_style="cyan"))
    for nivel in sorted({t["nivel"] for t in terminos}):
        tabla = Table(title=f"Nivel {nivel} · {NOMBRES_NIVEL.get(nivel, '')}", title_style="bold cyan",
                      expand=True, show_lines=False)
        del_nivel = sorted((t for t in terminos if t["nivel"] == nivel), key=lambda t: t["termino"].lower())
        ancho_id = max(len(t["id"]) for t in del_nivel)
        tabla.add_column("id", style="bold", no_wrap=True, min_width=ancho_id)
        tabla.add_column("Término", ratio=2)
        tabla.add_column("Categoría", style="dim", no_wrap=True, min_width=15)
        tabla.add_column("En una frase", ratio=5)
        for t in del_nivel:
            tabla.add_row(t["id"], t["termino"], t["categoria"], t["frase"])
        console.print(tabla)


def mostrar(t: dict, terminos: list[dict]) -> None:
    por_id = {x["id"]: x for x in terminos}
    estacion = NOMBRES_ESTACION.get(t.get("estacion") or "", None)
    cabecera = Text.assemble(
        (t["termino"], "bold cyan"), "\n",
        (f"Nivel {t['nivel']} · {t['categoria']}", "dim"),
        (f" · estación del laboratorio: {estacion}" if estacion else "", "dim"),
        ("\nTambién se dice: " + ", ".join(t.get("alias", [])), "dim") if t.get("alias") else "",
    )
    console.print(Panel(cabecera, border_style="cyan"))
    console.print(Panel(t["frase"], title="1 · En una frase", title_align="left", border_style="green"))
    console.print(Panel(t["analogia"], title="2 · Analogía", title_align="left", border_style="yellow"))
    console.print(Panel(t["de_donde_sale"], title="3 · ¿De dónde sale?", title_align="left", border_style="magenta"))
    console.print(Panel(Markdown(t["profundizar"]), title="4 · Profundizar", title_align="left", border_style="blue"))
    console.print(Panel(Syntax(t["codigo"], "python", theme="monokai", line_numbers=False, word_wrap=True),
                        title="Pruébalo en Python (desde la carpeta del proyecto)", title_align="left",
                        border_style="blue"))
    extra = [Text.assemble(("Errores comunes: ", "bold red"), t["errores_comunes"])]
    if t.get("ejemplo_visual"):
        prefijo = f"En el laboratorio ({estacion}): " if estacion else "En el laboratorio: "
        extra.append(Text.assemble((prefijo, "bold green"), t["ejemplo_visual"]))
    console.print(Panel(Group(*extra), border_style="dim"))
    relacionados = [por_id[r] for r in t.get("relacionados", []) if r in por_id]
    if relacionados:
        tabla = Table(title="Términos relacionados", title_justify="left", expand=True)
        tabla.add_column("Consulta con", style="bold", no_wrap=True)
        tabla.add_column("Término", no_wrap=True)
        tabla.add_column("En una frase")
        for r in relacionados:
            tabla.add_row(f"curso glosario {r['id']}", r["termino"], r["frase"])
        console.print(tabla)


def cmd_glosario(args) -> None:
    termino = getattr(args, "termino", None)
    if isinstance(termino, (list, tuple)):
        termino = " ".join(termino)
    terminos = cargar()
    if not termino:
        listar(terminos)
        return
    encontrado, sugerencias = buscar_termino(termino, terminos)
    if encontrado:
        mostrar(encontrado, terminos)
        return
    console.print(f"[yellow]No encontré «{termino}» en el glosario.[/]")
    if sugerencias:
        console.print("¿Quisiste decir alguno de estos?")
        for t in sugerencias:
            console.print(f"  • [bold]{t['id']}[/] — {t['termino']}")
    console.print("Lista completa: [bold]uv run curso glosario[/]")
