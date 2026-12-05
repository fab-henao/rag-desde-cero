"""Comando `curso`: tu tutor en la terminal.

    uv run curso                     -> estado + siguiente paso recomendado
    uv run curso diagnostico         -> test inicial/final para medir cuánto sabes
    uv run curso leer 1              -> teoría y lecciones del nivel 1
    uv run curso quiz 1              -> práctica con corrección inmediata
    uv run curso ejercicios 1        -> lista de ejercicios de código
    uv run curso ejercicio 1.2       -> corrige tu ejercicio 1.2
    uv run curso pista 1.2           -> te da una pista (queda registrada)
    uv run curso caso 1              -> caso práctico (crea tu plantilla de respuesta)
    uv run curso caso 1 --evaluar    -> la IA local corrige tu caso con la rúbrica
    uv run curso examen 1            -> examen del nivel (aprobar desbloquea el siguiente)
    uv run curso repaso              -> vuelve a preguntarte lo que fallaste
    uv run curso informe             -> genera un informe HTML de tu progreso
"""
import argparse
import random
import sys
import time

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from . import caso as caso_mod
from . import ejercicios as ej_mod
from . import niveles as nv_mod
from . import progreso as pg
from .preguntas import elegir_estratificado, hacer_pregunta, respuesta_correcta_texto

console = Console()


def barra(valor: float, ancho: int = 12) -> str:
    llenos = round(valor * ancho)
    color = "green" if valor >= 0.7 else "yellow" if valor >= 0.4 else "red"
    return f"[{color}]{'█' * llenos}[/][dim]{'░' * (ancho - llenos)}[/] {valor * 100:3.0f}%"


def desbloqueado(n: int, p: dict) -> bool:
    if n <= 0:
        return True
    previos = [nv for nv in nv_mod.listar() if nv["nivel"] < n]
    if not previos:
        return True
    anterior = max(previos, key=lambda d: d["nivel"])
    return any(r.get("aprobado") for r in pg.nivel(p, anterior["nivel"])["examen"])


# ---------------------------------------------------------------- estado
def cmd_estado(_args=None):
    p = pg.cargar()
    niveles = nv_mod.listar()
    tabla = Table(title="Tu progreso en RAG desde cero", title_style="bold cyan", expand=True)
    for col in ["Nivel", "Quiz", "Ejercicios", "Caso", "Examen", "Nota", ""]:
        tabla.add_column(col)
    siguiente = None
    for nv in niveles:
        datos = pg.nivel(p, nv["nivel"])
        r = nv_mod.resumen(nv, datos)
        abierto = desbloqueado(nv["nivel"], p)
        estado = "🏅 " + nv.get("insignia", "Completo") if r["completo"] else ("🔓" if abierto else "🔒")
        tabla.add_row(
            f"{nv['nivel']}. {nv['titulo']}",
            barra(r["quiz"], 6),
            f"{r['ejercicios_hechos']}/{r['ejercicios_total']}",
            "✔" if r["caso_hecho"] else ("—" if not nv.get("caso") else "·"),
            ("✔ " if r["aprobado_examen"] else "") + f"{r['examen'] * 100:.0f}%",
            barra(r["nota"], 8),
            estado,
        )
        if siguiente is None and not r["completo"]:
            siguiente = (nv, r)
    console.print(tabla)

    if p["diagnostico"]:
        primero, ultimo = p["diagnostico"][0], p["diagnostico"][-1]
        texto = f"Diagnóstico inicial: [bold]{primero['puntaje'] * 100:.0f}%[/]"
        if len(p["diagnostico"]) > 1:
            mejora = (ultimo["puntaje"] - primero["puntaje"]) * 100
            texto += f"  →  último: [bold]{ultimo['puntaje'] * 100:.0f}%[/]  ([green]{mejora:+.0f} puntos[/])"
        console.print(texto)
    if p["repaso"]:
        console.print(f"Tienes [bold]{len(p['repaso'])}[/] pregunta(s) pendientes de repaso → `uv run curso repaso`")

    console.print()
    if not p["diagnostico"]:
        consejo = "Empieza midiendo tu punto de partida: [bold]uv run curso diagnostico[/]"
    elif siguiente:
        nv, r = siguiente
        n = nv["nivel"]
        if r["quiz"] == 0:
            consejo = f"Lee la teoría y haz las lecciones: [bold]uv run curso leer {n}[/], luego [bold]uv run curso quiz {n}[/]"
        elif r["ejercicios_hechos"] < r["ejercicios_total"]:
            consejo = f"Resuelve los ejercicios: [bold]uv run curso ejercicios {n}[/]"
        elif nv.get("caso") and not r["caso_hecho"]:
            consejo = f"Haz el caso práctico: [bold]uv run curso caso {n}[/]"
        else:
            consejo = f"¡Listo para el examen! [bold]uv run curso examen {n}[/]"
    else:
        consejo = "¡Terminaste el curso! Repite el diagnóstico para ver cuánto mejoraste: [bold]uv run curso diagnostico[/]"
    console.print(Panel(consejo, title="Siguiente paso", border_style="green"))


# ---------------------------------------------------------------- leer
def cmd_leer(args):
    nv = nv_mod.obtener(args.nivel)
    console.print(Markdown((nv["_dir"] / "README.md").read_text(encoding="utf-8")))
    tabla = Table(title="Lecciones (ábrelas en VS Code y ejecuta celda a celda con 'Run Cell')")
    tabla.add_column("#")
    tabla.add_column("Lección")
    tabla.add_column("Archivo", overflow="fold")
    for i, lec in enumerate(nv.get("lecciones", []), start=1):
        tabla.add_row(str(i), lec["titulo"], f"niveles/{nv['_dir'].name}/{lec['archivo']}")
    console.print(tabla)


# ---------------------------------------------------------------- quiz / examen / diagnóstico
def _ronda(preguntas: list[dict], feedback: bool) -> tuple[int, list[tuple[dict, bool]]]:
    resultados = []
    for i, q in enumerate(preguntas, start=1):
        ok = hacer_pregunta(q, i, len(preguntas), mostrar_feedback=feedback)
        resultados.append((q, ok))
    return sum(ok for _, ok in resultados), resultados


def _por_tema(resultados) -> Table:
    temas: dict[str, list[bool]] = {}
    for q, ok in resultados:
        temas.setdefault(q.get("tema", "general"), []).append(ok)
    t = Table(title="Resultado por tema")
    t.add_column("Tema")
    t.add_column("Aciertos")
    t.add_column("")
    for tema, oks in sorted(temas.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
        t.add_row(tema, f"{sum(oks)}/{len(oks)}", barra(sum(oks) / len(oks), 10))
    return t


def cmd_quiz(args):
    nv = nv_mod.obtener(args.nivel)
    pool = [q for q in nv_mod.preguntas(nv) if "quiz" in q["uso"]]
    preguntas = elegir_estratificado(pool, args.n)
    console.print(Panel(f"Quiz de práctica · Nivel {nv['nivel']}: {nv['titulo']}\n"
                        f"{len(preguntas)} preguntas con corrección inmediata. No cuenta para aprobar, pero sí para tu nota.",
                        border_style="cyan"))
    p = pg.cargar()
    aciertos, resultados = _ronda(preguntas, feedback=True)
    for q, ok in resultados:
        if not ok:
            pg.registrar_fallo(p, q["id"])
    puntaje = aciertos / len(preguntas)
    pg.nivel(p, nv["nivel"])["quiz"].append({"fecha": pg.ahora(), "puntaje": puntaje})
    pg.guardar(p)
    console.print(_por_tema(resultados))
    console.print(f"\n[bold]Resultado: {aciertos}/{len(preguntas)}[/] {barra(puntaje)}")


def cmd_examen(args):
    nv = nv_mod.obtener(args.nivel)
    p = pg.cargar()
    if not desbloqueado(nv["nivel"], p) and not args.forzar:
        console.print("[yellow]Este nivel está bloqueado: aprueba antes el examen del nivel anterior "
                      "(o usa --forzar si ya dominas el tema).[/]")
        return
    cfg = nv["examen"]
    pool = [q for q in nv_mod.preguntas(nv) if "examen" in q["uso"]]
    preguntas = elegir_estratificado(pool, cfg.get("num_preguntas", 12))
    minutos = cfg.get("minutos", 20)
    minimo = nv_mod.UMBRAL_APROBADO
    console.print(Panel(
        f"[bold]Examen · Nivel {nv['nivel']}: {nv['titulo']}[/]\n"
        f"{len(preguntas)} preguntas · tiempo sugerido {minutos} min · apruebas con {minimo * 100:.0f}%\n"
        "No verás si aciertas hasta el final. Sin apuntes: así mides lo que de verdad sabes.",
        border_style="magenta"))
    if Prompt.ask("¿Empezamos? (s/n)", choices=["s", "n"], default="s", show_choices=False) != "s":
        return
    inicio = time.time()
    aciertos, resultados = _ronda(preguntas, feedback=False)
    duracion = (time.time() - inicio) / 60
    puntaje = aciertos / len(preguntas)
    aprobado = puntaje >= minimo
    for q, ok in resultados:
        if not ok:
            pg.registrar_fallo(p, q["id"])
    pg.nivel(p, nv["nivel"])["examen"].append(
        {"fecha": pg.ahora(), "puntaje": puntaje, "aprobado": aprobado, "minutos": round(duracion, 1)}
    )
    pg.guardar(p)

    console.rule("Corrección")
    for i, (q, ok) in enumerate(resultados, start=1):
        marca = "[green]✔[/]" if ok else "[red]✘[/]"
        console.print(f"{marca} {i}. {q['pregunta'].splitlines()[0][:90]}")
        if not ok:
            console.print(f"     [dim]Correcta:[/] {respuesta_correcta_texto(q)}")
            console.print(f"     [dim]{q.get('explicacion', '')}[/]")
    console.print(_por_tema(resultados))
    tiempo = f"{duracion:.1f} min" + (" [yellow](más del tiempo sugerido)[/]" if duracion > minutos else "")
    console.print(f"\n[bold]Nota: {aciertos}/{len(preguntas)}[/] {barra(puntaje)} · {tiempo}")
    if aprobado:
        console.print(Panel(f"🎉 ¡Aprobado! Insignia: [bold]{nv.get('insignia', 'Nivel ' + str(nv['nivel']))}[/]",
                            border_style="green"))
    else:
        console.print(Panel("No aprobado todavía. Repasa los temas en rojo, usa `uv run curso repaso` "
                            "y vuelve a intentarlo (las preguntas cambian).", border_style="yellow"))


def cmd_diagnostico(_args):
    p = pg.cargar()
    todas = [q for nv in nv_mod.listar() for q in nv_mod.preguntas(nv) if "diagnostico" in q["uso"]]
    if not todas:
        console.print("[yellow]Aún no hay preguntas de diagnóstico.[/]")
        return
    todas.sort(key=lambda q: (q["_nivel"], q["id"]))  # mismas preguntas siempre: compara antes/después
    console.print(Panel(
        f"[bold]Test diagnóstico[/] · {len(todas)} preguntas de todos los niveles.\n"
        "Si no sabes, elige lo que te parezca: es normal fallar casi todo al principio.\n"
        "Repítelo al terminar el curso para ver cuánto aprendiste.", border_style="cyan"))
    aciertos, resultados = _ronda(todas, feedback=False)
    por_nivel: dict[str, list[bool]] = {}
    for q, ok in resultados:
        por_nivel.setdefault(str(q["_nivel"]), []).append(ok)
    p["diagnostico"].append({
        "fecha": pg.ahora(),
        "puntaje": aciertos / len(todas),
        "por_nivel": {k: sum(v) / len(v) for k, v in por_nivel.items()},
    })
    pg.guardar(p)
    t = Table(title="Diagnóstico por nivel")
    t.add_column("Nivel")
    t.add_column("Dominio")
    for nv in nv_mod.listar():
        oks = por_nivel.get(str(nv["nivel"]), [])
        if oks:
            t.add_row(f"{nv['nivel']}. {nv['titulo']}", barra(sum(oks) / len(oks), 10))
    console.print(t)
    console.print(f"[bold]Total: {aciertos}/{len(todas)}[/]")


def cmd_repaso(args):
    p = pg.cargar()
    banco = nv_mod.todas_las_preguntas()
    ids = [i for i in p["repaso"] if i in banco]
    if not ids:
        console.print("[green]No tienes preguntas pendientes de repaso. 👌[/]")
        return
    ids.sort(key=lambda i: -p["repaso"][i]["fallos"])
    preguntas = [banco[i] for i in ids[: args.n]]
    random.shuffle(preguntas)
    console.print(Panel(f"Repaso: {len(preguntas)} pregunta(s) que fallaste antes. "
                        "Cada una sale de la lista al acertarla 2 veces seguidas.", border_style="cyan"))
    for i, q in enumerate(preguntas, start=1):
        ok = hacer_pregunta(q, i, len(preguntas), mostrar_feedback=True)
        if ok:
            if pg.registrar_acierto_repaso(p, q["id"]):
                console.print("[green]Dominada: sale de tu lista de repaso.[/]\n")
        else:
            pg.registrar_fallo(p, q["id"])
    pg.guardar(p)
    console.print(f"Quedan {len(p['repaso'])} en repaso.")


# ---------------------------------------------------------------- ejercicios
def cmd_ejercicios(args):
    nv = nv_mod.obtener(args.nivel)
    p = pg.cargar()
    datos = pg.nivel(p, nv["nivel"])
    t = Table(title=f"Ejercicios · Nivel {nv['nivel']}")
    for c in ["ID", "Ejercicio", "Archivo para editar", "Puntos", "Estado"]:
        t.add_column(c, overflow="fold")
    for ej in nv.get("ejercicios", []):
        reg = datos["ejercicios"].get(ej["id"], {})
        estado = "[green]✔ aprobado[/]" if reg.get("aprobado") else (f"{reg.get('intentos', 0)} intento(s)" if reg else "pendiente")
        t.add_row(ej["id"], ej["titulo"], f"niveles/{nv['_dir'].name}/{ej['archivo']}", str(ej.get("puntos", 10)), estado)
    console.print(t)
    console.print("Edita el archivo, completa los TODO y corrige con: [bold]uv run curso ejercicio <ID>[/]")


def cmd_ejercicio(args):
    nv, ej = nv_mod.buscar_ejercicio(args.id)
    console.print(Panel(f"[bold]Ejercicio {ej['id']}: {ej['titulo']}[/]\n{ej.get('descripcion', '')}\n"
                        f"Archivo: niveles/{nv['_dir'].name}/{ej['solucion'] if args.solucion else ej['archivo']}",
                        border_style="cyan"))
    r = ej_mod.ejecutar(nv, ej, solucion=args.solucion)
    if r["faltan"]:
        console.print(f"[yellow]Este ejercicio necesita: {', '.join(r['faltan'])}. "
                      "Arranca Ollama y/o `docker compose up -d` y vuelve a intentarlo.[/]")
        return
    for nombre, ok, msg in r["resultados"]:
        console.print(f"{'[green]✔[/]' if ok else '[red]✘[/]'} {nombre.removeprefix('test_').replace('_', ' ')}"
                      + ("" if ok else f"\n    [dim]{msg}[/]"))
    if args.solucion or args.sin_registrar:
        return
    p = pg.cargar()
    reg = pg.nivel(p, nv["nivel"])["ejercicios"].setdefault(ej["id"], {"aprobado": False, "intentos": 0})
    reg["intentos"] += 1
    if r["aprobado"] and not reg["aprobado"]:
        reg["aprobado"] = True
        reg["fecha"] = pg.ahora()
    pg.guardar(p)
    pasan = sum(ok for _, ok, _ in r["resultados"])
    console.print(f"\n[bold]{pasan}/{len(r['resultados'])} pruebas superadas[/]")
    if r["aprobado"]:
        console.print("[bold green]🎉 ¡Ejercicio aprobado![/]")
    else:
        console.print("Sigue intentándolo. ¿Atascado? → [bold]uv run curso pista " + ej["id"] + "[/]")


def cmd_pista(args):
    nv, ej = nv_mod.buscar_ejercicio(args.id)
    pistas = ej.get("pistas", [])
    if not pistas:
        console.print("Este ejercicio no tiene pistas.")
        return
    p = pg.cargar()
    datos = pg.nivel(p, nv["nivel"])
    usadas = datos["pistas"].get(ej["id"], 0)
    if usadas < len(pistas):
        usadas += 1
        datos["pistas"][ej["id"]] = usadas
        pg.guardar(p)
    for i in range(usadas):
        console.print(Panel(Markdown(pistas[i]), title=f"Pista {i + 1}/{len(pistas)}", border_style="yellow"))


# ---------------------------------------------------------------- caso práctico
def cmd_caso(args):
    nv = nv_mod.obtener(args.nivel)
    if not nv.get("caso"):
        console.print("Este nivel no tiene caso práctico.")
        return
    caso = nv["caso"]
    ruta = caso_mod.crear_plantilla(nv)
    relativa = f"niveles/{nv['_dir'].name}/respuestas/caso.md"
    if not args.evaluar and not args.autoevaluar:
        console.print(Markdown((nv["_dir"] / caso["archivo"]).read_text(encoding="utf-8")))
        console.print(Panel(f"Escribe tu respuesta en [bold]{relativa}[/]\n"
                            f"Cuando termines: [bold]uv run curso caso {nv['nivel']} --evaluar[/] (corrige la IA local)\n"
                            f"o [bold]uv run curso caso {nv['nivel']} --autoevaluar[/] (te corriges tú con la referencia)",
                            border_style="green"))
        return
    texto = ruta.read_text(encoding="utf-8")
    if caso_mod.respuesta_vacia(texto):
        console.print(f"[yellow]Tu respuesta en {relativa} está vacía o es muy corta.[/]")
        return
    p = pg.cargar()
    if args.evaluar:
        with console.status(f"La IA local ({caso_mod.MODELO_LLM}) está corrigiendo tu caso..."):
            res = caso_mod.evaluar_con_ia(nv)
        t = Table(title="Evaluación con rúbrica (IA local)")
        for c in ["Criterio", "Puntos", "Comentario"]:
            t.add_column(c)
        for c in caso["rubrica"]:
            item = res["criterios"][c["criterio"]]
            t.add_row(c["criterio"], f"{item['puntaje']}/{c['max']}", item["comentario"])
        console.print(t)
        console.print(f"[green]Fortalezas:[/] {res['fortalezas']}")
        console.print(f"[yellow]A mejorar:[/] {res['a_mejorar']}")
        console.print("[dim]Ojo: un LLM pequeño como evaluador es útil pero no infalible (lo estudiarás en el nivel 5).[/]")
        modo = "ia"
    else:
        referencia = nv["_dir"] / caso.get("referencia", "")
        if referencia.is_file():
            console.print(Panel(Markdown(referencia.read_text(encoding="utf-8")), title="Solución de referencia"))
        total = 0
        for c in caso["rubrica"]:
            console.print(f"[bold]{c['criterio']}[/] — {c['descripcion']}")
            total += IntPrompt.ask(f"  Tu puntaje (0-{c['max']})", choices=[str(i) for i in range(c["max"] + 1)])
        res = {"puntaje": total, "max": sum(c["max"] for c in caso["rubrica"])}
        modo = "autoevaluacion"
    pg.nivel(p, nv["nivel"])["caso"] = {"fecha": pg.ahora(), "puntaje": res["puntaje"], "max": res["max"], "modo": modo}
    pg.guardar(p)
    console.print(f"\n[bold]Caso práctico: {res['puntaje']}/{res['max']}[/] {barra(res['puntaje'] / res['max'])}")


# ---------------------------------------------------------------- informe
def cmd_informe(_args):
    from .informe import generar

    ruta = generar()
    console.print(f"Informe generado: [bold]{ruta}[/] (ábrelo en el navegador)")


def cmd_validar(args):
    from .validar import main as validar

    sys.exit(validar(args.nivel, args.lecciones))


def cmd_glosario(args):
    from .glosario import cmd_glosario as glosario

    glosario(args)


def main():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(prog="curso", description="Tu tutor de RAG en la terminal")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("estado", help="Tu progreso y el siguiente paso")
    sub.add_parser("diagnostico", help="Test diagnóstico (inicio y final)")
    s = sub.add_parser("leer", help="Teoría y lecciones de un nivel"); s.add_argument("nivel", type=int)
    s = sub.add_parser("quiz", help="Quiz de práctica"); s.add_argument("nivel", type=int); s.add_argument("--n", type=int, default=8)
    s = sub.add_parser("examen", help="Examen del nivel"); s.add_argument("nivel", type=int); s.add_argument("--forzar", action="store_true")
    s = sub.add_parser("repaso", help="Repasar preguntas falladas"); s.add_argument("--n", type=int, default=10)
    s = sub.add_parser("ejercicios", help="Lista de ejercicios"); s.add_argument("nivel", type=int)
    s = sub.add_parser("ejercicio", help="Corregir un ejercicio"); s.add_argument("id"); s.add_argument("--solucion", action="store_true", help=argparse.SUPPRESS); s.add_argument("--sin-registrar", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("pista", help="Pedir una pista"); s.add_argument("id")
    s = sub.add_parser("caso", help="Caso práctico"); s.add_argument("nivel", type=int)
    s.add_argument("--evaluar", action="store_true"); s.add_argument("--autoevaluar", action="store_true")
    sub.add_parser("informe", help="Informe HTML de progreso")
    s = sub.add_parser("glosario", help="Diccionario de términos (sin argumento: lista)"); s.add_argument("termino", nargs="*", help="id, nombre o alias")
    s = sub.add_parser("validar", help=argparse.SUPPRESS); s.add_argument("nivel", type=int, nargs="?"); s.add_argument("--lecciones", action="store_true")
    args = parser.parse_args()
    comandos = {
        None: cmd_estado, "estado": cmd_estado, "diagnostico": cmd_diagnostico, "leer": cmd_leer,
        "quiz": cmd_quiz, "examen": cmd_examen, "repaso": cmd_repaso, "ejercicios": cmd_ejercicios,
        "ejercicio": cmd_ejercicio, "pista": cmd_pista, "caso": cmd_caso, "informe": cmd_informe,
        "validar": cmd_validar, "glosario": cmd_glosario,
    }
    try:
        comandos[args.cmd](args)
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Interrumpido. Lo que no terminaste no se guardó.[/]")


if __name__ == "__main__":
    main()
