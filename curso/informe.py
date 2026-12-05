"""Genera salidas/informe_progreso.html con tu evolución."""
import html

from comun.config import DIR_SALIDAS

from . import niveles as nv_mod
from . import progreso as pg


def _pct(v: float) -> str:
    return f"{v * 100:.0f}%"


def _barra(v: float) -> str:
    color = "#2e9d5b" if v >= 0.7 else "#d49a1f" if v >= 0.4 else "#c8483c"
    return f'<div class="bar"><span style="width:{v * 100:.0f}%;background:{color}"></span></div>'


def generar() -> str:
    p = pg.cargar()
    filas, historial = [], []
    for nv in nv_mod.listar():
        datos = pg.nivel(p, nv["nivel"])
        r = nv_mod.resumen(nv, datos)
        filas.append(
            f"<tr><td>{nv['nivel']}. {html.escape(nv['titulo'])}</td><td>{_barra(r['quiz'])}{_pct(r['quiz'])}</td>"
            f"<td>{r['ejercicios_hechos']}/{r['ejercicios_total']}</td><td>{_pct(r['caso']) if r['caso_hecho'] else '—'}</td>"
            f"<td>{_barra(r['examen'])}{_pct(r['examen'])}</td><td><b>{_pct(r['nota'])}</b></td>"
            f"<td>{'🏅 ' + html.escape(nv.get('insignia', '')) if r['completo'] else ''}</td></tr>"
        )
        for tipo in ("quiz", "examen"):
            for intento in datos[tipo]:
                historial.append((intento["fecha"], f"Nivel {nv['nivel']}", tipo, intento["puntaje"]))
    for d in p["diagnostico"]:
        historial.append((d["fecha"], "Todos", "diagnóstico", d["puntaje"]))
    historial.sort()
    filas_hist = "".join(
        f"<tr><td>{f.replace('T', ' ')}</td><td>{n}</td><td>{t}</td><td>{_barra(v)}{_pct(v)}</td></tr>"
        for f, n, t, v in historial
    )
    diag = ""
    if p["diagnostico"]:
        a, b = p["diagnostico"][0]["puntaje"], p["diagnostico"][-1]["puntaje"]
        diag = f"<p class='big'>Diagnóstico: {_pct(a)} → {_pct(b)} <small>({(b - a) * 100:+.0f} puntos)</small></p>"
    documento = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Mi progreso · RAG desde cero</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;color:#1d2433}}
h1{{margin-bottom:4px}} table{{border-collapse:collapse;width:100%;margin:16px 0 32px}}
td,th{{padding:8px;border-bottom:1px solid #e3e6ec;text-align:left;font-size:14px}}
.bar{{display:inline-block;width:80px;height:8px;background:#e3e6ec;border-radius:4px;margin-right:8px;vertical-align:middle}}
.bar span{{display:block;height:100%;border-radius:4px}} .big{{font-size:20px}} small{{color:#5b6475}}
</style>
<h1>Mi progreso · RAG desde cero</h1><small>Inicio: {p['inicio'].replace('T', ' ')} · Generado: {pg.ahora().replace('T', ' ')}</small>
{diag}
<h2>Niveles</h2><table><tr><th>Nivel</th><th>Quiz</th><th>Ejercicios</th><th>Caso</th><th>Examen</th><th>Nota</th><th></th></tr>{''.join(filas)}</table>
<h2>Historial de intentos</h2><table><tr><th>Fecha</th><th>Nivel</th><th>Tipo</th><th>Puntaje</th></tr>{filas_hist}</table>
<p><small>Preguntas pendientes de repaso: {len(p['repaso'])}</small></p></html>"""
    DIR_SALIDAS.mkdir(exist_ok=True)
    ruta = DIR_SALIDAS / "informe_progreso.html"
    ruta.write_text(documento, encoding="utf-8")
    return str(ruta)
