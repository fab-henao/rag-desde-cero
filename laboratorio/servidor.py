"""Servidor del Laboratorio RAG.

Arranque:
    uv run laboratorio                     (o)   uv run python -m laboratorio.servidor

Variables de entorno:
    LAB_PUERTO=8000          puerto (por defecto 8000)
    LAB_NO_NAVEGADOR=1       no abrir el navegador al arrancar

Autodescubrimiento: cada archivo laboratorio/api/<nombre>.py que defina `router = APIRouter()`
se incluye solo bajo el prefijo /api. Los archivos que empiezan por "_" se ignoran.
"""
from __future__ import annotations

import importlib
import logging
import os
import pkgutil
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from laboratorio.compartido import ErrorLab, calentar_modelos, precargar_tokenizer

DIR_LAB = Path(__file__).resolve().parent
DIR_STATIC = DIR_LAB / "static"
DIR_API = DIR_LAB / "api"

log = logging.getLogger("laboratorio")

for _flujo in (sys.stdout, sys.stderr):  # que los símbolos ✔ ✖ → no rompan consolas cp1252
    try:
        _flujo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _descubrir_routers(app: FastAPI) -> None:
    cargados, fallidos = [], []
    for info in sorted(pkgutil.iter_modules([str(DIR_API)]), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        nombre = f"laboratorio.api.{info.name}"
        try:
            modulo = importlib.import_module(nombre)
            router = getattr(modulo, "router", None)
            if isinstance(router, APIRouter):
                app.include_router(router, prefix="/api")
                cargados.append(info.name)
            else:
                fallidos.append({"modulo": info.name, "error": "no define `router = APIRouter()`"})
        except Exception as exc:  # noqa: BLE001 - un router roto no debe tumbar el laboratorio
            fallidos.append({"modulo": info.name, "error": f"{type(exc).__name__}: {exc}"})
            log.error("No pude cargar %s:\n%s", nombre, traceback.format_exc())
    app.state.routers = {"cargados": cargados, "fallidos": fallidos}
    for f in fallidos:
        print(f"[laboratorio] ✖ router '{f['modulo']}' no cargado: {f['error']}")


def crear_app() -> FastAPI:
    app = FastAPI(title="Laboratorio RAG", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)

    @app.exception_handler(ErrorLab)
    async def _error_lab(_: Request, exc: ErrorLab):
        return JSONResponse(status_code=exc.estado_http, content=exc.a_dict())

    @app.exception_handler(StarletteHTTPException)
    async def _error_http(request: Request, exc: StarletteHTTPException):
        if not request.url.path.startswith("/api"):
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
        detalle = exc.detail
        if isinstance(detalle, dict):
            contenido = {"error": detalle.get("error", str(detalle)), **detalle}
        else:
            contenido = {"error": str(detalle) if exc.status_code != 404 else f"No existe el endpoint {request.url.path}"}
        return JSONResponse(status_code=exc.status_code, content=contenido)

    @app.exception_handler(RequestValidationError)
    async def _error_validacion(_: Request, exc: RequestValidationError):
        partes = []
        for e in exc.errors():
            campo = ".".join(str(x) for x in e.get("loc", [])[1:]) or "cuerpo"
            partes.append(f"{campo}: {e.get('msg', '')}")
        return JSONResponse(
            status_code=422,
            content={
                "error": "La petición tiene datos no válidos → " + "; ".join(partes),
                "como_arreglar": "Revisa los campos que envías (mira laboratorio/CONTRATO.md).",
                "detalle": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(Exception)
    async def _error_general(_: Request, exc: Exception):
        log.error("Error no controlado:\n%s", traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Error interno del laboratorio: {type(exc).__name__}: {exc}",
                "como_arreglar": "Mira la ventana donde corre el servidor para ver el detalle.",
            },
        )

    @app.middleware("http")
    async def _sin_cache(request: Request, call_next):
        respuesta = await call_next(request)
        if not request.url.path.startswith("/api"):
            # Durante el curso los archivos cambian a menudo: que el navegador no guarde versiones viejas.
            respuesta.headers["Cache-Control"] = "no-store"
        return respuesta

    _descubrir_routers(app)

    @app.get("/api/_routers", include_in_schema=False)
    def routers():
        """Qué archivos de laboratorio/api/ se cargaron (útil para depurar estaciones nuevas)."""
        return app.state.routers

    calentar_modelos()  # carga bge-m3 en Ollama en segundo plano
    precargar_tokenizer()  # descarga tokenizer.json de bge-m3 en segundo plano la primera vez
    app.mount("/", StaticFiles(directory=DIR_STATIC, html=True), name="static")
    return app


app = crear_app()


def _abrir_navegador_cuando_listo(url: str) -> None:
    def _esperar():
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "api/_routers", timeout=1)
                webbrowser.open(url)
                return
            except Exception:  # noqa: BLE001
                time.sleep(0.5)

    threading.Thread(target=_esperar, daemon=True).start()


def main() -> None:
    import uvicorn

    puerto = int(os.getenv("LAB_PUERTO", "8000"))
    url = f"http://localhost:{puerto}/"
    print(f"\n  LABORATORIO RAG → {url}   (Ctrl+C para detener)\n")
    if os.getenv("LAB_NO_NAVEGADOR", "") not in {"1", "true", "si", "sí"}:
        _abrir_navegador_cuando_listo(url)
    uvicorn.run(app, host="127.0.0.1", port=puerto, log_level="warning")


if __name__ == "__main__":
    main()
