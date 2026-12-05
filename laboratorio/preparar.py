"""Prepara la colección del laboratorio (lab_nebula) desde la terminal.

    uv run python -m laboratorio.preparar            (no repite si ya está lista)
    uv run python -m laboratorio.preparar --forzar   (la rehace desde cero)
"""
import sys

from laboratorio.compartido import ErrorLab, preparar_coleccion


def main() -> int:
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    try:
        r = preparar_coleccion(forzar="--forzar" in sys.argv)
    except ErrorLab as e:
        print(f"ERROR: {e.mensaje}")
        if e.como_arreglar:
            print(f"Cómo arreglarlo: {e.como_arreglar}")
        return 1
    print(f"{r['mensaje']} ({r['trozos']} trozos, {r['ms'] / 1000:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
