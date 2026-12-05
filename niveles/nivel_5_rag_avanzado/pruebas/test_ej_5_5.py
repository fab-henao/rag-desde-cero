"""Pruebas del ejercicio 5.5 (reranking con LLM). Usan el LLM local: comprueban hechos, no frases."""
import copy

REQUIERE = ["ollama"]

ALERGENOS = {
    "id": "menu.md::Alérgenos::0", "fuente": "menu.md", "seccion": "Alérgenos", "score": 0.485,
    "texto": "Carta de Nébula Café (temporada 2026) — Alérgenos\nEl Alfajor Lunar contiene gluten y lácteos. "
             "El Sándwich Saturno contiene gluten, lácteos y frutos secos (el pesto lleva nueces). Todas las bebidas "
             "pueden contener trazas de frutos secos porque se usa la misma lanza de vapor para la leche de almendra.",
}
VACACIONES = {
    "id": "politicas_empleados.md::Vacaciones::0", "fuente": "politicas_empleados.md", "seccion": "Vacaciones", "score": 0.41,
    "texto": "Manual del equipo de Nébula Café — Vacaciones\nCada persona tiene 15 días hábiles de vacaciones al año, "
             "más 1 día extra por cada 3 años de antigüedad. Las vacaciones se solicitan con 30 días de anticipación en la app Constelación.",
}
WIFI = {
    "id": "preguntas_frecuentes.md::¿Hay wifi?::0", "fuente": "preguntas_frecuentes.md", "seccion": "¿Hay wifi?", "score": 0.40,
    "texto": "Preguntas frecuentes de clientes — ¿Hay wifi?\nSí, el wifi es gratuito. La red se llama \"Nebula-Clientes\" "
             "y la clave viene impresa en el ticket de compra. La clave cambia todos los lunes.",
}
ECLIPSE = {
    "id": "menu.md::Bebidas de autor::0", "fuente": "menu.md", "seccion": "Bebidas de autor", "score": 0.462,
    "texto": "Carta de Nébula Café (temporada 2026) — Bebidas de autor\n- **Café Aurora**: espresso, leche de avena, "
             "cardamomo y miel de ulmo. Es la bebida más vendida de la cadena. Precio: $3.900.\n- **Eclipse**: cold brew "
             "con agua tónica y piel de naranja, servido con hielo. Precio: $3.600.",
}
E47 = {
    "id": "maquina_vesta_3000.md::Códigos de error::1", "fuente": "maquina_vesta_3000.md", "seccion": "Códigos de error", "score": 0.39,
    "texto": "Manual de la máquina espresso Vesta 3000 — Códigos de error\n- **E-34**: Presión de bomba sobre 11 bar. Apaga "
             "la máquina y avisa a la persona encargada.\n- **E-47**: Fallo del caudalímetro del grupo 2. Puedes seguir "
             "trabajando solo con el grupo 1 y debes llamar al servicio técnico.",
}


def test_sube_el_trozo_correcto_del_eclipse(m):
    trozos = [ALERGENOS, VACACIONES, ECLIPSE]  # el correcto viene ÚLTIMO
    r = m.reranquear_con_llm("¿Qué ingredientes lleva el Eclipse?", trozos)
    assert isinstance(r, list) and len(r) == 3, "Debe devolver una lista con los mismos 3 trozos."
    assert "tónica" in r[0]["texto"].lower(), (
        "Después del reranking, el primer trozo debería ser el que describe el Eclipse (agua tónica). "
        "¿Ordenaste de MAYOR a MENOR relevancia?")


def test_sube_el_codigo_e47(m):
    trozos = [WIFI, VACACIONES, E47]
    r = m.reranquear_con_llm("La máquina muestra el código E-47, ¿qué significa?", trozos)
    assert "caudalímetro" in r[0]["texto"].lower(), (
        "El trozo con el código E-47 (caudalímetro) debería quedar primero tras el reranking.")


def test_agrega_relevancia_sin_perder_trozos_ni_modificar_originales(m):
    trozos = [WIFI, ECLIPSE]
    copia = copy.deepcopy(trozos)
    r = m.reranquear_con_llm("¿Dónde encuentro la clave del wifi?", trozos)
    assert sorted(t["id"] for t in r) == sorted(t["id"] for t in trozos), (
        "El reranking solo reordena: deben salir exactamente los mismos trozos (mismos ids).")
    assert all(isinstance(t.get("relevancia"), int) and 0 <= t["relevancia"] <= 10 for t in r), (
        "Cada trozo devuelto debe tener la clave 'relevancia' con un entero entre 0 y 10 (usa extraer_puntaje).")
    assert all("score" in t and "fuente" in t for t in r), "Conserva las claves originales del trozo (copia con {**trozo, ...})."
    assert [t["relevancia"] for t in r] == sorted((t["relevancia"] for t in r), reverse=True), (
        "La lista debe ir ordenada de mayor a menor 'relevancia'.")
    assert trozos == copia, "No modifiques los dicts originales: agrega 'relevancia' a una COPIA."
