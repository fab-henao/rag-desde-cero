"""Configuración del curso. Lee el archivo .env de la raíz (si existe) y usa valores por defecto."""
import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

# 127.0.0.1 y no "localhost": en Windows localhost prueba primero IPv6 (::1) y Ollama solo escucha
# en IPv4, lo que añade ~2 s de espera a CADA petición.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "bge-m3")
MODELO_LLM = os.getenv("MODELO_LLM", "gemma3:4b")
COLECCION = os.getenv("COLECCION", "nebula_cafe")

DIR_DATOS = RAIZ / "datos"
DIR_DOCUMENTOS = DIR_DATOS / "documentos"
ARCHIVO_EVALUACION = DIR_DATOS / "evaluacion.json"
DIR_NIVELES = RAIZ / "niveles"
DIR_SALIDAS = RAIZ / "salidas"
