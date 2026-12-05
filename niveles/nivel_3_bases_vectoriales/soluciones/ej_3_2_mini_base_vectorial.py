"""Solución de referencia · Ejercicio 3.2 · MiniBaseVectorial"""
import numpy as np


class MiniBaseVectorial:
    def __init__(self):
        self.textos: list[str] = []
        self.vectores: np.ndarray | None = None  # (n, d), filas normalizadas

    def agregar(self, textos: list[str], vectores) -> None:
        vectores = np.asarray(vectores, dtype=np.float32)
        if vectores.ndim == 1:
            vectores = vectores.reshape(1, -1)
        if len(textos) != len(vectores):
            raise ValueError(f"Hay {len(textos)} textos y {len(vectores)} vectores: deben coincidir")
        vectores = vectores / np.linalg.norm(vectores, axis=1, keepdims=True)
        self.vectores = vectores if self.vectores is None else np.vstack([self.vectores, vectores])
        self.textos.extend(textos)

    def __len__(self) -> int:
        return len(self.textos)

    def buscar(self, vector, k: int = 3) -> list[tuple[str, float]]:
        if not self.textos:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / np.linalg.norm(q)
        sims = self.vectores @ q
        orden = np.argsort(-sims, kind="stable")[:k]
        return [(self.textos[i], float(sims[i])) for i in orden]
