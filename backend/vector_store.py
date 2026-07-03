import json

import numpy as np

from config import EMBEDDINGS_PATH, META_PATH
from embedder import embed_query


class VectorStore:
    def __init__(self):
        self.matrix: np.ndarray | None = None
        self.meta: list[dict] = []

    def is_loaded(self) -> bool:
        return self.matrix is not None

    def load(self) -> None:
        if not EMBEDDINGS_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError(
                "No index found. Run `python ingest.py` first to build the vector index."
            )
        self.matrix = np.load(EMBEDDINGS_PATH)
        with open(META_PATH, encoding="utf-8") as f:
            self.meta = json.load(f)

    def search(self, query: str, top_k: int = 5, exclude_thread_id: str | None = None) -> list[dict]:
        if self.matrix is None:
            raise RuntimeError("Vector store not loaded. Call load() first.")
        query_vec = embed_query(query)
        scores = self.matrix @ query_vec
        if exclude_thread_id is not None:
            mask = np.array([m["thread_id"] == exclude_thread_id for m in self.meta])
            scores = np.where(mask, -np.inf, scores)
        top_indices = np.argsort(-scores)[:top_k]
        results = []
        for idx in top_indices:
            entry = dict(self.meta[idx])
            entry["score"] = float(scores[idx])
            results.append(entry)
        return results
