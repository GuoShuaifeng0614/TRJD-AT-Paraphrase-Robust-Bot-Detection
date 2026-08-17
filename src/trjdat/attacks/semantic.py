from __future__ import annotations
import numpy as np


class SemanticSimilarity:
    def __init__(self, model_name_or_path: str):
        if not model_name_or_path:
            raise ValueError("A sentence-BERT-Chinese checkpoint path/name is required; the manuscript does not provide an immutable default ID.")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name_or_path)

    def cosine(self, a: str, b: str) -> float:
        emb = self.model.encode([a, b], normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))
