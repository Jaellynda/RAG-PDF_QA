"""
retriever.py
------------
Load the FAISS index built by ingest.py and return the chunks most similar to a question.

Usage:
    from retriever import Retriever
    hits = Retriever().query("What is the main finding?", top_k=3)
    # -> [{"source": "paper.pdf", "page": 4, "text": "...", "score": 0.71}, ...]
"""

from __future__ import annotations

import json
import os

import faiss
import numpy as np

import config


class IndexNotBuiltError(FileNotFoundError):
    """Raised when the index files are missing."""


class Retriever:
    def __init__(self, index_dir: str = config.INDEX_DIR, embedder=None):
        index_path = os.path.join(index_dir, "faiss.index")
        meta_path = os.path.join(index_dir, "chunks.json")
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            raise IndexNotBuiltError(f"No index found in {index_dir}/. Run `python ingest.py` first.")

        self.index = faiss.read_index(index_path)
        with open(meta_path, encoding="utf-8") as f:
            self.chunks = json.load(f)

        if embedder is None:
            from ingest import load_embedder

            embedder = load_embedder()
        self.embedder = embedder

    def query(self, text: str, top_k: int = 3, min_score: float = 0.0) -> list[dict]:
        """Return up to top_k chunks ranked by cosine similarity to `text`."""
        vector = np.asarray(self.embedder.encode([text], normalize_embeddings=True), dtype="float32")
        scores, ids = self.index.search(vector, min(top_k, self.index.ntotal))
        hits = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or score < min_score:  # FAISS pads with -1 when there are fewer results
                continue
            hits.append({**self.chunks[idx], "score": round(float(score), 4)})
        return hits


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What is this document about?"
    for hit in Retriever().query(question):
        print(f"[{hit['score']:.2f}] {hit['source']} p.{hit['page']}: {hit['text'][:150]}...")
