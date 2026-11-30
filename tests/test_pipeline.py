"""End-to-end tests that run in seconds: a tiny fake embedder replaces the
sentence-transformers model so no download or GPU is needed."""

import os
import sys

import fitz
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Generator  # noqa: E402
from ingest import build_index, chunk_text  # noqa: E402
from retriever import IndexNotBuiltError, Retriever  # noqa: E402

VOCAB = ["solar", "panel", "battery", "river", "flood", "rainfall", "vaccine", "clinic"]


class BagOfWordsEmbedder:
    """Deterministic stand-in for SentenceTransformer.encode."""

    def encode(self, texts, normalize_embeddings=True, **_):
        vecs = np.array([[t.lower().count(w) + 1e-3 for w in VOCAB] for t in texts], dtype="float32")
        if normalize_embeddings:
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)


def test_chunk_text_overlap_and_coverage():
    words = [f"w{i}" for i in range(23)]
    chunks = chunk_text(" ".join(words), chunk_size=10, chunk_overlap=3)
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]
    assert chunks[-1].split()[-1] == "w22"
    assert chunk_text("", 10, 3) == []


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=5, chunk_overlap=5)


def test_index_retrieve_and_cite(tmp_path):
    pdf = tmp_path / "report.pdf"
    make_pdf(pdf, ["Solar panel output and battery storage.", "River flood risk after heavy rainfall."])
    embedder = BagOfWordsEmbedder()

    n = build_index([str(pdf)], index_dir=str(tmp_path / "idx"), embedder=embedder)
    assert n == 2

    retriever = Retriever(index_dir=str(tmp_path / "idx"), embedder=embedder)
    hits = retriever.query("flood rainfall", top_k=5)
    assert hits[0]["page"] == 2 and hits[0]["source"] == "report.pdf"
    assert len(hits) == 2  # top_k larger than the index must not return padded -1 ids

    result = Generator(retriever=retriever, client=None).generate("flood rainfall")
    assert result["mode"] == "extractive"
    assert "report.pdf p.2" in result["answer"]


def test_missing_index_has_helpful_error(tmp_path):
    with pytest.raises(IndexNotBuiltError):
        Retriever(index_dir=str(tmp_path / "nothing"), embedder=BagOfWordsEmbedder())
