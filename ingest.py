"""
ingest.py
---------
Extract text from PDFs page by page, split it into overlapping chunks, embed the
chunks with a sentence-transformers model and store them in a FAISS index.

Each chunk keeps its source file and page number so answers can cite exactly
where a passage came from.

Usage:
    python ingest.py                      # index every PDF in sample_pdfs/
    python ingest.py --pdf-dir my_papers  # index another folder
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Iterable

import faiss
import fitz  # PyMuPDF
import numpy as np

import config


def extract_pages(path: str) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page that has text. Pages are 1-based."""
    with fitz.open(path) as doc:
        return [(i + 1, page.get_text()) for i, page in enumerate(doc) if page.get_text().strip()]


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of ~chunk_size words, each sharing chunk_overlap words with the previous one."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_embedder(model_name: str = config.EMBED_MODEL):
    """Load the sentence-transformers model (imported lazily so tests can run without torch)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def build_chunks(pdf_paths: Iterable[str], chunk_size: int, chunk_overlap: int) -> list[dict]:
    chunks = []
    for path in pdf_paths:
        print(f"Reading {path}")
        for page, text in extract_pages(path):
            for piece in chunk_text(text, chunk_size, chunk_overlap):
                chunks.append({"source": os.path.basename(path), "page": page, "text": piece})
    return chunks


def build_index(
    pdf_paths: Iterable[str],
    index_dir: str = config.INDEX_DIR,
    embedder=None,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> int:
    """Build a cosine-similarity FAISS index for the given PDFs. Returns the number of chunks indexed."""
    chunks = build_chunks(pdf_paths, chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError("No text found. Add text-based PDFs (scanned images need OCR first).")

    embedder = embedder or load_embedder()
    # Normalised vectors + inner product == cosine similarity.
    vectors = embedder.encode(
        [c["text"] for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    vectors = np.asarray(vectors, dtype="float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "faiss.index"))
    # JSON instead of pickle: human-readable and safe to load.
    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)

    print(f"Indexed {len(chunks)} chunks from {len({c['source'] for c in chunks})} PDF(s) into {index_dir}/")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs for question answering.")
    parser.add_argument("--pdf-dir", default=config.PDF_DIR)
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    pdfs = sorted(
        os.path.join(args.pdf_dir, f) for f in os.listdir(args.pdf_dir) if f.lower().endswith(".pdf")
    ) if os.path.isdir(args.pdf_dir) else []
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.pdf_dir}/. Add at least one PDF and re-run.")
    build_index(pdfs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)


if __name__ == "__main__":
    main()
