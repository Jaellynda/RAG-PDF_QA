"""Shared settings for the RAG-PDF-QA pipeline.

Every value can be overridden with an environment variable (or a .env file)
so the same code runs locally, in a notebook, or behind the API.
"""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

PDF_DIR = os.getenv("RAG_PDF_DIR", "sample_pdfs")
INDEX_DIR = os.getenv("RAG_INDEX_DIR", "index")
INDEX_FILE = os.path.join(INDEX_DIR, "faiss.index")
META_FILE = os.path.join(INDEX_DIR, "chunks.json")

EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "250"))  # words per chunk
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))  # words shared by neighbouring chunks

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
