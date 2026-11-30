# RAG-PDF-QA: cited question answering over your own PDFs

![tests](https://github.com/Jaellynda/RAG-PDF_QA/actions/workflows/tests.yml/badge.svg)

A small, readable Retrieval-Augmented Generation (RAG) pipeline. Drop PDFs into a folder, index them, and ask questions. Every answer comes back with the **file name and page number** of the passages it used, so a reader can check the source instead of trusting the model.

It is built to be easy to read end to end: about 250 lines of Python across four files, with no framework hiding the steps.

## Why

Language models answer fluently even when they are wrong. Grounding answers in a fixed set of documents, and showing exactly which page each answer came from, makes the system auditable. That matters most for reports, policies, and research that people make decisions from.

## How it works

```
PDFs ──► extract text per page (PyMuPDF)
     ──► split into overlapping 250-word chunks (page number kept)
     ──► embed chunks (all-MiniLM-L6-v2, normalised)
     ──► FAISS inner-product index  (= cosine similarity)

Question ──► embed ──► top-k chunks ──► answer + [file p.N] citations
```

| File | Role |
|---|---|
| [`ingest.py`](ingest.py) | Page-aware extraction, chunking, batch embedding, writes `index/faiss.index` and `index/chunks.json` |
| [`retriever.py`](retriever.py) | Loads the index, returns the top-k chunks with similarity scores |
| [`generator.py`](generator.py) | Builds a grounded prompt and calls an OpenAI model, or falls back to extractive mode |
| [`api.py`](api.py) | FastAPI service: `POST /query`, `GET /health` |
| [`config.py`](config.py) | All settings, overridable from environment variables |

### Two answer modes

- **Generative** (with `OPENAI_API_KEY`): the model is told to answer only from the retrieved passages, cite each claim, and say "I don't know" when the passages don't cover the question.
- **Extractive** (no key): returns the best-matching passage with its citation. Nothing leaves your machine; this mode needs no account or API key.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add OPENAI_API_KEY
# put one or more text-based PDFs in sample_pdfs/
python ingest.py
python generator.py "What are the main findings?"
```

Example output:

```
The study found that ... [annual_report.pdf p.4]

Sources:
  - annual_report.pdf p.4 (similarity 0.71)
  - annual_report.pdf p.5 (similarity 0.64)
```

### API

```bash
uvicorn api:app --reload
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "What dataset was used?", "top_k": 3}'
```

The response includes `answer`, `sources` (file, page, score), and `mode`. Interactive docs are at `http://127.0.0.1:8000/docs`.

### Notebook

[`demo_notebook.ipynb`](demo_notebook.ipynb) walks through the same steps one cell at a time.

## Tests

```bash
pytest -q
```

The tests build a real PDF and FAISS index but swap the embedding model for a tiny deterministic one, so they run in about a second and need no model download. They also run on every push through GitHub Actions.

## Design choices

- **Cosine similarity, not raw L2.** Embeddings are normalised and searched with inner product, which is what MiniLM's embeddings are trained for.
- **Page-level metadata.** Chunking happens per page, so every citation points at a real page.
- **JSON, not pickle.** Chunk metadata is stored as JSON, which is readable and safe to load from untrusted sources.
- **Lazy loading.** The API starts instantly and returns a clear `503` if the index hasn't been built yet.

## Limitations and next steps

- Scanned PDFs need OCR first (for example `ocrmypdf`). Pages without a text layer are skipped.
- Chunking is by word count; sentence-aware or layout-aware splitting would keep tables and paragraphs together better.
- No re-ranking yet. A cross-encoder re-ranker would improve precision on long documents.
- An evaluation set (questions with known answer pages) would let retrieval quality be measured rather than eyeballed.

## License

MIT
