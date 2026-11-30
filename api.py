"""
api.py
------
FastAPI service for the RAG pipeline.

Run:   uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from generator import Generator
from retriever import IndexNotBuiltError

app = FastAPI(title="RAG-PDF-QA", description="Ask questions about your PDFs and get cited answers.")


class Query(BaseModel):
    question: str = Field(..., min_length=1, examples=["What dataset did the authors use?"])
    top_k: int = Field(3, ge=1, le=10)


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    # Loaded on first request so the server starts instantly and can report a missing index clearly.
    return Generator()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query_endpoint(q: Query):
    if not q.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        result = get_generator().generate(q.question, top_k=q.top_k)
    except IndexNotBuiltError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"question": q.question, **result}
