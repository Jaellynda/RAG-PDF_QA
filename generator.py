"""
generator.py
------------
Answer a question from retrieved PDF passages.

* With an OPENAI_API_KEY: the passages are sent to an OpenAI chat model with
  instructions to answer only from them and cite [source p.N].
* Without a key: falls back to an extractive answer — the best-matching passages
  themselves, with citations — so the project still runs fully offline.

Usage:
    python generator.py "What problem does the paper solve?"
"""

from __future__ import annotations

import os

import config
from retriever import Retriever

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite every claim with the passage label in square brackets, e.g. [paper.pdf p.3]. "
    "If the passages do not contain the answer, say you don't know instead of guessing."
)


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits)


class Generator:
    def __init__(self, retriever: Retriever | None = None, client=None):
        self.retriever = retriever or Retriever()
        self.client = client
        if self.client is None and os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI

            self.client = OpenAI()

    def generate(self, question: str, top_k: int = 3) -> dict:
        hits = self.retriever.query(question, top_k=top_k)
        sources = [{"source": h["source"], "page": h["page"], "score": h["score"]} for h in hits]

        if not hits:
            return {"answer": "No relevant passages were found in the indexed PDFs.", "sources": [], "mode": "none"}

        if self.client is None:
            best = hits[0]
            answer = (
                "(Extractive mode — set OPENAI_API_KEY for generated answers.)\n"
                f"Most relevant passage [{best['source']} p.{best['page']}]:\n{best['text'][:800]}"
            )
            return {"answer": answer, "sources": sources, "mode": "extractive"}

        response = self.client.chat.completions.create(
            model=config.OPENAI_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{format_context(hits)}\n\nQuestion: {question}"},
            ],
        )
        return {"answer": response.choices[0].message.content.strip(), "sources": sources, "mode": "generative"}


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is this document about?"
    result = Generator().generate(q)
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  - {s['source']} p.{s['page']} (similarity {s['score']:.2f})")
