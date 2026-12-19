"""
llm.py
Build a prompt from retrieved chunks and ask a local Ollama model to answer.
No API key or billing needed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import quote

import ollama
from dotenv import load_dotenv

from app.retrieval import retrieve

# ---------------------------------------------------------------- config ----
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Change the model here, or set OLLAMA_MODEL in .env without touching code
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "context excerpts from the user's documents.\n"
    "Rules:\n"
    "- Base your answer strictly on the context. Do not use outside knowledge.\n"
    "- If the context does not contain the answer, say: "
    "\"I couldn't find that in the uploaded documents.\"\n"
    "- Be concise and clear. Use bullet points when listing several items.\n"
    "- When you use information from a source, mention it like [Source 1]."
)


# ----------------------------------------------------------- prompt build ----
def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as numbered sources."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        page = f", page {chunk['page']}" if chunk["page"] else ""
        parts.append(f"[Source {i}: {chunk['filename']}{page}]\n{chunk['text']}")
    return "\n\n".join(parts)


def build_user_message(question: str, chunks: list[dict]) -> str:
    return (
        f"<context>\n{build_context(chunks)}\n</context>\n\n"
        f"<question>\n{question}\n</question>"
    )


def source_url(filename: str, page: int) -> str:
    """URL that opens the original file; PDFs jump straight to the cited page."""
    url = f"/files/{quote(filename)}"
    if page and filename.lower().endswith(".pdf"):
        url += f"#page={page}"
    return url


def format_sources(chunks: list[dict]) -> list[dict]:
    """Return the chunks in a clean form to show alongside the answer."""
    return [
        {
            "source_number": i,
            "filename": chunk["filename"],
            "page": chunk["page"] or None,
            "score": chunk["score"],
            "text": chunk["text"],  # full passage, so it can be checked in the UI
            "snippet": chunk["text"][:200]
            + ("..." if len(chunk["text"]) > 200 else ""),
            "url": source_url(chunk["filename"], chunk["page"]),
        }
        for i, chunk in enumerate(chunks, start=1)
    ]


# ----------------------------------------------------------------- main ----
def answer_question(
    question: str,
    top_k: int = 4,
    filename: str | None = None,
    min_score: float | None = None,
) -> dict:
    """
    Full RAG step: retrieve chunks -> build prompt -> ask the local model.

    Returns {"answer": "...", "sources": [...]}
    """
    chunks = retrieve(question, top_k=top_k, filename=filename, min_score=min_score)

    # No relevant chunks: skip the model call
    if not chunks:
        return {
            "answer": "I couldn't find anything relevant in the uploaded documents.",
            "sources": [],
        }

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(question, chunks)},
            ],
            options={"temperature": 0.2, "num_ctx": 4096},
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not get an answer from Ollama model '{MODEL}'. "
            f"Is the Ollama app running, and have you run 'ollama pull {MODEL}'? "
            f"Original error: {e}"
        )

    answer = response["message"]["content"]

    return {"answer": answer.strip(), "sources": format_sources(chunks)}


# ------------------------------------------------- quick manual test (CLI) ----
if __name__ == "__main__":
    # Usage: python -m app.llm "your question here"
    if len(sys.argv) < 2:
        print('Usage: python -m app.llm "your question here"')
        sys.exit(1)

    result = answer_question(" ".join(sys.argv[1:]))

    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        page = f", page {s['page']}" if s["page"] else ""
        print(f"  [{s['source_number']}] {s['filename']}{page} (score: {s['score']})")