"""
llm.py
Build a prompt from retrieved chunks and ask a local Ollama model to answer.
Supports chat history: follow-up questions are rewritten into standalone
search queries, and earlier turns are included in the prompt.
No API key or billing needed.
"""

from __future__ import annotations

import os
import re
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

NUM_CTX = 8192               # context window; history + chunks need more room
MAX_HISTORY_MESSAGES = 8     # last 4 question/answer pairs
MAX_HISTORY_CHARS = 1500     # per history message, protects the context window

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "context excerpts from the user's documents.\n"
    "Rules:\n"
    "- Base your answer strictly on the context in the latest message. "
    "Do not use outside knowledge.\n"
    "- Earlier messages are only there so you understand what the user is "
    "referring to (for example 'it' or 'the second one'). Never take facts "
    "from them.\n"
    "- If the context does not contain the answer, say: "
    "\"I couldn't find that in the uploaded documents.\"\n"
    "- Be concise and clear. Use bullet points when listing several items.\n"
    "- When you use information from a source, mention it like [Source 1]."
)

REWRITE_PROMPT = (
    "You rewrite follow-up questions into standalone search queries.\n"
    "Using the conversation, rewrite the user's last question so it can be "
    "understood without the conversation: replace pronouns and vague references "
    "with the specific names and topics they refer to. If the question is "
    "already standalone, return it unchanged.\n"
    "Output ONLY the rewritten question on a single line. No quotes, no "
    "explanation, and do not answer it."
)

# Matches citation markers like [Source 1] or [Sources 1, 2]
_CITATION = re.compile(r"\s*\[Sources?[^\]]*\]", re.IGNORECASE)
# Matches a label the model sometimes adds, like "Rewritten question:"
_LABEL = re.compile(
    r"^(rewritten question|standalone question|search query|query)\s*:\s*",
    re.IGNORECASE,
)


# ---------------------------------------------------------------- history ----
def clean_history(history: list[dict] | None) -> list[dict]:
    """Keep the last few valid messages, trimmed and without old [Source N] tags."""
    cleaned = []
    for msg in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        # Old [Source N] numbers refer to a previous turn's sources, so drop them
        content = _CITATION.sub("", content).strip()
        cleaned.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})

    # the conversation must start with a user message
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    return cleaned


def rewrite_query(question: str, history: list[dict]) -> str:
    """
    Turn a follow-up like "and the second one?" into a standalone search query.
    Falls back to the original question if anything goes wrong.
    """
    if not history:
        return question

    transcript = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:500]}"
        for m in history
    )
    prompt = (
        f"Conversation:\n{transcript}\n\n"
        f"Last question: {question}\n\n"
        "Rewritten question:"
    )

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0, "num_ctx": NUM_CTX},
        )
        rewritten = response["message"]["content"].strip()
    except Exception:
        return question

    if not rewritten:
        return question
    rewritten = rewritten.splitlines()[0].strip()
    rewritten = _LABEL.sub("", rewritten).strip().strip("\"'").strip()

    # An empty or very long result means the model misbehaved
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten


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
    history: list[dict] | None = None,
    top_k: int = 4,
    filename: str | None = None,
    min_score: float | None = None,
) -> dict:
    """
    Full RAG step: rewrite follow-up -> retrieve chunks -> build prompt -> ask model.

    history is a list like [{"role": "user", "content": "..."},
                            {"role": "assistant", "content": "..."}]

    Returns {"answer": "...", "sources": [...], "search_query": "..."}
    """
    history = clean_history(history)

    # 1. make the question searchable on its own ("and the second one?" -> full question)
    search_query = rewrite_query(question, history)

    # 2. retrieve using the standalone query
    chunks = retrieve(search_query, top_k=top_k, filename=filename, min_score=min_score)

    # No relevant chunks: skip the model call
    if not chunks:
        return {
            "answer": "I couldn't find anything relevant in the uploaded documents.",
            "sources": [],
            "search_query": search_query,
        }

    # 3. earlier turns first, then the new question together with its context
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": build_user_message(question, chunks)}]
    )

    try:
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            options={"temperature": 0.2, "num_ctx": NUM_CTX},
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not get an answer from Ollama model '{MODEL}'. "
            f"Is the Ollama app running, and have you run 'ollama pull {MODEL}'? "
            f"Original error: {e}"
        )

    answer = response["message"]["content"]

    return {
        "answer": answer.strip(),
        "sources": format_sources(chunks),
        "search_query": search_query,
    }


# ------------------------------------------------- quick manual test (CLI) ----
def _print_result(result: dict) -> None:
    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        page = f", page {s['page']}" if s["page"] else ""
        print(f"  [{s['source_number']}] {s['filename']}{page} (score: {s['score']})")


if __name__ == "__main__":
    # Usage:
    #   python -m app.llm "your question here"   -> one question
    #   python -m app.llm --chat                 -> chat in the terminal (keeps history)
    if len(sys.argv) < 2:
        print('Usage: python -m app.llm "your question"  |  python -m app.llm --chat')
        sys.exit(1)

    if sys.argv[1] == "--chat":
        chat_history: list[dict] = []
        print("Chat mode. Type 'exit' to quit.")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            result = answer_question(q, history=chat_history)
            if result["search_query"] != q:
                print(f"(searched for: {result['search_query']})")
            _print_result(result)
            chat_history += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": result["answer"]},
            ]
    else:
        _print_result(answer_question(" ".join(sys.argv[1:])))