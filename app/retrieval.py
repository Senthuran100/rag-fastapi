"""
retrieval.py
Embed a question and fetch the most similar chunks from ChromaDB.
"""
from __future__ import annotations

import sys

from app.ingest import embed_texts, get_collection

DEFAULT_TOP_K = 4


def retrieve(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    filename: str | None = None,
    min_score: float | None = None,
) -> list[dict]:
    """
    Return the top_k chunks most similar to the question.

    Each result looks like:
        {"text": "...", "filename": "report.pdf", "page": 3, "score": 0.71}

    score is cosine similarity (higher = more similar, max 1.0).
    filename   -> only search inside one document
    min_score  -> drop chunks that are not similar enough
    """
    question = question.strip()
    if not question:
        return []

    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []  # nothing ingested yet

    # embed the question with the SAME model used at ingestion
    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        where={"filename": filename} if filename else None,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    # Chroma returns lists of lists (one inner list per query); we sent one query
    for text, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = 1 - distance  # cosine distance -> cosine similarity
        if min_score is not None and score < min_score:
            continue
        chunks.append(
            {
                "text": text,
                "filename": meta["filename"],
                "page": meta["page"],
                "score": round(score, 3),
            }
        )

    return chunks


# ------------------------------------------------- quick manual test (CLI) ----
if __name__ == "__main__":
    # Usage: python -m app.retrieval "your question here"
    if len(sys.argv) < 2:
        print('Usage: python -m app.retrieval "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    hits = retrieve(question)

    if not hits:
        print("No results. Have you ingested any documents?")
    for i, hit in enumerate(hits, start=1):
        page = f", page {hit['page']}" if hit["page"] else ""
        print(f"\n[{i}] {hit['filename']}{page}  (score: {hit['score']})")
        print(hit["text"][:300] + ("..." if len(hit["text"]) > 300 else ""))