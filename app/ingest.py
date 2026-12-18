"""
ingest.py
Parse -> chunk -> embed -> store uploaded documents in ChromaDB.
"""

import hashlib
import sys
from pathlib import Path

import chromadb
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------- config ----
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
BATCH_SIZE = 100      # chunks written to ChromaDB at a time

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------- shared resources (lazy init) ----
# retrieval.py imports these too, so queries and documents are always
# embedded with the same model and read from the same collection.
_model = None
_collection = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
    return _collection


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_model().encode(texts, show_progress_bar=False).tolist()


# ---------------------------------------------------------------- parsing ----
def parse_pdf(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text). Pages start at 1."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def parse_docx(path: Path) -> list[tuple[int, str]]:
    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [(0, text)] if text.strip() else []  # 0 = no page concept


def parse_text(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(0, text)] if text.strip() else []


def parse_file(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    if ext in {".txt", ".md"}:
        return parse_text(path)
    raise ValueError(f"Unsupported file type: {ext}")


# --------------------------------------------------------------- chunking ----
def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into overlapping chunks, preferring to cut at spaces."""
    text = " ".join(text.split())  # collapse whitespace and newlines
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # avoid cutting a word in half: back up to the last space
        if end < len(text):
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = end - overlap  # step back so chunks overlap

    return chunks


# ---------------------------------------------------------------- helpers ----
def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def delete_document(filename: str) -> int:
    """Remove all chunks of a file. Returns how many chunks were deleted."""
    collection = get_collection()
    existing = collection.get(where={"filename": filename})
    ids = existing["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def list_documents() -> list[dict]:
    """Return one entry per ingested file with its chunk count."""
    data = get_collection().get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data["metadatas"]:
        counts[meta["filename"]] = counts.get(meta["filename"], 0) + 1
    return [{"filename": name, "chunks": n} for name, n in sorted(counts.items())]


# -------------------------------------------------------------- main logic ----
def ingest_file(path: Path) -> dict:
    """Parse, chunk, embed and store one file."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    collection = get_collection()
    digest = file_hash(path)

    # 1. skip if this exact content is already stored
    already = collection.get(where={"file_hash": digest}, limit=1)
    if already["ids"]:
        return {"filename": path.name, "status": "skipped (already ingested)", "chunks": 0}

    # 2. same filename but different content -> replace the old version
    delete_document(path.name)

    # 3. parse and chunk
    pages = parse_file(path)
    ids, documents, metadatas = [], [], []
    for page_number, page_text in pages:
        for chunk in chunk_text(page_text):
            ids.append(f"{digest[:16]}_{len(ids)}")
            documents.append(chunk)
            metadatas.append(
                {
                    "filename": path.name,
                    "page": page_number,
                    "file_hash": digest,
                }
            )

    if not documents:
        return {"filename": path.name, "status": "no extractable text", "chunks": 0}

    # 4. embed and store in batches
    for i in range(0, len(documents), BATCH_SIZE):
        batch_docs = documents[i : i + BATCH_SIZE]
        collection.add(
            ids=ids[i : i + BATCH_SIZE],
            documents=batch_docs,
            embeddings=embed_texts(batch_docs),
            metadatas=metadatas[i : i + BATCH_SIZE],
        )

    return {"filename": path.name, "status": "ingested", "chunks": len(documents)}


def ingest_folder(folder: Path = UPLOAD_DIR) -> list[dict]:
    """Ingest every supported file in a folder (useful for a re-index endpoint)."""
    results = []
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            results.append(ingest_file(path))
    return results


# ------------------------------------------------- quick manual test (CLI) ----
if __name__ == "__main__":
    # Usage:
    #   python -m app.ingest                 -> ingest everything in data/uploads
    #   python -m app.ingest path/to/file    -> ingest one file
    if len(sys.argv) > 1:
        print(ingest_file(Path(sys.argv[1])))
    else:
        for result in ingest_folder():
            print(result)
    print("Stored documents:", list_documents())