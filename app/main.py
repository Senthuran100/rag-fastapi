"""
main.py
FastAPI routes that tie ingestion, retrieval and the LLM together,
plus the web UI and a route to open the original uploaded files.

Run with:  uvicorn app.main:app --reload
Web UI:    http://127.0.0.1:8000/
API docs:  http://127.0.0.1:8000/docs
"""

import shutil
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.ingest import (
    SUPPORTED_EXTENSIONS,
    UPLOAD_DIR,
    delete_document,
    ingest_file,
    ingest_folder,
    list_documents,
)
from app.llm import answer_question

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Simple RAG API", version="0.2.0")


# ---------------------------------------------------------------- schemas ----
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Your question")
    history: List[ChatMessage] = Field(
        default_factory=list, description="Earlier messages in this chat"
    )
    top_k: int = Field(4, ge=1, le=10, description="How many chunks to retrieve")
    filename: Optional[str] = Field(None, description="Only search this document")
    min_score: Optional[float] = Field(
        None, ge=0, le=1, description="Drop chunks below this similarity"
    )


# ----------------------------------------------------------------- routes ----
@app.get("/", include_in_schema=False)
def index():
    """Serve the web UI."""
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(
            status_code=404,
            detail="UI not found. Expected app/static/index.html",
        )
    return FileResponse(page)


@app.get("/health")
def health():
    return {"status": "ok", "message": "RAG API is running. See /docs"}


@app.get("/files/{filename}")
def get_file(filename: str):
    """Open an uploaded file (PDFs open in the browser, so #page=N works)."""
    filename = Path(filename).name  # block path tricks like ../../etc/passwd
    path = UPLOAD_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"'{filename}' not found")

    media_types = {
        ".pdf": "application/pdf",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/plain; charset=utf-8",  # show markdown as text, not download
    }
    return FileResponse(
        path,
        media_type=media_types.get(path.suffix.lower()),
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    """Save an uploaded file to data/uploads and ingest it."""
    # Path(...).name strips any folders, so "../../x" can't escape the upload dir
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()

    if not filename or ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    destination = UPLOAD_DIR / filename
    with open(destination, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = ingest_file(destination)
    except Exception as e:
        destination.unlink(missing_ok=True)  # don't keep a file we couldn't ingest
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return result


@app.post("/ask")
def ask(request: AskRequest):
    """Ask a question about the uploaded documents."""
    try:
        return answer_question(
            question=request.question,
            history=[{"role": m.role, "content": m.content} for m in request.history],
            top_k=request.top_k,
            filename=request.filename,
            min_score=request.min_score,
        )
    except RuntimeError as e:
        # e.g. Ollama is not running or the model is not pulled
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/documents")
def documents():
    """List ingested documents and how many chunks each has."""
    return {"documents": list_documents()}


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    """Delete a document's chunks from the vector store and its file from disk."""
    filename = Path(filename).name
    deleted_chunks = delete_document(filename)

    file_path = UPLOAD_DIR / filename
    file_existed = file_path.exists()
    if file_existed:
        file_path.unlink()

    if deleted_chunks == 0 and not file_existed:
        raise HTTPException(status_code=404, detail=f"'{filename}' not found")

    return {
        "filename": filename,
        "deleted_chunks": deleted_chunks,
        "file_deleted": file_existed,
    }


@app.post("/reindex")
def reindex():
    """Ingest any files dropped directly into data/uploads (already-known files are skipped)."""
    return {"results": ingest_folder()}