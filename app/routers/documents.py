"""Endpoints for uploading and seeding knowledge-base documents."""
import tempfile
import os
import traceback
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException

from app.config import get_settings
from app.models import DocumentMeta
from app.services.document_processor import process_document
from app.services.vector_store import (
    insert_document,
    insert_chunks,
    count_chunks,
    get_document_by_filename,
)

router = APIRouter(prefix="/documents", tags=["documents"])

_BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent


def _allowed(filename: str) -> bool:
    """Return True if the file extension is allowed for ingestion."""
    ext = (Path(filename).suffix or "").lstrip(".").lower()
    return ext in get_settings().allowed_extensions


@router.post("/upload", response_model=DocumentMeta)
async def upload_document(file: UploadFile = File(...)):
    """Upload a single document, process it, and store its chunks."""
    if not file.filename or not _allowed(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Allowed types: {', '.join(get_settings().allowed_extensions)}",
        )
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File too large (max {get_settings().max_upload_mb} MB)")

    try:
        suffix = Path(file.filename).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            chunks = process_document(tmp_path, file.content_type)
            if not chunks:
                raise HTTPException(status_code=400, detail="No text could be extracted from the document")
            doc_id = insert_document(file.filename, file.content_type)
            insert_chunks(doc_id, chunks, metadata={"filename": file.filename})
            return DocumentMeta(id=doc_id, filename=file.filename, content_type=file.content_type)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/seed", response_model=list[DocumentMeta])
def seed_knowledge_base():
    """Index all supported files in the configured knowledge base directory."""
    settings = get_settings()
    kb_dir = _BACKEND_ROOT / settings.knowledge_base_dir
    if not kb_dir.is_dir():
        raise HTTPException(
            status_code=404,
            detail=f"Knowledge base directory not found: {kb_dir}",
        )
    indexed: list[DocumentMeta] = []
    for ext in settings.allowed_extensions:
        for path in kb_dir.glob(f"*.{ext}"):
            if not path.is_file():
                continue
            try:
                # Skip if already indexed
                existing = get_document_by_filename(path.name)
                if existing:
                    indexed.append(DocumentMeta(
                        id=existing["id"],
                        filename=existing["filename"],
                        content_type=existing["content_type"]
                    ))
                    continue

                abs_path = path.resolve()
                chunks = process_document(str(abs_path), content_type=None)
                if not chunks:
                    continue
                doc_id = insert_document(path.name, content_type=None)
                insert_chunks(doc_id, chunks, metadata={"filename": path.name, "source": "knowledge_base"})
                indexed.append(DocumentMeta(id=doc_id, filename=path.name, content_type=None))
            except Exception as e:
                tb = traceback.format_exc()
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to index {path.name}: {str(e)}\n{tb}",
                )
    return indexed
