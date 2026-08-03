"""Document parsing and chunking utilities used by the RAG pipeline."""
import re
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader
from docx import Document as DocxDocument

from app.config import get_settings


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path, strict=False)
    if reader.pages is None:
        return ""
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def extract_text_from_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    paragraphs = []
    for p in doc.paragraphs:
        if p.text.strip():
            if p.style and "heading" in p.style.name.lower():
                paragraphs.append(f"\n\n## {p.text}\n")
            else:
                paragraphs.append(p.text)
    return "\n\n".join(paragraphs)


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def extract_text_from_md(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def extract_text(file_path: str, content_type: str = None) -> str:
    path = Path(file_path)
    ext = (path.suffix or "").lstrip(".").lower()
    if content_type and "pdf" in content_type:
        ext = "pdf"
    elif content_type and ("word" in content_type or "document" in content_type):
        ext = "docx"

    if ext == "pdf":
        return extract_text_from_pdf(file_path)
    if ext == "docx":
        return extract_text_from_docx(file_path)
    if ext in ("txt", "md", "markdown"):
        return extract_text_from_txt(file_path) if ext == "txt" else extract_text_from_md(file_path)
    raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[str]:
    settings = get_settings()
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            break_at = max(
                text.rfind("\n\n", start, end),
                text.rfind(". ", start, end),
                text.rfind(" ", start, end),
            )
            if break_at > start:
                end = break_at + 1

        chunk = text[start:end].strip()
        if chunk and len(chunk) > 20:
            chunks.append(chunk)

        start = end - overlap
        if start >= len(text):
            break

    return chunks


def process_document(file_path: str, content_type: str = None) -> list[str]:
    text = extract_text(file_path, content_type)
    return chunk_text(text)
