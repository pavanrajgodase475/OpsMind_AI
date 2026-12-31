from pathlib import Path

import pymupdf
from docx import Document as WordDocument


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def extract_pdf(file_path: str) -> list[dict]:
    """Extract text from each page of a PDF."""

    extracted_pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text").strip()

            if content:
                extracted_pages.append({
                    "page_number": page_number,
                    "content": content,
                })

    return extracted_pages


def extract_docx(file_path: str) -> list[dict]:
    """Extract paragraphs from a Word document."""

    document = WordDocument(file_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    content = "\n".join(paragraphs)

    if not content:
        return []

    return [{
        "page_number": None,
        "content": content,
    }]


def extract_document(file_path: str) -> list[dict]:
    """Extract text from a supported document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {path}"
        )

    extension = path.suffix.lower()

    if extension == ".pdf":
        pages = extract_pdf(str(path))

    elif extension == ".docx":
        pages = extract_docx(str(path))

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    if not pages:
        raise ValueError(
            "No extractable text found in the document. "
            "Scanned PDFs may require OCR."
        )

    return pages
