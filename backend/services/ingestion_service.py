
from pathlib import Path

from sqlalchemy.orm import Session

from backend.database.models import Document, DocumentChunk
from backend.services.document_loader import extract_document
from backend.services.chunking import split_document
from backend.services.embedding_service import generate_embeddings
from backend.services.file_hash_service import calculate_file_hash


def ingest_document(file_path: str, db: Session) -> dict:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    file_hash = calculate_file_hash(str(path))

    # Prevent duplicate documents from being ingested.
    existing_document = (
        db.query(Document)
        .filter(Document.sha256_hash == file_hash)
        .first()
    )

    if existing_document:
        raise ValueError(
            f"Duplicate document detected. "
            f"Existing document ID: {existing_document.id}"
        )

    pages = extract_document(str(path))
    chunks = split_document(pages)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    texts = [chunk["content"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    document = Document(
        filename=path.name,
        file_type=path.suffix.lower().lstrip("."),
        file_path=str(path.resolve()),
        sha256_hash=file_hash,
        status="processing",
    )

    try:
        db.add(document)
        db.flush()

        for chunk, embedding in zip(chunks, embeddings):
            if len(embedding) != 384:
                raise ValueError("Invalid embedding dimension.")

            db_chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=chunk["chunk_index"],
                page_number=chunk["page_number"],
                content=chunk["content"],
                embedding=embedding,
            )

            db.add(db_chunk)

        document.status = "completed"
        db.commit()
        db.refresh(document)

    except Exception:
        db.rollback()
        raise

    return {
        "document_id": document.id,
        "filename": document.filename,
        "total_chunks": len(chunks),
        "status": document.status,
    }
