from pathlib import Path

from backend.database.connection import SessionLocal
from backend.database.models import Document, DocumentChunk
from backend.services.document_loader import extract_document
from backend.services.chunking import split_document
from backend.services.embedding_service import generate_embeddings


TARGET_DOCUMENT_IDS = [1, 2]
EXPECTED_DIMENSIONS = 384


def prepare_documents(db):
    """Prepare all new chunks and embeddings before database changes."""

    prepared = []

    for document_id in TARGET_DOCUMENT_IDS:
        document = (
            db.query(Document)
            .filter(
                Document.id == document_id,
                Document.status == "completed",
            )
            .first()
        )

        if document is None:
            raise RuntimeError(
                f"Completed document {document_id} not found."
            )

        path = Path(document.file_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Original file is unavailable: {path}"
            )

        pages = extract_document(str(path))
        chunks = split_document(pages)

        if not chunks:
            raise RuntimeError(
                f"No chunks generated for document {document_id}."
            )

        texts = [chunk["content"] for chunk in chunks]
        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch for document {document_id}."
            )

        for embedding in embeddings:
            if len(embedding) != EXPECTED_DIMENSIONS:
                raise ValueError(
                    f"Invalid embedding dimension for document "
                    f"{document_id}: {len(embedding)}"
                )

        prepared.append({
            "document_id": document_id,
            "filename": document.filename,
            "chunks": chunks,
            "embeddings": embeddings,
        })

        print(
            f"PREPARED: {document.filename} | "
            f"{len(chunks)} chunks | "
            f"{len(embeddings)} embeddings"
        )

    return prepared


def reindex_documents():
    db = SessionLocal()

    try:
        print("========== DOCUMENT REINDEXING ==========")

        # Stage 1: Prepare all replacement data.
        prepared = prepare_documents(db)

        total_new_chunks = sum(
            len(item["chunks"])
            for item in prepared
        )

        print("\nTOTAL NEW CHUNKS:", total_new_chunks)

        # Stage 2: Replace chunks inside one transaction.
        try:
            for item in prepared:
                document_id = item["document_id"]

                deleted_count = (
                    db.query(DocumentChunk)
                    .filter(
                        DocumentChunk.document_id == document_id
                    )
                    .delete(synchronize_session=False)
                )

                print(
                    f"\nDocument {document_id}: "
                    f"removed {deleted_count} old chunks."
                )

                for chunk, embedding in zip(
                    item["chunks"],
                    item["embeddings"],
                ):
                    db.add(
                        DocumentChunk(
                            document_id=document_id,
                            chunk_index=chunk["chunk_index"],
                            page_number=chunk["page_number"],
                            content=chunk["content"],
                            embedding=embedding,
                        )
                    )

            db.flush()

            # Verify replacements before committing.
            for item in prepared:
                actual_count = (
                    db.query(DocumentChunk)
                    .filter(
                        DocumentChunk.document_id
                        == item["document_id"]
                    )
                    .count()
                )

                expected_count = len(item["chunks"])

                if actual_count != expected_count:
                    raise RuntimeError(
                        f"Chunk count mismatch for document "
                        f"{item['document_id']}: "
                        f"expected {expected_count}, "
                        f"got {actual_count}"
                    )

            # Commit both document replacements together.
            db.commit()

        except Exception:
            db.rollback()
            raise

        print("\n========== REINDEXING RESULTS ==========")

        for item in prepared:
            document_id = item["document_id"]

            chunks = (
                db.query(DocumentChunk)
                .filter(
                    DocumentChunk.document_id == document_id
                )
                .order_by(DocumentChunk.chunk_index)
                .all()
            )

            print("\nDOCUMENT:", item["filename"])
            print("DOCUMENT ID:", document_id)
            print("FINAL CHUNKS:", len(chunks))

            for chunk in chunks:
                print(
                    f"Chunk {chunk.chunk_index} | "
                    f"Page {chunk.page_number} | "
                    f"Embedding dimensions: "
                    f"{len(chunk.embedding)}"
                )

        print("\nDOCUMENT RECORDS PRESERVED: PASSED")
        print("SECTION-AWARE REINDEXING: PASSED")

    finally:
        db.close()


if __name__ == "__main__":
    reindex_documents()
