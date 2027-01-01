from pathlib import Path
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.core.security import get_current_user, require_admin
from backend.database.connection import get_db
from backend.database.models import Document, DocumentChunk, User
from backend.schemas.document import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
)
from backend.services.ingestion_service import ingest_document


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

UPLOAD_DIR = Path("data/uploads")
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE = 10 * 1024 * 1024
READ_CHUNK_SIZE = 1024 * 1024


@router.get("", response_model=DocumentListResponse)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    documents = (
        db.query(Document)
        .order_by(Document.uploaded_at.desc())
        .all()
    )

    return {
        "total": len(documents),
        "documents": documents,
    }


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {
        "id": document.id,
        "filename": document.filename,
        "file_type": document.file_type,
        "status": document.status,
        "uploaded_at": document.uploaded_at,
        "total_chunks": len(document.chunks),
    }


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    upload_root = UPLOAD_DIR.resolve()
    stored_path = Path(document.file_path).resolve()

    if not stored_path.is_relative_to(upload_root):
        raise HTTPException(
            status_code=409,
            detail="Stored file is outside the permitted upload directory.",
        )

    filename = document.filename

    deleted_chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .count()
    )

    try:
        db.delete(document)
        db.commit()

    except Exception:
        db.rollback()
        logger.exception("Database document deletion failed.")
        raise HTTPException(
            status_code=500,
            detail="Document deletion failed. Check server logs.",
        ) from None

    file_deleted = False

    try:
        if stored_path.is_file():
            stored_path.unlink()
            file_deleted = True

    except OSError:
        logger.exception(
            "Document database record deleted, but file cleanup failed: %s",
            stored_path,
        )

    message = "Document and associated chunks deleted successfully."

    if not file_deleted and stored_path.exists():
        message = (
            "Document and chunks deleted, but physical file cleanup failed."
        )
    elif not file_deleted:
        message = (
            "Document and associated chunks deleted. "
            "Stored file was already missing."
        )

    return {
        "message": message,
        "document_id": document_id,
        "filename": filename,
        "deleted_chunks": deleted_chunks,
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if not original_name or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    safe_filename = f"{uuid4().hex}{extension}"
    destination = UPLOAD_DIR / safe_filename
    total_size = 0

    try:
        with destination.open("wb") as output_file:
            while True:
                content = await file.read(READ_CHUNK_SIZE)

                if not content:
                    break

                total_size += len(content)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 10 MB upload limit.",
                    )

                output_file.write(content)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        result = ingest_document(
            file_path=str(destination.resolve()),
            db=db,
        )

        return {
            "message": "Document uploaded and processed successfully.",
            **result,
        }

    except ValueError as exc:
        destination.unlink(missing_ok=True)

        if "Duplicate document detected" in str(exc):
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

        logger.warning("Document validation failed: %s", exc)
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        destination.unlink(missing_ok=True)
        logger.exception("Document upload or ingestion failed.")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check server logs.",
        ) from None

    finally:
        await file.close()