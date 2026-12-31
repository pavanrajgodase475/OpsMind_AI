from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    id: int
    filename: str
    file_type: str
    status: str
    uploaded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentResponse]


class DocumentDetailResponse(DocumentResponse):
    total_chunks: int


class DocumentDeleteResponse(BaseModel):
    message: str
    document_id: int
    filename: str
    deleted_chunks: int
