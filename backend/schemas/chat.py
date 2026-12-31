from datetime import datetime

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Question sent to OpsMind AI.",
    )


class SourceReference(BaseModel):
    document_id: int
    chunk_id: int
    filename: str
    file_type: str
    uploaded_at: datetime
    page_number: int | None
    similarity_score: float | None
    vector_rank: int | None
    keyword_rank: int | None
    hybrid_score: float
    rerank_score: float
    rerank_rank: int


class ChatResponse(BaseModel):
    answer: str
    model: str
    status: str
    sources: list[SourceReference] = Field(
        default_factory=list
    )
