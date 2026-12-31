import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import Document, DocumentChunk
from backend.services.embedding_service import generate_query_embedding


RRF_K = 60


def _apply_metadata_filters(
    statement,
    document_id: int | None,
    file_type: str | None,
):
    statement = statement.where(
        Document.status == "completed",
    )

    if document_id is not None:
        statement = statement.where(
            Document.id == document_id
        )

    if file_type is not None:
        statement = statement.where(
            Document.file_type == file_type
        )

    return statement


def _normalize_content(content: str) -> str:
    """Normalize whitespace and case for duplicate detection."""

    return re.sub(
        r"\s+",
        " ",
        content,
    ).strip().casefold()


def _deduplicate_search_results(results: list) -> list:
    """
    Keep one result for each unique chunk content.

    Search results must be ordered by relevance, followed by
    document upload time and ID. Therefore, when identical
    content exists in multiple documents, the earliest
    uploaded document is preferred when relevance is tied.
    """

    unique_results = []
    seen_content = set()

    for row in results:
        chunk = row[0]

        normalized_content = _normalize_content(
            chunk.content
        )

        if not normalized_content:
            continue

        if normalized_content in seen_content:
            continue

        seen_content.add(normalized_content)
        unique_results.append(row)

    return unique_results

def _reciprocal_rank_fusion(
    vector_results: list,
    keyword_results: list,
) -> list[dict]:
    """
    Combine vector and keyword rankings using
    Reciprocal Rank Fusion (RRF).
    """

    combined_results = {}

    # Process vector search results.
    for rank, row in enumerate(
        vector_results,
        start=1,
    ):
        (
            chunk,
            filename,
            document_file_type,
            uploaded_at,
            similarity_distance,
        ) = row

        combined_results[chunk.id] = {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "filename": filename,
            "file_type": document_file_type,
            "uploaded_at": uploaded_at,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "content": chunk.content,
            "distance": float(similarity_distance),
            "similarity_score": (
                1.0 - float(similarity_distance)
            ),
            "vector_rank": rank,
            "keyword_rank": None,
            "hybrid_score": 1.0 / (RRF_K + rank),
        }

    # Process keyword search results.
    for rank, row in enumerate(
        keyword_results,
        start=1,
    ):
        (
            chunk,
            filename,
            document_file_type,
            uploaded_at,
            _,
        ) = row

        if chunk.id in combined_results:
            combined_results[chunk.id]["keyword_rank"] = rank

            combined_results[chunk.id]["hybrid_score"] += (
                1.0 / (RRF_K + rank)
            )

        else:
            combined_results[chunk.id] = {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "filename": filename,
                "file_type": document_file_type,
                "uploaded_at": uploaded_at,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "distance": None,
                "similarity_score": None,
                "vector_rank": None,
                "keyword_rank": rank,
                "hybrid_score": 1.0 / (RRF_K + rank),
            }

    return sorted(
        combined_results.values(),
        key=lambda item: item["hybrid_score"],
        reverse=True,
    )

def retrieve_relevant_chunks(
    
    query: str,
    db: Session,
    top_k: int = 5,
    document_id: int | None = None,
    file_type: str | None = None,
) -> list[dict]:

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    if document_id is not None and document_id <= 0:
        raise ValueError("document_id must be a positive integer.")

    if file_type is not None:
        file_type = file_type.strip().lower().lstrip(".")

        if not file_type:
            raise ValueError("file_type cannot be empty.")

    candidate_k = min(top_k * 4, 80)

    # Retrieve a larger pool to allow duplicate removal
    # before selecting the final candidate set.
    search_pool_k = min(candidate_k * 4, 320)

    # 1. VECTOR SEARCH

    query_embedding = generate_query_embedding(query)

    distance = DocumentChunk.embedding.cosine_distance(
        query_embedding
    )

    vector_statement = (
        select(
            DocumentChunk,
            Document.filename,
            Document.file_type,
            Document.uploaded_at,
            distance.label("distance"),
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(
            DocumentChunk.embedding.is_not(None),
        )
    )

    vector_statement = _apply_metadata_filters(
        vector_statement,
        document_id,
        file_type,
    )

    vector_statement = (
        vector_statement
        .order_by(
            distance,
            Document.uploaded_at.asc(),
            Document.id.asc(),
            DocumentChunk.chunk_index.asc(),
        )
        .limit(search_pool_k)
    )

    vector_results = db.execute(
        vector_statement
    ).all()

    # Remove duplicate content before assigning vector ranks.
    vector_results = _deduplicate_search_results(
        vector_results
    )[:candidate_k]

    # 2. OR-BASED KEYWORD SEARCH

    document_text = func.to_tsvector(
        "english",
        DocumentChunk.content,
    )

    query_lexemes = func.array_to_string(
        func.tsvector_to_array(
            func.to_tsvector(
                "english",
                query,
            )
        ),
        " | ",
    )

    search_query = func.to_tsquery(
        "english",
        query_lexemes,
    )

    keyword_rank = func.ts_rank_cd(
        document_text,
        search_query,
    )

    keyword_statement = (
        select(
            DocumentChunk,
            Document.filename,
            Document.file_type,
            Document.uploaded_at,
            keyword_rank.label("keyword_rank"),
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(
            document_text.op("@@")(search_query),
        )
    )

    keyword_statement = _apply_metadata_filters(
        keyword_statement,
        document_id,
        file_type,
    )

    keyword_statement = (
        keyword_statement
        .order_by(
            keyword_rank.desc(),
            Document.uploaded_at.asc(),
            Document.id.asc(),
            DocumentChunk.chunk_index.asc(),
        )
        .limit(search_pool_k)
    )

    keyword_results = db.execute(
        keyword_statement
    ).all()

    # Remove duplicate content before assigning keyword ranks.
    keyword_results = _deduplicate_search_results(
        keyword_results
    )[:candidate_k]

     # 3. RECIPROCAL RANK FUSION

    ranked_results = _reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    # 4. FINAL HYBRID RANKING

    return ranked_results[:top_k]  