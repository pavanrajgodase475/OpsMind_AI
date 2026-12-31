from sqlalchemy.orm import Session
from langchain_core.messages import SystemMessage, HumanMessage

from backend.services.llm_service import get_llm
from backend.services.retrieval_service import retrieve_relevant_chunks
from backend.services.reranking_service import rerank_chunks


def extract_response_text(content) -> str:
    """Convert LLM response content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):
                text_value = block.get("text")

                if isinstance(text_value, str):
                    parts.append(text_value)

        return "\n".join(parts)

    return str(content)


async def answer_question(
    query: str,
    db: Session,
    top_k: int = 5,
) -> dict:
    """Answer questions using hybrid retrieval and cross-encoder reranking."""

    if not query.strip():
        raise ValueError("Question cannot be empty.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    # Step 1: Retrieve additional candidates using hybrid search.
    candidate_k = min(top_k * 4, 20)

    candidate_chunks = retrieve_relevant_chunks(
        query=query,
        db=db,
        top_k=candidate_k,
    )

    if not candidate_chunks:
        return {
            "answer": (
                "I could not find relevant information "
                "in the available company documents."
            ),
            "sources": [],
            "status": "no_context",
        }

    # Step 2: Rerank candidates using the cross-encoder.
    retrieved_chunks = rerank_chunks(
        query=query,
        chunks=candidate_chunks,
        top_k=top_k,
    )

    if not retrieved_chunks:
        return {
            "answer": (
                "I could not find relevant information "
                "in the available company documents."
            ),
            "sources": [],
            "status": "no_context",
        }

    # Step 3: Build context with descriptive source references.
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        page_label = (
            str(chunk["page_number"])
            if chunk["page_number"] is not None
            else "Not available"
        )

        source_label = (
            f"[Source {index}: "
            f"File: {chunk['filename']}, "
            f"Document ID: {chunk['document_id']}, "
            f"Page: {page_label}]"
        )

        context_parts.append(
            f"{source_label}\n{chunk['content']}"
        )

    context = "\n\n".join(context_parts)

        # Step 4: Prepare grounded LLM instructions.
    system_message = SystemMessage(
        content=(
            "You are OpsMind AI, an enterprise knowledge "
            "and operations assistant.\n\n"

            "GROUNDING RULES:\n"
            "1. Answer using only the provided company document context.\n"
            "2. Never invent facts, figures, policies, or documented recommendations.\n"
            "3. Never present an inference or assumption as a fact from the report.\n"
            "4. Do not expand or change a documented recommendation.\n"
            "5. If the report says to review unused subscriptions, "
            "do not claim it explicitly recommends cancelling them.\n"
            "6. You may provide additional useful suggestions, but clearly "
            "label them as 'Additional recommendation (inferred)'.\n"
            "7. Clearly distinguish reported problems, documented "
            "recommendations, and your own inferences.\n"
            "8. If the context does not contain enough information, "
            "explain what is missing.\n\n"

            "CITATION RULES:\n"
            "9. Cite every factual claim using the exact source labels "
            "provided in the document context.\n"
            "10. Include the filename and page in citations.\n"
            "11. Never invent a source, filename, page, or citation.\n\n"

            "ANSWER QUALITY:\n"
            "12. Answer every part of the user's question.\n"
            "13. Use clear tables or numbered lists when useful.\n"
            "14. Avoid repeating the same information.\n"
            "15. Keep the answer concise, accurate, and professionally written."
        )
    )

    human_message = HumanMessage(
        content=(
            f"COMPANY DOCUMENT CONTEXT:\n\n"
            f"{context}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            f"Provide a clear and useful answer with source citations."
        )
    )

    # Step 5: Generate the grounded answer.
    llm = get_llm()

    response = await llm.ainvoke(
        [system_message, human_message]
    )

    answer = extract_response_text(response.content)

    # Step 6: Return detailed source attribution.
    sources = [
        {
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "filename": chunk["filename"],
            "file_type": chunk["file_type"],
            "uploaded_at": chunk["uploaded_at"],
            "page_number": chunk["page_number"],
            "similarity_score": chunk["similarity_score"],
            "vector_rank": chunk["vector_rank"],
            "keyword_rank": chunk["keyword_rank"],
            "hybrid_score": chunk["hybrid_score"],
            "rerank_score": chunk["rerank_score"],
            "rerank_rank": chunk["rerank_rank"],
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer,
        "sources": sources,
        "status": "success",
    }
