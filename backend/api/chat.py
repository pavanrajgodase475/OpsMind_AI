import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.database.models import User
from backend.schemas.chat import ChatRequest, ChatResponse
from backend.services.llm_service import get_llm_configuration
from backend.services.rag_service import answer_question


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat_with_opsmind(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: Annotated[
        User,
        Depends(get_current_user),
    ] = None,
):
    try:
        settings = get_settings()
        _, model_name = get_llm_configuration(settings)

        result = await answer_question(
            query=request.message,
            db=db,
            top_k=5,
        )

        return ChatResponse(
            answer=result["answer"],
            model=model_name,
            status=result["status"],
            sources=result["sources"],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError:
        logger.exception("AI service configuration error.")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration or availability error.",
        ) from None

    except Exception:
        logger.exception("RAG chat request failed.")
        raise HTTPException(
            status_code=502,
            detail="AI request failed. Check server logs.",
        ) from None