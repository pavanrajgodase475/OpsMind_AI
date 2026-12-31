from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from backend.core.config import get_settings
from backend.database.connection import engine

settings = get_settings()

APP_VERSION = "0.1.0"

APP_DESCRIPTION = (
    "Enterprise AI Knowledge & Operations Copilot "
    "powered by Agentic AI and RAG."
)

# Enable interactive API documentation only in development.
is_development = settings.app_env.lower() == "development"

app = FastAPI(
    title=settings.app_name,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    debug=settings.debug,
    docs_url="/docs" if is_development else None,
    redoc_url="/redoc" if is_development else None,
    openapi_url="/openapi.json" if is_development else None,
)

# Load explicitly configured frontend origins.
cors_origins = [
    origin.strip()
    for origin in settings.cors_origins.split(",")
    if origin.strip()
]

# Frontend access configuration.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
    ],
)
# Register API routers.
app.include_router(chat_router)
app.include_router(documents_router)


@app.get("/", tags=["General"])
async def root():
    return {
        "application": settings.app_name,
        "version": APP_VERSION,
        "message": "Welcome to OpsMind AI!",
        "documentation": "/docs" if is_development else None,
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Basic application liveness check."""

    return {
        "status": "healthy",
        "application": settings.app_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/ready", tags=["Health"])
def readiness_check():
    """Verify that the application and database are ready."""

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "ready",
            "application": settings.app_name,
            "database": "connected",
        }

    except SQLAlchemyError:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "application": settings.app_name,
                "database": "unavailable",
            },
        )



@app.get("/api/v1/status", tags=["System"])
async def application_status():
    return {
        "application": settings.app_name,
        "version": APP_VERSION,
        "status": "running",
        "modules": {
            "backend": "initialized",
            "rag": "pending",
            "langchain": "pending",
            "langgraph": "pending",
            "mcp": "pending",
            "database": "pending",
        },
    }