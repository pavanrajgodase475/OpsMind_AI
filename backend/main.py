
from datetime import datetime, timezone
from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Application configuration
APP_NAME = "OpsMind AI"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = (
    "Enterprise AI Knowledge & Operations Copilot "
    "powered by Agentic AI and RAG."
)

# Initialize FastAPI
app = FastAPI(
    title=APP_NAME,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Frontend development access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)
app.include_router(documents_router)

# Root endpoint
@app.get("/", tags=["General"])
async def root():
    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "message": "Welcome to OpsMind AI!",
        "documentation": "/docs",
    }


# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "application": APP_NAME,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# Application status endpoint
@app.get("/api/v1/status", tags=["System"])
async def application_status():
    return {
        "application": APP_NAME,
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
