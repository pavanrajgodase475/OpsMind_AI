from backend.database.connection import engine
from backend.database.base import Base

# Import models so SQLAlchemy registers their tables.
from backend.database.models import Document, DocumentChunk


def init_db():
    print("Initializing OpsMind AI database...")

    # Ensure pgvector is enabled.
    from sqlalchemy import text

    with engine.begin() as connection:
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector")
        )

    # Create all registered tables.
    Base.metadata.create_all(bind=engine)

    print("DATABASE INITIALIZATION SUCCESSFUL")
    print("Created tables:")

    for table_name in Base.metadata.tables:
        print(f"- {table_name}")


if __name__ == "__main__":
    init_db()
