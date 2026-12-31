from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine import URL
from dotenv import load_dotenv
import os

load_dotenv()

database_url = os.getenv("DATABASE_URL")

if not database_url:
    raise RuntimeError("DATABASE_URL is missing from .env")

engine = create_engine(
    database_url,
    pool_pre_ping=True,
)

try:
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT version()")
        )
        print("POSTGRESQL CONNECTION SUCCESSFUL")
        print(result.scalar())

        extension = connection.execute(
            text("""
                SELECT extname, extversion
                FROM pg_extension
                WHERE extname = 'vector'
            """)
        ).fetchone()

        if extension:
            print(f"PGVECTOR ACTIVE: {extension.extname} {extension.extversion}")
        else:
            print("WARNING: pgvector extension not found.")

except SQLAlchemyError:
    print("DATABASE CONNECTION FAILED.")
    raise

finally:
    engine.dispose()
