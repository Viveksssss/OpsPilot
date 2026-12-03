from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.postgres_url,
    echo=settings.debug,
    pool_size=10,
    max_overflow=20,
    pool_timeout=30,
    pool_recycle=1800,
    pool_pre_ping=True,
) 

AsyncSessionFactory = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Provide one database session per request or unit of work."""

    async with AsyncSessionFactory() as session:
        yield session


async def check_postgres_connection() -> bool:
    """Check whether PostgreSQL is reachable."""

    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))

    return True


async def close_postgres() -> None:
    """Dispose the SQLAlchemy connection pool."""

    await engine.dispose()
