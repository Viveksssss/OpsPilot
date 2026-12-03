import asyncio

from pymilvus import MilvusClient

from app.core.config import get_settings

settings = get_settings()

milvus_client = MilvusClient(
    uri=settings.milvus_uri,
)


async def check_milvus_connection() -> bool:
    """Check Milvus connectivity."""

    await asyncio.to_thread(
        milvus_client.list_collections
    )

    return True

async def close_milvus() -> None:
    """Close Milvus client."""

    await asyncio.to_thread(
        milvus_client.close
    )
