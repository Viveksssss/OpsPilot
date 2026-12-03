from elasticsearch import AsyncElasticsearch

from app.core.config import get_settings

settings = get_settings()

es_client = AsyncElasticsearch(
    hosts=[settings.elasticsearch_url],
    request_timeout=10,
    max_retries=2,
    retry_on_timeout=True,
)


async def check_elasticsearch_connection() -> bool:
    """Check Elasticsearch connectivity."""

    await es_client.info()
    return True


async def close_elasticsearch() -> None:
    """Close Elasticsearch client."""

    await es_client.close()
