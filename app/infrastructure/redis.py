from redis.asyncio import Redis

from app.core.config import get_settings

settings = get_settings()

redis_client: Redis = Redis.from_url(
    settings.redis_url,
    encoding="utf-8",
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=5,
    health_check_interval=30,
)


async def check_redis_connection() -> bool:
    """Check Redis connectivity."""

    return bool(await redis_client.ping())


async def close_redis() -> None:
    """Close the Redis connection pool."""

    await redis_client.aclose()
