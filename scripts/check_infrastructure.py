import asyncio
import sys
import uuid

from sqlalchemy import text

from app.infrastructure.elasticsearch import (
    check_elasticsearch_connection,
    es_client,
)
from app.infrastructure.milvus import (
    check_milvus_connection,
    milvus_client,
)
from app.infrastructure.postgres import (
    check_postgres_connection,
    engine,
)
from app.infrastructure.redis import (
    check_redis_connection,
    redis_client,
)


async def check_postgres() -> None:
    await check_postgres_connection()

    async with engine.connect() as connection:
        result = await connection.execute(text("SELECT version()"))
        print("[OK] PostgreSQL:", result.scalar_one())


async def check_redis() -> None:
    await check_redis_connection()

    key = f"opspilot:connectivity:{uuid.uuid4().hex}"

    await redis_client.set(key, "ok", ex=30)
    value = await redis_client.get(key)
    await redis_client.delete(key)

    assert value == "ok"

    print("[OK] Redis: SET / GET / DELETE")


async def check_elasticsearch() -> None:
    await check_elasticsearch_connection()

    info = await es_client.info()

    print(
        "[OK] Elasticsearch:",
        info.get("version", {}).get("number"),
    )


async def check_milvus() -> None:
    await check_milvus_connection()

    collections = await asyncio.to_thread(milvus_client.list_collections)

    print("[OK] Milvus collections:", collections)


async def main() -> None:
    checks = [
        ("PostgreSQL", check_postgres),
        ("Redis", check_redis),
        ("Elasticsearch", check_elasticsearch),
        ("Milvus", check_milvus),
    ]

    failed = []

    for name, check in checks:
        try:
            await check()
        except Exception as exc:
            failed.append(name)
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}")

    await es_client.close()
    await redis_client.aclose()
    await engine.dispose()

    await asyncio.to_thread(milvus_client.close)

    if failed:
        print("\nFailed services:", ", ".join(failed))
        sys.exit(1)

    print("\nAll infrastructure checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
