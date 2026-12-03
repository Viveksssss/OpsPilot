import asyncio
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.config import get_settings
from app.infrastructure.elasticsearch import check_elasticsearch_connection
from app.infrastructure.milvus import check_milvus_connection
from app.infrastructure.postgres import check_postgres_connection
from app.infrastructure.redis import check_redis_connection

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    environment: str


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return application health status."""

    settings = get_settings()

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/ready")
async def readiness_check() -> JSONResponse:
    """Check whether all infrastructure dependencies are ready."""

    checks = {
        "postgres": check_postgres_connection,
        "redis": check_redis_connection,
        "elasticsearch": check_elasticsearch_connection,
        "milvus": check_milvus_connection,
    }

    async def run_check(check):
        try:
            await asyncio.wait_for(check(), timeout=8)
            return "ok"
        except Exception:
            return "error"

    names = list(checks.keys())

    results = await asyncio.gather(
        *(run_check(check) for check in checks.values())
    )

    details = dict(zip(names, results, strict=True))

    all_ready = all(value == "ok" for value in details.values())

    return JSONResponse(
        status_code=200 if all_ready else 503,
        content={
            "status": "ready" if all_ready else "not_ready",
            "dependencies": details,
        },
    )
