import asyncio
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.core.config import get_settings
from app.core.exceptions import OpsPilotError
from app.core.logging import setup_logging
from app.infrastructure.elasticsearch import close_elasticsearch
from app.infrastructure.milvus import close_milvus
from app.infrastructure.postgres import close_postgres
from app.infrastructure.redis import close_redis
from app.providers import ModelGateway

settings = get_settings()
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    setup_logging(
        log_level=settings.log_level,
        json_logs=settings.is_production,
    )

    logger.info(
        "application_starting",
        app_name=settings.app_name,
        environment=settings.app_env,
    )

    gateway = ModelGateway()
    app.state.model_gateway = gateway

    try:
        yield
    finally:

        await gateway.close()

        logger.info("application_shutdown_started")

        results = await asyncio.gather(
            close_elasticsearch(),
            close_redis(),
            close_postgres(),
            close_milvus(),
            return_exceptions=True,
        )

        for result in results:
            if isinstance(result, Exception):
                logger.error(
                    "infrastructure_shutdown_failed",
                    error=str(result),
                )

        logger.info("application_shutdown_completed")


def create_app() -> FastAPI:
    """Application factory."""

    application = FastAPI(
        title=settings.app_name,
        description="Enterprise AI Operations and Incident Diagnosis Platform",
        version="0.1.0",
        debug=settings.debug,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        lifespan=lifespan,
    )

    @application.exception_handler(OpsPilotError)
    async def opspilot_exception_handler(
        request: Request,
        exc: OpsPilotError,
    ) -> JSONResponse:
        logger.warning(
            "business_exception",
            path=request.url.path,
            error_code=exc.code,
            error_message=exc.message,
        )

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )

    application.include_router(
        health_router,
        prefix=settings.api_prefix,
    )

    return application


app = create_app()
