from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.exceptions import ResourceNotFoundError


def test_business_exception_handler() -> None:
    app = FastAPI()

    @app.get("/test-error")
    async def raise_error():
        raise ResourceNotFoundError("Task does not exist")

    @app.exception_handler(ResourceNotFoundError)
    async def handle_error(request, exc: ResourceNotFoundError):
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )

    client = TestClient(app)

    response = client.get("/test-error")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "RESOURCE_NOT_FOUND"
