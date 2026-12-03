
# OpsPilot

Enterprise AI Operations and Incident Diagnosis Platform.

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- Pydantic Settings
- structlog
- uv

## Development

Install dependencies:

```bash
uv sync
```

Copy environment configuration:

```bash
cp .env.example .env
```

Run development server:

```bash
uv run uvicorn app.main:app --reload
```

Run tests:

```bash
uv run pytest
```

Run code checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

## API

Health check:

```text
GET /api/v1/health
```

API documentation:

```text
http://127.0.0.1:8000/docs
```
