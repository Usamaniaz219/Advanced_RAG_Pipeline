FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    # Install the locked dependencies into the system interpreter.
    UV_PROJECT_ENVIRONMENT=/usr/local \
    ENV=production

WORKDIR /app

# libgl1/libglib2.0-0 are needed by the OpenCV build that Docling's OCR uses.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Dependencies first, for layer caching. pyproject.toml + uv.lock are the single source of truth.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .

EXPOSE 8080

# Set MILVUS_URI and GOOGLE_API_KEY (or the apikeyliveclass JSON secret) at runtime.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
