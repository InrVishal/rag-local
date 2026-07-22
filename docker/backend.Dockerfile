# Backend image: FastAPI + PyMuPDF + SentenceTransformers + ChromaDB + Tesseract.
# Python 3.12 is used here for the broadest ML-wheel coverage.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

# System deps: Tesseract for OCR, libgl/libglib for image handling.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY README.md /app/README.md
RUN pip install --upgrade pip && pip install -e /app/backend

# Copy the application source.
COPY backend /app/backend

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
