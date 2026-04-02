FROM python:3.11-slim

WORKDIR /app

# Install uv (fast dependency installer)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy requirements first (for layer caching)
COPY requirements.txt ./

# Install dependencies
RUN uv pip install --system --no-cache -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create non-root user (security best practice)
RUN adduser --disabled-password --gecos "" appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Environment variables
ENV LOG_FORMAT=json
ENV PYTHONUNBUFFERED=1

# Start FastAPI app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]