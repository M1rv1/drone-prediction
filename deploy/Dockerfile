# drone prediction backend - Dockerfile
# Build: docker build -t drone-prediction-backend -f deploy/Dockerfile .
# Run: docker run -d --name drone-prediction -p 8000:8000 --env-file .env -v "$(pwd)/!DB:/app/!DB" drone-prediction-backend

FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r drone_prediction && useradd -r -g drone_prediction drone_prediction

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY backend/requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ /app/backend/

# Create necessary directories
RUN mkdir -p /app/backend/model/catboost_info /app/backend/!stabledata /app/!DB && \
    chown -R drone_prediction:drone_prediction /app

# Switch to non-root user
USER drone_prediction

# Environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')"

# Run application
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]