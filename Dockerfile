# Buddhi API Server
# Main FastAPI application

FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Install PyTorch (CPU version for API, GPU handled by transformer server)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Buddhi transformer package
COPY buddhi_transformer/ /app/buddhi_transformer/
RUN pip install -e /app/buddhi_transformer/

# Copy application code
COPY app/ /app/app/
COPY server/ /app/server/

# Set environment variables
ENV PYTHONPATH=/app
ENV TRANSFORMER_URL=http://transformer:8001

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
