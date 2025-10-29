FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Put parent of package on sys.path
WORKDIR /app

# System dependencies (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    default-jre-headless \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better caching
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy application code into /app/triagent so we can run as a package
COPY . /app/triagent

# Create non-root user
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

# Run as a package to support relative imports
CMD ["python", "-m", "triagent.main"]

