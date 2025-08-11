# Medical vs Non-Medical Image Classifier Docker Image
FROM python:3.9-slim

# Set build arguments
ARG BUILD_DATE
ARG VCS_REF
ARG VERSION=0.1.0

# Add metadata labels
LABEL maintainer="Harsh Patare <harshvardhanpatare@gmail.com>" \
      org.opencontainers.image.title="Medical vs Non-Medical Classifier" \
      org.opencontainers.image.description="Image classification system to distinguish medical from non-medical images" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.url="https://github.com/Harshawardhan2209/medical-vs-nonmedical-classifier" \
      org.opencontainers.image.source="https://github.com/Harshawardhan2209/medical-vs-nonmedical-classifier" \
      org.opencontainers.image.vendor="Harsh Patare" \
      org.opencontainers.image.licenses="MIT"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# Create non-root user for security
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Core system packages
    curl \
    wget \
    gnupg2 \
    ca-certificates \
    # Image processing libraries
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    # PDF processing
    libfontconfig1 \
    libfreetype6 \
    # Development tools (can be removed in production)
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Set working directory
WORKDIR /app

# Copy requirements first for better layer caching
COPY requirements.txt .
COPY setup.py .
COPY README.md .

# Install Python dependencies
# Install PyTorch CPU version for smaller image size
RUN pip install --upgrade pip wheel setuptools && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    # Clean pip cache
    pip cache purge

# Copy application code
COPY src/ src/
COPY tests/ tests/
COPY medical_classifier.py .
COPY notebooks/ notebooks/

# Install the package in development mode
RUN pip install -e .

# Create necessary directories
RUN mkdir -p /app/checkpoints /app/data /app/temp /app/logs

# Change ownership to non-root user
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port for potential web interface (future enhancement)
EXPOSE 8000

# Add health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import src; print('Health check passed')" || exit 1

# Set default command
CMD ["python", "medical_classifier.py", "--help"]

# Multi-stage build for production
FROM python:3.9-slim as production

# Copy build arguments to production stage
ARG BUILD_DATE
ARG VCS_REF
ARG VERSION=0.1.0

# Add metadata labels
LABEL maintainer="Harsh Patare <harshvardhanpatare@gmail.com>" \
      org.opencontainers.image.title="Medical vs Non-Medical Classifier" \
      org.opencontainers.image.description="Image classification system to distinguish medical from non-medical images" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${VCS_REF}"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Create non-root user
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libfontconfig1 \
    libfreetype6 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Set working directory
WORKDIR /app

# Copy only necessary files from the previous stage or host
COPY --from=0 /app /app

# Ensure proper ownership
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import src; print('Health check passed')" || exit 1

# Default command
CMD ["python", "medical_classifier.py", "--help"]
