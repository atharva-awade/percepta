# Percepta -- real-time multi-object perception engine
# Runs the dashboard server with the dependency-free MockDetector by default,
# so the image works end-to-end without any ML weights.
FROM python:3.11-slim

# OpenCV needs a couple of runtime shared libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install runtime dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application.
COPY percepta ./percepta
COPY README.md LICENSE ./

EXPOSE 8000

# Serve the live dashboard on 0.0.0.0:8000 using the mock backend.
CMD ["python", "-m", "percepta", "serve", "--host", "0.0.0.0", "--port", "8000"]
