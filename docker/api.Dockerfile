# Model API image (Task 6): the jerisk package served by uvicorn on port 8000.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && useradd --system --create-home app

USER app
# Keep a model refresh short when the MLflow server is unreachable (MLflow retries by default).
# No git in the image: keep GitPython quiet when MLflow probes for it.
ENV GIT_PYTHON_REFRESH=quiet \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=30 \
    MODEL_REFRESH_SECONDS=60
EXPOSE 8000
CMD ["uvicorn", "jerisk.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
