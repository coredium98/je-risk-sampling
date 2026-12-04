FROM python:3.11-slim-bookworm
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir . "psycopg[binary]==3.3.9" "httpx==0.29.0" && mkdir -p /control
COPY simulator/*.py simulator/
CMD ["python", "-m", "simulator.run"]
