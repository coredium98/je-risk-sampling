FROM python:3.11-slim-bookworm
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir . && mkdir -p /control
COPY simulator/*.py simulator/
COPY simulator/data/ simulator/data/
CMD ["python", "-m", "simulator.run"]
