# Evidently monitoring image (Task 9a): pandas 2 + Evidently 0.7.23, no jerisk.
# Target "test" adds pytest and the tests; CI builds it and runs them inside the image.
FROM python:3.11-slim AS runtime
WORKDIR /app
COPY requirements.txt .
# pip compiles the installed modules to bytecode, so Python never recompiles Evidently's
# sources (one has an invalid escape sequence that warns at compile time).
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --system --no-create-home app
COPY app.py .
# DO_NOT_TRACK switches off Evidently's usage telemetry.
ENV DO_NOT_TRACK=1 \
    MONITORING_INTERVAL_SEC=120 \
    PYTHONUNBUFFERED=1
USER app
CMD ["python", "app.py"]

FROM runtime AS test
USER root
COPY requirements-test.txt .
RUN pip install --no-cache-dir -r requirements-test.txt
COPY pytest.ini .
COPY tests ./tests
USER app
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider"]
