# Evidently monitoring image (Task 9a): pandas 2 + Evidently 0.7.23, no jerisk.
# Target "test" adds pytest and the tests; CI builds it and runs them inside the image.
FROM python:3.11-slim AS runtime
WORKDIR /app
COPY requirements.txt .
# --compile: byte-compile at install, so Python never compiles Evidently's sources at import
# (evidently/descriptors/text_match.py has an invalid escape sequence that warns when compiled).
RUN pip install --no-cache-dir --compile -r requirements.txt \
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
RUN pip install --no-cache-dir --compile -r requirements-test.txt
COPY pytest.ini .
COPY tests ./tests
USER app
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider"]
