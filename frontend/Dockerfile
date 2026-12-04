FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py api_contract.py display.py ./
COPY templates ./templates
RUN useradd --system --no-create-home app
USER app
ENV API_URL=http://api:8000
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "app:app"]
