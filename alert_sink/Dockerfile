FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py ./
RUN useradd --system --no-create-home app
USER app
EXPOSE 8080
# No control socket: the sink does not use gunicornc, and the default path ($HOME/.gunicorn)
# is not writable for this home-less user (startup logged "Permission denied").
# The flag exists since gunicorn 25.1.0 (requirements.txt pins 27.0.1).
CMD ["gunicorn", "--no-control-socket", "--bind", "0.0.0.0:8080", "app:app"]
