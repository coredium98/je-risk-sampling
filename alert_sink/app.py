"""alert-sink: the Grafana webhook contact point. It logs every notification it receives.

Each notification becomes one JSON line on stdout, so ``docker compose logs alert-sink`` is the
proof of delivery. The line holds the receiver, status, title, one summary per alert
(``alertname``, ``status``, ``startsAt``) and the full payload as Grafana sent it.

Endpoints:

- ``POST /alerts``: a Grafana webhook notification (a JSON object). Answers
  ``{"received": <number of alerts>}``; a body that is not a JSON object answers 400, a body
  over 1 MiB answers 413 (both logged as ``rejected``, the body cut to its first 1000 characters).
- ``GET /health``: ``{"status": "ok"}``.

Run with ``gunicorn app:app`` (see ``Dockerfile``).
"""

import json
import logging
import sys

from flask import Flask, request
from werkzeug.exceptions import RequestEntityTooLarge

LOGGER_NAME = "alert_sink"
MAX_BODY_BYTES = 1024 * 1024
LOGGED_BODY_CHARS = 1000


def _stdout_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    # One stdout handler, bound to the current sys.stdout (re-bound on every create_app).
    for handler in [h for h in logger.handlers if getattr(h, "alert_sink_stdout", False)]:
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.alert_sink_stdout = True
    logger.addHandler(handler)
    return logger


def _alert_summary(alert) -> dict:
    alert = alert if isinstance(alert, dict) else {}
    labels = alert.get("labels")
    labels = labels if isinstance(labels, dict) else {}
    return {
        "alertname": labels.get("alertname"),
        "status": alert.get("status"),
        "startsAt": alert.get("startsAt"),
    }


def create_app() -> Flask:
    app = Flask(__name__)
    # Flask answers 413 for a larger body (RequestEntityTooLarge, handled below).
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    logger = _stdout_logger()

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        # The body is not read in full; only its first characters are logged.
        head = request.environ["wsgi.input"].read(LOGGED_BODY_CHARS)
        logger.warning(
            json.dumps(
                {
                    "event": "rejected",
                    "reason": "body larger than 1 MiB",
                    "content_length": request.content_length,
                    "body": head.decode("utf-8", errors="replace")[:LOGGED_BODY_CHARS],
                }
            )
        )
        return {"error": "body larger than 1 MiB"}, 413

    @app.post("/alerts")
    def alerts():
        payload = request.get_json(force=True, silent=True)
        if not isinstance(payload, dict):
            logger.warning(
                json.dumps(
                    {
                        "event": "rejected",
                        "reason": "body is not a JSON object",
                        "body": request.get_data(as_text=True)[:LOGGED_BODY_CHARS],
                    }
                )
            )
            return {"error": "body must be a JSON object"}, 400
        received = payload.get("alerts")
        received = received if isinstance(received, list) else []
        logger.info(
            json.dumps(
                {
                    "event": "notification",
                    "receiver": payload.get("receiver"),
                    "status": payload.get("status"),
                    "title": payload.get("title"),
                    "alerts": [_alert_summary(alert) for alert in received],
                    "payload": payload,
                }
            )
        )
        return {"received": len(received)}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()
