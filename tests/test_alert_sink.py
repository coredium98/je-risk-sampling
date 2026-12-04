"""alert-sink tests: the webhook receiver logs every notification it gets (proof of delivery)."""

import json
import logging

import pytest

from alert_sink.app import create_app

# The shape of Grafana's default webhook payload (Grafana docs, "Configure the webhook notifier
# for Alerting", section "Default JSON payload"), trimmed to the fields the sink logs.
FIRING = {
    "receiver": "alert-sink",
    "status": "firing",
    "orgId": 1,
    "alerts": [
        {
            "status": "firing",
            "labels": {"alertname": "API degraded", "severity": "warning"},
            "annotations": {"summary": "Error rate above 5% or p95 latency above 1 s."},
            "startsAt": "2026-12-04T10:00:00Z",
            "endsAt": "0001-01-01T00:00:00Z",
        }
    ],
    "groupKey": '{}:{alertname="API degraded"}',
    "truncatedAlerts": 0,
    "title": "[FIRING:1] API degraded",
    "state": "alerting",
    "message": "**Firing**",
}


@pytest.fixture
def client():
    return create_app().test_client()


def notification_records(caplog):
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "alert_sink" and "notification" in record.getMessage()
    ]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json() == {"status": "ok"}


def test_notification_is_acknowledged(client):
    r = client.post("/alerts", json=FIRING)
    assert r.status_code == 200
    assert r.get_json() == {"received": 1}


def test_notification_is_logged_as_one_json_line(client, caplog):
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        client.post("/alerts", json=FIRING)
    [logged] = notification_records(caplog)
    assert logged["event"] == "notification"
    assert logged["receiver"] == "alert-sink"
    assert logged["status"] == "firing"
    assert logged["title"] == "[FIRING:1] API degraded"
    assert logged["alerts"] == [
        {"alertname": "API degraded", "status": "firing", "startsAt": "2026-12-04T10:00:00Z"}
    ]
    # The full payload is kept, so the log alone proves what Grafana delivered.
    assert logged["payload"] == FIRING


def test_every_notification_is_logged(client, caplog):
    resolved = {**FIRING, "status": "resolved"}
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        client.post("/alerts", json=FIRING)
        client.post("/alerts", json=resolved)
    assert [n["status"] for n in notification_records(caplog)] == ["firing", "resolved"]


def test_notification_without_alerts_is_still_logged(client, caplog):
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", json={"status": "firing"})
    assert r.status_code == 200
    assert r.get_json() == {"received": 0}
    [logged] = notification_records(caplog)
    assert logged["alerts"] == []
    assert logged["receiver"] is None


@pytest.mark.parametrize(
    "body", [b"not json", b"[1, 2]", b'"text"'], ids=["undecodable", "array", "string"]
)
def test_body_that_is_not_a_json_object_is_rejected_and_logged(client, caplog, body):
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", data=body, content_type="application/json")
    assert r.status_code == 400
    assert r.get_json() == {"error": "body must be a JSON object"}
    rejected = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "alert_sink" and record.levelno == logging.WARNING
    ]
    assert [entry["event"] for entry in rejected] == ["rejected"]
    assert notification_records(caplog) == []


def test_logs_go_to_stdout(capsys):
    create_app().test_client().post("/alerts", json=FIRING)
    out = capsys.readouterr().out
    assert '"event": "notification"' in out
    assert "API degraded" in out


def test_json_is_read_whatever_the_content_type(client, caplog):
    # Grafana's webhook lets the Content-Type header be overridden ("Extra Headers").
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", data=json.dumps(FIRING), content_type="text/plain")
    assert r.status_code == 200
    assert [n["status"] for n in notification_records(caplog)] == ["firing"]


MAX_BODY = 1024 * 1024


def rejected_records(caplog):
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "alert_sink" and record.levelno == logging.WARNING
    ]


def test_body_over_1_mib_is_rejected_with_a_truncated_log_line(client, caplog):
    body = b'{"pad": "' + b"x" * MAX_BODY + b'"}'
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", data=body, content_type="application/json")
    assert r.status_code == 413
    assert r.get_json() == {"error": "body larger than 1 MiB"}
    [rejected] = rejected_records(caplog)
    assert rejected["event"] == "rejected"
    assert rejected["content_length"] == len(body)
    assert len(rejected["body"]) <= 1000
    assert rejected["body"].startswith('{"pad": "xxx')
    assert notification_records(caplog) == []


def test_body_of_exactly_1_mib_is_accepted(client, caplog):
    head = b'{"status": "firing", "pad": "'
    body = head + b"x" * (MAX_BODY - len(head) - 2) + b'"}'
    assert len(body) == MAX_BODY
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", data=body, content_type="application/json")
    assert r.status_code == 200
    [logged] = notification_records(caplog)
    assert logged["status"] == "firing"


# --- Non-finite numbers (PR #23 review, finding 5) ------------------------------------------


def strict_json(text: str):
    """json.loads that refuses NaN and +/-Infinity, as a strict JSON log reader does."""

    def refuse(constant):
        raise ValueError(f"non-finite number {constant}")

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize(
    "body",
    [
        b'{"value": NaN}',
        b'{"value": Infinity}',
        b'{"value": -Infinity}',
        b'{"alerts": [{"values": {"A": NaN}}]}',
        # Valid JSON grammar, but no finite double: Python would read it as inf.
        b'{"value": 1e999}',
        b'{"value": -1e999}',
    ],
    ids=["nan", "infinity", "minus-infinity", "nested-nan", "overflow", "minus-overflow"],
)
def test_non_finite_numbers_are_rejected(client, caplog, body):
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        r = client.post("/alerts", data=body, content_type="application/json")
    assert r.status_code == 400
    assert r.get_json() == {"error": "body must be a JSON object"}
    assert notification_records(caplog) == []
    [rejected] = [
        strict_json(record.getMessage())
        for record in caplog.records
        if record.name == "alert_sink" and record.levelno == logging.WARNING
    ]
    assert rejected["event"] == "rejected"


def test_every_logged_record_is_strict_json(client, caplog):
    payload = {**FIRING, "values": {"A": 0.07, "B": 1e308}}
    with caplog.at_level(logging.INFO, logger="alert_sink"):
        client.post("/alerts", json=payload)
        client.post("/alerts", data=b'{"value": NaN}', content_type="application/json")
    records = [r.getMessage() for r in caplog.records if r.name == "alert_sink"]
    assert len(records) == 2
    for record in records:
        strict_json(record)
