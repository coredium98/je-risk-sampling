import hashlib
import pickle
import socket
import ssl
import struct
import threading
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jerisk.data import download
from jerisk.data.download import fetch_dib, load_ledger
from jerisk.data.schema import (
    CHART_OF_ACCOUNTS,
    KNOWN_USERS,
    REQUIRED_COLUMNS,
    TRAINING_COLUMNS,
    DataValidationError,
    ledger_alerts,
    validate_ledger,
)
from jerisk.data.split import holdout_split, split_by_year
from jerisk.monitoring.flow import _is_transient, _tls_failure


def _entry_labels(df: pd.DataFrame) -> pd.Series:
    return df.groupby("posting_id")["label"].max()


def test_fixture_has_all_markings(sample_ledger):
    assert set(range(1, 9)) <= set(sample_ledger["marking"].unique())
    assert (_entry_labels(sample_ledger) == 1).sum() >= 60


def test_load_parses_dates(sample_ledger):
    for col in ("document_date", "posting_date", "entered_date"):
        assert pd.api.types.is_datetime64_any_dtype(sample_ledger[col]), col
    assert pd.api.types.is_string_dtype(sample_ledger["posting_id"])
    assert list(sample_ledger.columns) == list(REQUIRED_COLUMNS)


def test_training_columns_subset_of_required():
    assert set(TRAINING_COLUMNS) <= set(REQUIRED_COLUMNS)
    assert len(REQUIRED_COLUMNS) == 19


def test_split_keeps_entries_whole(sample_ledger):
    a, b = split_by_year(sample_ledger)
    assert set(a.posting_id).isdisjoint(b.posting_id)
    assert len(a) + len(b) == len(sample_ledger)
    assert len(a) > 0 and len(b) > 0


def test_holdout_is_frozen(sample_ledger):
    a, _ = split_by_year(sample_ledger)
    assert holdout_split(a)[2] == holdout_split(a)[2]
    tr, ho, _ = holdout_split(a)
    assert set(tr.posting_id).isdisjoint(ho.posting_id)
    assert len(tr) + len(ho) == len(a)


def test_holdout_stratified(sample_ledger):
    a, _ = split_by_year(sample_ledger)
    tr, ho, _ = holdout_split(a)
    assert (_entry_labels(tr) == 1).sum() > 0
    assert (_entry_labels(ho) == 1).sum() > 0


def test_fetch_uses_cache_without_download(tmp_path, monkeypatch):
    payload = b"posting_id;x\na_1;1\n"
    cached = tmp_path / download.DIB_FILENAME
    cached.write_bytes(payload)
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(payload).hexdigest())

    def boom(url, dest, deadline_s=None):
        raise AssertionError("must not download when the cache is valid")

    monkeypatch.setattr(download, "_download_bounded", boom)
    assert fetch_dib(tmp_path) == cached


def test_fetch_rejects_bad_checksum(tmp_path, monkeypatch):
    def fake_download(url, dest, deadline_s=None):
        Path(dest).write_bytes(b"tampered")

    monkeypatch.setattr(download, "_download_bounded", fake_download)
    with pytest.raises(ValueError, match="checksum"):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fetch_downloads_and_caches(tmp_path, monkeypatch):
    payload = b"posting_id;x\na_1;1\n"
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(
        download,
        "_download_bounded",
        lambda url, dest, deadline_s=None: Path(dest).write_bytes(payload),
    )
    path = fetch_dib(tmp_path)
    assert path.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == [download.DIB_FILENAME]


class _FakeResponse:
    length = None  # as ``http.client`` for a body without Content-Length

    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return next(self._chunks, b"")


def test_download_passes_finite_timeout(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return _FakeResponse([b"abc"])

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    download._download("http://example.invalid/x", tmp_path / "x")
    assert seen["timeout"] == download.DOWNLOAD_TIMEOUT_S


def test_fetch_failure_propagates_and_removes_part(tmp_path, monkeypatch):
    def fail(url, dest, deadline_s=None):
        Path(dest).write_bytes(b"partial")
        raise TimeoutError("download exceeded deadline of 300s")

    monkeypatch.setattr(download, "_download_bounded", fail)
    with pytest.raises(TimeoutError):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


@contextmanager
def _local_server(respond):
    """Serve one connection on 127.0.0.1 with ``respond(conn)``; yield the URL."""
    srv = socket.create_server(("127.0.0.1", 0))

    def run():
        # The client may be killed at any point (that is what the deadline tests do), and on
        # macOS accept() itself then raises ECONNABORTED: every socket call is guarded, so no
        # exception escapes the thread and turns into a -W error failure in a later test.
        try:
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                respond(conn)
        except OSError:
            pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.getsockname()[1]}/"
    finally:
        srv.close()
        thread.join(timeout=15)


def _ok(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc")


def _slow_headers(conn):
    # Codex re-review 2: every header arrives within the socket timeout, so only a
    # wall-clock bound on the whole attempt stops it.
    conn.sendall(b"HTTP/1.1 200 OK\r\n")
    for i in range(20):
        time.sleep(0.5)
        conn.sendall(f"X-Slow-{i}: v\r\n".encode())
    conn.sendall(b"Content-Length: 3\r\n\r\nabc")


def test_bounded_download_succeeds(tmp_path):
    with _local_server(_ok) as url:
        download._download_bounded(url, tmp_path / "x", deadline_s=30)
    assert (tmp_path / "x").read_bytes() == b"abc"


def test_bounded_download_kills_slow_header_phase(tmp_path):
    start = time.monotonic()
    with (
        _local_server(_slow_headers) as url,
        pytest.raises(TimeoutError, match="deadline of 3s"),
    ):
        download._download_bounded(url, tmp_path / "x", deadline_s=3)
    # the server would take 10 s; the bound holds at the deadline plus process teardown
    assert time.monotonic() - start < 5


def test_bounded_download_reraises_child_error_type(tmp_path):
    port = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{port.getsockname()[1]}/"
    port.close()  # nothing listens any more: connection refused in the child
    with pytest.raises(urllib.error.URLError) as raised:
        download._download_bounded(url, tmp_path / "x", deadline_s=30)
    # PR #20 round 6: the refused connection is still transient once across the boundary.
    assert _is_transient(raised.value)


def _status(code: int):
    def respond(conn):
        conn.sendall(
            f"HTTP/1.1 {code} Status\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode()
        )

    return respond


@pytest.mark.parametrize(
    ("status", "transient"),
    [(404, False), (403, False), (429, True), (503, True)],
)
def test_http_status_of_the_download_crosses_the_process_boundary(tmp_path, status, transient):
    """PR #20 round 6: ``HTTPError`` cannot be unpickled, so the child sends its status in a
    ``DownloadHTTPError``; a 4xx stays permanent, 429 and 5xx are transient."""
    with (
        _local_server(_status(status)) as url,
        pytest.raises(download.DownloadHTTPError) as raised,
    ):
        download._download_bounded(url, tmp_path / "x", deadline_s=30)
    assert raised.value.status == status
    assert _is_transient(raised.value) is transient


def test_download_http_error_survives_pickling():
    error = pickle.loads(pickle.dumps(download.DownloadHTTPError(503, "http://host/")))
    assert (type(error), error.status, error.url) == (
        download.DownloadHTTPError,
        503,
        "http://host/",
    )


@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        (urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "try again")), True),
        (urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "unknown host")), False),
        (urllib.error.URLError(TimeoutError("timed out")), True),
        (urllib.error.URLError(ConnectionResetError("reset")), True),
        (urllib.error.URLError(ConnectionRefusedError("refused")), True),
        (urllib.error.URLError("unknown url type: ftp"), False),
        (urllib.error.URLError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol")), True),
        (urllib.error.URLError(ssl.SSLError(1, "[SSL: WRONG_VERSION_NUMBER]")), False),
        (download.DownloadHTTPError(404, "http://host/"), False),
        (download.DownloadHTTPError(500, "http://host/"), True),
    ],
    ids=[
        "dns_eai_again",
        "dns_eai_noname",
        "timeout",
        "reset",
        "refused",
        "bad_url",
        "tls_handshake_eof",
        "tls_wrong_version",
        "http_404",
        "http_500",
    ],
)
def test_only_temporary_download_failures_are_transient(exc, transient):
    assert _is_transient(exc) is transient


# --- PR #20 round 7 (Codex re-review 5) ------------------------------------------------------

_BODY = b"abcdefghijklmnop"  # 16 bytes


def _fixed_length(body: bytes, sent: int):
    def respond(conn):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n" + body[:sent])

    return respond


def _chunked(body: bytes, sent: int):
    def respond(conn):
        head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n"
        tail = b"\r\n0\r\n\r\n" if sent == len(body) else b""
        conn.sendall(head + body[:sent] + tail)

    return respond


def _reset_mid_body(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n" + _BODY[:3])
    time.sleep(0.3)  # the client is now waiting for the rest of the body
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # RST


_CUT_SHORT = {
    "fixed_length": _fixed_length(_BODY, 3),
    "chunked": _chunked(_BODY, 3),
    "reset": _reset_mid_body,
}
_COMPLETE = {"fixed_length": _fixed_length(_BODY, 16), "chunked": _chunked(_BODY, 16)}


@pytest.mark.parametrize("framing", ["fixed_length", "chunked", "reset"])
def test_body_cut_short_is_transient_and_the_next_download_succeeds(tmp_path, monkeypatch, framing):
    """Round 7, findings 1 and 7: a connection lost in the middle of the body (a chunk or a
    Content-Length left unfinished, or a reset) is a typed, transient interruption, raised
    before the checksum is compared; the next attempt against a complete answer succeeds."""
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(_BODY).hexdigest())
    with _local_server(_CUT_SHORT[framing]) as url:
        monkeypatch.setattr(download, "DIB_URL", url)
        with pytest.raises(download.DownloadInterrupted) as raised:
            fetch_dib(tmp_path)
    assert _is_transient(raised.value)
    assert list(tmp_path.iterdir()) == []  # the partial file is gone
    with _local_server(_COMPLETE.get(framing, _COMPLETE["fixed_length"])) as url:
        monkeypatch.setattr(download, "DIB_URL", url)
        path = fetch_dib(tmp_path)
    assert path.read_bytes() == _BODY


@pytest.mark.parametrize("framing", ["fixed_length", "chunked"])
def test_complete_body_with_a_wrong_checksum_is_still_refused(tmp_path, monkeypatch, framing):
    """Round 7, finding 7 control: a body received in full but with the wrong digest is not an
    interruption; it stays a permanent checksum mismatch."""
    monkeypatch.setattr(download, "DIB_SHA256", "0" * 64)
    with _local_server(_COMPLETE[framing]) as url:
        monkeypatch.setattr(download, "DIB_URL", url)
        with pytest.raises(ValueError, match="checksum mismatch") as raised:
            fetch_dib(tmp_path)
    assert not _is_transient(raised.value)


def test_download_interrupted_survives_pickling():
    error = pickle.loads(pickle.dumps(download.DownloadInterrupted(3, 16)))
    assert (type(error), error.received, error.expected) == (download.DownloadInterrupted, 3, 16)
    assert _is_transient(error)


def test_untrusted_certificate_of_the_download_crosses_the_boundary_as_permanent(
    tmp_path, untrusted_https_url
):
    """Round 7, finding 2: a certificate the client does not trust keeps its type across the
    process boundary and is never retried."""
    with pytest.raises(urllib.error.URLError) as raised:
        download._download_bounded(untrusted_https_url, tmp_path / "x", deadline_s=30)
    assert isinstance(raised.value.reason, ssl.SSLCertVerificationError)
    assert _tls_failure(raised.value) == "tls_untrusted"
    assert not _is_transient(raised.value)


def _ledger(rows):
    return pd.DataFrame(
        {
            "posting_id": [r[0] for r in rows],
            "posting_date": pd.to_datetime([r[1] for r in rows]),
            "label": 0,
        }
    )


def test_split_rejects_out_of_range_year():
    df = _ledger([("ok_1", "2023-05-01"), ("bad_9", "2022-12-31"), ("ok_2", "2024-01-02")])
    with pytest.raises(ValueError, match="bad_9"):
        split_by_year(df)


def test_split_error_lists_at_most_five_ids():
    df = _ledger([(f"bad_{i}", "2025-01-01") for i in range(8)])
    with pytest.raises(ValueError) as exc:
        split_by_year(df)
    assert "bad_4" in str(exc.value) and "bad_5" not in str(exc.value)


def test_split_mixed_year_entry_stays_whole_on_first_line_year():
    df = _ledger([("m_1", "2023-12-31"), ("m_1", "2024-01-01"), ("n_1", "2024-03-01")])
    a, b = split_by_year(df)
    assert list(a.posting_id) == ["m_1", "m_1"]
    assert list(b.posting_id) == ["n_1"]


# --- Task 1b: data contract (validate_ledger / ledger_alerts) -------------------------------

DIB_CACHE = Path.home() / ".cache" / "jerisk" / "journal_entries_4203.csv"


@pytest.fixture
def small(sample_ledger) -> pd.DataFrame:
    """Rows of the first three entries of the fixture: valid, and small enough to mutate."""
    ids = sample_ledger["posting_id"].drop_duplicates().iloc[:3]
    return sample_ledger[sample_ledger["posting_id"].isin(ids)].copy().reset_index(drop=True)


def _fails(df, code, match, mode="full"):
    with pytest.raises(DataValidationError, match=match) as exc:
        validate_ledger(df, mode=mode)
    assert exc.value.code == code
    return exc.value


def test_valid_ledger_passes(sample_ledger):
    validate_ledger(sample_ledger)


def test_missing_column_fails(sample_ledger):
    with pytest.raises(DataValidationError, match="gl_account"):
        validate_ledger(sample_ledger.drop(columns=["gl_account"]))


def test_missing_label_fails(sample_ledger):
    with pytest.raises(DataValidationError, match="label"):
        validate_ledger(sample_ledger.drop(columns=["label"]))


def test_null_label_fails():
    ledger = _balanced("nl_1", 10.0).astype({"label": "object"})
    ledger.loc[0, "label"] = None
    _fails(ledger, "value_missing", "label")


def test_error_is_a_value_error_with_a_code(small):
    err = _fails(small.drop(columns=["gl_account"]), "column_missing", "gl_account")
    assert isinstance(err, ValueError)


def test_missing_value_fails(small):
    small = small.astype({"user": "object"})
    small.loc[0, "user"] = None
    _fails(small, "value_missing", "user")


def test_missing_value_in_numeric_column_fails(small):
    small.loc[0, "tax_rate"] = float("nan")
    _fails(small, "value_missing", "tax_rate")


def test_missing_text_is_not_a_rejection(small):
    small = small.astype({"text": "object"})
    small.loc[0, "text"] = None
    validate_ledger(small)


@pytest.mark.parametrize("bad", [0.0, -5.0, 0.005, 10_000_000.01, 12.345])
def test_amount_out_of_contract_fails(small, bad):
    small.loc[0, "amount"] = bad
    _fails(small, "amount_invalid", "amount")


def test_amount_at_bounds_is_accepted():
    ledger = pd.concat(
        [
            _balanced("b_1", 0.01),
            _balanced("b_2", 10_000_000.0),
        ],
        ignore_index=True,
    )
    validate_ledger(ledger)


def _balanced(posting_id, amount):
    """Two-line balanced entry on valid accounts, full 19 columns."""
    rows = pd.DataFrame(
        {
            "posting_id": pd.array([posting_id] * 2, dtype="string"),
            "document_date": pd.to_datetime(["2023-05-02"] * 2),
            "posting_date": pd.to_datetime(["2023-05-02"] * 2),
            "entered_date": pd.to_datetime(["2023-05-03 10:00:00"] * 2),
            "gl_account": [3400, 1600],
            "gl_account_name": [
                CHART_OF_ACCOUNTS[3400],
                CHART_OF_ACCOUNTS[1600],
            ],
            "amount": [amount, amount],
            "cd_flag": ["D", "C"],
            "user": ["Alice", "Alice"],
            "tax_rate": [0.0, 0.0],
            "ref_id": ["0", "0"],
            "text": ["Rake", "Rake"],
            "promptly": [1, 1],
            "weekend": [0, 0],
            "nwh": [0, 0],
            "label": [0, 0],
            "marking": [0, 0],
            "top_n": [0, 0],
            "high_cash": [0, 0],
        }
    )
    return rows


def test_cd_flag_other_than_d_or_c_fails(small):
    small.loc[0, "cd_flag"] = "X"
    _fails(small, "cd_flag_invalid", "cd_flag")


def test_entry_with_only_debits_fails():
    ledger = _balanced("o_1", 50.0)
    ledger["cd_flag"] = "D"
    _fails(ledger, "entry_one_sided", "o_1")


def test_unbalanced_entry_fails():
    ledger = _balanced("u_1", 50.0)
    ledger.loc[1, "amount"] = 50.02
    _fails(ledger, "entry_unbalanced", "u_1")


def test_entry_off_by_one_cent_is_tolerated():
    ledger = _balanced("t_1", 50.0)
    ledger.loc[1, "amount"] = 50.01
    validate_ledger(ledger)


def _three_entries_each_one_cent_off():
    parts = []
    for i in range(3):
        e = _balanced(f"e_{i}", 100.0)
        e.loc[0, "amount"] = 100.01
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


def test_extract_unbalanced_fails_in_training_mode_only():
    ledger = _three_entries_each_one_cent_off()
    validate_ledger(ledger, mode="full")
    _fails(ledger, "extract_unbalanced", "extract", mode="training")


def test_unknown_account_is_an_alert_not_a_rejection():
    ledger = _balanced("a_1", 10.0)
    ledger.loc[0, "gl_account"] = 9999
    ledger.loc[0, "gl_account_name"] = "Anything"  # no expected name for an unknown account
    validate_ledger(ledger)
    assert _alert_codes(ledger).to_dict("records") == [
        {"posting_id": "a_1", "code": "account_unknown"}
    ]


def test_account_name_must_match_chart_in_full_mode():
    ledger = _balanced("n_1", 10.0)
    ledger.loc[0, "gl_account_name"] = "Something else"
    _fails(ledger, "account_name_mismatch", "gl_account_name")


def test_chart_of_accounts_matches_dib_shape():
    assert len(CHART_OF_ACCOUNTS) == 25
    assert CHART_OF_ACCOUNTS[1600] == "Trade payables"


def test_exact_duplicate_line_is_an_alert_not_a_rejection():
    ledger = _balanced("d_1", 10.0)
    dup = pd.concat([ledger, ledger.iloc[[0, 1]]], ignore_index=True)
    validate_ledger(dup)
    assert _alert_codes(dup).to_dict("records") == [{"posting_id": "d_1", "code": "line_duplicate"}]


@pytest.mark.parametrize(
    "column,value",
    [
        ("posting_date", "2022-12-31"),
        ("posting_date", "2025-01-01"),
        ("document_date", "2023-05-03"),
        ("entered_date", "2023-05-01 23:59:59"),
    ],
)
def test_incoherent_dates_fail(column, value):
    ledger = _balanced("dt_1", 10.0)
    ledger[column] = pd.to_datetime(value)
    _fails(ledger, "date_incoherent", column)


@pytest.mark.parametrize(
    "column,value",
    [
        ("posting_date", "2025-01-01"),
        ("document_date", "2023-05-03"),
        ("entered_date", "2023-05-01 23:59:59"),
    ],
)
def test_incoherent_date_names_its_column(column, value):
    ledger = _balanced("dt_1", 10.0)
    ledger[column] = pd.to_datetime(value)
    assert _fails(ledger, "date_incoherent", column).column == column


def test_validation_error_column_defaults_to_none():
    assert DataValidationError("value_missing", "x").column is None


def test_entered_same_day_as_document_is_accepted():
    ledger = _balanced("dt_2", 10.0)
    ledger["entered_date"] = pd.to_datetime("2023-05-02 00:00:00")
    validate_ledger(ledger)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_tax_rate_outside_unit_interval_fails(bad):
    ledger = _balanced("tx_1", 10.0)
    ledger.loc[0, "tax_rate"] = bad
    _fails(ledger, "tax_rate_invalid", "tax_rate")


@pytest.mark.parametrize("column,bad", [("label", 2), ("label", -1), ("marking", 9)])
def test_label_or_marking_out_of_range_fails(column, bad):
    ledger = _balanced("l_1", 10.0)
    ledger.loc[0, column] = bad
    _fails(ledger, "label_invalid", column)


@pytest.mark.parametrize("label,marking", [(1, 0), (0, 3)])
def test_label_marking_mismatch_fails(label, marking):
    ledger = _balanced("m_1", 10.0)
    ledger.loc[0, "label"] = label
    ledger.loc[0, "marking"] = marking
    _fails(ledger, "label_marking_mismatch", "marking")


def test_training_mode_accepts_training_columns_plus_label_marking(sample_ledger):
    cols = [*TRAINING_COLUMNS, "label", "marking"]
    validate_ledger(sample_ledger[cols], mode="training")


def test_training_mode_still_requires_label(sample_ledger):
    cols = list(TRAINING_COLUMNS)
    with pytest.raises(DataValidationError, match="label") as exc:
        validate_ledger(sample_ledger[cols], mode="training")
    assert exc.value.code == "column_missing"


def test_full_mode_requires_columns_training_does_not(sample_ledger):
    cols = [*TRAINING_COLUMNS, "label", "marking"]
    with pytest.raises(DataValidationError, match="gl_account_name"):
        validate_ledger(sample_ledger[cols], mode="full")


def _alert_codes(df):
    alerts = ledger_alerts(df)
    assert list(alerts.columns) == ["posting_id", "code"]
    return alerts


def test_clean_ledger_has_no_alert():
    assert _alert_codes(_balanced("c_1", 10.0)).empty


def test_user_unknown_alert_keeps_the_entry():
    ledger = _balanced("uu_1", 10.0)
    ledger["user"] = "Mallory"
    validate_ledger(ledger)  # alerts never reject
    alerts = _alert_codes(ledger)
    assert alerts.to_dict("records") == [{"posting_id": "uu_1", "code": "user_unknown"}]
    assert "Mallory" not in KNOWN_USERS and len(KNOWN_USERS) == 6


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_text_missing_alert(blank):
    ledger = _balanced("tm_1", 10.0).astype({"text": "object"})
    ledger.loc[1, "text"] = blank
    validate_ledger(ledger)
    alerts = _alert_codes(ledger)
    assert alerts.to_dict("records") == [{"posting_id": "tm_1", "code": "text_missing"}]


def test_entered_after_year_end_alert():
    ledger = _balanced("ey_1", 10.0)
    ledger["entered_date"] = pd.to_datetime("2024-01-15 09:00:00")
    validate_ledger(ledger)
    alerts = _alert_codes(ledger)
    assert alerts.to_dict("records") == [{"posting_id": "ey_1", "code": "entered_after_year_end"}]


def test_alerts_are_one_row_per_entry_and_code():
    ledger = _balanced("mm_1", 10.0).astype({"text": "object"})
    ledger["user"] = "Mallory"
    ledger["text"] = ""
    alerts = _alert_codes(ledger)
    assert sorted(alerts["code"]) == ["text_missing", "user_unknown"]
    assert (alerts["posting_id"] == "mm_1").all()


def test_alerts_do_not_raise_on_a_malformed_frame(small):
    small = small.astype({"text": "object"})
    small.loc[0, "text"] = None
    ledger_alerts(small)


@pytest.mark.integration
@pytest.mark.skipif(not DIB_CACHE.exists(), reason="DIB file not cached")
def test_full_dib_passes_validation():
    ledger = load_ledger(DIB_CACHE)
    validate_ledger(ledger)
    validate_ledger(ledger, mode="training")
    validate_ledger(ledger[list(TRAINING_COLUMNS)], mode="serving")


@pytest.mark.integration
@pytest.mark.skipif(not DIB_CACHE.exists(), reason="DIB file not cached")
def test_full_dib_alert_counts():
    alerts = ledger_alerts(load_ledger(DIB_CACHE))
    counts = alerts["code"].value_counts().to_dict()
    assert counts == {"entered_after_year_end": 336}


# --- Task 1b fix round 1 ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "training"])
def test_empty_frame_typed_fails(sample_ledger, mode):
    _fails(sample_ledger.iloc[:0], "extract_empty", "no lines", mode=mode)


@pytest.mark.parametrize("mode", ["full", "training"])
def test_empty_frame_object_dtype_fails(sample_ledger, mode):
    _fails(sample_ledger.iloc[:0].astype(object), "extract_empty", "no lines", mode=mode)


def test_empty_frame_with_missing_column_reports_the_column(sample_ledger):
    _fails(sample_ledger.iloc[:0].drop(columns=["label"]), "column_missing", "label")


@pytest.mark.parametrize("column", ["posting_id", "ref_id"])
@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_identifier_counts_as_missing(column, blank):
    ledger = _balanced("i_1", 10.0).astype({column: "object"})
    ledger.loc[0, column] = blank
    _fails(ledger, "value_missing", column)


def test_blank_posting_id_fails_in_training_mode():
    ledger = _balanced("i_2", 10.0).astype({"posting_id": "object"})
    ledger.loc[:, "posting_id"] = ""
    _fails(ledger, "value_missing", "posting_id", mode="training")


def test_blank_text_is_still_not_a_rejection():
    ledger = _balanced("i_3", 10.0).astype({"text": "object"})
    ledger["text"] = ""
    validate_ledger(ledger)


def test_entry_spanning_two_years_passes():
    ledger = _balanced("y_1", 10.0)
    ledger["posting_date"] = pd.to_datetime(["2023-12-31", "2024-01-01"])
    ledger["document_date"] = pd.to_datetime(["2023-12-31", "2023-12-31"])
    ledger["entered_date"] = pd.to_datetime("2024-01-02 08:00:00")
    validate_ledger(ledger)


def test_document_time_of_day_does_not_matter():
    ledger = _balanced("dd_1", 10.0)
    ledger["document_date"] = pd.to_datetime("2023-05-02 15:00:00")
    validate_ledger(ledger)


@pytest.mark.parametrize("column", ["document_date", "posting_date", "entered_date"])
def test_timezone_aware_date_fails_with_a_code(column):
    ledger = _balanced("tz_1", 10.0)
    ledger[column] = ledger[column].dt.tz_localize("UTC")
    _fails(ledger, "date_incoherent", column)


def test_alerts_on_a_frame_missing_a_needed_column_raise_with_a_code():
    with pytest.raises(DataValidationError, match="posting_id") as exc:
        ledger_alerts(pd.DataFrame({"user": ["Z"]}))
    assert exc.value.code == "column_missing"


def test_alerts_on_an_empty_validated_frame_are_empty(sample_ledger):
    assert ledger_alerts(sample_ledger.iloc[:0]).empty


def test_unknown_mode_is_a_caller_error(sample_ledger):
    with pytest.raises(ValueError, match="mode"):
        validate_ledger(sample_ledger, mode="other")


# --- Task 1b: Codex review of PR #11 ----------------------------------------------------------


def test_int8_amounts_do_not_wrap_around():
    ledger = _balanced("w_1", 10.0)
    ledger["amount"] = np.array([100, 36], dtype="int8")
    _fails(ledger, "entry_unbalanced", "w_1")


@pytest.mark.parametrize("bad", [0.009999999, 10000000.000000004])
def test_raw_bounds_are_checked_before_rounding(bad):
    ledger = _balanced("rb_1", 10.0)
    ledger["amount"] = bad
    _fails(ledger, "amount_invalid", "amount")


def test_floating_point_noise_is_not_excess_precision():
    ledger = _balanced("fp_1", 0.1 + 0.2)
    validate_ledger(ledger)


def test_integer_amounts_are_accepted():
    ledger = _balanced("ia_1", 10.0)
    ledger["amount"] = np.array([10, 10], dtype="int64")
    validate_ledger(ledger)


def test_serving_mode_needs_only_training_columns(sample_ledger):
    validate_ledger(sample_ledger[list(TRAINING_COLUMNS)], mode="serving")


def test_serving_mode_does_not_check_targets_or_extract_balance():
    ledger = _three_entries_each_one_cent_off()
    validate_ledger(ledger[list(TRAINING_COLUMNS)], mode="serving")
    ledger["label"] = 5  # ignored in serving mode, even when present and wrong
    validate_ledger(ledger, mode="serving")


def test_serving_mode_applies_per_entry_rules():
    ledger = _balanced("sv_1", 50.0)
    ledger.loc[1, "amount"] = 50.5
    _fails(ledger[list(TRAINING_COLUMNS)], "entry_unbalanced", "sv_1", mode="serving")
    _fails(
        _balanced("sv_2", 10.0)[list(TRAINING_COLUMNS)].drop(columns=["user"]),
        "column_missing",
        "user",
        mode="serving",
    )


def test_serving_input_gets_alerts(sample_ledger):
    serving = sample_ledger[list(TRAINING_COLUMNS)].copy()
    serving["user"] = "Mallory"
    assert set(ledger_alerts(serving)["code"]) >= {"user_unknown"}


@pytest.mark.parametrize("column", ["promptly", "weekend", "nwh", "top_n", "high_cash"])
@pytest.mark.parametrize("bad", [99, -1, 4])
def test_jet_flags_must_be_in_their_observed_domain_in_full_mode(column, bad):
    ledger = _balanced("fl_1", 10.0)
    ledger.loc[0, column] = bad
    _fails(ledger, "flag_invalid", column)


def test_binary_jet_flags_reject_two():
    ledger = _balanced("fl_3", 10.0)
    ledger.loc[0, "nwh"] = 2
    _fails(ledger, "flag_invalid", "nwh")


def test_graded_jet_codes_accept_their_dib_values():
    ledger = _balanced("fl_4", 10.0)
    ledger["promptly"] = [3, 2]
    ledger["weekend"] = [2, 1]
    validate_ledger(ledger)


def test_jet_flags_are_not_checked_in_training_mode():
    ledger = _balanced("fl_2", 10.0)
    ledger.loc[0, "weekend"] = 99
    validate_ledger(ledger, mode="training")


@pytest.mark.parametrize("column", ["posting_id", "ref_id"])
def test_identifiers_must_be_strings_in_full_mode(column):
    ledger = _balanced("id_1", 10.0).astype({column: "object"})
    ledger[column] = [123, 123]
    _fails(ledger, "value_type_invalid", column)


# --- Task 1b: Codex re-review of PR #11 -------------------------------------------------------


def test_duplicate_alert_ignores_extra_metadata_columns():
    serving = _balanced("md_1", 10.0)[list(TRAINING_COLUMNS)].copy()
    serving["meta"] = [["a"], ["b"]]  # list-valued, unhashable, not a ledger field
    validate_ledger(serving, mode="serving")
    assert ledger_alerts(serving).empty


def test_duplicate_alert_does_not_depend_on_extra_metadata_values():
    ledger = _balanced("md_2", 10.0)
    dup = pd.concat([ledger, ledger], ignore_index=True)
    dup["meta"] = range(len(dup))  # lines differ only in metadata: still identical lines
    assert _alert_codes(dup).to_dict("records") == [
        {"posting_id": "md_2", "code": "line_duplicate"}
    ]


@pytest.mark.parametrize("bad", ["not-an-account", "1000", 9999.5, True])
def test_malformed_account_identifier_is_rejected(bad):
    ledger = _balanced("ga_1", 10.0).astype({"gl_account": "object"})
    ledger.loc[0, "gl_account"] = bad
    _fails(ledger, "value_type_invalid", "gl_account")


@pytest.mark.parametrize("mode", ["training", "serving"])
def test_malformed_account_identifier_is_rejected_in_every_mode(mode):
    ledger = _balanced("ga_2", 10.0).astype({"gl_account": "object"})
    ledger.loc[0, "gl_account"] = 9999.5
    _fails(
        ledger[list(TRAINING_COLUMNS) + ["label", "marking"]],
        "value_type_invalid",
        "gl_account",
        mode=mode,
    )


def test_float_dtype_integral_accounts_are_accepted():
    ledger = _balanced("ga_3", 10.0)
    ledger["gl_account"] = ledger["gl_account"].astype("float64")
    validate_ledger(ledger)


def test_boolean_dtype_account_is_rejected():
    ledger = _balanced("ga_4", 10.0)
    ledger["gl_account"] = [True, False]
    _fails(ledger, "value_type_invalid", "gl_account")


def test_well_formed_unfamiliar_integer_account_stays_an_alert():
    ledger = _balanced("ga_5", 10.0)
    ledger.loc[0, "gl_account"] = 9999
    ledger.loc[0, "gl_account_name"] = "Anything"
    validate_ledger(ledger)
    assert _alert_codes(ledger).to_dict("records") == [
        {"posting_id": "ga_5", "code": "account_unknown"}
    ]


def test_tls_failure_of_the_download_is_permanent(tmp_path):
    """Round 7b, I3: an ``https://`` URL on a plain HTTP port is a TLS failure that is
    neither a refusal nor a disconnect: permanent, ``tls_failed``."""
    with _local_server(_ok) as url, pytest.raises(urllib.error.URLError) as raised:
        download._download_bounded(url.replace("http://", "https://"), tmp_path / "x", 30)
    assert isinstance(raised.value.reason, ssl.SSLError)
    assert _tls_failure(raised.value) == "tls_failed"
    assert not _is_transient(raised.value)


def test_redirect_whose_body_is_cut_short_is_an_interruption(tmp_path):
    """Round 7b, M2: urllib reads a redirect's body inside ``urlopen``, outside the body
    loop; a body cut short there is the same typed, transient interruption."""
    with _local_server(_ok) as target:

        def redirect(conn):
            conn.sendall(
                f"HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 16\r\n\r\nabc".encode()
            )

        with (
            _local_server(redirect) as url,
            pytest.raises(download.DownloadInterrupted) as raised,
        ):
            download._download_bounded(url, tmp_path / "x", deadline_s=30)
    assert _is_transient(raised.value)
