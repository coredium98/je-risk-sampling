from pathlib import Path

import pandas as pd
import pytest

from jerisk.data.download import load_ledger

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_sample.csv"


@pytest.fixture(scope="session")
def sample_ledger() -> pd.DataFrame:
    return load_ledger(FIXTURE)


@pytest.fixture(scope="session")
def ref(sample_ledger: pd.DataFrame):
    from jerisk.data.split import holdout_split, split_by_year
    from jerisk.features.build import fit_reference

    train, _holdout, _hash = holdout_split(split_by_year(sample_ledger)[0])
    return fit_reference(train)


@pytest.fixture(scope="session")
def prefect_harness(tmp_path_factory):
    """Temporary Prefect API, database and ``PREFECT_HOME`` for tests that run a Prefect flow.

    ``PREFECT_HOME`` points at a temporary directory so tests never touch ``~/.prefect``.
    """
    from prefect.settings import PREFECT_HOME, temporary_settings
    from prefect.testing.utilities import prefect_test_harness

    home = tmp_path_factory.mktemp("prefect-home")
    with temporary_settings(updates={PREFECT_HOME: home}), prefect_test_harness():
        yield home


@pytest.fixture
def untrusted_https_url(tmp_path):
    """An HTTPS server on 127.0.0.1 whose self-signed certificate no client trusts; yields its
    URL. It answers ``200 ok`` to every connection whose handshake succeeds (none, unless the
    client is told to trust the certificate). ``cryptography`` is an MLflow dependency."""
    import datetime
    import ipaddress
    import socket
    import ssl
    import threading

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    srv = socket.create_server(("127.0.0.1", 0))

    def run():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:  # the server socket was shut down: the test is over
                return
            with conn:
                conn.settimeout(10)  # a client that never finishes the handshake
                try:
                    with context.wrap_socket(conn, server_side=True) as tls:
                        tls.recv(4096)
                        tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                except (OSError, ssl.SSLError):  # the client refused the certificate
                    pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield f"https://127.0.0.1:{srv.getsockname()[1]}/"
    finally:
        # On Linux, close() from another thread does not wake a blocked accept(); shutdown()
        # does (accept then raises OSError, which ends the loop).
        try:
            srv.shutdown(socket.SHUT_RDWR)
        except OSError:  # macOS: a listening socket is not connected
            pass
        srv.close()
        thread.join(timeout=15)
