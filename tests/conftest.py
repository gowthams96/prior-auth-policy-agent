import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any test that opens a network connection (local AF_UNIX sockets are fine)."""
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        if self.family != socket.AF_UNIX:
            raise RuntimeError(f"network access in tests is not allowed: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda address, *a, **k: (_ for _ in ()).throw(
            RuntimeError(f"network access in tests is not allowed: {address!r}")
        ),
    )
