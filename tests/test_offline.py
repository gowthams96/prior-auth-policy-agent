import socket

import pytest


def test_network_is_blocked_in_tests():
    with pytest.raises(RuntimeError, match="network access"):
        socket.create_connection(("api.anthropic.com", 443), timeout=1)
