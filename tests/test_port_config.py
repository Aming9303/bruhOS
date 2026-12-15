"""Configured dashboard/bridge ports must be validated at load.

Before: dashboard serve(0) silently bound an ephemeral port, serve(65536/-1)
crashed with OverflowError, serve(True) bound port 1, and a bridge config URL
with port 0/65536/non-numeric was only rejected (if at all) deep inside the
websockets connect -- or masked by its absence. The CLI --port range and the
bridge URL scheme/host checks are covered by separate changes; this covers the
serve() boundary and the bridge URL's explicit port.
"""

import pytest

from bruhos._net import validate_port
from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.dashboard import serve


@pytest.mark.parametrize("port", [0, -1, 65536, 70000, "8765", 8765.0, True, None])
def test_dashboard_serve_rejects_invalid_port(port):
    with pytest.raises(ValueError, match="dashboard port must be an integer in 1..65535"):
        serve("traces", port)


@pytest.mark.parametrize("url", [
    "ws://127.0.0.1:0",
    "ws://127.0.0.1:65536",
    "ws://127.0.0.1:abc",
    "wss://bridge.example.com:99999",
])
def test_bridge_url_rejects_invalid_port_at_load(url):
    with pytest.raises(ValueError, match="bridge url port must be an integer in 1..65535"):
        ElizaBridgeBody({"body": {"url": url}})


def test_valid_ports_still_validate():
    assert validate_port(1) == 1
    assert validate_port(8765) == 8765
    assert validate_port(65535) == 65535
