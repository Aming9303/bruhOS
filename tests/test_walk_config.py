import pytest

from bruhos.body.eliza_bridge import ElizaBridgeBody


@pytest.mark.parametrize("key", ["forward_s", "turn_s", "heartbeat_s"])
@pytest.mark.parametrize("value", [True, "soon", None, 10**400])
def test_bad_interval_names_key_before_connection(monkeypatch, key, value):
    def unexpected_connect(self):
        pytest.fail("invalid walk interval reached connection setup")

    monkeypatch.setattr(ElizaBridgeBody, "_connect", unexpected_connect)
    with pytest.raises(ValueError, match=rf"walk\.{key}"):
        ElizaBridgeBody({"walk": {key: value}})
