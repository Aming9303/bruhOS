"""The default brain transport never follows redirects, so the API key cannot leave its origin (issue #4)."""

import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bruhos.brain.adapters.openai import OpenAICompatPlanner, http_post
from bruhos.sim.kinematic import SimBody

TOKEN = "Bearer test-only-not-a-real-key"
CODES = [301, 302, 303, 307, 308]


class Server:
    """Loopback HTTP server. ``location`` set: answer every request with that redirect, else 200 + a plan."""

    def __init__(self, location=None, code=302, fail_first=0, fail_code=503, retry_after=None):
        self.location, self.code, self.requests = location, code, []
        self.fail_first, self.fail_code, self.retry_after = fail_first, fail_code, retry_after
        srv = self

        class H(BaseHTTPRequestHandler):
            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                srv.requests.append((self.command, self.path, dict(self.headers), self.rfile.read(n)))
                if len(srv.requests) <= srv.fail_first:
                    self.send_response(srv.fail_code)
                    if srv.retry_after is not None:
                        self.send_header("Retry-After", srv.retry_after)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if srv.location and self.path == "/v1/chat/completions":
                    self.send_response(srv.code)
                    self.send_header("Location", srv.location(self))
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                out = json.dumps({"choices": [{"message": {"content": '{"plan": [{"skill": "wave", "args": {}}]}'}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out.encode())

            do_GET = do_POST = _handle

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def url(self, path="/v1", host="127.0.0.1", scheme="http"):
        return f"{scheme}://{host}:{self.port}{path}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def servers():
    made = []

    def make(**kw):
        made.append(Server(**kw))
        return made[-1]

    yield make
    for s in made:
        s.close()


def _post(src):
    return http_post(src.url("/v1/chat/completions"), {"Authorization": TOKEN, "Content-Type": "application/json"},
                     b'{"model": "m"}', 5)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("change", ["port", "host", "scheme"])
def test_cross_origin_redirect_never_sends_key(servers, code, change):
    other = servers()
    target = {"port": other.url("/steal"),
              "host": other.url("/steal", host="localhost"),
              "scheme": other.url("/steal", scheme="https")}[change]
    src = servers(location=lambda h: target, code=code)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(src)
    assert e.value.code == code and "refused" in str(e.value)
    assert other.requests == []
    assert len(src.requests) == 1 and src.requests[0][2]["Authorization"] == TOKEN


@pytest.mark.parametrize("code", CODES)
def test_same_origin_redirect_is_refused_too(servers, code):
    # Intended: no redirect is followed, even to the same origin. Configure base_url as the final endpoint.
    src = servers(location=lambda h: f"http://127.0.0.1:{h.server.server_address[1]}/elsewhere", code=code)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(src)
    assert e.value.code == code
    assert [r[1] for r in src.requests] == ["/v1/chat/completions"]


def test_direct_call_still_works_with_key(servers):
    src = servers()
    raw = _post(src)
    assert json.loads(raw)["choices"][0]["message"]["content"]
    method, path, headers, body = src.requests[0]
    assert (method, path, headers["Authorization"], body) == ("POST", "/v1/chat/completions", TOKEN, b'{"model": "m"}')


def test_transient_503_retries_honoring_retry_after_with_jitter(servers, monkeypatch):
    delays = []
    monkeypatch.setattr("bruhos.brain.adapters.openai.sleep", delays.append)
    monkeypatch.setattr("bruhos.brain.adapters.openai.uniform", lambda lo, hi: hi)
    src = servers(fail_first=2, fail_code=503, retry_after="1")
    raw = _post(src)
    assert json.loads(raw)["choices"][0]["message"]["content"]
    assert len(src.requests) == 3
    assert delays == [1.5, 1.5]  # Retry-After 1s + max jitter 0.5s


def test_persistent_429_raises_after_bounded_retries(servers, monkeypatch):
    delays = []
    monkeypatch.setattr("bruhos.brain.adapters.openai.sleep", delays.append)
    monkeypatch.setattr("bruhos.brain.adapters.openai.uniform", lambda lo, hi: hi)
    src = servers(fail_first=99, fail_code=429)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(src)
    assert e.value.code == 429
    assert len(src.requests) == 3
    assert delays == [0.5, 1.0]  # jittered exponential backoff, no Retry-After sent


@pytest.mark.parametrize("header, expected", [
    ("NaN", [0.5, 1.0]),
    ("Infinity", [0.5, 1.0]),
    ("29.9", [30.0, 30.0]),
    ("120", [30.0, 30.0]),
])
def test_retry_after_always_yields_bounded_delays(servers, monkeypatch, header, expected):
    delays = []
    monkeypatch.setattr("bruhos.brain.adapters.openai.sleep", delays.append)
    monkeypatch.setattr("bruhos.brain.adapters.openai.uniform", lambda lo, hi: hi)
    src = servers(fail_first=2, fail_code=503, retry_after=header)
    _post(src)
    assert len(src.requests) == 3
    assert delays == expected


def test_non_retryable_400_raises_immediately(servers, monkeypatch):
    monkeypatch.setattr("bruhos.brain.adapters.openai.sleep",
                        lambda _: pytest.fail("must not sleep/retry on 400"))
    src = servers(fail_first=99, fail_code=400)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(src)
    assert e.value.code == 400
    assert len(src.requests) == 1


def test_planner_with_default_transport_does_not_leak(servers):
    other = servers()
    src = servers(location=lambda h: other.url("/v1/chat/completions"), code=307)
    planner = OpenAICompatPlanner(base_url=src.url(), model="m", api_key="test-only-not-a-real-key")
    with pytest.raises(urllib.error.HTTPError):
        planner.plan("Wave.", SimBody().observe(), [])
    assert other.requests == []
