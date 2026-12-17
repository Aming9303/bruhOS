from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

from bruhos.trace import SinkDispatcher


def test_close_cannot_overtake_accepted_submit(monkeypatch):
    ready, release, closing = Event(), Event(), Event()
    sink = SimpleNamespace(name="record", emit=lambda ep: {"id": ep.episode_id})
    dispatcher = SinkDispatcher([sink])
    put = dispatcher._q.put

    def paused_put(item):
        if item is not None:
            ready.set()
            assert release.wait(5)
        put(item)

    def close():
        closing.set()
        dispatcher.close()

    monkeypatch.setattr(dispatcher._q, "put", paused_put)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submitted = pool.submit(dispatcher.submit, SimpleNamespace(episode_id="one"))
        try:
            assert ready.wait(2)
            closed = pool.submit(close)
            assert closing.wait(2)
            # Allow an unsynchronized close to enqueue its sentinel first.
            dispatcher._t.join(timeout=0.5)
        finally:
            release.set()
        submitted.result(timeout=2)
        closed.result(timeout=2)

    assert dispatcher.flush(timeout=1)
    assert dispatcher.receipts == [("one", "record", {"id": "one"})]
