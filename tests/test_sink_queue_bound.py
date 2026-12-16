import threading

import pytest

from bruhos.schemas import Episode
from bruhos.trace import Sink, SinkDispatcher


def _ep(i):
    return Episode(episode_id=f"e{i}", instruction="x", brain="b", body="b", started_at=0.0)


def test_pending_queue_is_bounded_and_drops_are_recorded():
    gate, started = threading.Event(), threading.Event()

    class BlockingSink(Sink):
        name = "blocking"

        def emit(self, ep):
            started.set()
            gate.wait(5)
            return {}

    d = SinkDispatcher([BlockingSink()], max_pending=3)
    try:
        assert d.submit(_ep(0)) is True
        assert started.wait(2)  # e0 in flight, queue empty
        assert [d.submit(_ep(i)) for i in range(1, 6)] == [True, True, True, False, False]
        dropped = [r for r in d.receipts if r[1] == "dispatcher"]
        assert [r[0] for r in dropped] == ["e4", "e5"]
        assert all("queue full" in r[2] for r in dropped)
    finally:
        gate.set()
    assert d.flush(5)
    emitted = [r[0] for r in d.receipts if r[1] == "blocking"]
    assert emitted == ["e0", "e1", "e2", "e3"]


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), 1.5, True])
def test_invalid_pending_limit_rejected_before_worker_start(limit, monkeypatch):
    monkeypatch.setattr(threading.Thread, "start", lambda self: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="max_pending"):
        SinkDispatcher([], max_pending=limit)


def test_max_pending_must_be_positive_or_none():
    try:
        SinkDispatcher([], max_pending=0)
    except ValueError:
        pass
    else:
        raise AssertionError("max_pending=0 accepted")


if __name__ == "__main__":
    test_pending_queue_is_bounded_and_drops_are_recorded()
    test_max_pending_must_be_positive_or_none()
    print("2 passed")
