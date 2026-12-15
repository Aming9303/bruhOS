"""A sink raising BaseException must not kill the SinkDispatcher worker.

Failing-test-first for a reproduced defect: the per-sink guard in
``SinkDispatcher._run`` caught only ``Exception``, so a sink raising
``SystemExit`` (e.g. a sink library or ChainSink submit callable calling
``sys.exit()`` on a config error) escaped it, killed the daemon worker
thread, and ``task_done()`` was never called. The sealed episode never
reached any later sink, ``flush()`` could never return True, and every
subsequent episode's trace was silently lost while the Runtime kept
reporting success. In a worker thread these are not process signals
(signals land on the main thread); they are just a failing sink, and the
code's own comment says a failing sink must never take down the runtime.
"""

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import Sink, SinkDispatcher


class _ExitSink(Sink):
    name = "exit"

    def emit(self, ep):
        raise SystemExit("sink blew up")


class _RecordingSink(Sink):
    name = "recording"

    def __init__(self):
        self.seen = []

    def emit(self, ep):
        self.seen.append(ep.episode_id)
        return {"ok": True}


def test_sink_raising_systemexit_does_not_kill_worker_or_lose_traces():
    good = _RecordingSink()
    dispatcher = SinkDispatcher([_ExitSink(), good])
    ep1 = Runtime(SimBody(), RulesPlanner(), dispatcher).run("Wave hello.")
    ep2 = Runtime(SimBody(), RulesPlanner(), dispatcher).run("Wave hello.")
    assert ep1.success and ep2.success
    assert dispatcher.flush(2)
    # The healthy sink still received both sealed episodes.
    assert good.seen == [ep1.episode_id, ep2.episode_id]
    # The failing sink is reported as an error receipt, not silently dropped.
    errors = [r for r in dispatcher.receipts if r[1] == "exit"]
    assert len(errors) == 2
    assert all(str(r[2]).startswith("error:") for r in errors)
    assert dispatcher._t.is_alive()
