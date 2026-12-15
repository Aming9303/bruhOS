"""Brain error text recorded in the trace must stay bounded.

Planner/transport errors can echo the whole untrusted response (the OpenAI
adapter accepts up to 4 MiB); that text lands in the rejected step's detail
and the episode end_reason, so it is persisted in episode.json/steps.jsonl,
served by the dashboard and printed by the CLI.
"""
from bruhos.runtime import Runtime
from bruhos.runtime.runtime import MAX_ERROR_TEXT
from bruhos.sim.kinematic import SimBody


class _Brain:
    name = "fake"
    version = "0"

    def __init__(self, exc):
        self.exc = exc

    def plan(self, instruction, obs, catalog):
        raise self.exc

    def replan(self, instruction, obs, catalog, history):
        raise self.exc


def test_huge_rejected_plan_error_is_truncated_in_trace():
    ep = Runtime(SimBody(), _Brain(ValueError("x" * 200_000))).run("hi")
    detail = ep.steps[0].outcome["detail"]
    assert len(detail) < MAX_ERROR_TEXT + 60
    assert detail.endswith("[truncated, 200000 chars total]")
    assert ep.end_reason == f"plan rejected: {detail}"


def test_rejected_plan_preserves_diagnostics_at_debug_only(caplog):
    error = ValueError("x" * MAX_ERROR_TEXT + "diagnostic tail")
    with caplog.at_level("DEBUG", logger="bruhos.runtime.runtime"):
        ep = Runtime(SimBody(), _Brain(error)).run("hi")
    assert "diagnostic tail" not in ep.end_reason
    assert "diagnostic tail" not in ep.steps[0].outcome["detail"]
    assert [r.levelname for r in caplog.records
            if r.exc_info and r.exc_info[1] is error] == ["DEBUG"]


def test_huge_brain_error_is_truncated_in_end_reason():
    ep = Runtime(SimBody(), _Brain(RuntimeError("y" * 200_000))).run("hi")
    assert len(ep.end_reason) < MAX_ERROR_TEXT + 80
    assert ep.end_reason.startswith("brain error: " + "y" * MAX_ERROR_TEXT)


def test_short_error_text_is_unchanged():
    ep = Runtime(SimBody(), _Brain(ValueError("bad plan"))).run("hi")
    assert ep.steps[0].outcome["detail"] == "bad plan"
    assert ep.end_reason == "plan rejected: bad plan"
