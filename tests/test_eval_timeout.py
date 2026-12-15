import threading
import time

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.brain.base import Planner
from bruhos.eval import run_eval
from bruhos.schemas import SkillCall


class HangingBrain(Planner):
    name = "hanging"

    def plan(self, instruction, obs, catalog):
        time.sleep(30)
        return []


class StopBrain(Planner):
    name = "stop"

    def plan(self, instruction, obs, catalog):
        return [SkillCall("stop")]


PROMPTS = [
    {"text": "hang please", "expect": ["success"]},
    {"text": "stop", "expect": ["stopped"]},
]


def test_hanging_prompt_times_out_and_eval_continues():
    brains = iter([HangingBrain, StopBrain, StopBrain])
    start = time.monotonic()
    report = run_eval(lambda: next(brains)(), prompts=PROMPTS, timeout_s=0.2)
    assert time.monotonic() - start < 5
    assert len(report.results) == 2
    timed_out, stopped = report.results
    assert not timed_out.passed
    assert timed_out.end_reason == "timeout after 0.2s"
    assert timed_out.failed_checks == ["success"]
    assert stopped.passed
    assert report.completion_rate == 0.5


def test_timeout_none_keeps_direct_path():
    report = run_eval(StopBrain, prompts=PROMPTS[1:], timeout_s=None)
    assert report.results[0].passed


def test_late_factory_error_is_isolated_from_next_prompt():
    release = threading.Event()
    first = None

    def make_brain():
        nonlocal first
        if first is None:
            first = threading.current_thread()
            assert release.wait(5)
            raise RuntimeError("late failure from first prompt")
        # Ensure the abandoned worker finishes during the second prompt.
        release.set()
        first.join(2)
        assert not first.is_alive()
        return StopBrain()

    report = run_eval(make_brain, prompts=PROMPTS, timeout_s=0.5)
    timed_out, stopped = report.results
    assert timed_out.end_reason == "timeout after 0.5s"
    assert stopped.text == "stop"
    assert stopped.passed


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_rejected(bad):
    with pytest.raises(ValueError, match="timeout_s"):
        run_eval(StopBrain, prompts=PROMPTS[1:], timeout_s=bad)


def test_rules_baseline_still_passes_with_default_deadline():
    report = run_eval(RulesPlanner, prompts=[{"text": "stop", "expect": ["stopped"]}])
    assert report.completion_rate == 1.0
