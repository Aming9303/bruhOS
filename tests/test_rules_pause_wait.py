"""Rules planner: "pause/wait/hold on" is stop, like "stop/halt/freeze".

On the base planner the stop branch only knew stop/halt/freeze, so these
instructions fell through every later branch and returned no plan at all.
"""

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody


def _plan(text):
    obs = Observation(t=0.0, frame=0)
    return [(c.skill, c.args) for c in RulesPlanner().plan(text, obs, [])]


@pytest.mark.parametrize("text", [
    "Pause.",
    "Wait.",
    "Please wait a moment.",
    "Hold on.",
    "Please hold   on.",
    "Stop, hold one red block.",
    "Hold on to the red block and wait.",
])
def test_pause_wait_hold_on_plan_stop(text):
    assert _plan(text) == [("stop", {})]


def test_episode_pauses():
    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run("Pause.")
    assert ep.success, ep.end_reason
    assert ep.end_reason == "stopped"
    assert [c["skill"] for c in ep.plan] == ["stop"]


@pytest.mark.parametrize("text", [
    "Hold the red block.",
    "Hold one red block.",
    "Hold onto the red block.",
    "Hold on to the red block.",
    "Hold on tight to the red block.",
])
def test_hold_object_is_unchanged(text):
    # "hold on" is the stop phrase; holding a named object still grabs it.
    assert _plan(text) == [("walk_toward", {"target": "red_block"}), ("grab", {})]
    assert _plan("Stop.") == [("stop", {})]
