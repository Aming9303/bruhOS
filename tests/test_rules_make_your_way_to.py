"""Rules planner: "make your way to <object>" walks toward the target."""

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody


def _plan(instruction):
    return RulesPlanner().plan(instruction, Observation(t=0.0, frame=0), [])


@pytest.mark.parametrize(
    ("instruction", "walk_instruction", "target"),
    [
        ("Make your way to the red block.", "Walk to the red block.", "red_block"),
        ("Please make your way to the blue cube.", "Walk to the blue cube.", "blue_block"),
        ("Can you make your way to the ball?", "Walk to the ball.", "ball"),
        ("Make your way over to the red block.", "Walk to the red block.", "red_block"),
        ("Make your way to the box.", "Walk to the box.", "box"),
    ],
)
def test_make_your_way_to_walks_toward_target(instruction, walk_instruction, target):
    plan = _plan(instruction)
    assert [call.skill for call in plan] == ["walk_toward"]
    assert plan[0].args == {"target": target}
    assert plan == _plan(walk_instruction)


def test_make_your_way_episode_succeeds():
    episode = Runtime(SimBody(), RulesPlanner()).run(
        "Make your way to the red block."
    )
    assert episode.success is True
    assert [call["skill"] for call in episode.plan] == ["walk_toward"]


def test_make_your_way_without_target_unchanged():
    assert _plan("Make your way.") == []


@pytest.mark.parametrize("instruction", [
    "Make your way away from the red block.",
    "Make your way around the box.",
    "Do not make your way to the ball.",
])
def test_no_approach_for_other_directions_or_negation(instruction):
    assert _plan(instruction) == []


def test_bare_make_unchanged():
    assert _plan("Make the red block.") == []


def test_made_your_way_past_tense_unchanged():
    assert _plan("Made your way to the red block.") == []
