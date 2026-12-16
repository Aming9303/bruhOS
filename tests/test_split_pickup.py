import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.schemas import Observation


def plan(text):
    calls = RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])
    return [(call.skill, call.args) for call in calls]


@pytest.mark.parametrize("phrase,target", [
    ("the red block", "red_block"),
    ("the ball", "ball"),
    ("a blue cube", "blue_block"),
])
def test_split_pickup_matches_contiguous(phrase, target):
    expected = [("walk_toward", {"target": target}), ("grab", {})]
    assert plan(f"Pick up {phrase}.") == expected
    assert plan(f"Pick {phrase} up.") == expected


@pytest.mark.parametrize("text", [
    "Pick the red block.",
    "Picked the red block up.",
    "Pick the block facing up.",
    "Pick the block up there.",
])
def test_not_a_pickup_command(text):
    assert plan(text) == []
