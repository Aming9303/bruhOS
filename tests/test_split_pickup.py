import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Observation
from bruhos.sim.kinematic import SimBody, World


def plan(text):
    calls = RulesPlanner().plan(text, Observation(t=0.0, frame=0), [])
    return [(call.skill, call.args) for call in calls]


@pytest.mark.parametrize("phrase,target", [
    ("the red block", "red_block"),
    ("a brick", "block"),
    ("a blue cube", "blue_block"),
])
def test_split_pickup_matches_contiguous(phrase, target):
    expected = [("walk_toward", {"target": target}), ("grab", {})]
    assert plan(f"Pick up {phrase}.") == expected
    assert plan(f"Pick {phrase} up.") == expected


def test_split_pickup_from_floor_in_sim():
    assert plan("Pick the blue cube up off the floor.") == plan("Pick up the blue cube.")
    world = World.tabletop()
    episode = Runtime(SimBody(world), RulesPlanner()).run("Pick the red block up.")
    assert episode.success
    assert world.holding.name == "red_block"


@pytest.mark.parametrize("text", [
    "Pick the ball up.",
    "Pick the yellow ball up.",
    "Pick the box up.",
    "Pick the blue bin up.",
    "Pick the line up.",
    "Pick the red line up.",
    "Pick it up.",
    "Do not pick the red block up.",
    "Pick the red block.",
    "Picked the red block up.",
    "Pick the block facing up.",
    "Pick the block up there.",
])
def test_not_a_pickup_command(text):
    assert plan(text) == []
