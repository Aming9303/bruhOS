"""Non-finite sim world geometry must be rejected, not simulated silently.

On base, ``World(heading_deg=nan)`` observed no objects and the first forward
step poisoned x/y with NaN permanently; ``line_m=inf`` made an endless tape
and ``line_m=-1``/``nan`` silently removed it.
"""

import math

import pytest

from bruhos.sim.kinematic import SimBody, World, WorldObject


@pytest.mark.parametrize("kwargs", [
    {"x": math.nan},
    {"y": math.inf},
    {"heading_deg": math.nan},
    {"heading_deg": math.inf},
    {"line_m": -1.0},
    {"line_m": math.inf},
    {"line_m": math.nan},
])
def test_world_rejects_non_finite_or_negative_geometry(kwargs):
    with pytest.raises(ValueError):
        World(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"heading_deg": 10**400},
    {"objects": [WorldObject("block", "red", 0, -(10**400))]},
])
def test_world_rejects_coordinates_outside_float_range(kwargs):
    with pytest.raises(ValueError, match="finite number"):
        World(**kwargs)


def test_world_rejects_non_finite_object_position():
    with pytest.raises(ValueError):
        World(objects=[WorldObject("block", "red", math.nan, 0.0)])


def test_tabletop_rejects_bad_line_m():
    with pytest.raises(ValueError):
        World.tabletop(line_m=-0.5)


def test_simbody_revalidates_world_mutated_after_construction():
    # Eval worlds are built, then overridden via setattr; SimBody must catch it.
    world = World.tabletop()
    world.heading_deg = math.nan
    with pytest.raises(ValueError):
        SimBody(world)


def test_valid_world_still_simulates():
    body = SimBody(World.tabletop(line_m=0.6))
    assert body.observe().line.visible
    assert body.act("forward")
    assert body.world.x == pytest.approx(0.05)
    assert body.world.line_m == pytest.approx(0.55)
