"""Sim visibility must match the 62-degree camera FOV in the scene spec."""

import math

import pytest

from bruhos.sim.kinematic import SimBody, World, WorldObject


def _visible_at(bearing_deg: float, heading_deg: float = 0.0) -> bool:
    rad = math.radians(heading_deg + bearing_deg)
    obj = WorldObject("block", "red", math.cos(rad), math.sin(rad))
    world = World(heading_deg=heading_deg, objects=[obj])
    return bool(SimBody(world).observe().objects)


@pytest.mark.parametrize("edge", [-31.0, 31.0])
def test_camera_edges_after_rotation(edge):
    for heading in range(360):
        assert _visible_at(edge, heading), heading
        assert not _visible_at(edge + math.copysign(1e-6, edge), heading), heading


@pytest.mark.parametrize("bearing_deg", [0.0, 30.0, 31.0, -31.0])
def test_object_inside_camera_fov_is_visible(bearing_deg):
    assert _visible_at(bearing_deg)


@pytest.mark.parametrize("bearing_deg", [31.5, 33.0, 35.0, -33.0])
def test_object_outside_camera_fov_is_not_visible(bearing_deg):
    assert not _visible_at(bearing_deg)
