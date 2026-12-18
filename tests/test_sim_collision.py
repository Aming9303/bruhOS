"""Forward steps must collide with solid tabletop objects, not tunnel through them."""
from bruhos.sim.kinematic import SimBody, World, WorldObject


def _body(*objects, line_m=0.0):
    return SimBody(World(objects=list(objects), line_m=line_m))


def test_exact_contact_allows_approach_but_not_penetration():
    body = _body(WorldObject("box", None, 0.09, 0.0))
    assert body.act("forward")
    assert not body.act("forward")
    assert body.world.x == 0.05


def test_forward_stops_at_box_instead_of_walking_through_it():
    body = _body(WorldObject("box", None, 0.12, 0.0), line_m=1.0)
    assert body.act("forward")          # 0.00 -> 0.05, still clear of the box
    assert not body.act("forward")      # 0.05 -> 0.10 would enter the box footprint
    assert (body.world.x, body.world.y) == (0.05, 0.0)
    assert body.world.line_m == 0.95    # a blocked step consumes no tape


def test_forward_does_not_tunnel_through_object_mid_step():
    body = _body(WorldObject("block", "red", 0.025, 0.0))
    assert not body.act("forward")
    assert body.world.x == 0.0


def test_forward_past_object_beside_the_path_is_allowed():
    body = _body(WorldObject("block", "red", 0.05, 0.10))
    assert body.act("forward")
    assert body.world.x == 0.05


def test_forward_can_step_out_of_footprint_after_fall_drop():
    # A fall drops the held object at the robot's feet; that must not trap it.
    body = _body(WorldObject("block", "red", 0.0, 0.0))
    assert body.act("forward")
    assert body.world.x == 0.05


def test_held_and_in_box_objects_do_not_block():
    held = WorldObject("block", "red", 0.05, 0.0)
    boxed = WorldObject("block", "blue", 0.05, 0.0, in_box=True)
    body = _body(held, boxed)
    body.world.holding = held
    assert body.act("forward")
