"""Regression tests for SimBody.act with an unknown primitive."""

from enum import Enum

from bruhos.sim import SimBody, World


def test_unknown_primitive_returns_false_without_advancing_time() -> None:
    body = SimBody(World(objects=[]))
    assert body.act("dance") is False
    assert body.act(None) is False  # type: ignore[arg-type]
    assert body.t == 0.0
    assert body.observe().t == 0.0


def test_known_primitive_still_runs() -> None:
    body = SimBody(World(objects=[]))
    assert body.act("forward") is True
    assert body.t > 0.0


def test_string_enum_dispatches_by_value() -> None:
    class Command(str, Enum):
        FORWARD = "forward"

    plain = SimBody(World(objects=[]))
    typed = SimBody(World(objects=[]))
    assert plain.act("forward")
    assert typed.act(Command.FORWARD)
    assert (typed.world.x, typed.t) == (plain.world.x, plain.t)
