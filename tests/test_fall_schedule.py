import pytest

from bruhos.sim.kinematic import SimBody


@pytest.mark.parametrize("schedule", [0, False, 3, "", b"", bytearray([1]), {2: "ignored"}])
def test_invalid_schedule_container(schedule):
    with pytest.raises(TypeError, match="falls_at"):
        SimBody(falls_at=schedule)


@pytest.mark.parametrize("schedule", [
    [1, True], [True, 1], [2, 2.0], [2.0, 2], [0], [-1], ["3"], [1.5],
])
def test_validate_steps_before_deduplication(schedule):
    with pytest.raises(ValueError, match="falls_at"):
        SimBody(falls_at=schedule)


def test_one_shot_schedule_keeps_one_based_steps():
    body = SimBody(falls_at=iter([2, 2]))
    assert body.falls_at == {2}
    body.act("forward")
    assert not body.world.fallen
    body.act("forward")
    assert body.world.fallen


def test_optional_schedule():
    assert SimBody().falls_at == SimBody(falls_at=[]).falls_at == set()
