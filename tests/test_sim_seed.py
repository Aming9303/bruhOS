from bruhos.sim.kinematic import SimBody


def _fall_direction(**kwargs):
    body = SimBody(**kwargs)
    assert body.act("forward")
    assert body.world.fallen
    return body.world.fell_forward


def test_scheduled_and_probabilistic_fall_share_seed_stream():
    # Same seed, fall on the same (first) locomotion step: the direction must
    # not depend on whether the fall was scheduled via falls_at or rolled
    # via fall_prob.
    for seed in range(20):
        scheduled = _fall_direction(fall_prob=0.0, falls_at={1}, seed=seed)
        rolled = _fall_direction(fall_prob=1.0, seed=seed)
        assert scheduled == rolled, seed


def test_next_roll_matches_after_recovery():
    # Seed 0 gives the same first direction even with the old short circuit.
    scheduled = SimBody(seed=0, falls_at={1})
    rolled = SimBody(seed=0, fall_prob=1.0)
    for body in (scheduled, rolled):
        assert body.act("forward")
        assert body.world.fallen
        assert body.act("stand_up_back")
        assert not body.world.fallen
        body.fall_prob = 0.5
        assert body.act("forward")

    assert scheduled.world.fallen == rolled.world.fallen
    assert scheduled.world.fell_forward == rolled.world.fell_forward


def test_same_seed_replays_identically():
    def run():
        body = SimBody(fall_prob=0.5, seed=7)
        out = []
        for _ in range(10):
            body.act("forward")
            out.append((body.world.fallen, body.world.fell_forward))
            if body.world.fallen:
                body.act("stand_up_front" if body.world.fell_forward else "stand_up_back")
        return out

    assert run() == run()
