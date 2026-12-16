"""A seeded sim episode must record its seed/fall_prob in the trace header.

Without them the saved trace cannot reproduce the run: `bruhos run --seed 42
--fall-prob 0.5` produced a header with neither value, and SimBody did not
even keep the seed. The values are committed into trace_root via the header
digest, so editing them after the fact fails verification. Episodes without
seeded randomness (hardware bodies, traces written before this field) omit
the keys entirely and keep verifying.
"""
from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Episode
from bruhos.sim.kinematic import SimBody
from bruhos.trace import LocalSink, load_episode, verify_episode
from bruhos.trace.hashing import seal


def test_sim_episode_records_seed_and_fall_prob(tmp_path):
    ep = Runtime(SimBody(fall_prob=0.5, seed=42), RulesPlanner()).run("Wave hello.")
    assert ep.header()["seed"] == 42
    assert ep.header()["fall_prob"] == 0.5
    loaded = load_episode(LocalSink(tmp_path).emit(ep)["path"])
    assert loaded.seed == 42 and loaded.fall_prob == 0.5
    assert verify_episode(loaded)


def test_seed_zero_is_recorded_not_dropped():
    ep = Runtime(SimBody(seed=0), RulesPlanner()).run("Wave hello.")
    assert ep.header()["seed"] == 0
    assert ep.header()["fall_prob"] == 0.0


def test_editing_recorded_seed_fails_verification(tmp_path):
    ep = Runtime(SimBody(fall_prob=0.5, seed=42), RulesPlanner()).run("Wave hello.")
    loaded = load_episode(LocalSink(tmp_path).emit(ep)["path"])
    loaded.seed = 43
    assert not verify_episode(loaded)


def test_legacy_positional_trace_root_is_not_a_seed():
    ep = Episode("old", "Wave hello.", "rules", "tonypi", 0.0, [], [], True,
                 0, 0, 1.0, "completed", "skills", "v1", "saved-root")
    assert ep.trace_root == "saved-root"
    assert "seed" not in ep.header() and "fall_prob" not in ep.header()


def test_unseeded_episode_omits_keys_and_still_verifies():
    ep = Episode(episode_id="old", instruction="Wave hello.", brain="rules",
                 body="tonypi", started_at=0.0, ended_at=1.0, end_reason="completed")
    seal(ep)
    assert "seed" not in ep.header() and "fall_prob" not in ep.header()
    assert verify_episode(ep)
