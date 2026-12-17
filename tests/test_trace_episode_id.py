import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace.writer import TraceWriter


@pytest.mark.parametrize("bad", [
    "", ".", "..", "a/b", "a\\b", "run.", "run ", "run?", "run\x00id", "run\tid",
])
def test_invalid_episode_id_is_refused(tmp_path, bad):
    ep = Runtime(SimBody(), RulesPlanner()).run("Wave hello.")
    ep.episode_id = bad
    root = tmp_path / "traces"
    with pytest.raises(ValueError, match="episode_id"):
        TraceWriter(root).write(ep)
    assert not root.exists()
    assert not (tmp_path / "episode.json").exists()


def test_episode_id_preserves_internal_spaces_and_dots(tmp_path):
    ep = Runtime(SimBody(), RulesPlanner()).run("Wave hello.")
    ep.episode_id = "run 1.2"
    path = TraceWriter(tmp_path).write(ep)
    assert path.name == ep.episode_id
    assert (path / "episode.json").is_file()
