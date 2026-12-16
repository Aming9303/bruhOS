"""`bruhos run` must not exit 0 when the episode trace was not persisted."""

from bruhos.cli import main


def test_run_exits_nonzero_when_trace_sink_fails(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    rc = main(["run", "Wave hello.", "--traces", str(blocker / "sub")])
    out = capsys.readouterr()
    assert "error:" in out.out + out.err
    assert rc != 0


def test_run_still_exits_zero_when_trace_persists(tmp_path):
    rc = main(["run", "Wave hello.", "--traces", str(tmp_path / "traces")])
    assert rc == 0
