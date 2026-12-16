"""`bruhos run` must not exit 0 when the episode trace was not persisted."""

from bruhos.cli import main
from bruhos.trace import SinkDispatcher


def test_flush_timeout_reports_uncertainty_even_if_file_exists(tmp_path, capsys, monkeypatch):
    flush = SinkDispatcher.flush

    def late_receipt(self, timeout):
        # Model a deadline racing with completion of the real write.
        assert flush(self, timeout)
        return False

    monkeypatch.setattr(SinkDispatcher, "flush", late_receipt)
    rc = main(["run", "Wave hello.", "--traces", str(tmp_path)])
    assert list(tmp_path.rglob("episode.json"))
    assert rc != 0
    err = capsys.readouterr().err
    assert "flush timed out" in err
    assert "was not persisted" not in err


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
