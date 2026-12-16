import subprocess
import sys
import textwrap


def test_sigquit_during_run_stops_flushes_closes_and_returns_131(tmp_path):
    marker = tmp_path / "cleanup.txt"
    script = textwrap.dedent(
        f"""
        import argparse, os, signal, time
        import bruhos.cli as cli
        import bruhos.runtime as runtime_mod
        import bruhos.trace as trace_mod

        marker = {str(marker)!r}
        def mark(name):
            with open(marker, "a") as f:
                f.write(name + "\\n")

        class Body:
            def close(self):
                mark("close")

        class Sinks:
            receipts = []
            def flush(self, timeout):
                mark("flush")

        class Runtime:
            def __init__(self, body, brain, sinks):
                pass
            def run(self, instruction):
                os.kill(os.getpid(), signal.SIGQUIT)
                time.sleep(5)
                raise AssertionError("SIGQUIT was not handled")
            def stop(self):
                mark("stop")

        cli._body = lambda *a, **k: Body()
        cli._brain = lambda *a, **k: object()
        runtime_mod.Runtime = Runtime
        trace_mod.LocalSink = lambda root: object()
        trace_mod.SinkDispatcher = lambda sinks: Sinks()

        previous = signal.getsignal(signal.SIGQUIT)
        args = argparse.Namespace(
            config=None, body="sim", brain=None, traces=None,
            fall_prob=0.0, seed=0, instruction="wave",
        )
        rc = cli.cmd_run(args)
        assert rc == 131, rc
        assert signal.getsignal(signal.SIGQUIT) is previous
        print("ok")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert proc.stdout.strip() == "ok"
    assert marker.read_text().splitlines() == ["stop", "flush", "close"]
