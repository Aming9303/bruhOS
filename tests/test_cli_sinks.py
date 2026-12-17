import argparse

import pytest

from bruhos.cli import _sinks, cmd_run


def _names(cfg):
    dispatcher = _sinks(cfg, None)
    try:
        return [s.name for s in dispatcher.sinks]
    finally:
        dispatcher.close()


def test_trace_sinks_default_to_local():
    assert _names({}) == ["local"]
    assert _names({"trace": {"root": "traces"}}) == ["local"]


def test_trace_sinks_honour_config_selection():
    assert _names({"trace": {"sinks": []}}) == []
    assert _names({"trace": {"sinks": ["ipfs"]}}) == ["ipfs"]
    assert _names({"trace": {"sinks": ["local", "ipfs"]}}) == ["local", "ipfs"]


@pytest.mark.parametrize("sinks", [["chain"], ["locl"], ["local", "local"], "local", [1]])
def test_trace_sinks_reject_bad_selection(sinks):
    with pytest.raises(SystemExit):
        _sinks({"trace": {"sinks": sinks}}, None)


@pytest.mark.parametrize("config", ["trace = false", "trace = []", "[[trace]]"])
def test_invalid_trace_table_fails_before_body(config, tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(config)
    monkeypatch.setattr("bruhos.cli._body", lambda *_: pytest.fail("opened body"))
    args = argparse.Namespace(config=str(path), traces=None, body="sim", fall_prob=0, seed=0)
    with pytest.raises(SystemExit, match="trace must be a TOML table"):
        cmd_run(args)


def test_dispatcher_closed_if_body_fails(monkeypatch):
    from unittest.mock import Mock

    dispatcher = Mock()
    monkeypatch.setattr("bruhos.cli._sinks", lambda *_: dispatcher)
    monkeypatch.setattr("bruhos.cli._body", Mock(side_effect=OSError("offline")))
    args = argparse.Namespace(config=None, traces=None, body="sim", fall_prob=0, seed=0)
    with pytest.raises(OSError, match="offline"):
        cmd_run(args)
    dispatcher.close.assert_called_once_with()


def test_run_with_no_sinks_writes_no_trace(tmp_path):
    """`sinks = []` is the operator opting out of traces; cmd_run used to ignore the
    list and always write a local trace anyway."""
    cfg = tmp_path / "config.toml"
    cfg.write_text("[trace]\nsinks = []\n")
    traces = tmp_path / "traces"
    args = argparse.Namespace(instruction="Wave hello.", body="sim", brain=None,
                              config=str(cfg), traces=str(traces), fall_prob=0.0, seed=0)
    assert cmd_run(args) == 0
    assert not traces.exists()
