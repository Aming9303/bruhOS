"""Empty --config/--traces values must be usage errors, not silent defaults.

On base, ``bruhos run "Wave hello." --config=`` ran successfully with no
config at all (an unset shell variable silently drops the robot config),
``--traces=`` silently fell back to the default trace root, and
``bruhos dashboard --traces=`` served ``Path("")`` -- the current directory.
"""

import pytest

from bruhos.cli import main


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "Wave hello.", "--config="],
        ["run", "Wave hello.", "--config", "  "],
        ["run", "Wave hello.", "--traces="],
        ["eval", "--config="],
        ["dashboard", "--traces="],
        ["dashboard", "--traces", " "],
    ],
)
def test_empty_option_value_is_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "must not be empty" in capsys.readouterr().err
