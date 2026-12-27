import pytest

from aviation_toa import cli


def parsed(monkeypatch, *argv):
    """Parse a command line without running the experiment."""
    seen = []
    monkeypatch.setattr(cli, "cmd_experiment", seen.append)
    cli.main(["experiment", *argv])
    return seen[0]


def test_experiment_uses_real_data_and_its_own_folder(monkeypatch):
    for a in (parsed(monkeypatch), parsed(monkeypatch, "--data", "real")):
        assert a.data == "real"
        assert a.out == str(cli.ROOT / "reports/results/real")
    assert parsed(monkeypatch, "--out", "elsewhere").out == "elsewhere"


def test_experiment_refuses_synthetic_data(monkeypatch):
    with pytest.raises(SystemExit):
        parsed(monkeypatch, "--data", "synthetic")
