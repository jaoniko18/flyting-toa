import pathlib

import pytest

from aviation_toa.simulation.scenarios import load_config

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(str(ROOT / "configs" / "default.yaml"))
