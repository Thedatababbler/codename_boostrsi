import sys
from pathlib import Path

import pytest

pytest.importorskip("tau2")  # run with the tau2 environment (envs/tau2); skipped elsewhere
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tau")]     # fakes.py, fake_server.py
import tau.run  # noqa: E402,F401  - TAU2_DATA_DIR before tau2's data is loaded
