"""Run every chapter script in SMOKE mode: `make smoke` (or `uv run pytest -q -k 05`)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted(ROOT.glob("chapters/*/[0-9][0-9]*.py"))
TORCHRUN = {"09_ddp.py", "09b_fsdp2.py"}  # need a process group
NEEDS = {"10-": "transformers", "11-": "peft", "12-": "onnxruntime"}  # chapter -> extra


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script(script: Path):
    for prefix, mod in NEEDS.items():
        if script.parent.name.startswith(prefix) and importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed (uv sync --all-extras)")
    cmd = [sys.executable, str(script)]
    if script.name in TORCHRUN:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1", str(script)]
    env = {**os.environ, "SMOKE": "1", "MPLBACKEND": "Agg"}
    subprocess.run(cmd, cwd=script.parent, env=env, check=True, timeout=900)
