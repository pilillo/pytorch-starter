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
# script prefix -> extra it needs
NEEDS = {"10": "transformers", "11": "peft", "12": "onnxruntime", "14": "transformers", "14c": "vllm"}
ENV = {**os.environ, "SMOKE": "1", "MPLBACKEND": "Agg"}


def run(cmd, cwd, env=ENV) -> str:
    r = subprocess.run(cmd, cwd=cwd, env=env, timeout=900, capture_output=True, text=True)
    print(r.stdout, r.stderr, sep="\n")  # shown by pytest on failure
    r.check_returncode()
    return r.stdout


def torchrun(script: Path, nproc: int) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", str(script)]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script(script: Path):
    for prefix, mod in NEEDS.items():
        if script.name.startswith(prefix) and importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed (make setup, or make setup-serve for vllm)")
    cmd = torchrun(script, 1) if script.name in TORCHRUN else [sys.executable, str(script)]
    run(cmd, script.parent)


def test_resume():
    """Train 2 epochs, then --resume: model/optimizer/scheduler state must load back (weights_only=True)."""
    script = ROOT / "chapters/05-training-loop/05_train.py"
    run([sys.executable, str(script), "--epochs", "2"], script.parent)
    out = run([sys.executable, str(script), "--epochs", "2", "--resume"], script.parent)
    assert "resumed from epoch 1" in out


def test_ddp_two_processes_cpu():
    """2 ranks on CPU (gloo): catches rank-divergence bugs that a single process can't."""
    script = ROOT / "chapters/09-distributed/09_ddp.py"
    out = run(torchrun(script, 2), script.parent, env={**ENV, "CUDA_VISIBLE_DEVICES": ""})
    assert "world=2" in out
