import contextlib
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def is_smoke() -> bool:
    """SMOKE=1 -> tiny data/models/steps so every script runs in seconds (used by tests)."""
    return os.environ.get("SMOKE", "0").lower() not in ("0", "", "false")


def smoke(full, small):
    """Pick `small` in smoke mode, `full` otherwise: epochs = smoke(10, 1)."""
    return small if is_smoke() else full


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """bf16 mixed precision on CUDA, no-op elsewhere. Explained in ch08."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def seed_everything(seed: int = 0, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds CPU and all CUDA devices
    if deterministic:  # slower, but bit-for-bit reproducible
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def count_params(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def data_dir() -> Path:
    d = ROOT / "data"
    d.mkdir(exist_ok=True)
    return d


def out_dir(name: str) -> Path:
    d = ROOT / "outputs" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class Timer:
    """with Timer("fwd"): ...  — syncs the GPU so timings are real."""

    def __init__(self, name: str = "", verbose: bool = True):
        self.name, self.verbose = name, verbose

    def __enter__(self):
        _sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync()
        self.elapsed = time.perf_counter() - self.t0
        if self.verbose:
            print(f"[{self.name}] {self.elapsed * 1000:.1f} ms")
