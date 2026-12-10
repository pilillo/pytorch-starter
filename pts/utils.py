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


def native_bf16(device: torch.device) -> bool:
    """True on Ampere+ (sm_80, RTX 30xx/A100 and newer). torch.cuda.is_bf16_supported() is NOT this test:
    it also returns True on older GPUs, where bf16 is emulated (slow) or some kernels are missing."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


def fast_dtype(device: torch.device) -> torch.dtype:
    """Best inference dtype: bf16 on Ampere+ (sm_80), fp16 on Volta/Turing (sm_70/75), else fp32.
    Don't trust torch.cuda.is_bf16_supported() for this: it also says True when bf16 is only emulated.
    Pre-Volta GPUs (e.g. GTX 10xx, sm_61) run fp16 at a fraction of fp32 speed, so fp32 is fastest there."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16 if major >= 7 else torch.float32


def autocast(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """bf16 mixed precision on GPUs with native bf16, no-op elsewhere (fp16 would need a GradScaler). See ch08."""
    if native_bf16(device):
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
    """outputs/<name>, or outputs/smoke/<name> in smoke mode so tests never overwrite real checkpoints."""
    d = ROOT / "outputs" / ("smoke" if is_smoke() else "") / name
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
