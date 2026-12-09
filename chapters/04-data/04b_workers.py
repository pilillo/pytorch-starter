# %% [markdown]
# # 04b · Multi-process loading
# Workers are separate processes, so real scripts need a `main()` behind the `__main__` guard.
# This is the structure to copy for any training script.

# %%
import time

import torch
from torch.utils.data import DataLoader, Dataset

from pts import get_device, smoke


class SlowDataset(Dataset):
    """Simulates expensive per-sample work (decoding JPEGs, tokenizing, ...)."""

    def __len__(self):
        return smoke(512, 64)

    def __getitem__(self, i):
        time.sleep(0.002)
        return torch.randn(3, 64, 64), i % 10


def epoch_time(num_workers: int, device) -> float:
    loader = DataLoader(SlowDataset(), batch_size=32, num_workers=num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device, non_blocking=True)  # async copy thanks to pinned memory
    return time.perf_counter() - t0


def main():
    device = get_device()
    for nw in (0, 2, 4):
        print(f"num_workers={nw}: {epoch_time(nw, device):.2f}s")


if __name__ == "__main__":
    main()
