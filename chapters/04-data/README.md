# 04 · Data: Dataset & DataLoader

- A **`Dataset`** answers "give me sample *i*".
- A **`DataLoader`** batches those samples, shuffles them and loads them in parallel worker processes.

## Key ideas
- **Map-style dataset:** implement `__len__` and `__getitem__(i)` and return tensors, or tuples/dicts of tensors.
  - For data already in memory, `TensorDataset` is enough.
- **Iterable-style dataset:** implement `__iter__` for streams or data too big to index. Each worker must read its own shard (`get_worker_info()`).
- **`collate_fn`** turns a list of samples into a batch. Override it for variable-length data (padding).
- **DataLoader knobs:**
  - `shuffle=True` for training only.
  - `num_workers=4..8` and `pin_memory=True` (with `.to(device, non_blocking=True)`) for GPU training.
  - `persistent_workers=True` and `drop_last=True` when batch-size consistency matters.
- **Workers are separate processes.**
  - The dataset must be picklable.
  - Scripts need `if __name__ == "__main__":` (macOS/Windows, and Python ≥3.14 on Linux, use spawn/forkserver).
  - Each worker gets its own RNG seed; pass `generator=` to the loader for reproducible shuffling.
- **Splits and imbalance:** `random_split` makes train/val splits. `WeightedRandomSampler` handles class imbalance (don't combine it with `shuffle`).
- **Where to transform:** do CPU work (decode, augment) in the dataset/workers. Batch-level work can go on the GPU.

## Is the loader my bottleneck?
If GPU utilization (`nvidia-smi`) is low and step time doesn't drop with a smaller model, it is. Raise `num_workers`, cache decoded data, or move augmentation to the GPU.
