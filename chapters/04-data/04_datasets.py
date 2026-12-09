# %% [markdown]
# # 04 · Datasets & DataLoaders

# %%
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import (
    DataLoader,
    Dataset,
    IterableDataset,
    TensorDataset,
    WeightedRandomSampler,
    get_worker_info,
    random_split,
)


# %% Map-style Dataset: __len__ + __getitem__
class SquaresDataset(Dataset):
    def __init__(self, n: int):
        self.x = torch.arange(n, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i : i + 1], self.x[i : i + 1] ** 2  # (features, target)


ds = SquaresDataset(100)
x, y = ds[3]
print(len(ds), x, y)

# %% DataLoader: batching + shuffling
g = torch.Generator().manual_seed(0)  # reproducible shuffle order
loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, generator=g)
xb, yb = next(iter(loader))
assert xb.shape == (16, 1) and len(loader) == 100 // 16

# %% In-memory data? TensorDataset + random_split
X, Y = torch.randn(1000, 8), torch.randint(0, 3, (1000,))
train_ds, val_ds = random_split(TensorDataset(X, Y), [0.8, 0.2], generator=g)
print(len(train_ds), len(val_ds))

# %% Variable-length data: custom collate_fn pads each batch
seqs = [torch.randint(1, 100, (n,)) for n in (5, 3, 8, 2)]  # e.g. token ids


def pad_collate(batch):
    lengths = torch.tensor([len(s) for s in batch])
    padded = pad_sequence(batch, batch_first=True, padding_value=0)  # (B, max_len)
    mask = torch.arange(padded.size(1))[None] < lengths[:, None]  # True = real token
    return padded, mask


tokens, mask = next(iter(DataLoader(seqs, batch_size=4, collate_fn=pad_collate)))
print(tokens.shape, mask.sum(1).tolist())

# %% Class imbalance: WeightedRandomSampler (replaces shuffle=True)
labels = torch.tensor([0] * 90 + [1] * 10)
weights = (1.0 / torch.bincount(labels).float())[labels]  # rare class -> high weight
sampler = WeightedRandomSampler(weights, num_samples=len(labels), replacement=True, generator=g)
batch_labels = torch.cat([b for (b,) in DataLoader(TensorDataset(labels), batch_size=50, sampler=sampler)])
print("class balance after sampling:", torch.bincount(batch_labels).tolist())  # ~[50, 50]

# %% IterableDataset for streams: shard the stream across workers yourself
class RangeStream(IterableDataset):
    def __init__(self, n: int):
        self.n = n

    def __iter__(self):
        info = get_worker_info()  # None in the main process
        start, step = (0, 1) if info is None else (info.id, info.num_workers)
        for i in range(start, self.n, step):
            yield torch.tensor(i)


print(sorted(torch.cat(list(DataLoader(RangeStream(10), batch_size=5))).tolist()))
print("04 OK  ->  see 04b_workers.py for multi-process loading")
