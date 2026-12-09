# %% [markdown]
# # 09 · DistributedDataParallel
# Launch: `torchrun --nproc_per_node=<num_gpus> 09_ddp.py`  (not as a notebook: needs torchrun)

# %%
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from pts import out_dir, smoke


def main():
    # 1) process group: torchrun sets RANK / LOCAL_RANK / WORLD_SIZE / MASTER_ADDR
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(0)  # same init on every rank (DDP also broadcasts rank 0's weights)

    # 2) data: DistributedSampler gives each rank a disjoint shard
    X = torch.randn(smoke(20_000, 512), 32)
    Y = (X.sum(1) > 0).long()
    ds = TensorDataset(X, Y)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    loader = DataLoader(ds, batch_size=64, sampler=sampler)  # no shuffle=True with a sampler

    # 3) model: move to this rank's device, then wrap
    model = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)
    model = DDP(model, device_ids=[local_rank] if cuda else None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(smoke(5, 1)):
        sampler.set_epoch(epoch)  # different shuffle each epoch
        correct = torch.zeros(1, device=device)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()  # gradients are all-reduced (averaged) across ranks here
            opt.step()
            correct += (logits.argmax(1) == y).sum()
        dist.all_reduce(correct)  # sum the metric over all ranks
        if rank == 0:  # 4) only rank 0 prints and saves
            print(f"epoch {epoch}: world={world} acc={correct.item() / len(ds):.4f}")

    if rank == 0:
        torch.save(model.module.state_dict(), out_dir("09") / "ddp_model.pt")  # .module = unwrapped
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
