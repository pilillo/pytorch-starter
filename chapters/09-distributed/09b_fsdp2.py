# %% [markdown]
# # 09b · FSDP2: shard params/grads/optimizer state across GPUs
# Launch: `torchrun --nproc_per_node=<num_gpus> 09b_fsdp2.py` (CUDA only).
# Same skeleton as DDP; only the wrapping and checkpointing change.

# %%
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from pts import native_bf16, smoke


def main():
    if not torch.cuda.is_available():
        print("FSDP2 demo needs CUDA - skipping")
        return
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # torch >= 2.6

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()

    d = smoke(2048, 128)
    model = nn.Sequential(*[nn.Sequential(nn.Linear(d, d), nn.GELU()) for _ in range(8)], nn.Linear(d, 10)).cuda()

    # Shard each block (unit of all-gather), then the root. bf16 compute, fp32 grad reduction (fp32 if no native bf16).
    bf16 = native_bf16(torch.device("cuda"))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bf16 else None, reduce_dtype=torch.float32)
    for block in model[:-1]:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)  # create AFTER sharding

    for step in range(smoke(20, 3)):
        x, y = torch.randn(32, d, device="cuda"), torch.randint(0, 10, (32,), device="cuda")
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if rank == 0 and step % 5 == 0:
            print(f"step {step} loss {loss.item():.4f} | "
                  f"local shard of layer 0: {model[0][0].weight.to_local().shape}")

    # Checkpointing sharded models: torch.distributed.checkpoint (DCP), each rank writes its shard.
    #   import torch.distributed.checkpoint as dcp
    #   dcp.save({"model": model.state_dict()}, checkpoint_id="ckpt/")
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
