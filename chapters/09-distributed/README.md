# 09 · Distributed training

You need this once a single GPU is too **slow** (use DDP) or the model is too **big** (use FSDP).

| | DDP | FSDP2 (`fully_shard`) |
|---|---|---|
| Each GPU holds | a full model copy | 1/N of params, grads and optimizer state |
| Use when | the model fits on one GPU | it doesn't, or the optimizer state is huge |
| Communication | all-reduce grads | all-gather params + reduce-scatter grads |
| DeepSpeed equivalent | ZeRO-0 | ZeRO-3 (FSDP2 `reshard_after_forward=False` ≈ ZeRO-2) |

**Bigger than FSDP can handle** (100B+ params, or very long sequences)? Combine FSDP with **tensor parallelism** (split each matmul across GPUs inside a node: `torch.distributed.tensor.parallel`) and **pipeline parallelism** (split the layers into stages: `torch.distributed.pipelining`). This is "3D/N-D parallelism", as in [torchtitan](https://github.com/pytorch/torchtitan). Most fine-tuning never needs it.

## The mental model
- **`torchrun` starts N processes, one per GPU.** Each process runs *the same script* with different env vars: `RANK`, `LOCAL_RANK`, `WORLD_SIZE`.
- **Every process:**
  1. `init_process_group("nccl")`, then `torch.cuda.set_device(local_rank)`
  2. wrap the model (`DDP(model)` or `fully_shard`)
  3. use a `DistributedSampler` so each rank sees a different data slice, and call `sampler.set_epoch(e)` every epoch
- **Only rank 0 logs and saves checkpoints.** `dist.barrier()` syncs everyone. `dist.all_reduce` aggregates metrics.
- **Effective batch size** = per-GPU batch × world size (× accumulation steps). Scale the LR accordingly.

## Launch
```bash
torchrun --nproc_per_node=2 09_ddp.py                     # 1 machine, 2 GPUs
torchrun --nproc_per_node=1 09_ddp.py                     # works with 1 GPU too (good for testing)
# multi-node: on every node
torchrun --nnodes=2 --node_rank=$i --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$HOST:29500 train.py
```

## Gotchas
- **`find_unused_parameters=True`** is needed only if some params get no gradient in a step. It's slower.
- **NCCL hangs** usually mean the ranks took different code paths (a rank-0-only forward, say). Debug with `NCCL_DEBUG=INFO` and `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
- **With DDP, save `model.module.state_dict()`** (the unwrapped model).
- **Gradient accumulation with DDP:** wrap the non-final micro-steps in `with model.no_sync():`. Otherwise gradients are all-reduced on every micro-batch, which wastes bandwidth.
- **Don't want to write this by hand?** HF `accelerate` / `Trainer` (ch10) and Lightning wrap all of the above. You'll still debug better knowing it.
