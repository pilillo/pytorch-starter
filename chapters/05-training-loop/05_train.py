# %% [markdown]
# # 05 · Training template (MNIST)
# `uv run python 05_train.py --epochs 5` | resume: `--resume` | expect ~98% val accuracy.
# Logging: `--tb`, then `uv run tensorboard --logdir outputs/05/tb`.

# %%
import argparse
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.transforms import v2

from pts import data_dir, get_device, is_smoke, out_dir, seed_everything, smoke


@dataclass
class Config:
    epochs: int = smoke(5, 1)
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 0.01
    patience: int = 3  # early stopping
    num_workers: int = smoke(4, 0)
    resume: bool = False
    tb: bool = False  # log metrics to TensorBoard
    seed: int = 0


# %% Data
def get_data(cfg: Config):
    if is_smoke():  # fake MNIST-shaped data, no download
        x, y = torch.randn(512, 1, 28, 28), torch.randint(0, 10, (512,))
        return TensorDataset(x, y), TensorDataset(x[:128], y[:128])
    tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.1307], [0.3081])])
    train = datasets.MNIST(data_dir(), train=True, download=True, transform=tf)
    val = datasets.MNIST(data_dir(), train=False, download=True, transform=tf)
    return train, val


# %% Model
def make_model() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(256, 10),  # logits
    )


# %% One epoch of training / evaluation
def train_one_epoch(model, loader, loss_fn, opt, sched, device):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total += loss.item() * len(y)  # .item() -> python float (don't keep the graph alive!)
        n += len(y)
    return total / n


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total / n, correct / n


# %% Main
def main(cfg: Config):
    seed_everything(cfg.seed)
    device = get_device()
    ckpt_path = out_dir("05") / "last.pt"
    best_path = out_dir("05") / "best.pt"

    train_ds, val_ds = get_data(cfg)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, **kw)

    model = make_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(  # warmup + cosine decay, stepped per batch
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(train_dl), pct_start=0.1)

    writer = None
    if cfg.tb:  # W&B instead: wandb.init(config=asdict(cfg)) here, wandb.log({...}) in the loop
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(out_dir("05") / "tb")

    start_epoch, best_acc, bad_epochs = 0, 0.0, 0
    if cfg.resume and ckpt_path.exists():  # resume with the SAME config (scheduler length is fixed)
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
        print(f"resumed from epoch {ck['epoch']}")

    for epoch in range(start_epoch, cfg.epochs):
        train_loss = train_one_epoch(model, train_dl, loss_fn, opt, sched, device)
        val_loss, val_acc = evaluate(model, val_dl, loss_fn, device)
        print(f"epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f} acc {val_acc:.4f} "
              f"| lr {sched.get_last_lr()[0]:.2e}")
        if writer:
            for k, v in {"loss/train": train_loss, "loss/val": val_loss, "acc/val": val_acc,
                         "lr": sched.get_last_lr()[0]}.items():
                writer.add_scalar(k, v, epoch)

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best_acc": max(best_acc, val_acc), "cfg": asdict(cfg)}, ckpt_path)
        if val_acc > best_acc:
            best_acc, bad_epochs = val_acc, 0
            torch.save(model.state_dict(), best_path)  # weights only, for inference
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print("early stopping")
                break
    if writer:
        writer.close()
    print(f"best val acc: {best_acc:.4f}  ->  {best_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f, v in asdict(Config()).items():  # every Config field becomes a --flag
        if isinstance(v, bool):
            p.add_argument(f"--{f.replace('_', '-')}", action="store_true")
        else:
            p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    main(Config(**vars(p.parse_known_args()[0])))  # parse_known: also works inside Jupyter
