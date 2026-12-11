"""Experiment runner: train DeepMLP variants, log per-layer gradient norms, cache to CSV."""
import itertools
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gradlab.data import make_torch_loaders
from gradlab.torch_models import DeepMLP, layer_grad_norms


def _config_columns(config):
    # None values are stored as the string "none" so they survive a CSV round-trip.
    return {k: ("none" if v is None else v) for k, v in config.items()}


@torch.no_grad()
def _evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    model.train()
    return correct / total


def train_torch(config, seed, epochs, lr, optimizer="sgd", clip=None, device=None,
                log_every=50, n_train=None, batch_size=128):
    """Train a DeepMLP and return a long DataFrame: one row per logged step and layer.

    `config` holds DeepMLP kwargs. grad_norm is measured before clipping. A
    non-finite loss logs a row with diverged=True and ends the run.
    """
    if optimizer not in ("sgd", "adam"):
        raise ValueError(f"optimizer must be 'sgd' or 'adam', got {optimizer!r}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    model = DeepMLP(**config).to(device)
    train_loader, test_loader = make_torch_loaders(batch_size=batch_size, n_train=n_train, seed=seed)
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    meta = {**_config_columns(config), "seed": seed}
    rows = []
    test_acc = float("nan")
    n_batches = len(train_loader)
    total_steps = epochs * n_batches
    step = 0
    model.train()
    for epoch in range(epochs):
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            loss_val = loss.item()
            diverged = not np.isfinite(loss_val)
            last_step = step == total_steps - 1
            should_log = step % log_every == 0 or last_step or diverged
            norms = layer_grad_norms(model) if should_log else None
            if not diverged:
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            if i == n_batches - 1 and not diverged:
                test_acc = _evaluate(model, test_loader, device)
            if should_log:
                for layer, g in enumerate(norms):
                    rows.append({"step": step, "epoch": epoch, "loss": loss_val,
                                 "test_acc": test_acc, "layer": layer, "grad_norm": g,
                                 "diverged": diverged, **meta})
            if diverged:
                return pd.DataFrame(rows)
            step += 1
    return pd.DataFrame(rows)


def run_grid(configs, seeds, cache_path, force=False, **train_kw):
    """Run every (config, seed); cache the concatenated result as CSV at cache_path."""
    if os.path.exists(cache_path) and not force:
        return pd.read_csv(cache_path)
    frames = [train_torch(cfg, seed, **train_kw) for cfg, seed in itertools.product(configs, seeds)]
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df
