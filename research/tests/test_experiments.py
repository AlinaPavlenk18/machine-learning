import numpy as np
import pandas as pd
import pytest

from gradlab import experiments
from gradlab.experiments import run_grid, train_torch

KW = dict(n_train=512, epochs=1, lr=0.01, log_every=2)
CFG = {"depth": 3, "width": 32, "activation": "relu", "init": "he", "norm": None}


def test_columns():
    df = train_torch(CFG, seed=0, **KW)
    base = ["step", "epoch", "loss", "test_acc", "layer", "grad_norm", "diverged"]
    for c in base + list(CFG) + ["seed"]:
        assert c in df.columns
    assert set(df["layer"]) == {0, 1, 2}
    assert (df["norm"] == "none").all()  # None configs stored as "none"
    assert df["test_acc"].iloc[-1] > 0.1  # evaluated at epoch end
    assert not df["diverged"].any()
    assert df["step"].iloc[-1] == 3  # 4 batches, last step logged


def test_cache_reused(tmp_path, monkeypatch):
    path = str(tmp_path / "c.csv")
    df1 = run_grid([CFG], [0], path, **KW)

    def boom(*a, **k):
        raise AssertionError("should not train")

    monkeypatch.setattr(experiments, "train_torch", boom)
    df2 = run_grid([CFG], [0], path, **KW)
    assert len(df2) == len(df1)
    assert (df2["norm"] == "none").all()


def test_force_recomputes(tmp_path, monkeypatch):
    path = str(tmp_path / "c.csv")
    run_grid([CFG], [0], path, **KW)
    calls = []
    real = experiments.train_torch
    monkeypatch.setattr(experiments, "train_torch", lambda *a, **k: calls.append(1) or real(*a, **k))
    run_grid([CFG], [0, 1], path, force=True, **KW)
    assert len(calls) == 2


def test_divergence_recorded():
    cfg = {"depth": 4, "width": 32, "activation": "relu", "init": "large"}
    df = train_torch(cfg, seed=0, n_train=512, epochs=1, lr=1e3, log_every=1)
    assert df["diverged"].any()


def test_residual_batchnorm_depth100_trains():
    cfg = {"depth": 100, "width": 32, "norm": "batch", "residual": True,
           "activation": "relu", "init": "he"}
    df = train_torch(cfg, seed=0, n_train=512, epochs=2, lr=1e-3, optimizer="adam", log_every=1)
    per_step = df.groupby("step")["loss"].first()
    assert np.isfinite(per_step.iloc[-1])
    assert per_step.iloc[-1] < per_step.iloc[0]
    assert df["layer"].nunique() == 101
