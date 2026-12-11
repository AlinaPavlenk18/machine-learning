import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes

from gradlab.numpy_mlp import NumpyMLP
from gradlab.plots import (
    plot_activation_hist,
    plot_grad_heatmap,
    plot_grad_profile,
    plot_learning_curves,
)


def _torch_df():
    rows = []
    for act in ("relu", "sigmoid"):
        for seed in (0, 1):
            for step in (0, 10, 20):
                for layer in range(3):
                    g = 0.0 if (act == "sigmoid" and layer == 0) else 10.0 ** (-layer - seed)
                    if act == "sigmoid" and step == 20 and layer == 2:
                        g = np.nan
                    rows.append(dict(
                        step=step, epoch=step // 10, loss=1.0 / (step + 1),
                        test_acc=0.1 * step if not (act == "sigmoid" and step == 20) else np.nan,
                        layer=layer, grad_norm=g,
                        diverged=(act == "sigmoid" and step == 20),
                        activation=act, seed=seed))
    return pd.DataFrame(rows)


def _numpy_df():
    df = _torch_df().drop(columns=["step", "seed"]).rename(columns={"test_acc": "val_acc"})
    df["epoch"] = df["epoch"] + 1
    return df.drop_duplicates(["activation", "epoch", "layer"])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.mark.parametrize("df", [_torch_df(), _numpy_df()], ids=["torch", "numpy"])
def test_df_plots_return_axes(df):
    metric = "test_acc" if "test_acc" in df else "val_acc"
    assert isinstance(plot_grad_profile(df, "activation", "t"), Axes)
    assert isinstance(plot_learning_curves(df, "activation", metric=metric), Axes)
    assert isinstance(plot_grad_heatmap(df[df["activation"] == "sigmoid"], "t"), Axes)


def test_ax_is_reused():
    df = _torch_df()
    for fn in (lambda ax: plot_grad_profile(df, "activation", "t", ax=ax),
               lambda ax: plot_learning_curves(df, "activation", ax=ax),
               lambda ax: plot_grad_heatmap(df, "t", ax=ax)):
        _, ax = plt.subplots()
        assert fn(ax) is ax


def test_profile_clamps_and_is_log():
    ax = plot_grad_profile(_torch_df(), "activation", "t")
    assert ax.get_yscale() == "log"
    for line in ax.get_lines():
        y = np.asarray(line.get_ydata(), dtype=float)
        assert (y[np.isfinite(y)] >= 1e-30).all()


def test_learning_curves_marks_divergence():
    ax = plot_learning_curves(_torch_df(), "activation")
    markers = [l for l in ax.get_lines() if l.get_marker() == "x"]
    assert len(markers) >= 1


def test_heatmap_has_image():
    ax = plot_grad_heatmap(_torch_df(), "t")
    assert len(ax.images) == 1


def test_activation_hist():
    model = NumpyMLP([8, 16, 16, 4], "tanh", "xavier", seed=0)
    model.forward(np.random.default_rng(0).standard_normal((32, 8)))
    ax = plot_activation_hist(model, [0, 1])
    assert isinstance(ax, Axes)
    assert len(ax.patches) > 0
    assert len(ax.get_legend().get_texts()) == 2
