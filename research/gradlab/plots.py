"""Plot helpers for the vanishing/exploding gradients notebook.

All functions accept both DataFrame shapes (train_numpy: epoch/val_acc; train_torch:
step/test_acc/seed), draw onto `ax` (creating a figure if None) and return the Axes.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FLOOR = 1e-30


def _axes(ax):
    return plt.subplots(figsize=(6, 4))[1] if ax is None else ax


def _xcol(df):
    return "step" if "step" in df.columns else "epoch"


def _run_keys(df, hue):
    return [hue] + (["seed"] if "seed" in df.columns else [])


def _clamp(values):
    return np.maximum(np.asarray(values, dtype=float), FLOOR)  # nan stays nan


def plot_grad_profile(df, hue, title, ax=None):
    """Gradient norm per layer at the last logged step/epoch of each run.

    Mean line plus +-std band across seeds (when a seed column exists), log y axis.
    """
    ax = _axes(ax)
    x = _xcol(df)
    keys = _run_keys(df, hue)
    last = df[df[x] == df.groupby(keys)[x].transform("max")]
    for name, g in last.groupby(hue, sort=True):
        # clamp per run first so zeros do not break the log scale
        g = g.assign(grad_norm=_clamp(g["grad_norm"]))
        stats = g.groupby("layer")["grad_norm"].agg(["mean", "std"]).sort_index()
        mean = stats["mean"].to_numpy()
        std = stats["std"].fillna(0.0).to_numpy()
        (line,) = ax.plot(stats.index, _clamp(mean), marker="o", label=str(name))
        ax.fill_between(stats.index, _clamp(mean - std), _clamp(mean + std),
                        color=line.get_color(), alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlabel("шар")
    ax.set_ylabel("норма градієнта")
    ax.set_title(title)
    ax.legend(title=hue)
    return ax


def plot_learning_curves(df, hue, metric="test_acc", ax=None):
    """Metric vs step/epoch per run (thin) and per-hue mean; diverged runs get an x."""
    ax = _axes(ax)
    x = _xcol(df)
    keys = _run_keys(df, hue)
    runs = df.drop_duplicates(keys + [x], keep="first")  # rows repeat per layer
    colors = {}
    for name, g in runs.groupby(hue, sort=True):
        mean = g.groupby(x)[metric].mean().sort_index()
        (line,) = ax.plot(mean.index, mean.to_numpy(), label=str(name))
        colors[name] = line.get_color()
    run_groups = dict(list(runs.groupby(keys, sort=True)))
    for key, g in df.groupby(keys, sort=True):
        bad = g[g["diverged"].astype(bool)]
        if bad.empty:
            continue
        xd = bad[x].min()
        r = run_groups[key].sort_values(x)
        r = r[np.isfinite(r[metric].to_numpy(dtype=float)) & (r[x] <= xd)]
        yd = r[metric].iloc[-1] if len(r) else 0.0  # last finite value at/before divergence
        name = key[0] if isinstance(key, tuple) else key
        ax.plot([xd], [yd], marker="x", color=colors[name], markersize=9,
                markeredgewidth=2, linestyle="none")
    ax.set_xlabel(x)
    ax.set_ylabel(metric)
    ax.legend(title=hue)
    return ax


def plot_grad_heatmap(df, title, ax=None):
    """Layer x step/epoch heatmap of log10(grad_norm); nan cells are blank."""
    ax = _axes(ax)
    x = _xcol(df)
    pivot = df.pivot_table(index="layer", columns=x, values="grad_norm", aggfunc="mean",
                           dropna=False).sort_index()
    data = _clamp(pivot.to_numpy())
    masked = np.ma.masked_invalid(np.log10(data))
    im = ax.imshow(masked, aspect="auto", origin="lower", cmap="viridis")
    cols = list(pivot.columns)
    ticks = np.linspace(0, len(cols) - 1, min(len(cols), 8)).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(cols[i]) for i in ticks])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel(x)
    ax.set_ylabel("шар")
    ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, label="log10 норми градієнта")
    return ax


def plot_activation_hist(model, layers, ax=None):
    """Overlaid histograms of hidden post-activations (call model.forward first)."""
    ax = _axes(ax)
    for i in layers:
        a = np.asarray(model.activations[i]).ravel()
        a = a[np.isfinite(a)]
        ax.hist(a, bins=50, alpha=0.5, label=f"шар {i}")
    ax.set_xlabel("активація")
    ax.set_ylabel("кількість")
    ax.legend()
    return ax
