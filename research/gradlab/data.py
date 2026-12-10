"""FashionMNIST loading: full 60k/10k, scaled to [0,1], standardized with train stats."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_fashion_mnist(root="research/data", n_train=None, flatten=True, seed=0):
    """Return (X_train, y_train, X_test, y_test) as float32 / int64 numpy arrays.

    Pixels are scaled to [0, 1] then standardized with the mean/std of the full
    training set. If n_train is given, a random subset (seeded) of train is used.
    """
    root = Path(root)
    if not root.is_absolute():
        root = _REPO_ROOT / root
    train = datasets.FashionMNIST(str(root), train=True, download=True)
    test = datasets.FashionMNIST(str(root), train=False, download=True)

    X_train = train.data.numpy().astype(np.float32) / 255.0
    X_test = test.data.numpy().astype(np.float32) / 255.0
    y_train = train.targets.numpy().astype(np.int64)
    y_test = test.targets.numpy().astype(np.int64)

    mean, std = X_train.mean(), X_train.std()
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    if n_train is not None:
        idx = np.random.default_rng(seed).permutation(len(X_train))[:n_train]
        X_train, y_train = X_train[idx], y_train[idx]

    if flatten:
        X_train = X_train.reshape(len(X_train), -1)
        X_test = X_test.reshape(len(X_test), -1)
    return X_train, y_train, X_test, y_test


def make_torch_loaders(batch_size=128, n_train=None, seed=0):
    """Return (train_loader, test_loader) over flattened FashionMNIST tensors."""
    X_train, y_train, X_test, y_test = load_fashion_mnist(n_train=n_train, seed=seed)
    g = torch.Generator().manual_seed(seed)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )
