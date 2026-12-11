import numpy as np

from gradlab.data import load_fashion_mnist


def test_shapes():
    X_train, y_train, X_test, y_test = load_fashion_mnist(n_train=1000)
    assert X_train.shape == (1000, 784)
    assert y_train.shape == (1000,)
    assert X_test.shape == (10000, 784)
    assert y_test.shape == (10000,)


def test_standardized():
    X_train, _, _, _ = load_fashion_mnist(n_train=1000)
    assert X_train.dtype == np.float32
    assert abs(X_train.mean()) < 0.05
    assert abs(X_train.std() - 1) < 0.05


def test_labels_range():
    _, y_train, _, y_test = load_fashion_mnist(n_train=1000)
    assert set(np.unique(y_train)) <= set(range(10))
    assert set(np.unique(y_test)) <= set(range(10))
