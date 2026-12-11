import numpy as np
import pytest

from gradlab.numpy_mlp import NumpyMLP, grad_check, train_numpy


def _data(n=32, d=10, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)), rng.integers(0, k, size=n)


def _gnorm(g):
    return float(np.linalg.norm(g["W"]))


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu", "gelu"])
def test_grad_check_all_activations(act):
    X, y = _data()
    model = NumpyMLP([10, 8, 8, 3], activation=act, init="xavier", seed=1)
    assert grad_check(model, X, y) < 1e-6


def test_sigmoid_vanishes_with_depth():
    X, y = _data(64, 20, 10)
    model = NumpyMLP([20] + [64] * 20 + [10], activation="sigmoid", init="small")
    model.forward(X)
    model.backward(y)
    assert _gnorm(model.grads[0]) < 1e-3 * _gnorm(model.grads[-1])


def test_he_relu_preserves_scale():
    X, y = _data(64, 20, 10)
    model = NumpyMLP([20] + [64] * 20 + [10], activation="relu", init="he")
    model.forward(X)
    model.backward(y)
    ratio = _gnorm(model.grads[0]) / _gnorm(model.grads[-1])
    assert 0.1 < ratio < 10


def test_clip():
    X, y = _data(64, 20, 10)
    model = NumpyMLP([20] + [64] * 5 + [10], activation="relu", init="large")
    model.forward(X)
    model.backward(y)
    pre = np.sqrt(sum(np.sum(g["W"] ** 2) + np.sum(g["b"] ** 2) for g in model.grads))
    assert pre > 1.0
    model.step(0.01, clip=1.0)
    assert model.grad_norm_used <= 1.0 + 1e-9


def test_nan_marks_diverged():
    X, y = _data(64, 10, 3)
    X[0, 0] = np.nan
    model = NumpyMLP([10, 8, 3], activation="relu", init="he")
    df = train_numpy(model, X, y, X, y, epochs=5, lr=0.1, batch_size=64)
    assert df["diverged"].any()
    assert df["epoch"].max() < 5  # run stopped early
    assert list(df.columns) == [
        "epoch", "loss", "val_acc", "layer", "grad_norm", "act_mean", "act_std", "diverged"
    ]


def test_train_numpy_learns_and_logs_layers():
    X, y = _data(128, 10, 3)
    model = NumpyMLP([10, 16, 3], activation="tanh", init="xavier")
    df = train_numpy(model, X, y, X, y, epochs=3, lr=0.1, batch_size=32)
    assert set(df["layer"]) == {0, 1}
    assert len(df) == 3 * 2
    assert not df["diverged"].any()


def test_params_roundtrip():
    m1 = NumpyMLP([10, 8, 3], seed=1)
    m2 = NumpyMLP([10, 8, 3], seed=2)
    m2.set_params(m1.params())
    X, _ = _data()
    assert np.allclose(m1.forward(X), m2.forward(X))


def test_invalid_config_raises():
    with pytest.raises(ValueError, match="sigmoid.*tanh.*relu.*gelu"):
        NumpyMLP([10, 8, 3], activation="swish")
    with pytest.raises(ValueError, match="small.*large.*xavier.*he"):
        NumpyMLP([10, 8, 3], init="bogus")
