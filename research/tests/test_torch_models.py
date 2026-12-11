import numpy as np
import pytest
import torch
import torch.nn as nn

from gradlab.numpy_mlp import NumpyMLP
from gradlab.torch_models import DeepMLP, from_numpy, layer_grad_norms


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu", "gelu"])
def test_bridge_matches_numpy(act):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 784))
    y = rng.integers(0, 10, 16)
    npm = NumpyMLP([784, 64, 64, 64, 10], activation=act, init="xavier", seed=1)
    npm.forward(X)
    npm.backward(y)
    expected = [np.linalg.norm(g["W"]) for g in npm.grads[:-1]]

    tm = from_numpy(npm)
    loss = nn.functional.cross_entropy(tm(torch.from_numpy(X)), torch.from_numpy(y))
    loss.backward()
    np.testing.assert_allclose(layer_grad_norms(tm), expected, rtol=1e-5)


def test_residual_1000_forward_finite():
    m = DeepMLP(depth=1000, residual=True, norm="layer", activation="relu", init="he")
    out = m(torch.randn(8, 784))
    assert torch.isfinite(out).all()


def _n_linear_hidden(m):
    return len([b.linear for b in m.hidden])


def test_depth_counts():
    assert _n_linear_hidden(DeepMLP(depth=7)) == 7
    # residual: input projection + `depth` residual blocks
    assert _n_linear_hidden(DeepMLP(depth=7, residual=True)) == 8


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        DeepMLP(depth=2, activation="swish")
    with pytest.raises(ValueError):
        DeepMLP(depth=2, norm="group")
    with pytest.raises(ValueError):
        DeepMLP(depth=2, init="bogus")


def test_residual_prenorm_no_drift_depth_1000():
    torch.manual_seed(0)
    m = DeepMLP(depth=1000, width=64, residual=True, norm="layer", activation="relu", init="he")
    x = torch.randn(32, 784)
    with torch.no_grad():
        h = x
        for b in m.hidden:
            h = b(h)
        logits = m.head(m.final_norm(h))
    assert abs(h.mean().item()) < 5
    loss = nn.functional.cross_entropy(logits, torch.randint(0, 10, (32,)))
    assert torch.isfinite(loss)


def test_residual_false_forward_unchanged():
    torch.manual_seed(0)
    m = DeepMLP(depth=3, width=16, activation="relu", init="he", norm="layer")
    x = torch.randn(5, 784)
    h = x
    for b in m.hidden:
        h = b.act(b.norm(b.linear(h)))   # plain block: act(norm(Linear(x)))
    assert isinstance(m.final_norm, nn.Identity)
    torch.testing.assert_close(m(x), m.head(h))
