"""PyTorch deep MLP and a bridge from NumpyMLP."""
import numpy as np
import torch
import torch.nn as nn

from gradlab.numpy_mlp import ACTIVATIONS, INITS

NORMS = (None, "batch", "layer")


def _make_act(name):
    return {
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "gelu": lambda: nn.GELU(approximate="tanh"),
    }[name]()


def _make_norm(norm, width):
    if norm == "batch":
        return nn.BatchNorm1d(width)
    if norm == "layer":
        return nn.LayerNorm(width)
    return nn.Identity()


class _Block(nn.Module):
    """f(norm(Linear(x))), optionally with a skip connection."""

    def __init__(self, fan_in, fan_out, activation, norm, residual):
        super().__init__()
        self.linear = nn.Linear(fan_in, fan_out)
        self.norm = _make_norm(norm, fan_out)
        self.act = _make_act(activation)
        self.residual = residual

    def forward(self, x):
        h = self.act(self.norm(self.linear(x)))
        return x + h if self.residual else h


class _PreNormResidualBlock(nn.Module):
    """Pre-norm residual block x + Linear(act(norm(x))) (He et al. 2016, identity mappings).

    The skip path carries no nonlinearity, and the branch output is zero-mean
    (zero-mean weights), so the stream does not drift with depth.
    """

    def __init__(self, width, activation, norm):
        super().__init__()
        self.norm = _make_norm(norm, width)
        self.act = _make_act(activation)
        self.linear = nn.Linear(width, width)

    def forward(self, x):
        return x + self.linear(self.act(self.norm(x)))


class DeepMLP(nn.Module):
    """Hidden Linear layers (`self.hidden`) followed by a Linear head.

    residual=False: `depth` blocks Linear(784,w)+act, then Linear(w,classes).
    residual=True: input projection 784->width, act(norm(.)) (no skip), then `depth`
    pre-norm residual blocks x + Linear(act(norm(x))), a final norm (if norm is set)
    and the head (depth + 1 hidden Linears).
    """

    def __init__(self, in_dim=784, width=128, depth=4, n_classes=10, activation="relu",
                 init="he", norm=None, residual=False):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
        blocks = []
        if residual:
            blocks.append(_Block(in_dim, width, activation, norm, False))
            blocks += [_PreNormResidualBlock(width, activation, norm) for _ in range(depth)]
        else:
            fan_in = in_dim
            for _ in range(depth):
                blocks.append(_Block(fan_in, width, activation, norm, False))
                fan_in = width
        self.hidden = nn.ModuleList(blocks)
        self.final_norm = _make_norm(norm, width) if residual else nn.Identity()
        self.head = nn.Linear(width if depth > 0 or residual else in_dim, n_classes)
        for lin in self._linears():
            fan_out, fan_in = lin.weight.shape
            std = {
                "small": 0.01,
                "large": 1.0,
                "xavier": float(np.sqrt(2.0 / (fan_in + fan_out))),
                "he": float(np.sqrt(2.0 / fan_in)),
            }[init]
            nn.init.normal_(lin.weight, mean=0.0, std=std)
            nn.init.zeros_(lin.bias)

    def _linears(self):
        return [b.linear for b in self.hidden] + [self.head]

    def forward(self, x):
        for b in self.hidden:
            x = b(x)
        return self.head(self.final_norm(x))


def from_numpy(np_model):
    """float64 DeepMLP (no norm, no residual) with weights copied from a NumpyMLP."""
    sizes = np_model.sizes
    hidden = sizes[1:-1]
    if len(set(hidden)) > 1:
        raise ValueError("from_numpy requires equal hidden widths")
    m = DeepMLP(in_dim=sizes[0], width=hidden[0], depth=len(hidden), n_classes=sizes[-1],
                activation=np_model.activation, init=np_model.init)
    m = m.double()
    with torch.no_grad():
        for lin, p in zip(m._linears(), np_model.params()):
            lin.weight.copy_(torch.from_numpy(p["W"].T.astype(np.float64)))
            lin.bias.copy_(torch.from_numpy(p["b"].astype(np.float64)))
    return m


def layer_grad_norms(model):
    """Frobenius norms of hidden Linear weight grads, in forward order (head excluded)."""
    return [float(b.linear.weight.grad.norm()) for b in model.hidden]
