"""Deep MLP in pure NumPy with per-layer gradient logging (softmax cross-entropy).

Indexing convention: layer i is the i-th Linear layer (0 = input layer,
last = output layer). `grads[i]` and `params()[i]` follow it.
"""
import numpy as np
import pandas as pd

ACTIVATIONS = ("sigmoid", "tanh", "relu", "gelu")
INITS = ("small", "large", "xavier", "he")

_GELU_C = np.sqrt(2.0 / np.pi)


def _act(name, z):
    if name == "sigmoid":
        return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-safe
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    u = _GELU_C * (z + 0.044715 * z ** 3)
    return 0.5 * z * (1.0 + np.tanh(u))


def _act_grad(name, z, a):
    """Derivative of activation wrt preactivation z (a = act(z))."""
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    if name == "relu":
        return (z > 0).astype(z.dtype)
    u = _GELU_C * (z + 0.044715 * z ** 3)
    t = np.tanh(u)
    du = _GELU_C * (1.0 + 3 * 0.044715 * z ** 2)
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * du


class NumpyMLP:
    def __init__(self, sizes, activation="sigmoid", init="small", seed=0, dtype=np.float64):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        self.sizes = list(sizes)
        self.activation = activation
        self.init = init
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            std = {
                "small": 0.01,
                "large": 1.0,
                "xavier": np.sqrt(2.0 / (fan_in + fan_out)),
                "he": np.sqrt(2.0 / fan_in),
            }[init]
            self.W.append((rng.standard_normal((fan_in, fan_out)) * std).astype(dtype))
            self.b.append(np.zeros(fan_out, dtype=dtype))
        self.activations = []
        self.preacts = []
        self.grads = []
        self.grad_norm_used = None  # global grad norm actually applied by last step()
        self._x = None

    @property
    def n_layers(self):
        return len(self.W)

    def forward(self, X):
        """Return logits; caches preacts and post-activations of hidden layers."""
        h = np.asarray(X, dtype=self.dtype)
        self._x = h
        self.preacts, self.activations = [], []
        with np.errstate(all="ignore"):
            for i in range(self.n_layers):
                z = h @ self.W[i] + self.b[i]
                if i == self.n_layers - 1:
                    return z
                h = _act(self.activation, z)
                self.preacts.append(z)
                self.activations.append(h)

    @staticmethod
    def _softmax_ce(logits, y):
        with np.errstate(all="ignore"):
            shifted = logits - logits.max(axis=1, keepdims=True)
            logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            n = len(y)
            loss = float(-logp[np.arange(n), y].mean())
            p = np.exp(logp)
            p[np.arange(n), y] -= 1.0
        return loss, p / n

    def backward(self, y):
        """Softmax-CE loss on the last forward() batch; fills self.grads."""
        y = np.asarray(y)
        logits = self._last_logits()
        loss, delta = self._softmax_ce(logits, y)
        grads = [None] * self.n_layers
        with np.errstate(all="ignore"):
            for i in range(self.n_layers - 1, -1, -1):
                inp = self.activations[i - 1] if i > 0 else self._x
                grads[i] = {"W": inp.T @ delta, "b": delta.sum(axis=0)}
                if i > 0:
                    delta = (delta @ self.W[i].T) * _act_grad(
                        self.activation, self.preacts[i - 1], self.activations[i - 1]
                    )
        self.grads = grads
        return loss

    def _last_logits(self):
        h = self.activations[-1] if self.activations else self._x
        with np.errstate(all="ignore"):
            return h @ self.W[-1] + self.b[-1]

    def step(self, lr, clip=None):
        """SGD step; clip is a global-norm threshold over all W and b grads."""
        with np.errstate(all="ignore"):
            total = float(np.sqrt(sum(np.sum(g["W"] ** 2) + np.sum(g["b"] ** 2) for g in self.grads)))
        scale = 1.0
        if clip is not None and total > clip:
            scale = clip / total
        self.grad_norm_used = total * scale
        for i, g in enumerate(self.grads):
            self.W[i] -= lr * scale * g["W"]
            self.b[i] -= lr * scale * g["b"]

    def params(self):
        return [{"W": w.copy(), "b": b.copy()} for w, b in zip(self.W, self.b)]

    def set_params(self, params):
        self.W = [np.array(p["W"], dtype=self.dtype) for p in params]
        self.b = [np.array(p["b"], dtype=self.dtype) for p in params]

    def loss(self, X, y):
        return self._softmax_ce(self.forward(X), np.asarray(y))[0]


def grad_check(model, X, y, eps=1e-6, n_checks=20, seed=0):
    """Max relative error between analytic and central-difference gradients."""
    model.forward(X)
    model.backward(y)
    analytic = model.grads
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_checks):
        i = int(rng.integers(model.n_layers))
        key = "W" if rng.random() < 0.5 else "b"
        arr = model.W[i] if key == "W" else model.b[i]
        idx = tuple(int(rng.integers(s)) for s in arr.shape)
        orig = arr[idx]
        arr[idx] = orig + eps
        lp = model.loss(X, y)
        arr[idx] = orig - eps
        lm = model.loss(X, y)
        arr[idx] = orig
        num = (lp - lm) / (2 * eps)
        ana = analytic[i][key][idx]
        worst = max(worst, abs(ana - num) / max(abs(ana) + abs(num), 1e-12))
    return worst


def train_numpy(model, X, y, Xv, yv, epochs, lr, batch_size=128, clip=None, seed=0):
    """Mini-batch SGD. Returns long-format DataFrame, one row per epoch x Linear layer.

    Columns: epoch (1-based), loss (mean batch loss), val_acc (accuracy on Xv,yv),
    layer (Linear layer index), grad_norm (Frobenius norm of that layer's W grad,
    mean over the epoch's batches), act_mean/act_std (post-activation stats of the
    layer's output, mean over batches; for the output layer, the logits),
    diverged (True on the epoch where loss became nan/inf; the run stops there).
    Gradient norms may underflow to 0; that is recorded as is.
    """
    rng = np.random.default_rng(seed)
    n, L = len(X), model.n_layers
    rows = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        losses = []
        gn = np.zeros(L)
        am = np.zeros(L)
        asd = np.zeros(L)
        nb = 0
        diverged = False
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            logits = model.forward(X[idx])
            loss = model.backward(y[idx])
            if not np.isfinite(loss):
                diverged = True
                losses.append(loss)
                break
            outs = model.activations + [logits]
            for i in range(L):
                gn[i] += np.linalg.norm(model.grads[i]["W"])
                am[i] += outs[i].mean()
                asd[i] += outs[i].std()
            losses.append(loss)
            nb += 1
            model.step(lr, clip=clip)
        if diverged:
            ep_loss = float("nan")
            gn[:] = am[:] = asd[:] = np.nan
            val_acc = float("nan")
        else:
            ep_loss = float(np.mean(losses))
            gn, am, asd = gn / nb, am / nb, asd / nb
            val_acc = float((model.forward(Xv).argmax(axis=1) == np.asarray(yv)).mean())
        for i in range(L):
            rows.append({
                "epoch": epoch, "loss": ep_loss, "val_acc": val_acc, "layer": i,
                "grad_norm": float(gn[i]), "act_mean": float(am[i]),
                "act_std": float(asd[i]), "diverged": diverged,
            })
        if diverged:
            break
    return pd.DataFrame(rows)
