"""A small multilayer perceptron in numpy: enough to run the tuned walking policy without a deep-learning framework."""

from __future__ import annotations

import numpy as np


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class MLP:
    """Weights W (out, in), biases b (out,), activation 'Elu' or None per layer; float64 throughout."""

    def __init__(self, layers):
        self.W = [np.array(W, np.float64) for W, _, _ in layers]
        self.b = [np.array(b, np.float64) for _, b, _ in layers]
        self.act = [a for _, _, a in layers]
        for a in self.act:
            if a not in ("Elu", None):
                raise ValueError(f"activation {a}")

    @classmethod
    def load(cls, archive, prefix):
        """Network stored in an .npz archive as <prefix>W0, <prefix>b0, ..., <prefix>act."""
        n = sum(1 for k in archive if k.startswith(prefix + "W"))
        acts = [str(a) or None for a in archive[prefix + "act"]]
        return cls([(archive[f"{prefix}W{k}"], archive[f"{prefix}b{k}"], acts[k]) for k in range(n)])

    def forward(self, x):
        h = np.asarray(x, np.float64)
        for W, b, a in zip(self.W, self.b, self.act):
            z = h @ W.T + b
            h = elu(z) if a == "Elu" else z
        return h
