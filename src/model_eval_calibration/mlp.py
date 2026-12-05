"""Raw logits from a fitted scikit-learn ``MLPClassifier`` (slice L).

``MLPClassifier.predict_proba`` returns softmax probabilities, so a post-hoc map that wants logits
has to undo the softmax with ``log p``, which loses everything below float precision. This module
runs the network's forward pass to the output layer and stops before the softmax.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

_ACT = {
    "relu": lambda a: np.maximum(a, 0.0),
    "tanh": np.tanh,
    "logistic": lambda a: 1.0 / (1.0 + np.exp(-a)),
    "identity": lambda a: a,
}


def mlp_logits(model, x) -> np.ndarray:
    """Pre-softmax outputs of a fitted multiclass ``MLPClassifier`` (or a Pipeline ending in one)."""
    x = np.asarray(x, dtype=float)
    if isinstance(model, Pipeline):
        for _, step in model.steps[:-1]:
            x = step.transform(x)
        model = model.steps[-1][1]
    if not isinstance(model, MLPClassifier) or not hasattr(model, "coefs_"):
        raise ValueError("need a fitted MLPClassifier")
    if model.out_activation_ != "softmax":
        raise ValueError("logits are only defined here for a multiclass (softmax) output layer")
    act = _ACT[model.activation]
    a = x
    last = len(model.coefs_) - 1
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        a = a @ w + b
        if i < last:
            a = act(a)
    return a
