"""
value_net.py — Fonction de valeur apprise (entraînée sur Colab : colab/value_net.ipynb), inférence NumPy.

Entrée : après-état (grille 64 bits, combo, mslc). Sorties : logit de « mort dans les H tours »
et points marqués pendant les H tours suivants (en millions), sous la politique grandmaster-v2-fast
dans le monde simulé réaliste. `features` doit rester identique à celle du notebook.
"""
import os

import numpy as np

NET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "value_net.npz")


def features(grids, combos, mslcs):
    """grids : uint64 (bit r*8+c) ; combos, mslcs : entiers. -> float32 (n, 71)."""
    g = np.asarray(grids, dtype=np.uint64).reshape(-1)
    cells = np.unpackbits(g.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little")
    c = np.asarray(combos, dtype=np.float32).reshape(-1, 1)
    m = np.minimum(np.asarray(mslcs, dtype=np.int64).reshape(-1), 3)
    return np.concatenate([cells.astype(np.float32), np.minimum(c, 400) / 100, np.minimum(c, 60) / 60,
                           (c > 0).astype(np.float32), np.eye(4, dtype=np.float32)[m]], axis=1)


class ValueNet:
    def __init__(self, path=NET_PATH):
        d = np.load(path)
        n = sum(k.startswith("W") for k in d.files)
        self.layers = [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32)) for i in range(n)]

    def __call__(self, grids, combos, mslcs):
        """-> (probabilité de mort dans l'horizon, points futurs en millions), tableaux (n,)."""
        x = features(grids, combos, mslcs)
        for W, b in self.layers[:-1]:
            x = np.maximum(x @ W + b, 0)
        W, b = self.layers[-1]
        out = x @ W + b
        return 1 / (1 + np.exp(-out[:, 0])), out[:, 1]


_NETS = {}


def get_net(path=NET_PATH):
    if path not in _NETS:
        _NETS[path] = ValueNet(path)
    return _NETS[path]
