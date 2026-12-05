import numpy as np

from agents.value_net import ValueNet, features


def test_features_bit_order_and_combo():
    x = features([1 << (2 * 8 + 5)], [70], [5])
    assert x.shape == (1, 71)
    assert x[0, :64].sum() == 1 and x[0, 21] == 1          # case (2, 5) = bit r*8+c
    assert np.allclose(x[0, 64:67], [0.7, 1.0, 1.0])       # combo/100, min(combo,60)/60, combo>0
    assert x[0, 67:].tolist() == [0, 0, 0, 1]              # mslc plafonné à 3


def test_value_net_forward(tmp_path):
    rng = np.random.default_rng(0)
    shapes = [(71, 8), (8, 2)]
    np.savez(tmp_path / "v.npz", **{f"W{i}": rng.normal(size=s) for i, s in enumerate(shapes)},
             **{f"b{i}": np.zeros(s[1]) for i, s in enumerate(shapes)})
    p, f = ValueNet(tmp_path / "v.npz")([0, (1 << 64) - 1], [0, 300], [0, 2])
    assert p.shape == f.shape == (2,) and ((p > 0) & (p < 1)).all()
