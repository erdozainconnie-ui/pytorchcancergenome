"""Proof that the training loop works.

This exists for a specific reason. The MLP in stage 6 may not beat the untrained
zero-shot baseline. When you report that, the first question anyone should ask
is "is your training loop broken?" These tests answer it: given a signal that is
definitely learnable, the loop learns it.

A negative result is only credible if you can show the method works on a
positive control.

Run:  python -m pytest tests/ -v     (or just: python tests/test_training.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _fit(kind: str, n: int, d: int, imbalance: float = 0.1, seed: int = 0):
    import torch
    from sklearn.metrics import roc_auc_score
    from src.model import predict, train_fold

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    latent = (X[:, 0] * 1.5 + X[:, 1] if kind == "linear"
              else X[:, 0] * X[:, 1] * 3.0)
    y = (latent > np.quantile(latent, 1 - imbalance)).astype(np.float32)

    n_tr, n_va = int(n * 0.6), int(n * 0.2)
    model, _, _ = train_fold(X[:n_tr], y[:n_tr],
                             X[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va],
                             torch.device("cpu"), epochs=60)
    p = predict(model, X[n_tr + n_va:], torch.device("cpu"))
    return roc_auc_score(y[n_tr + n_va:], p)


def test_learns_linear_signal():
    """Positive control: a linear decision boundary must be easy."""
    assert _fit("linear", n=6000, d=64) > 0.90


def test_learns_nonlinear_interaction():
    """The head must capture an interaction a linear probe cannot.

    This is the one that justifies using an MLP at all. If it fails, the
    network is not adding anything over logistic regression.
    """
    assert _fit("xor", n=6000, d=64) > 0.85


def test_window_coordinates_preserved():
    """Long-protein windowing must keep every residue at its true position.

    A stitching bug here assigns wrong embeddings silently - the numbers stay
    plausible and everything downstream is quietly wrong.
    """
    from src.embeddings import tile_windows
    for length in (150, 1022, 1023, 1210, 2843, 5000):
        windows = tile_windows(length)
        keeps = [(ks, ke) for _, _, ks, ke in windows]
        assert keeps[0][0] == 0 and keeps[-1][1] == length
        for (_, end_a), (start_b, _) in zip(keeps, keeps[1:]):
            assert end_a == start_b, f"gap or overlap at length {length}"
        for win_start, win_end, keep_start, keep_end in windows:
            assert win_end - win_start <= 1022
            assert win_start <= keep_start < keep_end <= win_end


def test_wildtype_validation_catches_misalignment():
    """The validation gate must reject a variant whose wild-type does not match."""
    from src.uniprot import validate_variants
    sequences = {"P00001": "MKVLAAR"}
    good = [{"gene": "X", "uniprot": "P00001", "position": 3, "wt_aa": "V",
             "mut_aa": "A"}]
    bad = [{"gene": "X", "uniprot": "P00001", "position": 3, "wt_aa": "R",
            "mut_aa": "A"}]
    out_of_range = [{"gene": "X", "uniprot": "P00001", "position": 99,
                     "wt_aa": "V", "mut_aa": "A"}]
    assert validate_variants(good, sequences) == []
    assert len(validate_variants(bad, sequences)) == 1
    assert len(validate_variants(out_of_range, sequences)) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("\nAll checks passed. The training loop learns learnable signals,\n"
          "so a weak result on real data is about the data, not the code.")
