"""FM-1 residual lemma for the repo's LSQ repair (one restructured layer, no BN):
y - y' = W (h - A h_K - c) exactly; it reduces to W_R (h_R - A_RK h_K - c_R) when the ridge -> 0."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.mlp import FC_MLP  # noqa: E402
from fm.lemma_check import check_layer  # noqa: E402


def _setup():
    torch.manual_seed(0)
    m = FC_MLP(10, [20, 16, 12], 5).eval()
    X = torch.rand(400, 10)
    stats = {}
    with torch.no_grad():
        for l, a in enumerate(m.get_layer_activations(X)):
            a = a.double()
            mu = a.mean(0)
            stats[l] = (mu, (a - mu).T @ (a - mu) / len(a))
    return m, X, stats


def test_full_residual_identity_exact_any_ridge():
    m, X, stats = _setup()
    for l in range(3):
        K = list(range(0, m.hidden_dims[l], 2))
        for ridge in (1e-3, 1e-1):
            r, _ = check_layer(m, stats, l, K, ridge, X)
            assert r["err_L1_full_residual"] < 1e-10, r
            assert r["kept_acts_equal_err"] == 0.0


def test_dropped_only_form_needs_zero_ridge():
    m, X, stats = _setup()
    K = list(range(0, 20, 2))
    r0, _ = check_layer(m, stats, 0, K, 0.0, X)
    assert r0["err_L2_dropped_only"] < 1e-8, r0
    r1, _ = check_layer(m, stats, 0, K, 1e-1, X)
    assert r1["err_L2_dropped_only"] > 1e-4, r1  # the kept rows contribute W_K((I - A_KK) h_K - c_K)
