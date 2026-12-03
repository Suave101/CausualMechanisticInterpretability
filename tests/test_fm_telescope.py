"""Telescoped residual bound (fm/telescope.py): the telescoped graph computes exactly f_T - f_S, reduces to the
single-layer residual lemma, and its CROWN bound is sound (>= PGD lower bound)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("auto_LiRPA")

from src.models.mlp import FC_MLP  # noqa: E402
from fm.nets import plain_mlp, padded_mlp, DiffNet  # noqa: E402
from fm.telescope import TelescopeNet, certify_delta_telescope  # noqa: E402
from fm.certify import pgd_delta  # noqa: E402


def _pair(seed=0, keep=0.6):
    torch.manual_seed(seed)
    t = FC_MLP(8, [16, 12, 10], 4).eval()
    s = FC_MLP(8, [16, 12, 10], 4).eval()
    s.load_state_dict(t.state_dict())
    with torch.no_grad():
        for p in s.parameters():
            p.add_(0.1 * torch.randn_like(p))
    mask = (torch.rand(38) < keep).float()
    mask[0] = mask[16] = mask[28] = 1.0
    return t, s, mask


def test_telescope_equals_difference():
    t, s, mask = _pair()
    T, S, Sp = plain_mlp(t), plain_mlp(s, mask), padded_mlp(s, mask)
    x = torch.rand(200, 8)
    with torch.no_grad():
        assert (TelescopeNet(T, Sp)(x) - DiffNet(T, S)(x)).abs().max() < 1e-5


def test_telescope_one_layer_is_residual():
    """Student = teacher except the last hidden->output map: only the last (linear) term survives."""
    t, _, _ = _pair()
    s = FC_MLP(8, [16, 12, 10], 4).eval()
    s.load_state_dict(t.state_dict())
    with torch.no_grad():
        s.fc_out.weight.add_(0.3)
    T, Sp = plain_mlp(t), padded_mlp(s, None)
    x = torch.rand(50, 8)
    net = TelescopeNet(T, Sp)
    with torch.no_grad():
        z = x
        for k in range(3):
            z = torch.relu(net.t[k](z))
        assert (net(x) - (net.t[3](z) - net.s[3](z))).abs().max() < 1e-5


def test_telescope_bound_sound():
    t, s, mask = _pair(1)
    T, S, Sp = plain_mlp(t), plain_mlp(s, mask), padded_mlp(s, mask)
    x0 = torch.rand(6, 8) * 0.8 + 0.1
    for eps in (0.01, 0.05):
        lb = pgd_delta(T, S, x0, eps, steps=30, restarts=2)["delta_lb"]
        for m in ("CROWN", "alpha-CROWN"):
            ub = certify_delta_telescope(T, Sp, x0, eps, method=m, alpha_iters=5)["delta"]
            assert (lb <= ub + 1e-4).all(), (eps, m, lb, ub)
