"""FM-1 tooling: plain-MLP extraction, soundness of certified deviation bounds (PGD <= CROWN),
Top-1 certification never contradicted by an attack. Skipped when auto_LiRPA is not installed
(it lives in the separate verification env, see fm/INSTALL.md)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("auto_LiRPA")

from src.models.mlp import FC_MLP  # noqa: E402
from fm.nets import plain_mlp, padded_mlp, check_plain, top1_spec, stacked_mlp, JointNet  # noqa: E402
from fm.certify import certify_delta, certify_top1, pgd_delta, pgd_disagree  # noqa: E402


def _pair(seed=0, keep=0.6):
    torch.manual_seed(seed)
    t = FC_MLP(8, [16, 12], 4).eval()
    s = FC_MLP(8, [16, 12], 4).eval()
    s.load_state_dict(t.state_dict())
    with torch.no_grad():
        for p in s.parameters():
            p.add_(0.05 * torch.randn_like(p))
    mask = (torch.rand(28) < keep).float()
    mask[0] = mask[16] = 1.0
    return t, s, mask


def test_plain_mlp_matches_masked_forward():
    t, s, mask = _pair()
    x = torch.rand(50, 8)
    assert check_plain(s, mask, plain_mlp(s, mask), x) < 1e-5
    assert check_plain(t, None, plain_mlp(t), x) < 1e-5
    assert check_plain(s, mask, padded_mlp(s, mask), x) < 1e-5
    T, S = plain_mlp(t), plain_mlp(s, mask)
    with torch.no_grad():
        assert (stacked_mlp(T, S)(x) - JointNet(T, S)(x)).abs().max() < 1e-5


def test_top1_spec_rows():
    C = top1_spec(torch.tensor([2]), 4)
    assert C.shape == (1, 6, 8)
    assert torch.all(C[0].sum(1) == 0) and torch.all(C[0, :3, 2] == 1) and torch.all(C[0, 3:, 6] == 1)


@pytest.mark.parametrize("method", ["IBP", "CROWN", "alpha-CROWN"])
def test_pgd_lower_bound_below_certified_delta(method):
    t, s, mask = _pair(1)
    T, S = plain_mlp(t), plain_mlp(s, mask)
    x = torch.rand(20, 8)
    for eps in (0.01, 0.1):
        ub = certify_delta(T, S, x, eps, method=method, alpha_iters=5)["delta"]
        lb = pgd_delta(T, S, x, eps, steps=30, restarts=2)["delta_lb"]
        assert torch.all(lb <= ub + 1e-5)
        with torch.no_grad():
            assert torch.all((T(x) - S(x)).abs().max(1).values <= ub + 1e-5)


def test_identical_nets_have_zero_crown_delta_only_up_to_relaxation():
    t, _, _ = _pair(2)
    T = plain_mlp(t)
    x = torch.rand(5, 8)
    ub = certify_delta(T, plain_mlp(t), x, 0.0, method="CROWN")["delta"]
    assert torch.all(ub < 1e-4)  # eps = 0: the region is a point


def test_top1_certificate_never_contradicted():
    t, s, mask = _pair(3, keep=0.9)
    T, S = plain_mlp(t), plain_mlp(s, mask)
    x = torch.rand(30, 8)
    with torch.no_grad():
        c = T(x).argmax(1)
    for eps in (0.005, 0.05, 0.3):
        cert = certify_top1(T, S, x, c, eps, method="CROWN")["certified"]
        dis = pgd_disagree(T, S, x, c, eps, steps=30)
        assert not torch.any(cert & dis)
