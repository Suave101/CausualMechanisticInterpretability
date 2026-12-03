"""Sequential LSQ refit on FC_MLP (used by FM-1, fm/students_seq.py): the classifier (.fc_out) is refit, the
refit lowers the output error of an LSQ-repaired masked MLP, an unpruned network is left (numerically) unchanged,
and the refit student is still exactly representable as a plain Linear/ReLU net."""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.mlp import FC_MLP  # noqa: E402
from src.utils.seqlsq import sequential_refit, _head  # noqa: E402
from src.utils.structure import get_specs, mask_from_kept  # noqa: E402
from src.utils import CausalRestructuringMethod as CR  # noqa: E402


def _teacher(seed=0):
    torch.manual_seed(seed)
    return FC_MLP(12, [32, 24, 16], 5).eval()


def _kept(sizes, frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    return {l: sorted(rng.choice(n, int(n * frac), replace=False).tolist()) for l, n in enumerate(sizes)}


def _err(s, t, mask, x):
    with torch.no_grad():
        return float((s.forward_with_mask(x, mask) - t(x)).pow(2).mean())


def _lsq_student(t, kept, x):
    stats = CR.collect_activation_stats(t, [(x, torch.zeros(len(x), dtype=torch.long))], "cpu", max_samples=len(x))
    cmap = {l: [(u, [u]) for u in ks] for l, ks in kept.items()}
    return CR.build_restructured_model(t, cmap, "lsq", stats, "cpu", ridge=1e-3).eval()


def test_mlp_head_found():
    t = _teacher()
    assert _head(t) is t.fc_out


def test_mlp_refit_reduces_error_and_refits_head():
    t = _teacher()
    sizes = [sp["producer"].weight.shape[0] for sp in get_specs(t)]
    kept = _kept(sizes)
    mask = mask_from_kept(kept, sizes)
    x = torch.rand(512, 12)
    s = _lsq_student(t, kept, x)
    e_lsq = _err(s, t, mask, x)
    w0 = s.fc_out.weight.clone()
    for scope in ("consumers", "all"):
        r = copy.deepcopy(s)
        sequential_refit(r, t, mask, x, kept, scope=scope, target="stream", ridge=1e-3)
        assert not torch.equal(w0, r.fc_out.weight), scope
        assert _err(r, t, mask, x) < e_lsq, (scope, _err(r, t, mask, x), e_lsq)
    # held-out inputs from the same distribution: still better than LSQ alone
    xt = torch.rand(512, 12)
    r = copy.deepcopy(s)
    sequential_refit(r, t, mask, x, kept, scope="all", target="stream", ridge=1e-3)
    assert _err(r, t, mask, xt) < _err(s, t, mask, xt)


def test_mlp_refit_identity_when_pruned_unit_is_unused():
    """Pruning a unit whose outgoing weights are zero keeps the teacher's function; the refit must find it."""
    t = _teacher(1)
    with torch.no_grad():
        t.layers[1].weight[:, 3] = 0.0  # unit 3 of layer 0 has no effect
    sizes = [sp["producer"].weight.shape[0] for sp in get_specs(t)]
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    kept[0] = [u for u in range(sizes[0]) if u != 3]
    mask = mask_from_kept(kept, sizes)
    x = torch.rand(400, 12)
    s = copy.deepcopy(t)
    sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-9)
    with torch.no_grad():
        ys, yt = s.forward_with_mask(x, mask), t(x)
    assert (ys - yt).abs().max() < 1e-3 * yt.abs().max()


def test_refit_student_is_plain_mlp():
    import pytest
    pytest.importorskip("auto_LiRPA")  # fm.nets lives with the verification tooling
    from fm.nets import plain_mlp, check_plain
    t = _teacher(2)
    sizes = [sp["producer"].weight.shape[0] for sp in get_specs(t)]
    kept = _kept(sizes, 0.6, 1)
    mask = mask_from_kept(kept, sizes)
    x = torch.rand(256, 12)
    s = _lsq_student(t, kept, x)
    sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-3)
    assert check_plain(s, mask, plain_mlp(s, mask), x) < 1e-5
