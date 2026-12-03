"""Telescoped residual bound: a whole-network generalisation of the FM-1 residual lemma.

The residual lemma (fm/lemma_check.py) bounds a ONE-layer restructuring through a teacher-only graph: the student
shares the teacher's trunk up to the restructured layer, so the difference is a function of one trunk and no
correlation between two independently relaxed branches is lost. Restructured students change every layer, so we
telescope over hybrid networks that run the teacher for the first k layers and the student afterwards:

    H_k = S_{k+1..L}( T_{1..k}(x) ),   H_L = f_T,  H_0 = f_S,
    f_T - f_S = sum_{k=1..L} (H_k - H_{k-1})
              = sum_k [ S_{k+1..L}(relu(t_k z_{k-1})) - S_{k+1..L}(relu(s_k z_{k-1})) ],   z_{k-1} = T_{1..k-1}(x)

(the last term is the linear residual (t_L - s_L) z_{L-1}). Every term shares the teacher trunk z_{k-1}; the
single-layer case reduces to the lemma's teacher-only residual W r(x). The student is used in its zero-padded,
teacher-width form (fm.nets.padded_mlp; removed units output relu(0) = 0 and have zero outgoing weights), so the
two branches of every term take inputs of the same width.

TelescopeNet computes exactly f_T - f_S (checked numerically in tests/test_fm_telescope.py) as a different
computational graph; CROWN / alpha-CROWN on it is therefore another SOUND bound on sup_B ||f_T - f_S||_inf.

Negative result (FM-1, fm/FM1.md): the bound is the same as the difference-graph bound. The first branch of
term k, S_{k+1..L}(relu(t_k z_{k-1})), is node-for-node the second branch of term k+1. CROWN relaxes identical
nodes identically, so the intermediate hybrids cancel in the back-substitution and the graph collapses to
f_T - f_S. Measured on MLP-5 seed 0, ours-seq 70%, eps 0.01, 100 regions: the CROWN and alpha-CROWN medians
match the difference graph to 2e-6, at about 4x the time. The single-layer lemma helps because the student
reuses the teacher's kept activations there. That shared trunk is missing once every layer is restructured.
"""
import time

import torch
import torch.nn as nn


def _linears(seq):
    return [m for m in seq if isinstance(m, nn.Linear)]


class TelescopeNet(nn.Module):
    def __init__(self, teacher, padded_student):
        super().__init__()
        lt, ls = _linears(teacher), _linears(padded_student)
        assert len(lt) == len(ls), (len(lt), len(ls))
        for a, b in zip(lt, ls):
            assert a.weight.shape == b.weight.shape, (a.weight.shape, b.weight.shape)
        self.t = nn.ModuleList(lt)
        self.s = nn.ModuleList(ls)

    def _student_from(self, k, h):
        """Apply student layers k..L-1 to a post-activation h of width = input width of layer k."""
        L = len(self.s)
        for j in range(k, L):
            h = self.s[j](h)
            if j < L - 1:
                h = torch.relu(h)
        return h

    def forward(self, x):
        L = len(self.t)
        z = x
        out = 0.0
        for k in range(L):  # term k: layer k is the one that switches from teacher to student
            if k < L - 1:
                ht = torch.relu(self.t[k](z))
                hs = torch.relu(self.s[k](z))
                out = out + (self._student_from(k + 1, ht) - self._student_from(k + 1, hs))
                z = ht
            else:
                out = out + (self.t[k](z) - self.s[k](z))
        return out


def certify_delta_telescope(teacher, padded_student, x0, eps, method="CROWN", lo=0.0, hi=1.0, device="cpu",
                            alpha_iters=20, chunk=20):
    """The telescoped graph has ~L^2/2 student layers, so regions are bounded in chunks (GPU memory)."""
    from fm.certify import _bounded, _region, _sync
    net = TelescopeNet(teacher, padded_student).to(device).eval()
    x0 = x0.to(device)
    deltas, dt = [], 0.0
    for i in range(0, len(x0), chunk):
        xc = x0[i:i + chunk]
        bm = _bounded(net, xc, device)
        if method.lower() == "alpha-crown":
            bm.set_bound_opts({"optimize_bound_args": {"iteration": alpha_iters, "lr_alpha": 0.1}})
        _sync(device)
        t = time.time()
        lb, ub = bm.compute_bounds(x=(_region(xc, eps, lo, hi),), method=method)
        _sync(device)
        dt += time.time() - t
        deltas.append(torch.maximum(ub, -lb).max(dim=1).values.detach().cpu())
        del bm, lb, ub
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return dict(delta=torch.cat(deltas), time_s=dt)
