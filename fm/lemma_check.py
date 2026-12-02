"""Numerical check of the FM-1 "LSQ residual lemma".

Restructure ONE hidden layer l of an FC_MLP with the repo's LSQ repair
(CausalRestructuringMethod.build_restructured_model, fold_mode="lsq"):
    A = Sigma[:, K] (Sigma_KK + lam I)^-1,  c = mu - A mu_K,  next layer W' = W A (columns K), b' = b + W c.
Claims checked on test inputs x, with h = h_l(x) the TEACHER's layer-l activations,
y = teacher pre-activation of layer l+1, y' = student pre-activation of layer l+1:
  (L1, general)  y - y' = W (h - A h_K - c)                     for every ridge lam
  (L2, brief)    y - y' = W_R (h_R - A_RK h_K - c_R)            iff A_KK = I and c_K = 0, i.e. lam = 0
(L2 is what the brief states; with the pipeline's ridge (1e-3 * tr(Sigma_KK)/|K|) the kept rows add a
 small extra term W_K ((I - A_KK) h_K - c_K).)
Conditions: student layer-l kept activations must equal the teacher's (true when layer l is the
first restructured layer: its incoming weights for kept units are untouched); no BN between l and
l+1 (FC_MLP has none; with BN, recalibration changes the affine maps and the identity holds only
pre-recalibration).

Also compares two sound CROWN bounds on sup_{x in B} ||y - y'||_inf:
  (a) difference graph of the two truncated nets;  (b) teacher-only residual net x -> W r(x).

    python -m fm.lemma_check --out fm/results/lemma_check.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def lsq_A_c(stats, K, ridge):
    mean, cov = stats
    Kt = torch.tensor(K)
    cov_kk = cov[Kt][:, Kt]
    lam = ridge * torch.trace(cov_kk) / len(K) + 1e-12
    A = cov[:, Kt] @ torch.linalg.inv(cov_kk + lam * torch.eye(len(K), dtype=cov.dtype))
    return A, mean - A @ mean[Kt]


class Trunk(nn.Module):
    """x -> h_l (post-ReLU, all units) of an FC_MLP (optionally masked at layer l)."""

    def __init__(self, model, l, mask_l=None):
        super().__init__()
        self.lins = nn.ModuleList([model.layers[i] for i in range(l + 1)])
        self.register_buffer("m", mask_l if mask_l is not None else torch.ones(model.layers[l].out_features,
                                                                                 dtype=model.layers[l].weight.dtype))

    def forward(self, x):
        h = x
        for lin in self.lins:
            h = torch.relu(lin(h))
        return h * self.m


class PreAct(nn.Module):
    def __init__(self, trunk, nxt):
        super().__init__()
        self.trunk, self.nxt = trunk, nxt

    def forward(self, x):
        return self.nxt(self.trunk(x))


class Residual(nn.Module):
    """x -> W (h(x) - A h_K(x) - c), teacher trunk only."""

    def __init__(self, trunk, W, A, c, K):
        super().__init__()
        self.trunk = trunk
        n = A.shape[0]
        P = torch.zeros(n, n, dtype=A.dtype)
        P[:, K] = A  # A h_K = P h
        M = W @ (torch.eye(n, dtype=A.dtype) - P)
        self.lin = nn.Linear(n, W.shape[0])
        self.lin.weight.data = M.clone()
        self.lin.bias.data = -(W @ c).clone()

    def forward(self, x):
        return self.lin(self.trunk(x))


def check_layer(teacher, stats, l, K, ridge, X, dtype=torch.float64):
    import src.utils.CausalRestructuringMethod as CR
    t = __import__("copy").deepcopy(teacher).to(dtype).eval()
    st = {k: (m.double(), c.double()) for k, (m, c) in stats.items()}  # the repo's LSQ expects float64 stats
    stud = CR.build_restructured_model(t, {l: [(k, [k]) for k in K]}, "lsq", st, "cpu", ridge=ridge).eval()
    n = t.layers[l].out_features
    R = sorted(set(range(n)) - set(K))
    mask = torch.zeros(n, dtype=dtype)
    mask[K] = 1
    nxt_t = t.layers[l + 1] if l + 1 < len(t.layers) else t.fc_out
    nxt_s = stud.layers[l + 1] if l + 1 < len(stud.layers) else stud.fc_out
    X = X.to(dtype)
    with torch.no_grad():
        h = Trunk(t, l)(X)
        hs = Trunk(stud, l, mask)(X)
        y, ys = nxt_t(h), nxt_s(hs)
        A, c = lsq_A_c(st[l], K, ridge)
        A, c = A.to(dtype), c.to(dtype)
        W = nxt_t.weight.data
        r_full = h - h[:, K] @ A.T - c
        r_R = r_full[:, R]
        diff = y - ys
        e1 = (diff - r_full @ W.T).abs().max().item()
        e2 = (diff - r_R @ W[:, R].T).abs().max().item()
        kept_same = (h[:, K] - hs[:, K]).abs().max().item()
        live = [i for i, k in enumerate(K) if st[l][1][k, k] > 0]  # dead (constant-0) kept units get A_kk = 0
        AKK_dev = (A[K][live][:, live] - torch.eye(len(live), dtype=dtype)).abs().max().item()
        rK = r_full[:, K].abs().max().item()
        WK_rK = (r_full[:, K] @ W[:, K].T).abs().max().item()
        cK = c[K].abs().max().item()
    return dict(layer=l, n_units=n, n_kept=len(K), ridge=ridge, dtype=str(dtype).replace("torch.", ""),
                max_abs_diff=diff.abs().max().item(), err_L1_full_residual=e1, err_L2_dropped_only=e2,
                kept_acts_equal_err=kept_same, max_abs_AKK_minus_I_live=AKK_dev, n_dead_kept=len(K) - len(live), max_abs_cK=cK,
                max_abs_r_kept=rK, max_abs_WK_rK=WK_rK,
                rel_err_L2=e2 / max(diff.abs().max().item(), 1e-300)), (t, stud, mask, A, c, K, nxt_t, nxt_s)


def crown_compare(parts, l, x0, eps):
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    t, stud, mask, A, c, K, nxt_t, nxt_s = parts
    f32 = lambda m: m.float().eval()
    import copy
    T = f32(PreAct(Trunk(copy.deepcopy(t), l), copy.deepcopy(nxt_t)))
    S = f32(PreAct(Trunk(copy.deepcopy(stud), l, mask.clone()), copy.deepcopy(nxt_s)))

    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.T, self.S = T, S

        def forward(self, x):
            return self.T(x) - self.S(x)

    Rn = f32(Residual(Trunk(copy.deepcopy(t), l), nxt_t.weight.data.clone(), A.clone(), c.clone(), K))
    x0 = x0.float()
    out = {}
    reg = BoundedTensor(x0, PerturbationLpNorm(norm=float("inf"), x_L=(x0 - eps).clamp(0, 1), x_U=(x0 + eps).clamp(0, 1)))
    for name, net in (("diff_graph", D().eval()), ("teacher_residual", Rn)):
        bm = BoundedModule(net, torch.zeros_like(x0[:1]), bound_opts={"verbosity": 0})
        lb, ub = bm.compute_bounds(x=(reg,), method="CROWN")
        out[name] = torch.maximum(ub, -lb).max(1).values
    with torch.no_grad():
        gap = (D()(x0) - Rn(x0)).abs().max().item()
    return {"eps": eps, "same_function_err_fp32": gap,
            "crown_delta_diff_graph_median": out["diff_graph"].median().item(),
            "crown_delta_teacher_residual_median": out["teacher_residual"].median().item(),
            "ratio_median": (out["diff_graph"] / out["teacher_residual"]).median().item()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlp5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep", type=float, default=0.5)
    p.add_argument("--out", default="fm/results/lemma_check.json")
    a = p.parse_args(argv)
    from fm.students import get_teacher
    import src.utils.CausalRestructuringMethod as CR
    from src.utils.DataLoader import get_dataset
    teacher, ckpt = get_teacher(a.model, a.seed)
    train_loader, _, test_loader, *_ = get_dataset("uci_digits", batch_size=32, seed=0)
    stats = CR.collect_activation_stats(teacher, train_loader, "cpu", max_samples=2048)
    X = torch.cat([x for x, _ in test_loader])
    rng = np.random.default_rng(0)
    rows, crown = [], []
    for l in range(len(teacher.hidden_dims)):
        n = teacher.hidden_dims[l]
        K = sorted(rng.choice(n, int(round(a.keep * n)), replace=False).tolist())
        for ridge in (1e-3, 1e-6, 0.0):
            for dt in (torch.float64, torch.float32):
                r, parts = check_layer(teacher, stats, l, K, ridge, X, dt)
                rows.append(r)
                print(json.dumps(r))
                if ridge == 1e-3 and dt == torch.float64:
                    for eps in (0.01, 0.02, 0.05):
                        cr = dict(layer=l, **crown_compare(parts, l, X[:100], eps))
                        crown.append(cr)
                        print(json.dumps(cr))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"checkpoint": ckpt, "keep": a.keep, "rows": rows, "crown_compare": crown}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
