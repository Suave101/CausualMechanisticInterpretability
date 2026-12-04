"""
Transformer (ViT / DeiT) pieces of the restructuring pipeline that the conv code does not have.

  apply_mean_shift      VBP's compensation (Berisha et al., ICCV 2025): every dropped hidden unit is replaced
                        by its mean, folded into the consumer's bias, b2 += W2[:, P] mu_P (A = 0 in our
                        LSQ notation). Works for any foldable layer whose consumer is an nn.Linear with a bias.
  dvbp_scores           DVBP's hybrid score (Lee, Choo, Jeon, ECCV 2026): (1-p) diag(C) + p diag(C_denoised),
                        C_denoised = the covariance restricted to eigenvalues above the Marchenko-Pastur bulk
                        edge, noise scale from the median eigenvalue (Gavish & Donoho), aspect ratio
                        d / N with N = number of calibration *images*.
                        DVBP's OB2C weight update is algebraically our LSQ repair: by the Schur complement,
                        W - W_P [(C^-1)_PP]^-1 (C^-1)_P: restricted to the kept columns K equals
                        W_K + W_P C_PK C_KK^-1 = (W A)_K with A = C_:K C_KK^-1, and its bias (W - W_hat) mu equals
                        our offset W (mu - A mu_K). The only difference is our ridge on C_KK.
  global_counts         VBP/DVBP's allocation: rank the units of all prunable layers by one score and keep the
                        global top-k (per-layer counts follow), for a unit target or a FLOPs target.
  mlp_counts            per-layer counts for an MLP-neuron pruning ratio (budget_metric "mlp": the target is the
                        % of prunable hidden units removed) under the uniform / sensitivity allocators.
  vit_sequential_refit  sequential, error-propagating least-squares refit of a pruned ViT, block by block
                        (the transformer version of src/utils/seqlsq.py), see its docstring.
"""
import numpy as np
import torch
import torch.nn as nn

from src.utils import budget as BUD


# ---- VBP mean-shift compensation -------------------------------------------------------------------------
@torch.no_grad()
def apply_mean_shift(model, layer_cluster_map, act_stats):
    """b_next += W_next[:, dropped] mu[dropped]; dropped producer rows and consumer columns are zeroed."""
    specs = model.get_unit_layer_specs()
    for l, clusters in layer_cluster_map.items():
        s = specs[l]
        if s["coupled"] or not s["consumers"] or l not in act_stats:
            continue
        nxt = s["consumers"][0]
        if not isinstance(nxt, nn.Linear) or nxt.bias is None:
            raise TypeError("mean-shift compensation needs a Linear consumer with a bias")
        mean = act_stats[l][0].to(nxt.weight.device)
        n = mean.shape[0]
        kept = sorted(m for m, _ in clusters)
        dropped = sorted(set(range(n)) - set(kept))
        if not dropped:
            continue
        D = torch.tensor(dropped, device=nxt.weight.device)
        W = nxt.weight.data
        nxt.bias.data += (W[:, D].double() @ mean[D].double()).to(nxt.bias.dtype)
        W[:, D] = 0.0
        prod = s["producer"]
        prod.weight.data[D] = 0.0
        if prod.bias is not None:
            prod.bias.data[D] = 0.0


def build_mean_shift_model(teacher, layer_cluster_map, act_stats, device):
    import copy
    sub = copy.deepcopy(teacher).to(device)
    apply_mean_shift(sub, layer_cluster_map, act_stats)
    return sub


# ---- DVBP hybrid denoised-variance score ----------------------------------------------------------------
_MP_MEDIAN = {}


def mp_median(beta):
    """Median of the Marchenko-Pastur law with unit noise variance and aspect ratio beta in (0, 1]."""
    beta = float(min(max(beta, 1e-6), 1.0))
    key = round(beta, 6)
    if key not in _MP_MEDIAN:
        from scipy.integrate import quad
        from scipy.optimize import brentq
        a, b = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
        dens = lambda t: np.sqrt(max((b - t) * (t - a), 0.0)) / (2 * np.pi * beta * t)
        total = quad(dens, a, b, limit=200)[0]
        _MP_MEDIAN[key] = brentq(lambda x: quad(dens, a, x, limit=200)[0] / total - 0.5, a + 1e-12, b)
    return _MP_MEDIAN[key]


def denoised_variance(cov, n_samples):
    """diag of the covariance rebuilt from the eigenpairs above the MP bulk edge (DVBP Sec. 3.3-3.4)."""
    C = cov.double()
    d = C.shape[0]
    evals, evecs = torch.linalg.eigh(0.5 * (C + C.T))
    beta = min(d, n_samples) / max(d, n_samples)
    nz = evals[-min(d, n_samples):]  # the non-zero part of the spectrum (all of it when d <= N)
    scale = float(nz.median().clamp_min(0)) / mp_median(beta)  # sigma^2 * max(1, d/N)
    edge = scale * (1 + np.sqrt(beta)) ** 2
    sig = evals > edge
    V = evecs[:, sig]
    return ((V * evals[sig]) @ V.T).diagonal() if sig.any() else torch.zeros(d, dtype=C.dtype, device=C.device)


def dvbp_scores(act_stats, sizes, layers, n_samples, p, cache=None):
    """(1 - p) var + p denoised var for the units of `layers` (0 elsewhere); p = pruning ratio in [0, 1]."""
    out = []
    for l, n in enumerate(sizes):
        if l not in layers or l not in act_stats:
            out.append(np.zeros(n))
            continue
        cov = act_stats[l][1]
        var = cov.diagonal().double().cpu().numpy()
        if cache is not None and l in cache:
            dvar = cache[l]
        else:
            dvar = denoised_variance(cov, n_samples).cpu().numpy()
            if cache is not None:
                cache[l] = dvar
        out.append((1.0 - p) * var + p * dvar)
    return np.concatenate(out)


# ---- allocations ---------------------------------------------------------------------------------------
def _counts_from_topk(order, owner, layers, k):
    counts = {l: 0 for l in layers}
    for g in order[:k]:
        counts[owner[g]] += 1
    return {l: max(1, c) for l, c in counts.items()}


def global_counts(scores, sizes, layers, metric, target, cost_model=None):
    """Keep the global top-k of `scores` over the units of `layers` (higher = keep).
    metric "mlp": target = % of those units removed; "flops": target = % MACs reduction (k by bisection)."""
    layers = sorted(layers)
    offs = np.cumsum([0] + list(sizes))
    idx = np.concatenate([np.arange(offs[l], offs[l + 1]) for l in layers])
    owner = {int(g): l for l in layers for g in range(offs[l], offs[l + 1])}
    order = idx[np.argsort(-scores[idx], kind="stable")]
    N = len(idx)
    if metric == "mlp":
        return _counts_from_topk(order, owner, layers, int(round((1.0 - target / 100.0) * N)))
    if metric != "flops":
        raise ValueError(metric)
    goal = BUD.target_macs(cost_model, target)
    lo, hi = 0, N
    while hi - lo > 1:  # largest k whose MACs stay <= goal
        mid = (lo + hi) // 2
        if BUD.macs_of(cost_model, _counts_from_topk(order, owner, layers, mid)) <= goal:
            lo = mid
        else:
            hi = mid
    cands = [_counts_from_topk(order, owner, layers, k) for k in (lo, hi)]
    return min(cands, key=lambda c: abs(BUD.macs_of(cost_model, c) - goal))


class _UnitsView:
    """Cost-model stand-in over the prunable layers only (BUD's 'units' allocators then count those)."""

    def __init__(self, sizes):
        self.sizes = list(sizes)


def mlp_counts(cost_model, layers, target, budget, sensitivity=None, allocator="greedy", floor=None, min_keep=0.0):
    """budget_metric 'mlp': remove target% of the hidden units of `layers` (uniform: in every layer).
    floor / min_keep: profile conditioning of the sensitivity allocators (src/utils/budget.py; default off)."""
    layers = sorted(layers)
    sizes = cost_model.sizes
    if budget == "uniform":
        return {l: max(1, int(round((1.0 - target / 100.0) * sizes[l]))) for l in layers}
    view = _UnitsView([sizes[l] for l in layers])
    sens = {i: sensitivity[l] for i, l in enumerate(layers)}
    fn = BUD.dp_counts if allocator == "dp" else BUD.greedy_counts
    c = fn(view, "units", 100.0 - target, sens, floor=floor, min_keep=min_keep)
    return {l: int(c.get(i, sizes[l])) for i, l in enumerate(layers)}


# ---- sequential refit ------------------------------------------------------------------------------------
class _LSQ:
    """Accumulates the normal equations of  min ||[X 1] Wb - Y||^2 + lam ||W||^2  over batches (rows = tokens)."""

    def __init__(self):
        self.G = self.C = None
        self.ysq = 0.0

    def add(self, X, Y, w=None):
        """w: optional per-row weights (rows of the flattened X), i.e. min sum_i w_i ||[x_i 1] Wb - y_i||^2."""
        X = X.reshape(-1, X.shape[-1])
        Y = Y.reshape(-1, Y.shape[-1])
        X = X if X.dtype == torch.float64 else X.float()
        X = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)], 1)
        Y = Y.to(X.dtype)
        if w is not None:
            sw = w.reshape(-1, 1).to(X.dtype).sqrt()
            X, Y = X * sw, Y * sw
        g, c = (X.T @ X).double(), (X.T @ Y).double()
        self.G = g if self.G is None else self.G + g
        self.C = c if self.C is None else self.C + c
        self.ysq += float((Y.double() ** 2).sum())

    def solve_into(self, lin, ridge):
        G, C = self.G, self.C
        D = G.shape[0] - 1
        lam = ridge * torch.trace(G[:D, :D]) / max(1, D) + 1e-12
        reg = torch.full((D + 1,), float(lam), dtype=G.dtype, device=G.device)
        reg[D] = 0.0
        Wb = torch.linalg.solve(G + torch.diag(reg), C)
        lin.weight.data.copy_(Wb[:D].T.to(lin.weight.dtype))
        lin.bias.data.copy_(Wb[D].to(lin.bias.dtype))
        resid = self.ysq - 2 * float((Wb * C).sum()) + float((Wb * (G @ Wb)).sum())
        return resid / max(self.ysq, 1e-12)


@torch.no_grad()
def _token_rows(t, stride, cls_weight):
    """(B, T, C) -> the token rows used in a fit (cls + every stride-th patch token) and their weights."""
    if stride > 1:
        t = torch.cat([t[:, :1], t[:, 1::stride]], 1)
    if cls_weight == 1.0:
        return t, None
    w = torch.ones(t.shape[0], t.shape[1], device=t.device)
    w[:, 0] = cls_weight
    return t, w


@torch.no_grad()
def vit_sequential_refit(student, teacher, mask, calib_x, kept, scope="consumers", target="stream", ridge=1e-3,
                         batch=64, classifier=True, offload=False, cls_weight=1.0, token_stride=1, head_ridge=None):
    """
    Block-by-block least-squares refit of a pruned ViT on the inputs it actually receives (student stream x^S,
    masked) against the teacher (stream x^T):

      scope "consumers": fc2 of every pruned block (+ the classifier)
            "all":       out_proj, fc1 and fc2 of every block from the first pruned one on (+ the classifier)
      target "stream": residual-stream producers (out_proj, fc2) absorb the drift of the residual input, i.e.
                       x^S + out_proj(ctx^S) ~= x^T + out_proj(ctx^T)  and  x_mid^S + fc2(a^S) ~= x_mid^T + fc2(a^T)
                       -- the target is the teacher's block (half-block) output;
             "local":  each module is fit to the teacher's output of the same module.
      fc1 is always fit locally (teacher pre-activation); the classifier is fit to the teacher's logits from the
      student's final LayerNorm'ed cls token. Dropped hidden units are zero inputs, so their fc2 weights are 0.
    student: masked model (any prior repair, overwritten where refit); mask: full-length unit mask.
    offload: keep the two residual streams on the CPU (large calibration sets on small GPUs).
    cls_weight: weight of the cls-token rows in the block fits (1 = every token alike; the classifier only reads
                the cls token). token_stride: fit on the cls token and every stride-th patch token.
    classifier=False keeps the (repaired) classifier; head_ridge: ridge of the classifier fit (default `ridge`).
    Defaults reproduce the original behaviour.
    Returns {name: relative residual} for diagnostics.
    """
    sub = lambda t: _token_rows(t, token_stride, cls_weight)
    student.eval()
    teacher.eval()
    sizes = student.layer_sizes()
    offs = np.cumsum([0] + sizes)
    blocks_s, blocks_t = student.encoder_blocks(), teacher.encoder_blocks()
    pruned_blocks = sorted({l // 2 for l in range(len(sizes)) if l in kept and len(kept[l]) < sizes[l]})
    if not pruned_blocks:
        return {}
    first = pruned_blocks[0]
    dev = calib_x.device
    store = (lambda t: t.cpu()) if offload else (lambda t: t)
    load = lambda t: t.to(dev)
    m = [mask[offs[l]:offs[l + 1]].to(dev) for l in range(len(sizes))]
    stream = target == "stream"

    xs = [store(student.blocks[0].run(calib_x[i:i + batch], None)) for i in range(0, calib_x.shape[0], batch)]
    xt = [store(teacher.blocks[0].run(calib_x[i:i + batch], None)) for i in range(0, calib_x.shape[0], batch)]
    report = {}
    for b, (bs, bt) in enumerate(zip(blocks_s, blocks_t)):
        mh, mo = m[2 * b].view(1, 1, -1), m[2 * b + 1].view(1, 1, -1)
        if b >= first:
            if scope == "all":
                fit = _LSQ()
                for s_, t_ in zip(xs, xt):
                    s_, t_ = load(s_), load(t_)
                    ctx_t = bt.attn_context(t_)
                    y = bt.attn_out(t_, ctx_t) - (s_ if stream else t_)  # x^T + out_proj(ctx^T) - x^S
                    X, w = sub(bs.attn_context(s_))
                    fit.add(X, sub(y)[0], w)
                report[f"b{b}.out_proj"] = fit.solve_into(bs.blk.self_attention.out_proj, ridge)
                fit = _LSQ()
                for s_, t_ in zip(xs, xt):
                    s_, t_ = load(s_), load(t_)
                    X, w = sub(bs.blk.ln_2(bs.mid(s_)))
                    fit.add(X, sub(bt.fc1(bt.blk.ln_2(bt.mid(t_))))[0], w)
                report[f"b{b}.fc1"] = fit.solve_into(bs.fc1, ridge)
            if scope == "all" or b in pruned_blocks:
                fit = _LSQ()
                for s_, t_ in zip(xs, xt):
                    s_, t_ = load(s_), load(t_)
                    xm_s, xm_t = bs.mid(s_), bt.mid(t_)
                    y = bt.fc2(bt.hidden(xm_t)) + ((xm_t - xm_s) if stream else 0.0)
                    X, w = sub(bs.hidden(xm_s) * mh)
                    fit.add(X, sub(y)[0], w)
                report[f"b{b}.fc2"] = fit.solve_into(bs.fc2, ridge)
        for i, (s_, t_) in enumerate(zip(xs, xt)):
            s_, t_ = load(s_), load(t_)
            xm_s = bs.mid(s_)
            xs[i] = store(xm_s + bs.fc2(bs.hidden(xm_s) * mh) * mo)
            xt[i] = store(bt.run(t_, None))
    if classifier:
        fit = _LSQ()
        for s_, t_ in zip(xs, xt):
            fit.add(student.features(load(s_)), teacher.head(load(t_)))
        report["head"] = fit.solve_into(student.classifier, ridge if head_ridge is None else head_ridge)
    return report
