"""
Channel/neuron selection criteria. Every criterion picks k units per layer; repair (LSQ or none), BN
recalibration and the per-layer budget are shared and applied by the caller, so the criteria differ
only in *which* units are kept.

Score-based criteria return one importance vector over all units (higher = keep); nested ones (ID and
ThiNet) encode their greedy order as a score. Criteria that are not nested (k-means, causal reserve +
clustering) are handled by the caller.

  l1        L1 norm of the producing filter (Li et al. 2017)
  bn        |gamma| of the BatchNorm after the producer (Network Slimming, Liu et al. 2017); conv only
  taylor    first-order Taylor on the validation split (Molchanov et al. 2019): mean over mini-batches of
            (dL/dm_c)^2 for a channel gate m_c = 1, i.e. (sum_{n,hw} a * dL/da)^2
  hrank     mean rank of each channel's feature map (Lin et al. 2020); conv only
  chip      channel independence: mean over samples of ||A||_* - ||A with row c zeroed||_* where A is the
            C x HW feature-map matrix (Sui et al. 2021); conv only
  fpgm      distance of the filter from the others' geometric median, sum_j ||w_c - w_j||_2 (He et al. 2019)
  actvar    activation variance (pooled over samples and positions)
  actenergy activation second moment E[a^2]
  random    uniform random (seeded)
  id        interpolative decomposition / column-pivoted QR on the activation matrix (Chee et al. 2022):
            pivot order of QR with column pivoting on R where R^T R = E[a a^T] (the same pivots as on the
            raw activation matrix, whose Gram matrix it is)
  thinet    ThiNet-style greedy removal (Luo et al. 2017): repeatedly remove the channel whose addition to
            the removed set T least increases E||sum_{c in T} W_c a_c||^2 at the next layer, using the
            second-moment approximation G_cd = E[a_c a_d] <W_:,c, W_:,d>_F (spatial cross terms ignored)
  causal    our ablation score 1 - cos(z, z^(c)) (top-score selection)
"""
import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F

from src.utils.structure import get_specs

SCORE_METHODS = ["l1", "bn", "taylor", "hrank", "chip", "fpgm", "actvar", "actenergy", "random", "id", "thinet",
                 "causal"]
CONV_ONLY = {"bn", "hrank", "chip"}
DISPLAY = {"l1": "L1-norm", "bn": "BN-|gamma|", "taylor": "Taylor-FO", "hrank": "HRank", "chip": "CHIP",
           "fpgm": "FPGM", "actvar": "Act-variance", "actenergy": "Act-energy", "random": "Random", "id": "ID (QR)",
           "thinet": "ThiNet", "causal": "Top-score", "kmeans": "k-means",
           "deepabstract": "DeepAbstract"}


def applicable(method, is_conv):
    return is_conv or method not in CONV_ONLY


def _collect(loader, n):
    xs, ys, seen = [], [], 0
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        seen += x.shape[0]
        if seen >= n:
            break
    return torch.cat(xs)[:n], torch.cat(ys)[:n]


def weight_scores(model, method):
    out = []
    for s in get_specs(model):
        w = s["producer"].weight.detach().float()
        w2 = w.reshape(w.shape[0], -1)
        if method == "l1":
            out.append(w2.abs().sum(1))
        elif method == "bn":
            if s["bn"] is None or not s["bn"].affine:
                out.append(w2.abs().sum(1))  # no BN: fall back to L1 (never reached for conv models here)
            else:
                out.append(s["bn"].weight.detach().float().abs())
        elif method == "fpgm":
            out.append(torch.cdist(w2, w2).sum(1))
        else:
            raise ValueError(method)
    return torch.cat(out).cpu().numpy()


def taylor_scores(model, loader, device, num_samples=1024, batch_size=32):
    """(dL/dm)^2 averaged over mini-batches of the validation split, gate m = 1 on every unit."""
    model.eval()
    x_all, y_all = _collect(loader, num_samples)
    total = model.get_total_units()
    acc = torch.zeros(total, device=device)
    nb = 0
    for i in range(0, x_all.shape[0], batch_size):
        x, y = x_all[i:i + batch_size].to(device), y_all[i:i + batch_size].to(device)
        m = torch.ones(total, device=device, requires_grad=True)
        loss = F.cross_entropy(model.forward_with_mask(x, m), y)
        g, = torch.autograd.grad(loss, m)
        acc += g.detach() ** 2
        nb += 1
    model.zero_grad(set_to_none=True)
    return (acc / max(1, nb)).cpu().numpy()


@torch.no_grad()
def feature_map_scores(model, loader, device, method, num_samples=256, batch_size=32, layers=None, chunk=64):
    """HRank (mean feature-map rank) or CHIP (nuclear-norm channel independence) for every conv unit.
    Layers not in `layers` (or 2D activations) get 0."""
    model.eval()
    x_all, _ = _collect(loader, num_samples)
    sums = None
    for i in range(0, x_all.shape[0], batch_size):
        acts = model.get_layer_activations(x_all[i:i + batch_size].to(device))
        if sums is None:
            sums = [torch.zeros(a.shape[1], dtype=torch.float64) for a in acts]
        for l, a in enumerate(acts):
            if a.dim() != 4 or (layers is not None and l not in layers):
                continue
            a = a.float()
            n, c = a.shape[:2]
            if method == "hrank":
                sums[l] += torch.linalg.matrix_rank(a).double().sum(0).cpu()
            else:
                A = a.reshape(n, c, -1)
                full = torch.linalg.svdvals(A).sum(-1)  # (n,)
                for c0 in range(0, c, chunk):
                    cs = list(range(c0, min(c, c0 + chunk)))
                    Ar = A.unsqueeze(1).repeat(1, len(cs), 1, 1)  # (n, g, c, hw)
                    for j, cc in enumerate(cs):
                        Ar[:, j, cc] = 0.0
                    red = torch.linalg.svdvals(Ar).sum(-1)  # (n, g)
                    sums[l][c0:c0 + len(cs)] += (full.unsqueeze(1) - red).double().sum(0).cpu()
    return (torch.cat(sums) / x_all.shape[0]).numpy()


def stat_scores(act_stats, sizes, method):
    out = []
    for l, n in enumerate(sizes):
        if l not in act_stats:
            out.append(np.zeros(n))
            continue
        mean, cov = act_stats[l]
        var = torch.diagonal(cov).cpu().numpy()
        out.append(var if method == "actvar" else var + (mean.cpu().numpy() ** 2))
    return np.concatenate(out)


def id_scores(act_stats, sizes, layers=None):
    """Column-pivoted QR order (Chee et al. 2022) from the uncentered second moment of each layer."""
    out = []
    for l, n in enumerate(sizes):
        if l not in act_stats or (layers is not None and l not in layers):
            out.append(np.zeros(n))
            continue
        mean, cov = act_stats[l]
        M = (cov + torch.outer(mean, mean)).cpu().numpy()
        M = 0.5 * (M + M.T) + 1e-10 * (np.trace(M) / n + 1e-12) * np.eye(n)
        R = _psd_factor(M)
        _, _, piv = scipy.linalg.qr(R, pivoting=True, mode="economic")
        sc = np.empty(n)
        sc[piv] = n - np.arange(n)  # first pivot = most important
        out.append(sc)
    return np.concatenate(out)


def _psd_factor(M):
    try:
        return np.linalg.cholesky(M).T
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(M)
        return (V * np.sqrt(np.clip(w, 0, None))).T


def thinet_scores(model, act_stats, sizes, layers=None):
    """Greedy removal order under the ThiNet next-layer reconstruction objective (approximation above)."""
    specs = get_specs(model)
    out = []
    for l, n in enumerate(sizes):
        if l not in act_stats or (layers is not None and l not in layers):
            out.append(np.zeros(n))
            continue
        mean, cov = act_stats[l]
        M = (cov + torch.outer(mean, mean)).double().cpu()
        cons = specs[l]["consumers"]
        if cons:
            W = cons[0].weight.detach().double().cpu()
            Wc = W.transpose(0, 1).reshape(n, -1)  # per input channel: all its outgoing weights
            G = (M * (Wc @ Wc.T)).numpy()
        else:
            G = M.numpy()  # no single consumer (residual stream): plain activation energy
        removed = np.zeros(n, dtype=bool)
        acc = np.zeros(n)  # sum_{d in T} G_cd
        order = []
        for _ in range(n):
            inc = 2.0 * acc + np.diag(G)
            inc[removed] = np.inf
            c = int(np.argmin(inc))
            removed[c] = True
            order.append(c)
            acc += G[:, c]
        sc = np.empty(n)
        sc[order] = np.arange(n)  # removed last = most important
        out.append(sc)
    return np.concatenate(out)


def random_scores(n_units, seed):
    return np.random.default_rng(seed).random(n_units)


def compute_scores(method, model, ctx):
    """ctx: dict with device, val_loader, act_stats, sizes, causal (scores), seed, samples, layers."""
    if method in ("l1", "bn", "fpgm"):
        return weight_scores(model, method)
    if method == "taylor":
        return taylor_scores(model, ctx["val_loader"], ctx["device"], num_samples=ctx.get("taylor_samples", 1024))
    if method in ("hrank", "chip"):
        n = ctx.get("hrank_samples", 256) if method == "hrank" else ctx.get("chip_samples", 64)
        return feature_map_scores(model, ctx["val_loader"], ctx["device"], method, num_samples=n,
                                  layers=ctx.get("layers"))
    if method in ("actvar", "actenergy"):
        return stat_scores(ctx["act_stats"], ctx["sizes"], method)
    if method == "id":
        return id_scores(ctx["act_stats"], ctx["sizes"], layers=ctx.get("layers"))
    if method == "thinet":
        return thinet_scores(model, ctx["act_stats"], ctx["sizes"], layers=ctx.get("layers"))
    if method == "random":
        return random_scores(sum(ctx["sizes"]), ctx["seed"])
    if method == "causal":
        return np.asarray(ctx["causal"])
    raise ValueError(f"unknown selection method {method}")


def topk_per_layer(scores, sizes, counts):
    """{layer: k} -> {layer: sorted local indices of the k highest scores}; layers not in counts keep all."""
    kept, off = {}, 0
    for l, n in enumerate(sizes):
        s = scores[off:off + n]
        k = counts.get(l, n)
        kept[l] = sorted(np.argsort(-s, kind="stable")[:k].tolist()) if k < n else list(range(n))
        off += n
    return kept


def kmeans_per_layer(fps, sizes, counts, seed=42):
    """k-means on fingerprints, keep the member nearest each centroid (the existing k-means control)."""
    from sklearn.cluster import KMeans
    kept, off = {}, 0
    for l, n in enumerate(sizes):
        k = counts.get(l, n)
        if k >= n:
            kept[l] = list(range(n))
        else:
            f = fps[off:off + n]
            km = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(f)
            sel = [int(np.where(km.labels_ == c)[0][np.argmin(np.linalg.norm(f[km.labels_ == c] - km.cluster_centers_[c], axis=1))])
                   for c in range(k) if np.any(km.labels_ == c)]
            kept[l] = sorted(sel)
        off += n
    return kept
