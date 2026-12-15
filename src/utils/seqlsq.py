"""
Sequential (error-propagating) least-squares repair.

The default LSQ repair (CausalRestructuringMethod.apply_lsq_reconstruction) rebuilds each consumer from the
*teacher's* activation statistics of its own layer, independently of every other layer. Errors introduced
upstream are never compensated. Here every conv/linear is refit front to back on the inputs it actually
receives in the *pruned* network (masked forward of the student built so far), regressing onto the
teacher's output of the same module (OBC / SparseGPT / ThiNet-style layer-wise reconstruction):

    min_W  sum_{n, p} || W x^S_{n,p} + c - y^T_{n,p} ||^2 + lam ||W||^2

x^S are the student's input patches (unfolded conv receptive fields, dropped channels are all-zero so their
weights are 0), y^T the teacher's pre-BN conv (or classifier) outputs. The intercept c goes into the
following BatchNorm's running mean (conv) or the bias (linear), so the teacher's BN statistics stay valid
and no BN recalibration is needed.

scope   "consumers": refit only the consumers of pruned layers (+ the classifier)
        "all":       refit every producer from the first pruned layer on (+ the classifier)
target  "local":  y^T is the teacher's output of the same module
        "stream": (ResNet residual-stream producers) the target additionally absorbs the drift of the block's
                  shortcut, so that bn2(conv2(a^S)) + shortcut(x^S) ~= bn2(conv2(a^T)) + shortcut(x^T)
                  (torchvision Bottleneck, tv_resnet50: the same with conv3/bn3 and shortcut = downsample or
                  identity; the downsample conv is not a unit layer and is never refit)
Models: ResNet-56, VGG-16, CIFAR ResNet-18 and the torchvision tv_resnet18 / tv_resnet50 (fc head).

stream_weight (only for target "stream" residual-stream producers)
        "div": (default, paper) the drift is mapped into pre-BN space, target y^T + (s^T - s^S) / g with the BN
               gain g = gamma / sqrt(var + eps) (|g| clamped at min_bn_scale) -- explodes for |g| -> 0
               (pretrained tv_resnet50 bn3: 127 / 15104 channels with |g| < 1e-2, min ~1e-7).
        "g2":  the fit is done in post-BN space without any division,
                   min_W,c  || g * (W x^S + c - y^T) - (s^T - s^S) ||^2 + lam_post ||W||^2,
               lam_post = ridge * tr(X^T X) / D * mean_o(g_o^2) (the ridge in post-BN units). Per output channel
               this is the 'div' solution with the effective ridge lam * mean(g^2) / g_o^2, i.e. identical when all
               g are equal and W_o -> 0 (finite) for g_o -> 0. The mean drift goes into the BN bias beta (exact
               post-BN shift), the local intercept into the running mean as usual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.structure import get_specs


class _Stop(Exception):
    pass


def _patches(mod, x):
    """Rows = one receptive field (conv) or one sample (linear)."""
    if isinstance(mod, nn.Conv2d):
        u = F.unfold(x, mod.kernel_size, dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
        return u.transpose(1, 2).reshape(-1, u.shape[1])
    return x.reshape(x.shape[0], -1)


def _rows(y):
    return y.permute(0, 2, 3, 1).reshape(-1, y.shape[1]) if y.dim() == 4 else y


def _capture(model, x, mask, mods, kind):
    """Inputs (kind='in') or outputs (kind='out') of `mods` for one forward; stops after the last one."""
    got, hooks = {}, []
    last = mods[-1]
    for m in mods:
        if kind == "in":
            def fn(mod, inp, m=m):
                got[m] = inp[0]
                if m is last:
                    raise _Stop
            hooks.append(m.register_forward_pre_hook(fn))
        else:
            def fn(mod, inp, out, m=m):
                got[m] = out
                if m is last:
                    raise _Stop
            hooks.append(m.register_forward_hook(fn))
    try:
        if mask is None:
            model(x)
        else:
            model.forward_with_mask(x, mask)
    except _Stop:
        pass
    finally:
        for h in hooks:
            h.remove()
    return [got[m] for m in mods]


class _Res:
    """Residual block view for the 'stream' target: conv1 (its input is the block input) and shortcut(x)."""

    def __init__(self, conv1, shortcut):
        self.conv1 = conv1
        self.shortcut = shortcut


def _tv_shortcut(blk):
    return (lambda x: blk.downsample(x)) if blk.downsample is not None else (lambda x: x)


def _block_of(model, conv):
    """Residual block whose last (residual-stream) conv is `conv`:
      * ResNet-56 BasicBlockA / CIFAR ResNet-18 BasicBlock: conv2 + a callable .shortcut
      * torchvision BasicBlock (conv2) / Bottleneck (conv3) of tv_resnet18/50: shortcut = .downsample or identity
    Returns an object with .conv1 and .shortcut(x), or None (e.g. the stem conv)."""
    for blk in model.modules():
        if not hasattr(blk, "conv1") or not hasattr(blk, "conv2"):
            continue
        if callable(getattr(blk, "shortcut", None)):
            if blk.conv2 is conv:
                return blk
        elif hasattr(blk, "downsample"):
            last = blk.conv3 if hasattr(blk, "conv3") else blk.conv2
            if last is conv:
                return _Res(blk.conv1, _tv_shortcut(blk))
    return None


def _head(model):
    """Final linear classifier (ResNet-56/VGG: .classifier, ResNet-18: .linear, FC_MLP: .fc_out)."""
    for name in ("classifier", "linear", "fc", "fc_out"):
        m = getattr(model, name, None)
        if isinstance(m, nn.Linear):
            return m
    return None


@torch.no_grad()
def sequential_refit(student, teacher, mask, calib_x, kept, scope="consumers", target="local", ridge=1e-3,
                     batch=128, classifier=True, min_bn_scale=1e-6, stream_weight="div"):
    """
    student: deep copy of the teacher (any prior repair applied or not; refit modules are overwritten)
    mask:    full-length unit mask of the pruned model (student.forward_with_mask)
    calib_x: calibration images (tensor, on the model's device)
    kept:    {layer: kept local indices} (only used to decide which modules need refitting)
    stream_weight: "div" (paper) or "g2" (post-BN fit of residual-stream producers, see the module docstring).
    Returns {module index: relative residual of the fit} for diagnostics.
    """
    if stream_weight not in ("div", "g2"):
        raise ValueError(stream_weight)
    student.eval()
    teacher.eval()
    specs_s, specs_t = get_specs(student), get_specs(teacher)
    sizes = [s["producer"].weight.shape[0] for s in specs_s]
    pruned = [l for l in range(len(sizes)) if l in kept and len(kept[l]) < sizes[l]]
    if not pruned:
        return {}
    first = min(pruned)
    bn_of = {id(s["producer"]): s["bn"] for s in specs_s}
    # (student module, teacher module, residual-stream producer?)
    todo = []
    if scope == "all":
        for l in range(first, len(specs_s)):
            todo.append((specs_s[l]["producer"], specs_t[l]["producer"], specs_s[l]["coupled"]))
    elif scope == "consumers":
        prod_s = [s["producer"] for s in specs_s]
        prod_t = [s["producer"] for s in specs_t]
        for l in pruned:
            for c in specs_s[l]["consumers"]:
                if c in prod_s:
                    j = prod_s.index(c)
                    todo.append((c, prod_t[j], specs_s[j]["coupled"]))
        todo.sort(key=lambda t: [s["producer"] for s in specs_s].index(t[0]))
    else:
        raise ValueError(scope)
    if classifier and _head(student) is not None:
        todo.append((_head(student), _head(teacher), False))
    # de-duplicate, keep order
    seen, uniq = set(), []
    for t in todo:
        if id(t[0]) not in seen:
            seen.add(id(t[0]))
            uniq.append(t)
    todo = uniq

    report = {}
    for i, (ms, mt, coupled) in enumerate(todo):
        blk_s = _block_of(student, ms) if (target == "stream" and coupled) else None
        blk_t = _block_of(teacher, mt) if blk_s is not None else None
        bn = bn_of.get(id(ms))
        if blk_s is not None and stream_weight == "g2" and bn is not None:
            report[i] = _fit_post_bn(student, teacher, mask, calib_x, ms, mt, blk_s, blk_t, bn, ridge, batch)
            continue
        G = C = None
        ysq = 0.0
        for b0 in range(0, calib_x.shape[0], batch):
            x = calib_x[b0:b0 + batch]
            if blk_s is not None:
                xs, xin_s = _capture(student, x, mask, [blk_s.conv1, ms], "in")
                (xin_t,) = _capture(teacher, x, None, [blk_t.conv1], "in")
            else:
                (xin_s,) = _capture(student, x, mask, [ms], "in")
            (yt,) = _capture(teacher, x, None, [mt], "out")
            if blk_s is not None:
                # bn2(z) + s_S = bn2(z_T) + s_T  <=>  z = z_T + (s_T - s_S) * sqrt(var + eps) / gamma
                scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps))
                scale = torch.where(scale.abs() < min_bn_scale, torch.full_like(scale, min_bn_scale), scale)
                drift = blk_t.shortcut(xin_t) - blk_s.shortcut(xs)
                yt = yt + drift / scale.view(1, -1, 1, 1)
            X = _patches(ms, xin_s)
            X = X if X.dtype == torch.float64 else X.float()  # float64 models (tests) stay exact
            X = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)], 1)
            Y = _rows(yt).to(X.dtype)
            g, c = (X.T @ X).double(), (X.T @ Y).double()
            G = g if G is None else G + g
            C = c if C is None else C + c
            ysq += float((Y.double() ** 2).sum())
        D = G.shape[0] - 1
        lam = ridge * torch.trace(G[:D, :D]) / max(1, D) + 1e-12
        reg = torch.full((D + 1,), float(lam), dtype=G.dtype, device=G.device)
        reg[D] = 0.0
        Wb = torch.linalg.solve(G + torch.diag(reg), C)  # (D+1, out)
        W, c = Wb[:D].T, Wb[D]
        resid = ysq - 2 * float((Wb * C).sum()) + float((Wb * (G @ Wb)).sum())
        report[i] = resid / max(ysq, 1e-12)
        ms.weight.data.copy_(W.reshape(ms.weight.shape).to(ms.weight.dtype))
        if getattr(ms, "bias", None) is not None:
            ms.bias.data.copy_(c.to(ms.bias.dtype))
        elif bn is not None:
            bn.running_mean.data -= c.to(bn.running_mean.dtype)
        else:
            raise RuntimeError("no place for the intercept")
    return report


def _fit_post_bn(student, teacher, mask, calib_x, ms, mt, blk_s, blk_t, bn, ridge, batch):
    """stream_weight='g2': per output channel o
        min_{w,c} sum_rows (g_o (x w + c - y_o) - d_o)^2 + lam_post ||w||^2,   d = s^T - s^S (post-BN drift)
    solved via the eigendecomposition of the centred Gram (one per module, all channels at once):
        w_o = Q diag(1 / (g_o^2 L + lam_post)) Q^T (g_o^2 Xc^T yc_o + g_o Xc^T dc_o).
    The local intercept ybar - mu^T w goes into bn.running_mean, the mean drift dbar into bn.bias.
    Returns the relative post-BN residual ||g (Xw + c - y) - d||^2 / ||g y + d||^2 (summed over channels)."""
    g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).double()  # signed, unclamped
    G = Cy = Cd = None
    syy = syd = sdd = 0.0
    for b0 in range(0, calib_x.shape[0], batch):
        x = calib_x[b0:b0 + batch]
        xs, xin_s = _capture(student, x, mask, [blk_s.conv1, ms], "in")
        (xin_t,) = _capture(teacher, x, None, [blk_t.conv1], "in")
        (yt,) = _capture(teacher, x, None, [mt], "out")
        drift = blk_t.shortcut(xin_t) - blk_s.shortcut(xs)
        X = _patches(ms, xin_s)
        X = X if X.dtype == torch.float64 else X.float()
        X = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)], 1)
        Y, Dr = _rows(yt).to(X.dtype), _rows(drift).to(X.dtype)
        Xd = X.double()
        g_, cy, cd = Xd.T @ Xd, Xd.T @ Y.double(), Xd.T @ Dr.double()
        G = g_ if G is None else G + g_
        Cy = cy if Cy is None else Cy + cy
        Cd = cd if Cd is None else Cd + cd
        Yd, Dd = Y.double(), Dr.double()
        syy = syy + (Yd * Yd).sum(0)
        syd = syd + (Yd * Dd).sum(0)
        sdd = sdd + (Dd * Dd).sum(0)
    D = G.shape[0] - 1
    n = G[D, D]
    mu = G[:D, D] / n
    Gc = G[:D, :D] - n * torch.outer(mu, mu)
    ybar, dbar = Cy[D] / n, Cd[D] / n
    Cyc = Cy[:D] - torch.outer(mu, Cy[D])
    Cdc = Cd[:D] - torch.outer(mu, Cd[D])
    lam = ridge * torch.trace(G[:D, :D]) / max(1, D) + 1e-12  # same scale as the 'div' fit
    lam_post = lam * (g * g).mean() + 1e-30
    L, Q = torch.linalg.eigh(Gc)
    L = L.clamp_min(0)
    R = Cyc * (g * g) + Cdc * g  # (D, out)
    W = Q @ ((Q.T @ R) / (L[:, None] * (g * g)[None, :] + lam_post))  # (D, out)
    c_loc = ybar - mu @ W
    # post-BN residual per channel (centred part; the intercepts make the mean part exact)
    yy = syy - n * ybar ** 2
    yd = syd - n * ybar * dbar
    dd = sdd - n * dbar ** 2
    wGw = (W * (Gc @ W)).sum(0)
    r = g * g * (wGw - 2 * (W * Cyc).sum(0) + yy) - 2 * g * ((W * Cdc).sum(0) - yd) + dd
    tot = g * g * syy + 2 * g * syd + sdd
    ms.weight.data.copy_(W.T.reshape(ms.weight.shape).to(ms.weight.dtype))
    if getattr(ms, "bias", None) is not None:  # conv bias before the BN: same as a running-mean shift
        ms.bias.data.copy_(c_loc.to(ms.bias.dtype))
    else:
        bn.running_mean.data -= c_loc.to(bn.running_mean.dtype)
    if bn.bias is not None:
        bn.bias.data += dbar.to(bn.bias.dtype)
    else:  # no affine shift available: fall back to the pre-BN intercept where g != 0
        safe = torch.where(g.abs() > 0, g, torch.ones_like(g))
        bn.running_mean.data -= torch.where(g.abs() > 0, dbar / safe, torch.zeros_like(g)).to(bn.running_mean.dtype)
    return float(r.clamp_min(0).sum() / tot.sum().clamp_min(1e-12))
