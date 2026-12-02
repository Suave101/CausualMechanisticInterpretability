"""Plain (verifier-friendly) copies of FC_MLP teachers / restructured students and the
teacher-minus-student difference networks used by FM-1.

A restructured student in this repo is `sub.forward_with_mask(x, mask)`: every hidden layer is
h_l = relu(W_l h_{l-1} + b_l) * m_l. Because relu(z) * 0 = 0, the student is *exactly* the plain
MLP obtained by keeping rows idx_l = {u : m_l[u] = 1} of layer l and columns idx_{l-1} of the next
layer. `plain_mlp` builds that nn.Sequential (Linear/ReLU only, which every verifier supports),
and `check_plain` asserts the equality on data.
"""
import torch
import torch.nn as nn


def _layer_masks(model, mask):
    """Split a global hidden-unit mask into per-layer kept-index tensors."""
    sizes = list(model.hidden_dims)
    if mask is None:
        return [torch.arange(n) for n in sizes]
    mask = mask.detach().cpu()
    assert mask.numel() == sum(sizes), (mask.numel(), sizes)
    out, off = [], 0
    for n in sizes:
        out.append(torch.nonzero(mask[off:off + n] > 0.5).flatten())
        off += n
    return out


def plain_mlp(model, mask=None, dtype=torch.float32):
    """FC_MLP (+ optional global hidden mask) -> nn.Sequential(Linear, ReLU, ..., Linear)."""
    idx = _layer_masks(model, mask)
    mods, prev = [], None
    for l, lin in enumerate(model.layers):
        W = lin.weight.detach().cpu()
        b = lin.bias.detach().cpu()
        W = W[idx[l]] if prev is None else W[idx[l]][:, prev]
        new = nn.Linear(W.shape[1], W.shape[0])
        new.weight.data = W.clone().to(dtype)
        new.bias.data = b[idx[l]].clone().to(dtype)
        mods += [new, nn.ReLU()]
        prev = idx[l]
    W = model.fc_out.weight.detach().cpu()[:, prev]
    out = nn.Linear(W.shape[1], W.shape[0])
    out.weight.data = W.clone().to(dtype)
    out.bias.data = model.fc_out.bias.detach().cpu().clone().to(dtype)
    mods.append(out)
    return nn.Sequential(*mods).eval()


def padded_mlp(model, mask=None, dtype=torch.float32):
    """Like plain_mlp but keeps the teacher's widths: removed units get zero incoming rows/bias (relu(0)=0)
    and zero outgoing columns. Same function; needed by VeryDiff, which pairs neuron i of both nets."""
    idx = _layer_masks(model, mask)
    mods, prev = [], None
    for l, lin in enumerate(model.layers):
        W = lin.weight.detach().cpu().clone()
        b = lin.bias.detach().cpu().clone()
        keep = torch.zeros(W.shape[0], dtype=torch.bool)
        keep[idx[l]] = True
        W[~keep] = 0.0
        b[~keep] = 0.0
        if prev is not None:
            W[:, ~prev] = 0.0
        new = nn.Linear(W.shape[1], W.shape[0])
        new.weight.data, new.bias.data = W.to(dtype), b.to(dtype)
        mods += [new, nn.ReLU()]
        prev = keep
    W = model.fc_out.weight.detach().cpu().clone()
    W[:, ~prev] = 0.0
    out = nn.Linear(W.shape[1], W.shape[0])
    out.weight.data, out.bias.data = W.to(dtype), model.fc_out.bias.detach().cpu().clone().to(dtype)
    mods.append(out)
    return nn.Sequential(*mods).eval()


@torch.no_grad()
def check_plain(model, mask, plain, x, tol=1e-4):
    """max |plain(x) - model.forward_with_mask(x, mask)| (or model(x) when mask is None)."""
    model = model.cpu().eval()
    ref = model(x) if mask is None else model.forward_with_mask(x, mask.cpu())
    err = (plain(x) - ref).abs().max().item()
    assert err <= tol, f"plain MLP differs from the masked model by {err}"
    return err


def hidden_units(seq):
    return [m.out_features for m in seq if isinstance(m, nn.Linear)][:-1]


class DiffNet(nn.Module):
    """D(x) = f_T(x) - f_S(x) with a shared input (the FM-1 difference graph)."""

    def __init__(self, teacher, student):
        super().__init__()
        self.teacher, self.student = teacher, student

    def forward(self, x):
        return self.teacher(x) - self.student(x)


class JointNet(nn.Module):
    """[f_T(x), f_S(x)] (2K outputs) for Top-1 specifications."""

    def __init__(self, teacher, student):
        super().__init__()
        self.teacher, self.student = teacher, student

    def forward(self, x):
        return torch.cat([self.teacher(x), self.student(x)], dim=1)


def stacked_mlp(T, S):
    """Single plain MLP computing [f_T(x), f_S(x)]: first layer [W_T; W_S], later layers blockdiag(W_T, W_S).
    Exactly JointNet, but as a Gemm/ReLU chain that any ONNX-based verifier (alpha-beta-CROWN) loads."""
    lt = [m for m in T if isinstance(m, nn.Linear)]
    ls = [m for m in S if isinstance(m, nn.Linear)]
    assert len(lt) == len(ls)
    mods = []
    for i, (a, b) in enumerate(zip(lt, ls)):
        if i == 0:
            W = torch.cat([a.weight.data, b.weight.data], 0)
        else:
            W = torch.block_diag(a.weight.data, b.weight.data)
        lin = nn.Linear(W.shape[1], W.shape[0])
        lin.weight.data = W.clone()
        lin.bias.data = torch.cat([a.bias.data, b.bias.data]).clone()
        mods.append(lin)
        if i < len(lt) - 1:
            mods.append(nn.ReLU())
    return nn.Sequential(*mods).eval()


def top1_spec(c, num_classes):
    """C matrix (B, 2(K-1), 2K): rows T_c - T_j and S_c - S_j for j != c.
    All lower bounds > 0 on a region  =>  teacher and student both predict c everywhere on it,
    hence they are Top-1 equivalent there (sound, not complete: they could also switch class together)."""
    B, K = len(c), num_classes
    C = torch.zeros(B, 2 * (K - 1), 2 * K)
    for b, cb in enumerate(c.tolist()):
        r = 0
        for net in range(2):
            for j in range(K):
                if j == cb:
                    continue
                C[b, r, net * K + cb] = 1.0
                C[b, r, net * K + j] = -1.0
                r += 1
    return C
