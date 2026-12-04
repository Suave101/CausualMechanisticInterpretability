"""Vision-transformer support (src/models/vit.py, src/utils/vit_prune.py) on a tiny random ViT (CPU, float64)."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.vit import TorchvisionViT, timm_to_torchvision
from src.utils import CausalRestructuringMethod as CR
from src.utils import vit_prune as VP
from src.utils.structure import CostModel, count_macs_params, mask_from_kept, reduce_mask, slice_model

CFG = dict(image_size=32, patch_size=8, num_layers=3, num_heads=2, hidden_dim=16, mlp_dim=48)


def tiny(seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    m = TorchvisionViT(None, pretrained=False, num_classes=10, config=CFG).to(dtype).eval()
    with torch.no_grad():  # a non-trivial head and biases (torchvision zero-inits the head)
        for p in m.parameters():
            if p.dim() == 1 and p.shape[0] > 1:
                p.add_(0.1 * torch.randn_like(p))
        m.classifier.weight.normal_(0, 0.3)
    return m


def data(n=64, seed=1, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, 32, generator=g).to(dtype)


def loader(x, bs=16):
    return [(x[i:i + bs], torch.zeros(len(x[i:i + bs]), dtype=torch.long)) for i in range(0, len(x), bs)]


def kept_plan(m, frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    sizes = m.layer_sizes()
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    for l in range(0, len(sizes), 2):  # hidden layers only
        kept[l] = sorted(rng.choice(sizes[l], int(frac * sizes[l]), replace=False).tolist())
    return kept


def cmap_of(kept, sizes):
    return {l: [(u, [u]) for u in kept[l]] for l in range(0, len(sizes), 2)}


def test_wrapper_exact_and_structure():
    m = tiny()
    x = data(8)
    sizes = m.layer_sizes()
    assert sizes == [48, 16] * 3
    specs = m.get_unit_layer_specs()
    assert [s["coupled"] for s in specs] == [False, True] * 3
    with torch.no_grad():
        ref = m.net(x)
        assert torch.allclose(m._forward(x), ref, atol=1e-12)
        assert torch.allclose(m.forward_with_mask(x, torch.ones(sum(sizes), dtype=x.dtype)), ref, atol=1e-12)
        acts = m.get_layer_activations(x)
        assert [a.shape for a in acts][:2] == [(8, 48, 17, 1), (8, 16, 17, 1)]
        # the hand-written attention (used by the sequential refit) equals nn.MultiheadAttention
        h = m.blocks[0].run(x, None)
        b = m.blocks[1]
        assert torch.allclose(b.attn_out(h), b.mid(h), atol=1e-12)


def test_ablation_fast_matches_slow():
    m = tiny()
    x = data(6)
    sizes = m.layer_sizes()
    offs = np.cumsum([0] + sizes)
    fast = m.ablation_scores_fast(x, layers=None, max_batch=24)
    with torch.no_grad():
        base = m(x)
        for l in range(len(sizes)):
            for u in (0, sizes[l] // 2, sizes[l] - 1):
                slow = 1 - F.cosine_similarity(base, m.forward_with_ablation(x, l, u), dim=1).mean().item()
                assert abs(fast[offs[l] + u] - slow) < 1e-6 * max(1.0, abs(slow))  # scores are stored as float32


def test_cost_model_matches_counted_and_sliced():
    m = tiny(dtype=torch.float32)
    cm = CostModel(m, (3, 32, 32))
    assert cm.full == count_macs_params(m, (3, 32, 32))
    T, D, M, L = 17, 16, 48, 3
    expect = (16 * 3 * 64 * 16) + L * (T * D * 3 * D + 2 * T * T * D + T * D * D + 2 * T * D * M) + D * 10
    assert cm.full["macs"] == expect
    kept = kept_plan(m)
    sliced, sl = slice_model(m, kept)
    assert sl == [0, 2, 4]
    keeps = [len(kept[l]) for l in range(len(m.layer_sizes()))]
    assert cm.cost(keeps) == count_macs_params(sliced, (3, 32, 32))


def test_lsq_exact_unpruned_beats_mask_and_slice_equals_mask():
    m = tiny()
    x = data(256)
    stats = CR.collect_activation_stats(m, loader(x), torch.device("cpu"), max_samples=256)
    sizes = m.layer_sizes()
    full = {l: list(range(sizes[l])) for l in range(len(sizes))}
    sub = CR.build_restructured_model(m, cmap_of(full, sizes), "lsq", stats, torch.device("cpu"))
    with torch.no_grad():
        assert torch.allclose(sub(x), m(x), atol=1e-12)
    kept = kept_plan(m, 0.5)
    mask = mask_from_kept(kept, sizes).double()
    errs = {}
    for fold in ("none", "lsq"):
        s = CR.build_restructured_model(m, cmap_of(kept, sizes), fold, stats, torch.device("cpu"), ridge=1e-6)
        with torch.no_grad():
            out = s.forward_with_mask(x, mask)
            errs[fold] = (out - m(x)).pow(2).mean().item()
            sliced, sl = slice_model(s, kept)
            rm = reduce_mask(mask, sizes, sl, kept)
            assert torch.allclose(sliced.forward_with_mask(x, rm), out, atol=1e-10)
            assert torch.allclose(sliced(x), out, atol=1e-10)  # all coupled layers unmasked: plain forward
    ms = VP.build_mean_shift_model(m, cmap_of(kept, sizes), stats, torch.device("cpu"))
    with torch.no_grad():
        errs["meanshift"] = (ms.forward_with_mask(x, mask) - m(x)).pow(2).mean().item()
    assert errs["lsq"] < errs["meanshift"] < errs["none"], errs


def test_mean_shift_exact_for_constant_units():
    m = tiny()
    x = data(32)
    b = m.blocks[1]
    with torch.no_grad():  # units 0..9 of block 0: constant activation gelu(0.7)
        b.fc1.weight[:10] = 0.0
        b.fc1.bias[:10] = 0.7
    stats = CR.collect_activation_stats(m, loader(x), torch.device("cpu"), max_samples=32)
    sizes = m.layer_sizes()
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    kept[0] = list(range(10, 48))
    ms = VP.build_mean_shift_model(m, cmap_of(kept, sizes), stats, torch.device("cpu"))
    with torch.no_grad():
        assert torch.allclose(ms.forward_with_mask(x, mask_from_kept(kept, sizes).double()), m(x), atol=1e-10)


def test_sequential_refit():
    m = tiny()
    x = data(512)
    sizes = m.layer_sizes()
    kept = kept_plan(m, 0.5)
    mask = mask_from_kept(kept, sizes).double()
    stats = CR.collect_activation_stats(m, loader(x), torch.device("cpu"), max_samples=512)
    full = {l: list(range(n)) for l, n in enumerate(sizes)}
    assert VP.vit_sequential_refit(copy.deepcopy(m), m, mask_from_kept(full, sizes).double(), x, full) == {}
    xe = data(128, seed=7)
    errs = {}
    lsq = CR.build_restructured_model(m, cmap_of(kept, sizes), "lsq", stats, torch.device("cpu"), ridge=1e-6)
    with torch.no_grad():
        errs["lsq"] = (lsq.forward_with_mask(xe, mask) - m(xe)).pow(2).mean().item()
    for scope in ("consumers", "all"):
        s = copy.deepcopy(lsq)
        rep = VP.vit_sequential_refit(s, m, mask, x, kept, scope=scope, ridge=1e-6, batch=100)
        assert "head" in rep and all(0 <= v < 1 for v in rep.values())
        with torch.no_grad():
            errs[scope] = (s.forward_with_mask(xe, mask) - m(xe)).pow(2).mean().item()
            sliced, sl = slice_model(s, kept)  # slicing stays exact after the refit
            assert torch.allclose(sliced(xe), s.forward_with_mask(xe, mask), atol=1e-10)
    # both refits beat the independent LSQ repair on held-out images ("all" fits more modules and can overfit
    # this tiny calibration set, so the two are not ordered here)
    assert max(errs["all"], errs["consumers"]) < 0.5 * errs["lsq"], errs
    # offload gives the same refit
    s1, s2 = copy.deepcopy(lsq), copy.deepcopy(lsq)
    VP.vit_sequential_refit(s1, m, mask, x, kept, scope="all", batch=100)
    VP.vit_sequential_refit(s2, m, mask, x, kept, scope="all", batch=100, offload=True)
    assert torch.allclose(s1.classifier.weight, s2.classifier.weight, atol=1e-10)


def test_sequential_refit_exact_when_dropped_units_are_dead():
    m = tiny()
    with torch.no_grad():
        for b in m.encoder_blocks():  # 12 hidden units per block never fire (GELU(-30) ~ -3e-197)
            b.fc1.weight[:12] = 0.0
            b.fc1.bias[:12] = -30.0
    x = data(256)
    sizes = m.layer_sizes()
    kept = {l: (list(range(12, n)) if l % 2 == 0 else list(range(n))) for l, n in enumerate(sizes)}
    mask = mask_from_kept(kept, sizes).double()
    s = copy.deepcopy(m)
    VP.vit_sequential_refit(s, m, mask, x, kept, scope="all", ridge=1e-12, batch=128)
    xe = data(32, seed=3)
    with torch.no_grad():
        assert torch.allclose(s.forward_with_mask(xe, mask), m(xe), atol=1e-6)


def test_timm_key_conversion_matches_reference_forward():
    """A plain re-implementation of the timm/DeiT forward from the raw timm keys == the converted torchvision model."""
    src = tiny(seed=3)
    tv = src.net.state_dict()
    L, D, H = CFG["num_layers"], CFG["hidden_dim"], CFG["num_heads"]
    sd = {"patch_embed.proj.weight": tv["conv_proj.weight"], "patch_embed.proj.bias": tv["conv_proj.bias"],
          "cls_token": tv["class_token"], "pos_embed": tv["encoder.pos_embedding"] + 0.05,
          "norm.weight": tv["encoder.ln.weight"], "norm.bias": tv["encoder.ln.bias"],
          "head.weight": tv["heads.head.weight"], "head.bias": tv["heads.head.bias"]}
    g = torch.Generator().manual_seed(5)
    for i in range(L):
        for k, shape in (("norm1", (D,)), ("norm2", (D,))):
            sd[f"blocks.{i}.{k}.weight"] = 1 + 0.1 * torch.randn(shape, generator=g, dtype=torch.float64)
            sd[f"blocks.{i}.{k}.bias"] = 0.1 * torch.randn(shape, generator=g, dtype=torch.float64)
        for k, (o, n) in (("attn.qkv", (3 * D, D)), ("attn.proj", (D, D)), ("mlp.fc1", (48, D)), ("mlp.fc2", (D, 48))):
            sd[f"blocks.{i}.{k}.weight"] = 0.3 * torch.randn(o, n, generator=g, dtype=torch.float64)
            sd[f"blocks.{i}.{k}.bias"] = 0.1 * torch.randn(o, generator=g, dtype=torch.float64)
    m = TorchvisionViT(None, pretrained=False, num_classes=10, config=CFG).double().eval()
    m.net.load_state_dict(timm_to_torchvision({"model": sd}, L))

    def ref(x):  # timm VisionTransformer.forward (class-token pooling, pre-norm blocks)
        t = F.conv2d(x, sd["patch_embed.proj.weight"], sd["patch_embed.proj.bias"], stride=8).flatten(2).transpose(1, 2)
        t = torch.cat([sd["cls_token"].expand(len(x), -1, -1), t], 1) + sd["pos_embed"]
        for i in range(L):
            p = lambda k: sd[f"blocks.{i}.{k}"]
            y = F.layer_norm(t, (D,), p("norm1.weight"), p("norm1.bias"), eps=1e-6)
            B, N, _ = y.shape
            qkv = F.linear(y, p("attn.qkv.weight"), p("attn.qkv.bias")).reshape(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
            att = ((qkv[0] @ qkv[1].transpose(-2, -1)) * (D // H) ** -0.5).softmax(-1)
            t = t + F.linear((att @ qkv[2]).transpose(1, 2).reshape(B, N, D), p("attn.proj.weight"), p("attn.proj.bias"))
            y = F.layer_norm(t, (D,), p("norm2.weight"), p("norm2.bias"), eps=1e-6)
            t = t + F.linear(F.gelu(F.linear(y, p("mlp.fc1.weight"), p("mlp.fc1.bias"))), p("mlp.fc2.weight"), p("mlp.fc2.bias"))
        t = F.layer_norm(t, (D,), sd["norm.weight"], sd["norm.bias"], eps=1e-6)
        return F.linear(t[:, 0], sd["head.weight"], sd["head.bias"])

    x = data(4)
    with torch.no_grad():
        assert torch.allclose(m(x), ref(x), atol=1e-10)


@pytest.mark.parametrize("name", ["deit_tiny_patch16_224", "deit_small_patch16_224"])
def test_timm_conversion_against_timm(name):
    """Optional (timm installed): a randomly initialised timm DeiT converted to torchvision keys gives the same logits."""
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    ref = timm.create_model(name, pretrained=False).double().eval()
    with torch.no_grad():  # non-trivial head / biases / pos-embed
        for p in ref.parameters():
            p.add_(0.02 * torch.randn_like(p))
    key = {"deit_tiny_patch16_224": "deit_t", "deit_small_patch16_224": "deit_s"}[name]
    m = TorchvisionViT(key, pretrained=False, num_classes=1000).double().eval()
    m.net.load_state_dict(timm_to_torchvision(ref.state_dict(), len(ref.blocks)))
    x = torch.randn(2, 3, 224, 224, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(m(x), ref(x), atol=1e-8)


def test_dvbp_denoising():
    assert abs(VP.mp_median(1.0) - 0.6528) < 1e-3  # Gavish & Donoho (2014): mu_1 ~ 0.6528
    assert abs(VP.mp_median(0.25) - 0.916) < 2e-3  # Monte Carlo: median eigenvalue of X^T X / 4000, X 4000x1000
    g = torch.Generator().manual_seed(0)
    d, N = 64, 4096
    noise = torch.randn(N, d, generator=g, dtype=torch.float64)
    C = noise.T @ noise / N
    assert VP.denoised_variance(C, N).abs().max() < 1e-12  # pure noise: nothing above the bulk edge
    sig = torch.randn(N, 1, generator=g, dtype=torch.float64) * 5.0
    X = noise.clone()
    X[:, :4] += sig  # a strong rank-1 signal on units 0..3
    C = X.T @ X / N
    dv = VP.denoised_variance(C, N)
    assert dv[:4].min() > 20 and dv[4:].max() < 0.5
    stats = {0: (torch.zeros(d), C), 1: (torch.zeros(3), torch.eye(3))}
    s = VP.dvbp_scores(stats, [d, 3], {0}, N, p=0.5)
    assert s.shape == (d + 3,) and np.all(s[d:] == 0)
    assert np.allclose(s[:d], 0.5 * C.diagonal().numpy() + 0.5 * dv.numpy())


def test_global_and_mlp_counts():
    m = tiny(dtype=torch.float32)
    cm = CostModel(m, (3, 32, 32))
    sizes = cm.sizes
    layers = [0, 2, 4]
    rng = np.random.default_rng(0)
    scores = rng.random(sum(sizes))
    c = VP.global_counts(scores, sizes, layers, "mlp", 50.0)
    assert sum(c.values()) == 72 and set(c) == set(layers)
    off = np.cumsum([0] + sizes)
    allv = np.concatenate([scores[off[l]:off[l + 1]] for l in layers])
    thr = np.sort(allv)[::-1][71]
    assert all(c[l] == int((scores[off[l]:off[l + 1]] >= thr).sum()) for l in layers)
    cf = VP.global_counts(scores, sizes, layers, "flops", 20.0, cost_model=cm)
    from src.utils import budget as BUD
    macs = BUD.macs_of(cm, cf)
    per_unit = 2 * 17 * 16
    assert abs(macs - 0.8 * cm.full["macs"]) <= per_unit
    u = VP.mlp_counts(cm, layers, 25.0, "uniform")
    assert u == {0: 36, 2: 36, 4: 36}
    sens = {l: {1.0: 0.0, 0.5: 0.1 * (l + 1), 0.25: 1.0 * (l + 1)} for l in layers}
    g = VP.mlp_counts(cm, layers, 25.0, "sens", sens)
    assert sum(g.values()) == 108 and g[0] <= g[4]
