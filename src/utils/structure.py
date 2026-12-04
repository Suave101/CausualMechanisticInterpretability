"""
Model structure: unit-layer specs, physical slicing, analytic MACs/params and measured latency.

Residual-stream policy (stated in README and recorded in every result row):
  * A unit layer is *coupled* when its output enters a residual add (ResNet stem and the last conv of
    every block). Coupled channels are never physically removed. In the FLOPs-budget mode
    (--budget_metric flops) they are not pruned at all, i.e. only block-internal channels are pruned
    (the He et al. 2017 / Neuron Merging convention). In the legacy units mode they may still be
    masked; their FLOPs are then still counted in `flops` (honest: the dense model computes them) and
    the hypothetical saving is reported separately as `flops_masked`.
  * Every non-coupled layer (block-internal convs, all VGG convs, all MLP hidden layers) is sliced: the
    producer's output channels, its BatchNorm and the consumer's input channels are physically removed,
    so a sliced model is a smaller dense model.

Specs are dicts {"producer", "bn", "consumers", "coupled"}; see get_specs.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from src.models.mlp import FC_MLP
from src.models.resnet_cifar import ResNet18CIFAR, ResNet50CIFAR


def get_specs(model):
    if hasattr(model, "get_unit_layer_specs"):
        return model.get_unit_layer_specs()
    if isinstance(model, FC_MLP):
        mods = list(model.layers) + [model.fc_out]
        return [{"producer": mods[i], "bn": None, "consumers": [mods[i + 1]], "coupled": False}
                for i in range(len(model.layers))]
    if isinstance(model, (ResNet18CIFAR, ResNet50CIFAR)):
        bottleneck = isinstance(model, ResNet50CIFAR)
        specs = [{"producer": model.conv1, "bn": model.bn1, "consumers": [], "coupled": True}]
        for group in (model.layer1, model.layer2, model.layer3, model.layer4):
            for blk in group:
                specs.append({"producer": blk.conv1, "bn": blk.bn1, "consumers": [blk.conv2], "coupled": False})
                if bottleneck:
                    specs.append({"producer": blk.conv2, "bn": blk.bn2, "consumers": [blk.conv3], "coupled": False})
                    specs.append({"producer": blk.conv3, "bn": blk.bn3, "consumers": [], "coupled": True})
                else:
                    specs.append({"producer": blk.conv2, "bn": blk.bn2, "consumers": [], "coupled": True})
        return specs
    raise TypeError(f"no unit-layer specs for {type(model).__name__}")


def layer_sizes(model):
    return [s["producer"].weight.shape[0] for s in get_specs(model)]


def coupled_layers(model):
    return {l for l, s in enumerate(get_specs(model)) if s["coupled"]}


def kept_by_layer(kept_units, unit_map, n_layers=None):
    """Global kept indices -> {layer: sorted local indices}."""
    n_layers = n_layers if n_layers is not None else (max(l for l, _ in unit_map) + 1)
    out = {l: [] for l in range(n_layers)}
    for g in kept_units:
        l, u = unit_map[g]
        out[l].append(u)
    return {l: sorted(v) for l, v in out.items()}


def mask_from_kept(kept, sizes, device=None):
    """{layer: local kept indices} -> concatenated 0/1 mask over all units."""
    parts = []
    for l, n in enumerate(sizes):
        m = torch.zeros(n, device=device)
        m[list(kept.get(l, range(n)))] = 1.0
        parts.append(m)
    return torch.cat(parts)


# ---- physical slicing ------------------------------------------------------------------------------
def _slice_out(mod, idx):
    mod.weight = nn.Parameter(mod.weight.data[idx].clone())
    if getattr(mod, "bias", None) is not None:
        mod.bias = nn.Parameter(mod.bias.data[idx].clone())
    if isinstance(mod, nn.Conv2d):
        mod.out_channels = len(idx)
    elif isinstance(mod, nn.Linear):
        mod.out_features = len(idx)


def _slice_bn(bn, idx):
    if bn is None:
        return
    if bn.affine:
        bn.weight = nn.Parameter(bn.weight.data[idx].clone())
        bn.bias = nn.Parameter(bn.bias.data[idx].clone())
    if bn.track_running_stats and bn.running_mean is not None:
        bn.running_mean = bn.running_mean[idx].clone()
        bn.running_var = bn.running_var[idx].clone()
    bn.num_features = len(idx)


def _slice_in(mod, idx):
    mod.weight = nn.Parameter(mod.weight.data[:, idx].clone())
    if isinstance(mod, nn.Conv2d):
        mod.in_channels = len(idx)
    elif isinstance(mod, nn.Linear):
        mod.in_features = len(idx)


def slice_model(model, kept):
    """
    Physically sliced deep copy. kept: {layer: local kept indices}. Non-coupled layers are sliced;
    coupled layers keep their full width (mask them with reduce_mask). Returns (sliced, sliced_layers).
    """
    sub = copy.deepcopy(model)
    specs = get_specs(sub)
    sliced = []
    for l, s in enumerate(specs):
        if s["coupled"] or l not in kept:
            continue
        idx = torch.as_tensor(sorted(kept[l]), dtype=torch.long, device=s["producer"].weight.device)
        if len(idx) == s["producer"].weight.shape[0]:
            continue
        if len(idx) == 0:
            raise ValueError(f"layer {l}: cannot slice to zero channels")
        _slice_out(s["producer"], idx)
        _slice_bn(s["bn"], idx)
        for c in s["consumers"]:
            _slice_in(c, idx)
        sliced.append(l)
    if isinstance(sub, FC_MLP):
        sub.hidden_dims = [m.out_features for m in sub.layers]
    sub.sliced_layers = sliced
    return sub, sliced


def reduce_mask(mask, sizes, sliced_layers, kept):
    """Full-length mask -> mask for the sliced model (sliced layers keep only their kept entries)."""
    parts, off = [], 0
    sliced_layers = set(sliced_layers)
    for l, n in enumerate(sizes):
        m = mask[off:off + n]
        parts.append(m[sorted(kept[l])] if l in sliced_layers else m)
        off += n
    return torch.cat(parts)


# ---- analytic cost --------------------------------------------------------------------------------
def _trace_modules(model, input_shape):
    """Output spatial size of every Conv2d/Linear, in call order, from one forward on a dummy input."""
    info = {}
    hooks = []

    def mk(m):
        def fn(mod, inp, out):
            # conv: output positions; token-wise linear (B, T, C) (vision transformers): tokens; else 1
            info[mod] = out.shape[2] * out.shape[3] if out.dim() == 4 else (out.shape[1] if out.dim() == 3 else 1)
        return fn

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(mk(m)))
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return info


class CostModel:
    """
    MACs and params of the model as a function of per-layer kept-channel counts, evaluated analytically:
    conv MACs = H_out*W_out*k_h*k_w*(C_in/groups)*C_out, linear MACs = in*out; params = conv/linear
    weights and biases plus BatchNorm affine parameters (running statistics excluded).

    physical(): what a dense sliced model costs (coupled layers at full width).
    masked():   additionally credits masked outputs of coupled producers (an upper bound on the
                saving that removing residual-stream channels would give; reported, never budgeted).
    """

    def __init__(self, model, input_shape):
        self.specs = get_specs(model)
        self.sizes = [s["producer"].weight.shape[0] for s in self.specs]
        self.coupled = [s["coupled"] for s in self.specs]
        hw = _trace_modules(model, input_shape)
        out_layer, in_layer, bn_layer = {}, {}, {}
        for l, s in enumerate(self.specs):
            out_layer[s["producer"]] = l
            if s["bn"] is not None:
                bn_layer[s["bn"]] = l
            for c in s["consumers"]:
                in_layer[c] = l
        self.mods = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if isinstance(m, nn.Conv2d):
                    k = m.kernel_size[0] * m.kernel_size[1]
                    cin, cout, groups = m.in_channels, m.out_channels, m.groups
                else:
                    k, cin, cout, groups = 1, m.in_features, m.out_features, 1
                self.mods.append(dict(hw=hw.get(m, 0), k=k, cin=cin, cout=cout, groups=groups,
                                      bias=m.bias is not None, out_l=out_layer.get(m), in_l=in_layer.get(m)))
        self.bns = [dict(n=m.num_features, affine=m.affine, l=bn_layer.get(m))
                    for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        # cost outside Conv2d/Linear module calls (vision transformers: attention, see src/models/vit.py)
        self.extra = model.extra_cost() if hasattr(model, "extra_cost") else {"macs": 0, "params": 0}
        self.full = self.cost(self.sizes)

    def _eff(self, keeps, masked):
        def out_n(d):
            l = d["out_l"]
            if l is None:
                return d["cout"]
            return keeps[l] if (not self.coupled[l] or masked) else d["cout"]

        def in_n(d):
            l = d["in_l"]
            return d["cin"] if l is None else keeps[l]
        return out_n, in_n

    def cost(self, keeps, masked=False):
        out_n, in_n = self._eff(keeps, masked)
        macs = params = 0
        for d in self.mods:
            co, ci = out_n(d), in_n(d)
            macs += d["hw"] * d["k"] * (ci // d["groups"] if d["groups"] > 1 else ci) * co
            params += d["k"] * (ci // d["groups"] if d["groups"] > 1 else ci) * co + (co if d["bias"] else 0)
        for b in self.bns:
            n = b["n"]
            if b["l"] is not None and (not self.coupled[b["l"]] or masked):
                n = keeps[b["l"]]
            params += 2 * n if b["affine"] else 0
        return {"macs": int(macs) + self.extra["macs"], "params": int(params) + self.extra["params"]}

    def report(self, keeps):
        """Percentages relative to the unpruned model, physical and masked accounting."""
        phys, msk = self.cost(keeps), self.cost(keeps, masked=True)
        return {"macs": phys["macs"], "params": phys["params"],
                "flops_pct": 100.0 * phys["macs"] / self.full["macs"],
                "params_pct": 100.0 * phys["params"] / self.full["params"],
                "flops_pct_masked": 100.0 * msk["macs"] / self.full["macs"],
                "params_pct_masked": 100.0 * msk["params"] / self.full["params"]}


def count_macs_params(model, input_shape):
    """Measured by forward hooks on the actual (possibly sliced) modules; matches CostModel.physical."""
    hw = _trace_modules(model, input_shape)
    macs = params = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            kk = m.kernel_size[0] * m.kernel_size[1]
            macs += hw[m] * kk * (m.in_channels // m.groups) * m.out_channels
            params += m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
        elif isinstance(m, nn.Linear):
            macs += hw.get(m, 0) * m.in_features * m.out_features  # tokens x in x out; 0 if never called
            params += m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
        elif isinstance(m, nn.modules.batchnorm._BatchNorm) and m.affine:
            params += m.weight.numel() + m.bias.numel()
    if hasattr(model, "extra_cost"):
        e = model.extra_cost()
        macs, params = macs + e["macs"], params + e["params"]
    return {"macs": int(macs), "params": int(params)}


@torch.no_grad()
def measure_latency(model, input_shape, batch_size=1, device=None, warmup=10, iters=50):
    """Median wall-clock forward latency (ms) of the dense model on random input."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.randn(batch_size, *input_shape, device=device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        model(x)
        sync()
        times.append(1000.0 * (time.perf_counter() - t))
    return float(np.median(times))
