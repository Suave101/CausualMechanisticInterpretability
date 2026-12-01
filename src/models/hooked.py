"""
Block-structured models with one code path for plain forward, activation capture, single-unit ablation,
masking and fast (downstream-only, batched) ablation scoring.

A HookedModel is a list of blocks plus a head. Each block owns `n_layers` unit layers (conv channels or
FC neurons) and implements

    run(x, hook, resume=None) -> block output

`hook(k, t)` is called on the k-th unit activation of the block and returns the (possibly modified)
tensor that the rest of the block consumes. `resume=(k, act)` restarts the block right after its k-th
unit activation, with `act` in its place; this is what makes ablation scoring run only downstream.

Unit layers are numbered globally in execution order. get_unit_layer_specs() describes, for every unit
layer, the module producing it, its BatchNorm, the modules consuming it and whether it is coupled to a
residual add (coupled layers cannot be sliced without slicing the whole residual stream).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import RearrangeableModel


def _apply_channel_mask(t, m):
    return t * (m.view(1, -1, 1, 1) if t.dim() == 4 else m.view(1, -1))


class HookedModel(RearrangeableModel):
    """Subclasses set self.blocks (nn.ModuleList of blocks with .n_layers and .run) and implement head(x)."""

    def head(self, x):
        raise NotImplementedError

    # ---- core ------------------------------------------------------------------------------------
    def _forward(self, x, hook=None):
        out = x
        offset = 0
        for blk in self.blocks:
            h = None if hook is None else (lambda k, t, o=offset: hook(o + k, t))
            out = blk.run(out, h)
            offset += blk.n_layers
        return self.head(out)

    def forward(self, x):
        return self._forward(x)

    def layer_block_index(self):
        """[(block index, local layer index)] for every global unit layer."""
        idx = []
        for b, blk in enumerate(self.blocks):
            idx += [(b, k) for k in range(blk.n_layers)]
        return idx

    def get_layer_activations(self, x):
        acts = []

        def hook(l, t):
            acts.append(t)
            return t

        self._forward(x, hook)
        return acts

    def forward_with_ablation(self, x, layer_idx, unit_idx):
        def hook(l, t):
            if l == layer_idx:
                t = t.clone()
                t[:, unit_idx] = 0.0
            return t

        return self._forward(x, hook)

    def forward_with_mask(self, x, mask_vector):
        """mask_vector concatenates per-layer masks in layer order; layer sizes are read from the tensors,
        so a physically sliced model takes the correspondingly shorter mask."""
        state = {"offset": 0}

        def hook(l, t):
            c = t.shape[1]
            m = mask_vector[state["offset"]: state["offset"] + c].to(t.dtype)
            state["offset"] += c
            return _apply_channel_mask(t, m)

        return self._forward(x, hook)

    # ---- structure -------------------------------------------------------------------------------
    def get_unit_layer_specs(self):
        specs = []
        for blk in self.blocks:
            specs += blk.specs()
        # the consumer of the last unit layer(s) of a block chain is set by the block or the model
        return self.finalize_specs(specs)

    def finalize_specs(self, specs):
        return specs

    def layer_sizes(self):
        return [s["producer"].weight.shape[0] for s in self.get_unit_layer_specs()]

    def get_total_units(self):
        return sum(self.layer_sizes())

    def get_foldable_layers(self):
        return [l for l, s in enumerate(self.get_unit_layer_specs()) if not s["coupled"]]

    def get_target_layers(self):
        """Producer of every unit layer, then the classifier: param_layers[l + 1] consumes layer l for every
        non-coupled layer (the layout extract_target_layers/LSQ expect)."""
        return [s["producer"] for s in self.get_unit_layer_specs()] + [self.classifier]

    def get_target_bns(self):
        return [s["bn"] for s in self.get_unit_layer_specs()] + [None]

    # ---- fast ablation scores ---------------------------------------------------------------------
    @torch.no_grad()
    def ablation_scores_fast(self, x, layers=None, max_batch=1024, amp_dtype=None, progress=False, metric="cos"):
        """
        1 - mean_n cos(z_n, z_n^(l,u)) for every unit, computed by caching each block's input and the
        layer's activation once and running only the remainder of the network on a batch that stacks
        several single-unit ablations (len(x) * g <= max_batch). Equivalent to forward_with_ablation.
        layers: optional iterable of global layer indices to score (others get NaN).
        amp_dtype: e.g. torch.float16 / torch.bfloat16 to run under autocast (CUDA); cosines in fp32.
        metric: "cos" (default, 1 - mean cosine of the logits) or "kl" (mean KL(p_base || p_ablated)).
        """
        dev = x.device
        ac = (torch.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None
              else torch.autocast(device_type=dev.type, enabled=False))
        n = x.shape[0]
        bk = self.layer_block_index()
        wanted = set(range(len(bk))) if layers is None else set(layers)
        scores = []
        with ac:
            base = self._forward(x).float()
        g_max = max(1, max_batch // n)
        blocks = list(enumerate(self.blocks))
        if progress:
            from tqdm import tqdm
            blocks = tqdm(blocks, desc="ablation scores (fast)", unit="block")
        out = x
        offset = 0
        # One block at a time: only that block's input and activations are cached
        for b, blk in blocks:
            local = []

            def hook(k, t, local=local):
                local.append(t)
                return t

            with ac:
                nxt = blk.run(out, hook)
            for k, act in enumerate(local):
                c = act.shape[1]
                res = torch.full((c,), float("nan"))
                if offset + k in wanted:
                    for u0 in range(0, c, g_max):
                        units = list(range(u0, min(c, u0 + g_max)))
                        g = len(units)
                        a = act.repeat(g, *([1] * (act.dim() - 1)))
                        for j, u in enumerate(units):
                            a[j * n:(j + 1) * n, u] = 0.0
                        xin = out.repeat(g, *([1] * (out.dim() - 1)))
                        with ac:
                            o = blk.run(xin, None, resume=(k, a))
                            for later in self.blocks[b + 1:]:
                                o = later.run(o, None)
                            z = self.head(o).float()
                        if metric == "kl":
                            lp0 = torch.log_softmax(base, dim=1).repeat(g, 1)
                            kl = (lp0.exp() * (lp0 - torch.log_softmax(z, dim=1))).sum(1)
                            res[u0:u0 + g] = kl.view(g, n).mean(dim=1).cpu()
                        else:
                            sim = F.cosine_similarity(base.repeat(g, 1), z, dim=1).view(g, n).mean(dim=1)
                            res[u0:u0 + g] = (1.0 - sim).cpu()
                scores.append(res)
            offset += blk.n_layers
            out = nxt
        return torch.cat(scores).numpy()


def _h(hook):
    return hook if hook is not None else (lambda k, t: t)


class ConvUnit(nn.Module):
    """conv3x3 -> BN -> ReLU (-> 2x2 max-pool); one unit layer, recorded after ReLU/pool (what the next
    layer consumes; channel masks commute with ReLU and max-pool)."""
    n_layers = 1

    def __init__(self, cin, cout, pool=False, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.pool = pool

    def run(self, x, hook, resume=None):
        if resume is not None:
            return resume[1]
        t = F.relu(self.bn(self.conv(x)))
        if self.pool:
            t = F.max_pool2d(t, 2)
        return _h(hook)(0, t)

    def specs(self, coupled=False):
        return [{"producer": self.conv, "bn": self.bn, "consumers": [], "coupled": coupled}]


class BasicBlockA(nn.Module):
    """CIFAR ResNet basic block (He et al. 2016, Sec. 4.2) with the option-A shortcut: identity, or
    stride-2 subsampling plus zero channel padding when the width changes (parameter-free)."""
    n_layers = 2

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride
        self.pad = planes - in_planes

    def shortcut(self, x):
        if self.stride == 1 and self.pad == 0:
            return x
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))

    def run(self, x, hook, resume=None):
        h = _h(hook)
        k0 = -1 if resume is None else resume[0]
        if k0 < 0:
            a = h(0, F.relu(self.bn1(self.conv1(x))))
        if k0 < 1:
            if k0 == 0:
                a = resume[1]
            b = h(1, self.bn2(self.conv2(a)))
        else:
            b = resume[1]
        return F.relu(b + self.shortcut(x))

    def specs(self):
        return [{"producer": self.conv1, "bn": self.bn1, "consumers": [self.conv2], "coupled": False},
                {"producer": self.conv2, "bn": self.bn2, "consumers": [], "coupled": True}]
