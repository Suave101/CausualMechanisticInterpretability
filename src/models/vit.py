"""
Vision transformers (torchvision ViT-B/16, ViT-B/32, ViT-L/16 and DeiT-T/S/B) behind the HookedModel interface.

Unit layers (two per encoder block, in execution order):
  * MLP hidden neurons  (fc1 output after GELU = fc2 input; producer fc1, consumer fc2) -- prunable, sliceable
  * MLP output channels (fc2 output, added to the residual stream; producer fc2)       -- coupled, never sliced
Attention heads are not unit layers (MLP-only pruning, the VBP / DVBP protocol).

A token activation (B, T, C) is presented to hooks as a (B, C, T, 1) "feature map", so every conv-style
helper (channel masks, ablation scoring, pooled mean/covariance statistics, fingerprints = token means) works
unchanged; statistics are pooled over images and tokens (the VBP / DVBP convention). There is no BatchNorm:
LayerNorm needs no recalibration.

DeiT (Touvron et al. 2021) is architecturally the torchvision ViT (pre-LN, cls token, GELU MLP, LayerNorm
eps 1e-6, no distillation token for the non-distilled models); its official checkpoints
(dl.fbaipublicfiles.com/deit, timm key names) are converted to torchvision keys by `timm_to_torchvision`,
so timm is not needed. Evaluate DeiT with bicubic resize 256 / center crop 224 (`eval_interpolation`).

MACs: Linear/Conv modules are counted by structure.CostModel (Linear MACs x tokens); the parts that are not
nn.Linear calls -- the fused qkv projection, the attention matmuls QK^T and AV, and out_proj (called through
F.linear inside nn.MultiheadAttention) -- are added analytically by `extra_cost`, as are LayerNorm, cls-token
and position-embedding parameters. ViT-B/16 / DeiT-B: 17.57 GMACs, 86.57M params; DeiT-S 4.61 G / 22.05M;
DeiT-T 1.26 G / 5.72M.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.models.vision_transformer import VisionTransformer

from .hooked import HookedModel

DEIT_URLS = {
    "deit_t": "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
    "deit_s": "https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth",
    "deit_b": "https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth",
}
# (patch, layers, heads, hidden, mlp)
ARCHS = {
    "vit_b_16": (16, 12, 12, 768, 3072), "vit_b_32": (32, 12, 12, 768, 3072), "vit_l_16": (16, 24, 16, 1024, 4096),
    "deit_t": (16, 12, 3, 192, 768), "deit_s": (16, 12, 6, 384, 1536), "deit_b": (16, 12, 12, 768, 3072),
}
TV_CTORS = {"vit_b_16": tvm.vit_b_16, "vit_b_32": tvm.vit_b_32, "vit_l_16": tvm.vit_l_16}
VIT_MODELS = list(ARCHS)


def eval_interpolation(name):
    """Resize interpolation of the model's reference ImageNet evaluation (torchvision ViT: bilinear)."""
    return "bicubic" if name.startswith("deit") else "bilinear"


def _h(hook):
    return hook if hook is not None else (lambda k, t: t)


def _to4(t):
    """(B, T, C) -> (B, C, T, 1) view."""
    return t.transpose(1, 2).unsqueeze(-1)


def _from4(t):
    return t.squeeze(-1).transpose(1, 2)


class _Embed:
    """Patch embedding + cls token + position embedding (no unit layers)."""
    n_layers = 0

    def __init__(self, net):
        self.net = net

    def run(self, x, hook, resume=None):
        n = self.net
        x = n._process_input(x)
        x = torch.cat([n.class_token.expand(x.shape[0], -1, -1), x], dim=1)
        return n.encoder.dropout(x + n.encoder.pos_embedding)

    def specs(self):
        return []


class _Block:
    """One torchvision EncoderBlock: x_mid = x + attn(ln_1(x)); out = x_mid + fc2(gelu(fc1(ln_2(x_mid))))."""
    n_layers = 2

    def __init__(self, blk):
        self.blk = blk
        self.fc1, self.act, self.drop1, self.fc2, self.drop2 = (blk.mlp[i] for i in range(5))

    # pieces (also used by the sequential refit)
    def attn_context(self, x):
        """Concatenated head outputs (the input of out_proj), for x = block input."""
        mha = self.blk.self_attention
        y = self.blk.ln_1(x)
        B, T, D = y.shape
        H = mha.num_heads
        qkv = F.linear(y, mha.in_proj_weight, mha.in_proj_bias).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return ctx.transpose(1, 2).reshape(B, T, D)

    def attn_out(self, x, ctx=None):
        mha = self.blk.self_attention
        ctx = self.attn_context(x) if ctx is None else ctx
        return x + self.blk.dropout(F.linear(ctx, mha.out_proj.weight, mha.out_proj.bias))

    def mid(self, x):
        y = self.blk.ln_1(x)
        y, _ = self.blk.self_attention(y, y, y, need_weights=False)
        return x + self.blk.dropout(y)

    def hidden(self, xm):
        return self.drop1(self.act(self.fc1(self.blk.ln_2(xm))))

    def run(self, x, hook, resume=None):
        k0 = -1 if resume is None else resume[0]
        xm = self.mid(x)
        if k0 < 1:
            if k0 == 0:
                a = _from4(resume[1])
            else:
                a = self.hidden(xm)
                if hook is not None:
                    a = _from4(hook(0, _to4(a)))
            y = self.drop2(self.fc2(a))
            if hook is not None:
                y = _from4(hook(1, _to4(y)))
        else:
            y = _from4(resume[1])
        return xm + y

    def specs(self):
        return [{"producer": self.fc1, "bn": None, "consumers": [self.fc2], "coupled": False},
                {"producer": self.fc2, "bn": None, "consumers": [], "coupled": True}]


def timm_to_torchvision(sd, num_layers):
    """timm / official-DeiT ViT state_dict -> torchvision VisionTransformer state_dict."""
    sd = sd.get("model", sd)
    out = {"conv_proj.weight": sd["patch_embed.proj.weight"], "conv_proj.bias": sd["patch_embed.proj.bias"],
           "class_token": sd["cls_token"], "encoder.pos_embedding": sd["pos_embed"],
           "encoder.ln.weight": sd["norm.weight"], "encoder.ln.bias": sd["norm.bias"],
           "heads.head.weight": sd["head.weight"], "heads.head.bias": sd["head.bias"]}
    m = {"norm1": "ln_1", "attn.qkv": "self_attention.in_proj", "attn.proj": "self_attention.out_proj",
         "norm2": "ln_2", "mlp.fc1": "mlp.0", "mlp.fc2": "mlp.3"}
    for i in range(num_layers):
        for src, dst in m.items():
            for p in ("weight", "bias"):
                key = f"blocks.{i}.{src}.{p}"
                if dst == "self_attention.in_proj":
                    out[f"encoder.layers.encoder_layer_{i}.self_attention.in_proj_{p}"] = sd[key]
                else:
                    out[f"encoder.layers.encoder_layer_{i}.{dst}.{p}"] = sd[key]
    return out


class TorchvisionViT(HookedModel):
    """name in ARCHS (pretrained ImageNet-1k weights: torchvision IMAGENET1K_V1 for vit_*, official DeiT
    checkpoints for deit_*), or name=None with an explicit `config` dict of VisionTransformer kwargs (tests)."""

    def __init__(self, name="vit_b_16", pretrained=True, num_classes=1000, config=None):
        super().__init__()
        self.variant = name
        if config is not None:
            self.net = VisionTransformer(num_classes=num_classes, **config)
        elif name in TV_CTORS:
            self.net = TV_CTORS[name](weights="IMAGENET1K_V1" if pretrained else None, num_classes=num_classes)
        else:
            p, L, H, D, M = ARCHS[name]
            self.net = VisionTransformer(image_size=224, patch_size=p, num_layers=L, num_heads=H, hidden_dim=D,
                                         mlp_dim=M, num_classes=num_classes)
            if pretrained:
                sd = torch.hub.load_state_dict_from_url(DEIT_URLS[name], map_location="cpu", check_hash=True)
                self.net.load_state_dict(timm_to_torchvision(sd, L))
        self._build_blocks()

    def _build_blocks(self):
        blocks = [_Embed(self.net)] + [_Block(b) for b in self.net.encoder.layers]
        self.__dict__["blocks"] = blocks  # parameters stay registered once, under self.net

    def encoder_blocks(self):
        return self.blocks[1:]

    @property
    def classifier(self):
        return self.net.heads.head

    def features(self, x):
        """Final LayerNorm'ed cls token (the classifier's input), x = output of the last block."""
        return self.net.encoder.ln(x)[:, 0]

    def head(self, x):
        return self.net.heads(self.features(x))

    def forward(self, x):
        return self.net(x)

    def num_tokens(self):
        return (self.net.image_size // self.net.patch_size) ** 2 + 1

    def extra_cost(self, keep_heads=None):
        """MACs/params outside nn.Linear/Conv2d module calls (see module docstring)."""
        T, D = self.num_tokens(), self.net.hidden_dim
        macs = params = 0
        for blk in self.net.encoder.layers:
            macs += T * D * 3 * D + 2 * T * T * D + T * D * D  # qkv, QK^T and AV, out_proj (F.linear)
            params += 3 * D * D + 3 * D + 4 * D               # qkv weight/bias, ln_1 + ln_2
        params += 2 * D + D + T * D                          # final LayerNorm, cls token, position embedding
        return {"macs": int(macs), "params": int(params)}

    def untraced_linears(self):
        """Linear modules whose forward is never called as a module (MACs are in extra_cost instead)."""
        return [b.self_attention.out_proj for b in self.net.encoder.layers]
