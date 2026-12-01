import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.registry import build_model
from src.utils.structure import CostModel, count_macs_params


@pytest.mark.parametrize("name,units,gmacs,mparams", [("tv_resnet18", 3904, 1.814, 11.69), ("tv_resnet50", 22720, 4.089, 25.56)])
def test_torchvision_wrapper(name, units, gmacs, mparams):
    torch.manual_seed(0)
    m = build_model(name, num_classes=1000, pretrained=False).eval()  # weights=None: no download
    assert m.get_total_units() == units
    c = count_macs_params(m, (3, 224, 224))
    assert abs(c["macs"] / 1e9 - gmacs) < 0.01 and abs(c["params"] / 1e6 - mparams) < 0.05
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref = m.net(x)
        assert torch.allclose(m._forward(x), ref, atol=1e-4)
        assert torch.allclose(m.forward_with_mask(x, torch.ones(units)), ref, atol=1e-4)
        acts = m.get_layer_activations(x)
        assert sum(a.shape[1] for a in acts) == units
    cm = CostModel(m, (3, 224, 224))
    assert sum(not c for c in cm.coupled) == (8 if name == "tv_resnet18" else 32)


def test_fast_scores_match_slow_tv_resnet18():
    torch.manual_seed(0)
    m = build_model("tv_resnet18", num_classes=1000).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
    x = torch.randn(2, 3, 64, 64)
    sizes = m.layer_sizes()
    offs = np.cumsum([0] + sizes)
    layers = [0, 1, 2, 9, len(sizes) - 2]
    fast = m.ablation_scores_fast(x, layers=layers, max_batch=32)
    with torch.no_grad():
        base = m(x)
        for l in layers:
            for u in (0, sizes[l] // 2, sizes[l] - 1):
                slow = 1.0 - F.cosine_similarity(base, m.forward_with_ablation(x, l, u), dim=1).mean().item()
                assert abs(fast[offs[l] + u] - slow) < 1e-5


def test_resnet_imagenet_legacy_name():
    from src.models.resnet_imagenet import ResNetImageNet
    m = ResNetImageNet("resnet18", pretrained=False)
    assert m.get_total_units() == 3904
