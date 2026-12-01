import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.registry import build_model
from src.utils.structure import get_specs, count_macs_params
from src.utils import CausalRestructuringMethod as CR


def _model(name, nc=10):
    torch.manual_seed(0)
    m = build_model(name, num_classes=nc).eval()
    # non-trivial BN statistics so masking/ablation differences are visible
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.1, 0.1)
    return m


@pytest.mark.parametrize("name,units,n_layers", [("vgg16", 4224, 13), ("resnet56", 2032, 55)])
def test_unit_counts(name, units, n_layers):
    m = _model(name)
    assert m.get_total_units() == units
    acts = m.get_layer_activations(torch.randn(2, 3, 32, 32))
    assert len(acts) == n_layers
    assert sum(a.shape[1] for a in acts) == units
    assert len(get_specs(m)) == n_layers


def test_standard_sizes():
    r56 = count_macs_params(_model("resnet56"), (3, 32, 32))
    vgg = count_macs_params(_model("vgg16"), (3, 32, 32))
    # published: ResNet-56 0.85M params / 125.5M FLOPs(MACs); CIFAR VGG-16 ~14.7M params / 313M MACs
    assert abs(r56["macs"] / 1e6 - 125.5) < 1.0 and abs(r56["params"] / 1e6 - 0.85) < 0.02
    assert abs(vgg["macs"] / 1e6 - 313.5) < 2.0 and abs(vgg["params"] / 1e6 - 14.73) < 0.1


@pytest.mark.parametrize("name", ["vgg16", "resnet56", "resnet18", "mlp3"])
def test_all_ones_mask_equals_forward(name):
    m = _model(name)
    x = torch.randn(4, 64) if name.startswith("mlp") else torch.randn(4, 3, 32, 32)
    ones = torch.ones(m.get_total_units())
    with torch.no_grad():
        assert torch.allclose(m(x), m.forward_with_mask(x, ones), atol=1e-5)


@pytest.mark.parametrize("name", ["vgg16", "resnet56"])
def test_ablation_equals_mask(name):
    m = _model(name)
    x = torch.randn(3, 3, 32, 32)
    sizes = [a.shape[1] for a in m.get_layer_activations(x)]
    offs = np.cumsum([0] + sizes)
    for l, u in [(0, 3), (1, 0), (len(sizes) - 1, 5), (len(sizes) // 2, 7)]:
        mask = torch.ones(m.get_total_units())
        mask[offs[l] + u] = 0.0
        with torch.no_grad():
            a = m.forward_with_ablation(x, l, u)
            b = m.forward_with_mask(x, mask)
            assert torch.allclose(a, b, atol=1e-5)
            assert not torch.allclose(a, m(x), atol=1e-6)


@pytest.mark.parametrize("name", ["vgg16", "resnet56"])
def test_fast_ablation_scores_match_slow(name):
    m = _model(name)
    x = torch.randn(4, 3, 32, 32)
    layers = [0, 1, 2, len(m.layer_sizes()) - 1]
    fast = m.ablation_scores_fast(x, layers=layers, max_batch=16)
    sizes = m.layer_sizes()
    offs = np.cumsum([0] + sizes)
    with torch.no_grad():
        base = m(x)
        for l in layers:
            for u in range(0, sizes[l], max(1, sizes[l] // 5)):
                slow = 1.0 - F.cosine_similarity(base, m.forward_with_ablation(x, l, u), dim=1).mean().item()
                assert abs(fast[offs[l] + u] - slow) < 1e-5
    assert np.isnan(fast[offs[3]])  # unscored layer


def test_target_layers_and_bns_align():
    for name in ["vgg16", "resnet56"]:
        m = _model(name)
        tl = CR.extract_target_layers(m)
        bns = CR.extract_target_bns(m, tl)
        specs = get_specs(m)
        assert len(tl) == len(specs) + 1 and bns[-1] is None
        for l in m.get_foldable_layers():
            assert tl[l + 1] is specs[l]["consumers"][0]
            assert tl[l].weight.shape[0] == tl[l + 1].weight.shape[1]
        if name == "resnet56":
            assert m.get_foldable_layers() == [1 + 2 * b for b in range(27)]
        else:
            assert m.get_foldable_layers() == list(range(13))
