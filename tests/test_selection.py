import numpy as np
import pytest
import scipy.linalg
import torch

from src.models.registry import build_model
from src.utils import selection as SEL
from src.utils import CausalRestructuringMethod as CR
from src.utils.structure import get_specs


def _setup(name="resnet56"):
    torch.manual_seed(0)
    m = build_model(name, num_classes=10).eval()
    shape = (64,) if name.startswith("mlp") else (3, 32, 32)
    loader = [(torch.randn(16, *shape), torch.randint(0, 10, (16,))) for _ in range(4)]
    stats = CR.collect_activation_stats(m, loader, torch.device("cpu"), max_samples=64)
    sizes = [s["producer"].weight.shape[0] for s in get_specs(m)]
    ctx = dict(device=torch.device("cpu"), val_loader=loader, act_stats=stats, sizes=sizes, seed=0,
               causal=np.random.default_rng(0).random(sum(sizes)), taylor_samples=32, hrank_samples=8, chip_samples=4)
    return m, ctx, sizes


@pytest.mark.parametrize("method", SEL.SCORE_METHODS)
def test_every_criterion_scores_every_unit(method):
    m, ctx, sizes = _setup("resnet56")
    sc = SEL.compute_scores(method, m, ctx)
    assert sc.shape == (sum(sizes),) and np.all(np.isfinite(sc))
    counts = {l: max(1, n // 3) for l, n in enumerate(sizes)}
    kept = SEL.topk_per_layer(sc, sizes, counts)
    assert all(len(kept[l]) == counts[l] for l in counts)


@pytest.mark.parametrize("method", [m for m in SEL.SCORE_METHODS if m not in SEL.CONV_ONLY])
def test_mlp_criteria(method):
    m, ctx, sizes = _setup("mlp3")
    assert SEL.compute_scores(method, m, ctx).shape == (sum(sizes),)


def test_id_matches_pivoted_qr_on_activations():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 12)) @ rng.standard_normal((12, 12)) + 0.3
    Zt = torch.tensor(Z)
    mean = Zt.mean(0)
    cov = (Zt.T @ Zt) / Zt.shape[0] - torch.outer(mean, mean)
    sc = SEL.id_scores({0: (mean, cov)}, [12])
    _, _, piv = scipy.linalg.qr(Z, pivoting=True, mode="economic")
    assert list(np.argsort(-sc)[:6]) == list(piv[:6])


def test_thinet_and_fpgm_orders():
    m, ctx, sizes = _setup("vgg16")
    th = SEL.thinet_scores(m, ctx["act_stats"], sizes)
    off = 0
    for n in sizes:
        assert sorted(th[off:off + n].tolist()) == list(range(n))
        off += n
    # a duplicated filter sits closer to the others' geometric median than an outlier
    conv = get_specs(m)[0]["producer"]
    with torch.no_grad():
        conv.weight[1] = conv.weight[0]
        conv.weight[2] = 10 * conv.weight[2]
    f = SEL.weight_scores(m, "fpgm")[:sizes[0]]
    assert f[2] == f.max()


def test_taylor_matches_manual_gradient():
    m, ctx, sizes = _setup("mlp3")
    x, y = ctx["val_loader"][0]
    sc = SEL.taylor_scores(m, [(x, y)], torch.device("cpu"), num_samples=16, batch_size=16)
    acts = m.get_layer_activations(x)
    for a in acts:
        a.retain_grad()
    # recompute with explicit activations: dL/dm_c = sum_n a_nc dL/da_nc
    h = x
    outs = []
    for layer in m.layers:
        h = torch.relu(layer(h))
        h.retain_grad()
        outs.append(h)
    loss = torch.nn.functional.cross_entropy(m.fc_out(h), y)
    loss.backward()
    manual = torch.cat([(o * o.grad).sum(0) ** 2 for o in outs]).detach().numpy()
    assert np.allclose(sc, manual, rtol=1e-4, atol=1e-10)
