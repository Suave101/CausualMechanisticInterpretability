import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from src.models.registry import build_model
from src.utils.structure import CostModel
from src.utils import budget as BUD
R = sys.argv[1]; KEY = "lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c2048"
for base in ["resnet56_cifar10", "resnet56_cifar100", "resnet18_cifar10", "vgg16_cifar10", "vgg16_cifar100", "tv_resnet18_imagenet"]:
    mname, ds = base.rsplit("_", 1)
    ncls = 1000 if ds == "imagenet" else (100 if ds == "cifar100" else 10)
    m = build_model(mname, num_classes=ncls) if ds == "imagenet" else build_model(mname, num_classes=ncls, in_dim=64)
    cost = CostModel(m, (3, 224, 224) if ds == "imagenet" else (3, 32, 32)); layers = BUD.prunable_layers(cost, "flops")
    out = []
    for s in range(3):
        f = f"{R}/{base}_seed{s}/main_flops/suite.json"
        if not os.path.exists(f): continue
        st = json.load(open(f)); sens = {int(l): {float(r): v for r, v in c.items()} for l, c in st["sensitivity"][KEY].items()}
        for t in st["config"]["targets"]:
            a = BUD.greedy_counts(cost, "flops", t, sens); b = BUD.greedy_counts(cost, "flops", t, sens, floor="auto")
            d = [abs(a[l] - b[l]) / cost.sizes[l] for l in layers]
            out.append(f"s{s}@{t:g}: mean|dkeep| {np.mean(d):.3f} max {np.max(d):.2f}")
    print(base, "; ".join(out))
