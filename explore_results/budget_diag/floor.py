"""Floor analysis of the stored layer-sensitivity curves (KL at keep 0.9 vs deeper keeps)."""
import json, sys, numpy as np
R = sys.argv[1]
runs = ["tv_resnet50_imagenet_seed0", "tv_resnet50_imagenet_seed1", "tv_resnet50_imagenet_seed2",
        "tv_resnet18_imagenet_seed0", "resnet56_cifar10_seed0", "resnet56_cifar100_seed0",
        "resnet18_cifar10_seed0", "vgg16_cifar10_seed0", "vgg16_cifar100_seed0"]
key = "lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c2048"
for run in runs:
    s = json.load(open(f"{R}/{run}/main_flops/suite.json"))
    sens = s["sensitivity"][key]
    L = sorted(sens, key=int)
    k09 = np.array([sens[l]["0.9"] for l in L]); k05 = np.array([sens[l]["0.5"] for l in L])
    k03 = np.array([sens[l]["0.3"] for l in L]); k01 = np.array([sens[l]["0.1"] for l in L])
    # how flat: fraction of KL(0.5) already reached at 0.9
    print(f"{run:28s} nL={len(L):2d} KL0.9 med {np.median(k09):.4f} (min {k09.min():.4f} max {k09.max():.4f}) "
          f"KL0.5 med {np.median(k05):.4f} KL0.1 med {np.median(k01):.4f} | KL0.9/KL0.5 med {np.median(k09/np.maximum(k05,1e-9)):.2f} "
          f"| KL0.9/KL0.1 med {np.median(k09/np.maximum(k01,1e-9)):.2f}")
