"""
Conditioning of the kept MLP units of a pruned ViT/DeiT, per block, for different selectors (review point: why does the
8192-image refit with the head kept hurt the causal-score budgeted rows on DeiT-T/S but help the variance / DVBP rows?)

    python experiments/vit_kept_unit_stats.py --out results/deit_t_imagenet_seed0/vit_flops_keptdiag/kept_stats.json \
        -- <experiment_restructuring_suite.py arguments, e.g. --model deit_t --dataset imagenet --seed 0 --suite vit
            --budget_metric flops --targets 20 30 40 --vit_configs ours actvar_sens dvbp_sens --budget_floor auto
            --budget_min_keep 0.3 --imagenet_calib 8192 --calib_samples 8192 --out_dir ... --sens_from ...>

1. Runs the suite in-process with --dump_kept (no sequential refit; the kept sets do not depend on it), unless the
   kept file already holds rows (resume).
2. Collects the teacher's MLP hidden-unit statistics (mean, covariance over all tokens) on the suite's calibration
   images (--calib_samples, same loader) and, for every (config, target) and block, reports on the kept set K:
     n_kept, kappa      = lambda_max / lambda_min of Sigma_KK (centred covariance),
     kappa_ridge        = the same with the LSQ ridge 1e-3 tr(Sigma_KK)/|K| added (CR / seqlsq convention),
     kappa_M_ridge      = uncentred second moment M_KK = Sigma_KK + mu mu^T with that ridge (the refit's Gram),
     mean_var           = mean token variance diag(Sigma_KK), mean_var_dropped (dropped units), var_frac_kept,
     eff_rank           = exp(entropy of the normalised eigenvalues of Sigma_KK), eff_rank_frac = eff_rank / |K|,
     lambda_min.
Arguments after the first "--" (or any argument this script does not know) go to the suite.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import experiment_restructuring_suite as SU  # noqa: E402
from src.models.registry import build_model  # noqa: E402
from src.utils import CausalRestructuringMethod as CR  # noqa: E402
from src.utils.repro import seed_all  # noqa: E402


def kept_stats(mean, cov, K, ridge=1e-3):
    """Statistics of the kept units K (list of indices) of one layer; cov/mean float64 tensors."""
    K = torch.as_tensor(sorted(K), dtype=torch.long, device=cov.device)
    D = cov.shape[0]
    drop = torch.ones(D, dtype=torch.bool, device=cov.device)
    drop[K] = False
    S = cov[K][:, K]
    ev = torch.linalg.eigvalsh(S).clamp_min(0)
    lam = ridge * float(S.trace()) / max(1, len(K))
    M = S + torch.outer(mean[K], mean[K])
    lamM = ridge * float(M.trace()) / max(1, len(K))
    evM = torch.linalg.eigvalsh(M).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-300)
    H = float(-(p[p > 0] * p[p > 0].log()).sum())
    var = torch.diagonal(cov)
    tiny = 1e-300
    return dict(n_kept=int(len(K)), n_total=int(D),
                kappa=float(ev.max() / max(float(ev.min()), tiny)),
                kappa_ridge=float((ev.max() + lam) / (ev.min() + lam)),
                kappa_M_ridge=float((evM.max() + lamM) / (evM.min() + lamM)),
                lambda_min=float(ev.min()), lambda_max=float(ev.max()),
                mean_var=float(var[K].mean()), mean_var_dropped=float(var[drop].mean()) if drop.any() else None,
                var_frac_kept=float(var[K].sum() / var.sum().clamp_min(tiny)),
                eff_rank=float(np.exp(H)), eff_rank_frac=float(np.exp(H) / max(1, len(K))))


def summarise(per_block):
    keys = ("kappa", "kappa_ridge", "kappa_M_ridge", "mean_var", "var_frac_kept", "eff_rank_frac")
    out = {}
    for k in keys:
        v = np.array([b[k] for b in per_block.values() if b.get(k) is not None], dtype=float)
        if v.size:
            out[k] = dict(median=float(np.median(v)), max=float(v.max()), min=float(v.min()),
                          log10_mean=float(np.mean(np.log10(np.maximum(v, 1e-300)))))
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        own, rest = argv[:i], argv[i + 1:]
    else:
        own, rest = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--kept", default=None, help="kept-set JSON (default: <out>.kept.json)")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated layer indices")
    a, unknown = ap.parse_known_args(own)
    suite_argv = unknown + rest
    kept_path = a.kept or os.path.splitext(a.out)[0] + ".kept.json"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sargs = SU.build_parser().parse_args(suite_argv + ["--dump_kept", kept_path])
    if sargs.seq_refit != "none":
        raise SystemExit("run the diagnostic without --seq_refit (the kept sets do not depend on it)")
    if not (os.path.exists(kept_path) and json.load(open(kept_path))):
        SU.run_suite(sargs)
    kept_all = json.load(open(kept_path))

    # teacher statistics on the suite's calibration images (same loader, same sample count)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(0)
    is_imagenet = sargs.dataset == "imagenet"
    batch_size = sargs.batch_size or (128 if is_imagenet else 32)
    train_loader, *_rest, num_classes, _in_dim, _is_conv = SU.load_data(sargs, batch_size)
    seed_all(sargs.seed)
    model = build_model(sargs.model, num_classes=num_classes, pretrained=not getattr(sargs, "random_teacher", False))
    model = model.to(device).eval()
    n_cal = 128 if sargs.smoke else sargs.calib_samples
    seed_all(0)
    g = getattr(train_loader, "generator", None)
    if g is not None:
        g.manual_seed(g.initial_seed())
    stats = CR.collect_activation_stats(model, train_loader, device, max_samples=n_cal)
    layers = None if a.layers == "all" else {int(x) for x in a.layers.split(",")}
    out = {"model": sargs.model, "seed": sargs.seed, "budget_metric": sargs.budget_metric, "calib_samples": n_cal,
           "suite_argv": suite_argv, "rows": {}}
    for key, kept in kept_all.items():
        per_block = {}
        for l, K in kept.items():
            l = int(l)
            if (layers is not None and l not in layers) or l not in stats or len(K) == 0:
                continue
            mean, cov = stats[l]
            per_block[str(l)] = kept_stats(mean, cov, K)
        out["rows"][key] = {"blocks": per_block, "summary": summarise(per_block)}
        sm = out["rows"][key]["summary"]
        print(f"{key:48s} " + " ".join(f"{k}={v['median']:.3g}" for k, v in sm.items()), flush=True)
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
