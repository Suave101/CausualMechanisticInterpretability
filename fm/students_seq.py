"""Students with the sequential LSQ refit (src/utils/seqlsq.py) for FM-1, built by the unmodified run_suite.

    baselines suite, units budget, --methods causal id --budgets sens --repairs lsq
    --seq_refit all --seq_target stream --seq_bn none (the recommended "+ seq" setting of hpc/make_plans)

gives, per keep target,
    "Causal + LSQ (budget)" + seq  = OURS-SEQ (top causal score per layer, our sensitivity budget, LSQ, seq refit)
    "ID + LSQ (budget)" + seq      = strong control (interpolative decomposition / pivoted QR selection)
We only observe the models: a pass-through wrapper on the suite's slice_model() (called by finish() right after
repair + refit + BN step) deep-copies the masked sub-model and its kept units. FC_MLP has no BN; with --seq_bn none
nothing changes after the refit. The suite's sensitivity profile is reused from the old-pipeline suite.json of the
same teacher (--sens_from), so both "ours" variants get the same per-layer budget input.
"""
import copy
import json
import os

from fm.students import get_teacher

METHODS = {"causal": "ours-seq", "id": "id-seq"}


def build_seq_students(model_name="mlp5", seed=0, targets=(70.0, 50.0, 30.0), sens_from=None,
                       ckpt_dir="/home/suave101/fm/runs/checkpoints/v2", out_dir="/home/suave101/fm/runs/suite_seq"):
    """-> (students, suite_json); students[(name, target)] = (sub_model, global_mask, suite_row)."""
    import experiment_restructuring_suite as S
    from src.utils.structure import mask_from_kept, layer_sizes

    teacher, ckpt = get_teacher(model_name, seed, ckpt_dir)
    sizes = layer_sizes(teacher)
    tag = f"{model_name}_uci_seed{seed}"
    out = os.path.join(out_dir, tag)
    argv = ["--model", model_name, "--dataset", "uci_digits", "--seed", str(seed), "--checkpoint", ckpt,
            "--suite", "baselines", "--budget_metric", "units", "--no_report", "--out_dir", out,
            "--cache_dir", os.path.join(out, "cache"), "--methods", *METHODS, "--budgets", "sens",
            "--repairs", "lsq", "--seq_refit", "all", "--seq_target", "stream", "--seq_bn", "none",
            "--targets", *[str(t) for t in targets]]
    if sens_from:
        argv += ["--sens_from", sens_from]
    args = S.build_parser().parse_args(argv)
    js = os.path.join(out, "suite.json")
    if os.path.exists(js):  # the suite resumes finished rows; we need the models
        os.remove(js)
    captured = []
    orig = S.slice_model

    def slice_model(sub, kept):
        captured.append((copy.deepcopy(sub).cpu().eval(), {l: list(v) for l, v in kept.items()}))
        return orig(sub, kept)

    try:
        S.slice_model = slice_model
        S.seed_all(0)
        S.run_suite(args)
    finally:
        S.slice_model = orig
    rows = [r for r in json.load(open(js))["results"]]
    if len(rows) != len(captured) or len(rows) != len(METHODS) * len(targets):
        raise RuntimeError(f"{len(rows)} suite rows vs {len(captured)} captured models")
    students = {}
    for r, (sub, kept) in zip(rows, captured):
        assert r.get("seq_refit") == ["all", "stream", 1e-3, 2048, "none"], r.get("seq_refit")
        assert r["method"] in METHODS and r["budget"] == "sens" and r["repair"] == "lsq", r
        n_kept = sum(len(kept[l]) for l in range(len(sizes)))
        assert abs(100.0 * n_kept / sum(sizes) - r["pct_kept"]) < 1e-9, (n_kept, r["pct_kept"])
        students[(METHODS[r["method"]], float(r["target"]))] = (sub, mask_from_kept(kept, sizes).cpu(), r)
    return students, js
