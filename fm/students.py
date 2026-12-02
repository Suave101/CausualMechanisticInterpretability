"""Teacher + restructured students for FM-1, produced by the repo's own pipeline.

* Teacher: experiments/experiment_mlp_suite.train_mlp_teacher (paper recipe: Adam 1e-3, batch 32,
  30 epochs), trained only if the checkpoint is missing.
* Students: experiments/experiment_restructuring_suite.run_suite (main suite, units budget) is run
  unchanged; we only *observe* the models it builds:
    - "Causal + LSQ + budget (s=1)" (the paper method, OURS) via a pass-through wrapper on
      CausalRestructuringMethod.perform_causal_restructuring (captures sub-model + kept units);
    - "DeepAbstract" via a pass-through wrapper on DeepAbstractBaseline.recalibrate_batchnorm, which
      run_deepabstract_baseline calls once with the finished abstraction and its mask.
  The suite's other rows are disabled for speed by narrowing CONFIGS/CONTROLS in memory (the suite
  file is not edited). The suite.json it writes (zero-shot acc/agreement) goes next to the cache.
No BatchNorm exists in FC_MLP, so BN recalibration is a no-op and the captured models are the
deployed students.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

OURS = "Causal + LSQ + budget (s=1)"


def get_teacher(model_name="mlp5", seed=0, ckpt_dir="/home/suave101/fm/runs/checkpoints/v2", epochs=30):
    from src.models.registry import build_model, default_checkpoint
    import experiment_mlp_suite as mlp_suite
    ckpt = default_checkpoint(model_name, "uci", seed, root=ckpt_dir)
    if not os.path.exists(ckpt):
        mlp_suite.train_mlp_teacher(model_name, seed, ckpt, epochs=epochs)
    model = build_model(model_name, num_classes=10, in_dim=64)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval(), ckpt


def build_students(model_name="mlp5", seed=0, targets=(90.0, 70.0, 50.0, 30.0),
                   ckpt_dir="/home/suave101/fm/runs/checkpoints/v2", out_dir="/home/suave101/fm/runs/suite"):
    """-> (teacher, ckpt, students, suite_json); students[(method, target)] = (sub_model, global_mask)."""
    import experiment_restructuring_suite as S
    import src.utils.CausalRestructuringMethod as CR
    import src.utils.DeepAbstractBaseline as DAB
    from src.utils.structure import kept_by_layer, mask_from_kept, layer_sizes

    teacher, ckpt = get_teacher(model_name, seed, ckpt_dir)
    captured = {"ours": [], "da": []}
    orig_pcr, orig_rbn = CR.perform_causal_restructuring, DAB.recalibrate_batchnorm
    orig_configs, orig_controls = S.CONFIGS, S.CONTROLS

    def pcr(*a, **kw):
        out = orig_pcr(*a, **kw)
        captured["ours"].append((kw, out))
        return out

    def rbn(model, val_loader, mask_vector, device, num_batches=50):
        captured["da"].append((model, mask_vector.detach().clone()))
        return orig_rbn(model, val_loader, mask_vector, device, num_batches=num_batches)

    tag = f"{model_name}_uci_seed{seed}"
    out = os.path.join(out_dir, tag)
    args = S.build_parser().parse_args([
        "--model", model_name, "--dataset", "uci_digits", "--seed", str(seed), "--checkpoint", ckpt,
        "--suite", "main", "--budget_metric", "units", "--no_report", "--out_dir", out,
        "--cache_dir", os.path.join(out, "cache"), "--targets", *[str(t) for t in targets]])
    if os.path.exists(os.path.join(out, "suite.json")):  # the suite resumes finished rows; we need the models
        os.remove(os.path.join(out, "suite.json"))
    try:
        CR.perform_causal_restructuring, DAB.recalibrate_batchnorm = pcr, rbn
        S.CONFIGS = [c for c in orig_configs if c[0] == OURS]
        S.CONTROLS = []
        S.seed_all(0)
        S.run_suite(args)
    finally:
        CR.perform_causal_restructuring, DAB.recalibrate_batchnorm = orig_pcr, orig_rbn
        S.CONFIGS, S.CONTROLS = orig_configs, orig_controls
    if len(captured["ours"]) != len(targets) or len(captured["da"]) != len(targets):
        raise RuntimeError(f"captured {len(captured['ours'])} ours / {len(captured['da'])} DA students for "
                           f"{len(targets)} targets")
    sizes = layer_sizes(teacher)
    students = {}
    for t, (kw, res) in zip(targets, captured["ours"]):
        assert abs(kw["top_n_pct"] - t) < 1e-9 and kw["fold_mode"] == "lsq", kw.get("top_n_pct")
        sub, kept_units = res[0], res[1]
        mask = mask_from_kept(kept_by_layer(kept_units, kw["unit_map"], len(sizes)), sizes)
        students[("ours", t)] = (sub.cpu().eval(), mask.cpu())
    for t, (sub, mask) in zip(targets, captured["da"]):
        students[("deepabstract", t)] = (sub.cpu().eval(), mask.cpu())
    return teacher, ckpt, students, os.path.join(out, "suite.json")
