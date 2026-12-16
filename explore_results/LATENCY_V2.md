# Latency benchmark v2 (fair teacher vs pruned timing)

Branch `exp/latency-fix`. Bench: `experiments/latency_bench.py`; phases `latency_v2_h200` / `latency_v2_a100`
(`hpc/plans/latency_v2_*.txt`, `hpc/config.sh`). Outputs go to `results/latency/v2_{h200,a100}_<model>_<ds>_seed0.json`.
The v1 phases `latency_h200` / `latency_a100` and their results are left as they were.

## What v1 got wrong and what changed

1. **Unequal forward paths.** v1 timed `teacher(x)` against `sliced.forward_with_mask(x, rmask)`, so the per-layer
   hook and mask multiplies were charged to the pruned models only. In all six `kept.json` files no coupled
   (residual-stream) layer is pruned, so `rmask` is all ones after slicing. The sliced model has already removed
   every pruned unit. v2 (`--timing_path auto`) therefore times `sliced(x)` against `teacher(x)`. If a row prunes
   a coupled layer, it switches to the masked path for both models instead (`teacher_masked` row, all-ones mask).
   Each row records `timing_path`, `rmask_all_ones`, and `max_abs_diff_vs_masked` (0.0 on every smoke row).
2. **Odd widths.** `--pad 1 8` also times each row with sliced widths rounded up to a multiple of 8, adding the
   lowest-index pruned units. These rows are named `'<row> [pad8]'`. They are timing-only: they are not the
   evaluated models and support no accuracy claim.
3. **Too few iterations, plus a compile artifact.** Defaults are now warmup 50, 200 iterations per round, and
   5 interleaved rounds. Each entry reports the median plus `ms_p10` / `ms_p90` over the round medians, the
   iteration-level p10/p90, and `speedup_p10` / `speedup_p90`. The DeiT 60% compile-on slowdown was a dynamo cache
   overflow, not noise. All sliced models share one `forward` code object, and with more than 8 graphs dynamo hits
   `recompile_limit` and silently runs the remaining rows in eager mode. v2 raises the limit and compiles with
   `dynamic=False`.
   The JSON is backward compatible: every v1 key (`ms`, `img_s`, `speedup`, `params`) is kept, and the new
   fields are additions.

## Local smoke (RTX A1000, fp16, b=1, random weights)

Teacher-relative speedup. The v2 brackets are the p10–p90 range over 5 rounds. Raw JSONs are in
`explore_results/latency_v2_smoke_a1000/`.

| model | prune | v1 off | v2 off exact | v2 off pad8 | v1 compile | v2 compile exact | v2 compile pad8 |
|---|---|---|---|---|---|---|---|
| resnet56 | 30% | 0.66 | 0.92 [0.90–0.95] | 0.99 [0.97–1.00] | 0.76 | 0.77 [0.73–0.79] | 0.99 [0.99–1.00] |
| resnet56 | 50% | 0.63 | 0.94 [0.93–0.97] | 1.04 [1.01–1.09] | 0.77 | 0.80 [0.76–0.81] | 1.00 [0.95–1.01] |
| resnet56 | 70% | 0.70 | 0.99 [0.97–1.01] | 1.08 [1.06–1.12] | 0.79 | 0.78 [0.70–0.81] | 0.98 [0.91–0.99] |
| deit_s | 20% | 0.80 | 0.91 [0.69–0.94] | 0.99 [0.96–1.23] | 0.89 | 0.98 [0.98–0.99] | 1.03 [1.01–1.05] |
| deit_s | 30% | 0.79 | 0.96 [0.71–1.04] | 1.00 [0.95–1.24] | 0.93 | 1.02 [1.02–1.03] | 1.10 [1.08–1.10] |
| deit_s | 40% | 0.33 | 0.99 [0.94–1.15] | 0.97 [0.73–1.18] | 1.11 | 1.06 [1.05–1.06] | 1.11 [1.11–1.14] |
| deit_s | 50% | 0.79 | 0.97 [0.96–1.16] | 0.96 [0.74–1.16] | 1.12 | 1.08 [1.05–1.08] | 1.17 [1.13–1.17] |
| deit_s | 60% | 0.80 | 0.97 [0.97–1.16] | 1.04 [0.96–1.29] | **0.42** | 1.12 [1.11–1.14] | 1.19 [1.15–1.21] |

How to read this: at b=1 these models are bound by kernel launches and CPU overhead, because pruning keeps the
depth and the number of kernels the same. Expect about 1.0–1.2× at b=1; any FLOP-proportional gain shows up at
b=256 (cluster only). Under compile, ResNet-56's odd exact widths cost about 20% (0.78×) compared with the padded
widths (about 1.0×). The A1000 is a laptop-class GPU on WSL: eager-mode DeiT rows are bimodal (wide p10–p90), so
read the compile-on columns locally and the cluster runs for the real numbers.

## Cluster commands

The branch is not pushed yet. Push it from the workstation first:

```bash
git -C /mnt/c/users/adoyle2025/CMI-latfix push -u origin exp/latency-fix
```

On the cluster, in `$PROJECT_DIR`:

```bash
cd ~/suave101/CausualMechanisticInterpretability
git status --short                  # must be clean (results/ and logs/ aside)
squeue -u $USER                     # pending array tasks of other phases read this checkout: see risks
git fetch origin
git checkout exp/latency-fix && git pull --ff-only origin exp/latency-fix
ls results/*_seed0/*_lat/kept.json  # the 6 latency_kept outputs must exist (they do locally)
python hpc/check_plans.py latency_v2_h200 latency_v2_a100   # expect: 12 outputs ... 0 errors

# H200 needs the Python header fix (torch.compile/Triton builds a C helper); set it in this same shell
PY="$(uv python dir)/cpython-3.12.14-linux-x86_64-gnu/bin/python3.12"; export CPATH="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"

# dry run first (prints both sbatch lines, submits nothing)
hpc/submit_all.sh --dry-run --phase latency_v2_h200 --phase latency_v2_a100
# submit both together (two independent arrays: h200 partition and gpu1/A100, 6 tasks each, 1 at a time)
hpc/submit_all.sh --phase latency_v2_h200 --phase latency_v2_a100
```

Do **not** add `--phase latency_kept`. The kept.json files already exist, and `DEPENDS_latency_v2_*=latency_kept`
only applies when both are in the same call.

Time limit: same as v1 (01:00:00). v2 does about 17× more timed iterations on twice as many rows. Estimated from
the v1 per-row times, DeiT-B on the A100 needs about 34 min of timing plus compile of 44 graphs, which is close to
or over 1 h. DeiT-S/B on the H200 need about 16 min. To avoid a timeout, prefix the submit with
`TIME_latency_v2_a100=02:00:00 TIME_latency_v2_h200=02:00:00` (config.sh honours environment overrides).

Afterwards: `python hpc/check_plans.py --status latency_v2_h200 latency_v2_a100`.
