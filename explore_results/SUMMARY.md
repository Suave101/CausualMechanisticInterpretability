# Training-free pruning exploration: sequential LSQ refit (branch `explore`)

Status 2026-12-01. CIFAR-10, zero-shot (no fine-tuning), FLOPs budget, reductions 30/50/70 % (FLOPs kept 70/50/30 %).
Accuracy is top-1 on the full 10k CIFAR-10 test set. Every number below comes from a JSON file in this directory.
The default pipeline is unchanged: `--seq_refit` defaults to `none`, and the explore harness is not a paper entry point.

## TL;DR

* **Sequential, error-propagating LSQ refit (`seq=all, tgt=stream, bn=none`) is the variant to use.** It beats the
  paper method on all 4 teachers and all 3 budgets. On ResNet-56 (mean of 3 seeds) it gets 92.79 / 90.77 / 84.07 vs
  89.13 / 81.70 / 62.77, which is **+3.7 / +9.1 / +21.3** points at 30/50/70 %. VGG-16-BN: +1.3 / +2.0 / +3.4.
  ResNet-18: +1.3 / +2.2 / +4.8.
* The greedy and dp allocators are tied within noise (R56 mean: dp 92.92 / 90.95 / 83.94). **Keep greedy**, which is
  simpler and always hits the FLOPs target. dp lands 0.2–0.5 % below the FLOPs target on R56 and 0.5 % above it on VGG.
* **The causal score still matters, but only compared with random or uniform:**
  * Random selection under the same budget and refit loses −1.2 / −2.2 / −5.7 (R56 mean). It loses less on VGG and
    ResNet-18.
  * Dropping the sensitivity budget (top-score uniform + seq) loses −0.3 / −1.3 / −3.5 on R56 and up to −3.8 on VGG.
  * **ID (a training-free importance score) under the same budget and refit is as good as the causal score.** It is
    slightly worse on R56 (−0.2 / −0.6 / −1.3 mean) and equal or slightly better on VGG (+0.2 / 0.0 / +0.1) and
    ResNet-18 (+0.1 / +0.1 / +0.7).
  * So the paper's contribution after this change is the **budget plus the refit**. The selection score is second
    order. Report ID + seq as a strong control.

## Audit (task 1)

**Data use (`experiments/explore_fast.py`, `src/utils/seqlsq.py`, suite `--seq_refit`):**

* `get_dataset` (`src/utils/DataLoader.py`) splits CIFAR-10 *train* 80/20 using a stratified split with seed 42.
  * `train_loader` gets the 40k training part (augmented).
  * `val_loader` gets the 10k held-out part (not augmented).
  * `test_loader` is the official 10k test set.
* **Calibration and refit use only training images.**
  * In explore_fast, `cal_x` is materialised from `train_loader`. LSQ activation statistics use `cal_x[:2048]`. The
    sequential refit uses `cal_x[:ncal]` (default 2048, the same images). The sensitivity profile also uses `cal_x`
    with its labels.
  * In the suite, `get_seq_x()` reads `train_loader`.
* **Validation images are used for scores and BN recalibration only.** Causal and KL scores and fingerprints use
  `val_x[:256]`. BN recalibration uses `val_x` (1600 images). With `bn=none` (the recommended setting) BN
  recalibration is a no-op.
* **Test images are used only for evaluation.** They appear only in teacher accuracy, `evaluate()` and the suite's
  `finish()`, all on the full 10k set.
* **No test leakage.** Nothing fitted, selected, budgeted or calibrated touches `test_x` or `test_loader`.
* One caveat: the calibration images are drawn through the training augmentation (random crop and flip). That is
  legitimate, but the refit statistics depend on the augmentation RNG.

**What the settings mean.**

* **`seq=all`**: every conv/linear from the first pruned layer to the end is re-solved front to back, and the
  classifier is re-solved too. Each layer is a ridge least-squares problem:
  `min_W Σ ||W x^S + c − y^T||² + λ||W||²`.
  * `x^S` are the layer's input patches in the **pruned student built so far**. This is a masked forward through the
    already-refit earlier layers, so upstream error is propagated and compensated.
  * `y^T` is the **teacher's** pre-BN output of the same module.
  * The intercept `c` goes into the following BN `running_mean`, or into the bias for the classifier. This keeps the
    teacher's BN statistics valid, which is why `bn=none` is best and recalibration *hurts* (screen1: bn=full −1.6 /
    −2.5 / −5.4).
  * `seq=cons` refits only the consumers of pruned layers plus the classifier.
* **`tgt=stream`**: for residual-stream producers (block `conv2`), the target also absorbs the drift of the block's
  shortcut input, `y^T + (shortcut(x^T) − shortcut(x^S)) / (γ/√(var+ε))`. The block output
  `bn2(conv2) + shortcut` then matches the teacher's, even though the student's residual stream has drifted.
  * Non-residual layers (and all of VGG) are unaffected.
  * `tgt=local` matches only the conv output.
  * On R56 s0, stream beats local by +0.4 / +1.4 / +5.1 (screen1).

**Suite path reproduces explore_fast.** File: `explore_results/suite_seq_r56_s0/suite.json`. Command:
`experiment_restructuring_suite.py --model resnet56 --seed 0 --suite main --budget_metric flops --seq_refit all --seq_target stream --seq_bn none`.
The paper sensitivity profile was reused from the cache. Only the first config (ours, s=1) was run, then the suite was
stopped.

| R56 s0 | 30 % | 50 % | 70 % |
|---|---|---|---|
| suite, physically sliced | 92.50 | 89.70 | 83.73 |
| explore_fast, masked (screen1) | 92.56 | 89.81 | 83.53 |
| difference | −0.06 | −0.11 | +0.20 |
| FLOPs kept (both) | 69.9 | 49.9 | 30.0 |
| max abs logit diff, sliced vs masked | 0.003 | 0.006 | 0.008 |

* All differences are within 0.3 points, and FLOPs are identical.
* Slicing is exact up to fp32 noise; 20/25/27 layers are physically sliced.
* The remaining ±0.2 is attributed to different random augmentation draws for the 2048 calibration images (the suite
  reads its own pass of `train_loader`). This was not isolated further.

**Fixes made during the audit:**

* `c840ffe`: `seqlsq._block_of` and the head lookup were ResNet-56/VGG-only. On **ResNet-18**, `tgt=stream` silently
  fell back to local, and the `.linear` classifier was never refit. Both are now found generically, with a new unit
  test; 4/4 `tests/test_seqlsq.py` tests pass. **ResNet-56 and VGG are not affected**, so the earlier screens remain
  valid.
* `7514282`: explore_fast passed no labels to the sensitivity profiler. A *fresh* profile crashed; the screens never
  hit this because they reused the suite's profile. Also added `--score_batch` and `--mem_frac` to stay under the
  GPU share.

## Confirmation (task 2)

All runs use the same seq refit (`seq=all, tgt=stream, bn=none`, ridge 1e-3, 2048 calibration images).

* "budget" is the paper's KL sensitivity budget with the greedy allocator, unless the row says otherwise.
* The paper method is `sel=causal` with per-layer LSQ and BN recalibration on the full 1600 images.
* For the new teachers, sensitivity profiles were computed in memory by explore_fast with the same function and
  settings as the suite.

### ResNet-56: mean over seeds 0, 1, 2

Sources: s0 from `r56_s0_screen1.json` and `r56_s0_screen2.json`; s1 and s2 from `confirm_resnet56_s{1,2}.json`.
Teacher accuracy is 93.91 / 94.07 / 93.68.

| variant | 30 % | 50 % | 70 % | per-seed 70 % |
|---|---|---|---|---|
| Paper (causal + LSQ + budget, BN full) | 89.13 | 81.70 | 62.77 | 59.33 / 61.98 / 66.99 |
| **Seq-LSQ, causal, greedy** | **92.79** | 90.77 | **84.07** | 83.53 / 83.57 / 85.11 |
| Seq-LSQ, causal, dp | **92.92** | **90.95** | 83.94 | 82.87 / 83.97 / 84.99 |
| Top-score uniform + seq | 92.45 | 89.49 | 80.53 | 80.53 / 80.58 / 80.48 |
| ID + budget + seq | 92.58 | 90.18 | 82.79 | 81.91 / 82.67 / 83.79 |
| Random + budget + seq | 91.61 | 88.53 | 78.33 | 76.35 / 78.18 / 80.47 |

For reference, the paper's own HPC suite on R56 s0 gives 89.53 / 79.63 / 59.44
(`CMI-exp/results/resnet56_cifar10_seed0/main_flops/suite.json`), consistent with the explore "Paper" row
89.61 / 79.55 / 59.33.

### VGG-16-BN s0: `confirm_vgg16_s0.json` (teacher 93.43)

| variant | 30 % | 50 % | 70 % | FLOPs kept |
|---|---|---|---|---|
| Paper | 91.83 | 90.70 | 87.07 | 70.0/49.9/30.0 |
| **Seq-LSQ greedy** | 93.15 | 92.69 | 90.48 | 70.0/49.9/30.0 |
| Seq-LSQ dp | 93.24 | 92.82 | 90.01 | 70.5/50.4/30.5 (over target) |
| Top-score uniform + seq | 92.37 | 90.60 | 86.65 | 70.2/49.9/30.0 |
| ID + budget + seq | 93.39 | 92.71 | 90.58 | 70.0/49.9/30.0 |
| Random + budget + seq | 92.80 | 91.37 | 88.33 | 70.0/49.9/30.0 |

### ResNet-18 s0: `confirm_resnet18_s0.json` (teacher 94.89; only the 8 block-internal conv1 layers are prunable)

| variant | 30 % | 50 % | 70 % | FLOPs kept |
|---|---|---|---|---|
| Paper | 93.25 | 91.68 | 86.41 | 69.9/50.0/30.0 |
| **Seq-LSQ greedy** | 94.52 | 93.87 | 91.17 | 69.9/50.0/30.0 |
| Seq-LSQ dp | 94.53 | 93.68 | 91.22 | 69.5/49.6/29.5 |
| Top-score uniform + seq | 94.27 | 93.38 | 89.81 | 70.2/50.2/30.2 |
| ID + budget + seq | 94.58 | 93.95 | 91.84 | 69.9/50.0/30.0 |
| Random + budget + seq | 94.37 | 93.42 | 90.21 | 69.9/50.0/30.0 |

The per-seed tables, with wall time per run, can be regenerated with
`python experiments/explore_tables.py explore_results/confirm_*.json`.

## R56 s0 single-factor screens on top of seq (`r56_s0_screen1.json`, `r56_s0_screen2.json`)

| change vs seq=all, tgt=stream, bn=none (92.56 / 89.81 / 83.53) | 30 / 50 / 70 % | verdict |
|---|---|---|
| seq=cons (consumers only), tgt=local | 91.66 / 85.39 / 65.48 | much worse |
| seq=all, tgt=local | 92.19 / 88.41 / 78.43 | stream matters on ResNet |
| bn=full / bn=mean | 90.98 / 87.27 / 78.16 ; 92.14 / 89.28 / 77.87 | BN recal hurts after the refit |
| alloc=dp | 92.75 / 90.46 / 82.87 | tie (see 3-seed mean) |
| budget=uniform | 92.31 / 88.85 / 80.53 | budget helps, most at 70 % |
| ncal=8192 | 92.61 / 89.85 / 83.77 | +0.05–0.2 for about 4× the time; not worth it |
| sridge 1e-2 / 1e-4 | 92.48 / 89.81 / 83.37 ; 92.57 / 89.85 / 83.55 | insensitive |
| sel=kl | 92.00 / 89.55 / 81.76 | worse than cos |
| sel=thinet | 92.41 / 89.45 / 82.60 | slightly worse |
| sel=hybrid0.5 (causal + ID rank) | 92.42 / 89.45 / 83.19 | no gain |
| sel=id / id+uniform | 92.33 / 89.14 / 81.91 ; 92.26 / 88.74 / 79.01 | see 3-seed table |
| sel=random | 91.37 / 87.23 / 76.35 | clearly worse |

## Cost

* **Extra calibration data: none.** The refit reuses the same 2048 training images already used for the LSQ
  activation statistics (`ncal=2048`, suite `--seq_samples 2048`). No labels are used by the refit. The only extra
  cost is forward passes.
* **Wall time per pruned model** (RTX A1000 8 GB, shared with a running queue job, so times are noisy and include
  contention):

  | model | refit time per pruned model | paper repair + BN recal + eval |
  |---|---|---|
  | R56 | about 42–45 s in the suite (`timings.repair`); 44–90 s in explore_fast | about 3 s |
  | VGG-16 | about 30 s | |
  | R18 | about 70–100 s | |

* Runs with long times (150–290 s) coincide with queue-job contention and are not intrinsic.
* The sensitivity profile is unchanged and is shared with the paper method.

## Recommended defaults for the HPC plan

* Add **`--seq_refit all --seq_target stream --seq_bn none --seq_ridge 1e-3 --seq_samples 2048`** for "ours".
  * Keep `--allocator greedy`, `--budget_objective kl`, and causal (cos) selection with s=1.
  * Keep `--seq_refit none` as the default so existing paper rows and resume checks are unchanged. A seq run records
    `seq_refit` in `run_config`, so it needs its own `--out_dir`.
* Run the **controls under the same refit**: random, top-score uniform, and ID (plus the baselines suite methods)
  with `--seq_refit all`. Otherwise the comparison credits the refit to the selection score.
* For "beat SOTA" claims, compare against published *training-free* numbers at equal FLOPs. Fine-tuned SOTA rows
  are not comparable to these zero-shot numbers.

## Caveats and uncertainties

* VGG-16 and ResNet-18 are **one seed each**. Their causal-vs-ID differences (≤0.7) are within the seed-to-seed
  spread seen on R56 (up to about 1.5 at 70 %).
* The causal > ID claim on R56 is small (0.2–1.3) and comes from 3 seeds. Do not over-claim it.
* explore_fast evaluates the **masked** model. Only R56 s0 was cross-checked against the sliced suite path (±0.2).
  VGG and R18 were not re-run through the suite here. The suite's slice check (`slice_err`) applies when they are.
* ResNet-18 results use the fixed `seqlsq` (`c840ffe`). Before that fix, R18 would have run with local targets and
  no head refit.
* The confirm-run sensitivity profiles were computed by explore_fast rather than taken from suite.json. They use the
  same function and data source, but the augmentation draws may differ, so budgets can differ slightly from a suite
  run.
* Wall times are contaminated by the concurrent queue job.
