# Calibration-size sweep (E-calib): plan, not submitted

Branch `exp/calib-sweep` (from `f1319b0`, origin/explore at the time; `campaign-w2` = `d87732b`). Nothing here has touched
the cluster. **Goal:** one figure per model with 3 panels (one per pruning budget). x = total calibration images N (log
scale), y = zero-shot top-1 (mean ± std over calibration seeds 0-2), lines for ours, ours + refit and one strong
baseline, and a dashed teacher line.

## Design

**One total budget N.** `--calib_total N` caps every calibration consumer at min(its default, N): causal-score images
(256), LSQ / activation statistics (`--calib_samples`; ViT 8192), the profile's BN re-estimation and KL images, the
final BN re-estimation (50 batches), the sequential refit (`--seq_samples` 2048), and the side scores (Taylor, HRank,
CHIP, DeepAbstract). The evaluation set never changes: CIFAR test 10k, ImageNet val 50k.

**Nested subsets.** The image set for N is the first N images of one fixed permutation per seed. Each component also
takes the first k images of that set, so every component's images are nested across N as well.
- The current selection is **not nested.** ImageNet uses a sorted `rng.choice` over a pool whose size grows with the
  request (4 × `--imagenet_calib`). Sorted choices of 256 and 512 are not subsets of each other, and the pool itself
  changes. `tests/test_calibsize.py::test_original_selection_is_not_nested` shows this. On CIFAR, LSQ and the refit
  read a shuffled 40k loader, and the order depends on the loader's history.
- The new option is opt-in. `get_imagenet(..., nested=True)` and `wds_datasets(..., nested=True)` return
  `permutation(pool)[:cap]` in permutation order, with the pool fixed by the cap (`--imagenet_calib`), and the suite
  takes the first N. On CIFAR, `nested_calib_loaders` takes the first N of seeded permutations of the augmented
  training split (stream `[seed, 0]`) and of the held-out validation split (stream `[seed, 1]`), unshuffled.
  Augmentation still comes from the reseeded global RNG. The default (`nested=False`) runs the original code
  unchanged.
- `--calib_seed` sets the permutation seed (default `--seed`). On ImageNet `--seed` is the calibration seed, as
  before. On CIFAR the plans use teacher seed = calibration seed = s, so the std combines teacher and subset variance,
  as in the paper's CIFAR tables. For a fixed teacher, set `--seed 0 --calib_seed s`.

**Saturation, and cells that are not run.** Above a family's saturation point every consumer already uses its default
image count, so larger N gives identical results by construction. Those cells are skipped, and the plot extends the
last point with a dotted line up to 8192.

| family | largest default consumer | N run |
|---|---|---|
| DeiT-T/S/B, ViT-B/16 | LSQ / activation stats / DVBP: 8192 (pool `--imagenet_calib 8192`) | 256 … 8192 (6) |
| ResNet-50 | final BN re-estimation: 50 × 128 ≥ the whole 4096-image pool | 256 … 4096 (5) |
| ResNet-56 / CIFAR-10 | LSQ, rtrain2048 re-estimation, refit: 2048 (val pool: BN 1600, KL `val[320:832]`) | 256 … 2048 (4) |

**ImageNet cap.** Every cluster log (`logs/cmi_*.out`, 444 ImageNet task headers) reads
`/shared/datasets/imagenet-1k/shards` with `train_shards_total: 147` (the full train set), and the largest calibration
draw any run made is `calib_images: 8192` (4 shards indexed). The ViT sweep therefore stops at 8192, which is also the
paper's ViT protocol (DVBP's 8192). No cluster run has drawn more than that. A larger N is not limited by the data, but
it is above every ViT default, so it would be saturated anyway.
On CIFAR, N = 16384 would be possible for the training pool but not for the 10k validation pool. It would also be
saturated (> 2048), so it is not run.

**Budgets.**
- ViT: MLP ratio 30/40/60 %, the 2nd, 3rd and 5th columns of `tab:vit-mlp`. 20 % is near saturation: every method is
  within about 1-2 points of the teacher, so it can't show a calibration effect. 50 % and 60 % behave alike, and 60 %
  is the stress case where the methods separate most (DVBP's denoising matters there, and the std is largest).
- ResNet-50: 44/54/63 %.
- CIFAR: 30/50/70 %.

**Methods per cell.** Each uses the paper's default for its family (§Default procedure):
- ViT: ours = causal top-score + LSQ + unified profiler (`--profile_ref bnrecal`) + min keep 0.3, without the refit,
  and the same with refit₂₀₄₈ (stream target, classifier refit). Baseline: DVBP + OB²C (global), the paper's ViT
  baseline, run in the same process as ours.
- ResNet-50: ours with pbn, ± refit. Baseline: **ThiNet + LSQ (budget)** on the same profile. ThiNet is the strongest
  rule on ResNet-50 (`tab:r50sel`: best at 63 % without the refit, at 44/54 % with it) and on CIFAR-100. It also
  *consumes calibration images* (activation statistics). L1 and FPGM select without data, so they would only measure
  the effect on the profile and LSQ. Using the same profile keeps the comparison a selection-rule comparison, as in
  `tab:r50sel`.
- ResNet-56 / CIFAR-10: ours with pbn + rtrain2048 (the CIFAR default), ± refit, and ThiNet + LSQ (budget).

## Cache-key audit (critical)

Before this change:

| cache / key | contents | N | subset seed |
|---|---|---|---|
| causal scores `cache/{cache_id}_p{n}[_int]_causal_cache_fp32.pt` | `cache_id = {model}_{ds}_seed{s}_{ckpt}` | only via `p{n}` | ImageNet yes (seed); CIFAR no (loader seed fixed at 0) |
| side scores `{cache_id}_{method}_{n}_c{calib}_scores.npy` | cache_id + counts | via counts | same as above |
| DeepAbstract activations `{cache_id}_n{n}_…pt` | cache_id | via n | same |
| profile key `{fold}_s…_p{n}_c{n}[_refbnrecal][_rc…]` (and `--sens_from`) | counts | partly | no |
| `run_config` (resume check) | counts, seed, imagenet_calib | partly | no |

With nested subsets, the same counts can mean different image sets. For example, p256 at N=512 vs N=1024 uses the same
images, but p256 in nested mode vs the default subset does not, so stale reuse was possible.

The fix: `calib_tag()` = `_ct{N}cs{seed}[ic{pool}]` is appended to `cache_id`, so it reaches every disk cache, and to
the profile key. `run_config["calib_total"] = {n, seed, imagenet_calib, nested}`, which also gates `--sens_from`. The
tag is **empty when `--calib_total` is 0**, so every default key is unchanged.
- Tests: `test_suite_keys_separate_n_and_seed` (4 cache files and 4 profile keys for default / N=64 / N=96 / seed 1;
  resume with another N is refused; `--sens_from` of another N or of a default run is ignored; same-N reuse works) and
  `test_flags_default_off_and_tag_empty`.
- **Proof of unchanged defaults.** The same 4 default smoke configs (R56 pbn rtrain, + seq with `--sens_from`, ThiNet
  baselines, DeiT-T vit pbn min keep 0.3 with DVBP) were run from a `git archive f1319b0` export and from this branch.
  Cache file names, `run_config`, profile keys, profiles and every result row are **identical** (`ALL EQUAL`, e.g.
  key `lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c128_refbnrecal_rctrain128`). All pre-existing plan files and
  `experiments/jobs_plan_local.tsv` regenerate byte-identically. No existing result semantics changed.
- Pre-existing gap, not fixed because fixing it would change default keys: in default mode, `imagenet_calib` is not in
  `cache_id` or in the `--sens_from` check. Two runs of the same model and seed with different `--imagenet_calib`
  could share causal scores. No existing plan does this (ResNet-50 always uses 4096, ViTs always 8192). In nested mode
  the pool is in the tag.
- Aggregator: `aggregate_results.py` now tags every row of a `--calib_total` run with ` [calib:N]` and treats it as a
  variant. Without this, sweep rows such as DVBP global at N=256 would sort before `vit_mlp/` and replace the paper's
  rows in `summary.json`.

## Phases (`hpc/make_plans.py`, `hpc/config.sh`)

Out_dirs: `results/<model>_<ds>_seed<s>/calibsize/<name>_n<N>`. Each `_dep` / `_seq` phase waits (afterok) for its
parent and reuses that run's profile for the same N and seed via `--sens_from`. The refit and the rule never enter the
profile key.

| phase | lines | content | partition | limit | % | waits for |
|---|---|---|---|---|---|---|
| `calibsize_vit` | 72 | 4 ViTs × 6 N × 3 seeds: ours + DVBP (global), no refit | h200 (stage localscratch) | 4 h | 12 | – |
| `calibsize_vit_seq` | 72 | same cells: ours + refit₂₀₄₈ | h200 | 2 h | 12 | `calibsize_vit` |
| `calibsize_r50` | 15 | 5 N × 3 seeds: ours (pbn) | h200 | 2 h | 8 | – |
| `calibsize_r50_dep` | 30 | ours + refit; ThiNet + LSQ (budget) | h200 | 2 h | 8 | `calibsize_r50` |
| `calibsize_cifar` | 12 | R56 C10, 4 N × 3 seeds: ours (pbn rtrain2048) | gpu1 | 1 h | 8 | – |
| `calibsize_cifar_dep` | 24 | ours + refit; ThiNet + LSQ (budget) | gpu1 | 1 h | 8 | `calibsize_cifar` |
| **total** | **225** | | h200 189, gpu1 36 | | | |

`check_plans.py` on the 6 phases: 225 outputs, 126 `--sens_from` (all produced by these phases), **0 errors, 0
warnings**. Over all 45 phases: 1252 outputs, all unique, 0 errors. `submit_all.sh --dry-run` prints the 6 sbatch lines
with `--dependency=afterok:` for the dependent phases.

## GPU-hours (A100-PCIe-equivalent; H200 should not be slower)

Bases: measured task wall-clock from `logs/cmi_*.out` (header to `exit code 0`) and per-stage medians from
`explore_results/timing_table.json`. A cell with N ≤ default never does more work than the default run: N only
shrinks statistics and refit passes, and the 50k evaluations dominate. The measured default runs are therefore upper
bounds. One thing is new: the per-N cache keys mean **every `calibsize_vit` / `calibsize_r50` / `calibsize_cifar` line
recomputes causal scores**, whereas the measured profilefix runs had them cached.

| phase | per-line basis | arithmetic | GPU-h |
|---|---|---|---|
| `calibsize_vit` | profilefix `vit_mlp_pbn_min03` (5 ours rows, profile computed): DeiT-B 0.239, DeiT-S 0.098 h; ViT-B/16 := DeiT-B, DeiT-T := DeiT-S; × 6/5 for the 6 rows (ours + DVBP × 3 targets); + causal p256 from timing_table (DeiT-B 2262 s = 0.63 h, DeiT-S 447 s = 0.12, DeiT-T 112 s = 0.03, ViT-B := DeiT-B) | 18 × [(0.12+0.03) + (0.12+0.12) + (0.29+0.63) + (0.29+0.63)] = 18 × 2.23 | **40.1** |
| `calibsize_vit_seq` | profilefix `vit_mlp_seq_pbn_min03` (5 rows): DeiT-B 0.292, DeiT-S 0.115 h (not scaled down to 3 rows; causal from cache) | 18 × (0.115 + 0.115 + 0.29 + 0.29) = 18 × 0.81 | **14.6** |
| `calibsize_r50` | profilefix `main_flops_pbn` 0.194 h + causal p256 105 s (0.03 h) | 15 × 0.22 | **3.3** |
| `calibsize_r50_dep` | profilefix `main_flops_seq_pbn` 0.207 h; ThiNet: rules_pbn 0.294 h / 13 rules, rounded up to 0.05 h incl. startup | 15 × 0.21 + 15 × 0.05 | **3.9** |
| `calibsize_cifar` | pbn_recal_variants `main_flops_pbn_rtrain2048` R56 C10 0.068 h | 12 × 0.068 | **0.8** |
| `calibsize_cifar_dep` | `main_flops_seq_pbn_rtrain2048` 0.015 h; ThiNet ≤ rules_pbn_cifar 13-rule line 0.037 h | 12 × 0.015 + 12 × 0.037 | **0.6** |
| **total** | | h200 61.9, gpu1 1.4 | **≈ 63** |

Wall-clock: about 190 h200 tasks at 12 in parallel take ≈ 5-6 h; the CIFAR phases take < 1 h.
Limits leave ≥ 4× headroom on the measured bases. The DeiT-B/ViT-B no-refit lines are the tightest, at ≈ 0.9 h against
4 h.
Possible saving, **not applied** because the brief forbids cross-N reuse: for N ≥ 256 the causal-score images are
identical (the first 256 of the same permutation). Keying the causal cache on min(256, N) instead of N would skip 5 of
the 6 causal computations per (model, seed): 3 seeds × 5 × (0.63 + 0.63 + 0.12 + 0.03) ≈ 21 GPU-h.

## Local checks (RTX A1000, `/home/suave101/anaconda3/bin/python`)

- `pytest tests`: **181 passed, 5 skipped, 0 failed** (11 new in `tests/test_calibsize.py`).
- Real-data smoke test: ResNet-56 / CIFAR-10, the real seed-0 teacher (93.91 %), target 50 %, pbn + rtrain2048, using
  the plan's flags:

  | N | ours | ours + refit | ThiNet + LSQ (budget) | wall-clock |
  |---|---|---|---|---|
  | 256 | 81.57 | 89.81 | 78.29 | 115 s / 37 s / 24 s |
  | 512 | 81.38 | 89.67 | 79.81 | similar |

  The refit and ThiNet runs reused the profile of the same N (`--sens_from: reused 27 layer profiles`). The profile
  key was `..._p256_c256_refbnrecal_rctrain256_ct256cs0`, and the causal cache
  `resnet56_cifar10_seed0_fa48534f7ef3_ct256cs0_p256_int_causal_cache_fp32.pt`. For reference, the paper's
  N = 2048-equivalent headline at 50 % is 90.1 with the refit. The numbers are single-seed and only show that the
  pipeline runs.
- Not exercised locally: the ImageNet / ViT paths on real data (no ImageNet here; the nested wds selection is
  unit-tested on synthetic tar shards, and DeiT-T ran on synthetic ImageNet in the default-equality proof), and
  `submit_all.sh` beyond `--dry-run`.

## Submit (AI.Panther login node; after the branch is pushed, which this task did not do)

Running jobs read code from `$PROJECT_DIR` at start-up. Do **not** switch the main checkout's branch while campaign
arrays are queued or running. Pick one of these:
(a) once nothing else is queued, merge `exp/calib-sweep` into `explore` (defaults are unchanged) and submit from the
main checkout; or
(b) use a second checkout: `git worktree add ~/suave101/CMI-calib exp/calib-sweep`, link `.venv` and `checkpoints`
from the main checkout, and set `PROJECT_DIR`. Results then land in that worktree.

```bash
cd ~/suave101/CausualMechanisticInterpretability          # or the worktree of option (b), with PROJECT_DIR=$PWD
git fetch origin && git checkout exp/calib-sweep && git pull --ff-only      # option (a): merge into explore instead
test -z "$(git status --porcelain --untracked-files=no -- . ':(exclude)results' ':(exclude)logs')"
CAL="calibsize_vit calibsize_vit_seq calibsize_r50 calibsize_r50_dep calibsize_cifar calibsize_cifar_dep"
.venv/bin/python hpc/check_plans.py $CAL > logs/check_plans_calib.txt && tail -1 logs/check_plans_calib.txt   # 0 errors
# dry runs first
hpc/submit_all.sh --dry-run --phase calibsize_cifar --phase calibsize_cifar_dep
hpc/submit_all.sh --dry-run --phase calibsize_r50 --phase calibsize_r50_dep
hpc/submit_all.sh --dry-run --phase calibsize_vit --phase calibsize_vit_seq
# then (each call wires its own afterok chain; the three groups are independent)
hpc/submit_all.sh --phase calibsize_cifar --phase calibsize_cifar_dep        # gpu1 12 + 24
hpc/submit_all.sh --phase calibsize_r50 --phase calibsize_r50_dep            # h200 15 + 30
hpc/submit_all.sh --phase calibsize_vit --phase calibsize_vit_seq            # h200 72 + 72
.venv/bin/python hpc/check_plans.py --status $CAL                           # afterwards
```

If a parent task fails, its `_dep` / `_seq` array is held (afterok). Rerun the failed line with
`--phase <p> --lines <ids>` and resubmit the dependent phase with `--after <jobid>`. A dependent line whose source is
missing re-profiles: same numbers, more time.

## Plot

```bash
python experiments/plot_calibsize.py --roots results --out results/aggregate/calibsize   # --extend_to 0 disables the dotted saturation lines
```

This writes `calibsize_<model>_<dataset>.{pdf,png}` (3 panels, mean ± std band, teacher dashed) and
`calibsize_summary.json` (mean, std and seeds per method, budget and N). It was tested on synthetic data (3 seeds × 3
budgets, `test_plot_calibsize_synthetic`) and on the real N=256/512 smoke-test output.

## Caveats / open risks

1. **CIFAR "total" N is per pool.** CIFAR has two disjoint calibration pools: the held-out clean validation split
   (causal scores, profile KL, BN re-estimation) and the augmented training split (LSQ, rtrain re-estimation, refit).
   N caps each pool, so a CIFAR run sees up to 2N distinct images, against N on ImageNet, where both loaders share one
   subset. Merging the pools would change where the paper's components draw their images from.
2. **Small-N overlap.** When N < the profile's re-estimation + KL count (ImageNet 1280 + 512, CIFAR rtrain 2048 + 512
   from different pools), the existing `draw_batches` rule applies: the KL set is the last min(512, N) images and
   overlaps the re-estimation set. This is documented and deterministic, but at N ≤ 1024 on ImageNet the profile's
   reference and KL images are not disjoint.
3. **No N reproduces the paper's headline exactly**, because the nested subset differs from the original sorted
   choice. Compare N = default against the headline rows only within noise (e.g. N=2048 for R56: ±0.2-0.5).
4. **ViT refit = refit₂₀₄₈** (the default procedure). The paper notes it lowers transformer accuracy. refit₈₁₉₂
   (head kept) would be an extra 72-line phase if wanted.
5. **The causal score cache is recomputed per N** (≈ 21 GPU-h of the 63 could be saved by sharing it; see GPU-hours).
6. **Estimates use A100-PCIe-equivalent numbers.** H200 wall-clock and /localscratch space (≈ 7 GB per task × 12)
   were not measured, the same as for the winter campaign.
7. **The figure was produced but not looked at.** The PNG/PDF render without error (1962 × 619 px), but no person or
   tool has checked the layout visually here.
