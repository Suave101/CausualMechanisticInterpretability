# Why the sensitivity budget hurts on ImageNet ResNet-50 (and a fix)

Data: `CMI-dev/results/*/main_flops*/suite.json` (profile key `lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c2048`,
allocator `greedy`). Offline scripts: `explore_results/budget_diag/variants.py` (output
`variants_out.txt`), `alloc.py` (per-layer table), `floor.py`.

## 1. Diagnosis

### 1a. The profiles have a layer-independent floor on ImageNet
`profile_layer_sensitivity` re-estimates **all** BN statistics (`bn_recal full`: `reset_running_stats` on every
BN, 10 batches of the *augmented* train loader) for every (layer, keep) point and compares with the teacher on
512 augmented train images. Keep 1.0 is never profiled; it is stored as 0. On a pretrained torchvision teacher
the BN re-estimation alone shifts the output, so every curve starts with a constant jump:

| run | KL(keep .9) median [min,max] | KL(.5) med | KL(.1) med | KL(.9)/KL(.5) |
|---|---|---|---|---|
| tv_resnet50 ImageNet s0/1/2 | 0.0195 [0.0167,0.0263] / 0.0189 / 0.0242 | 0.029 / 0.029 / 0.034 | 0.09-0.10 | **0.65-0.72** |
| tv_resnet18 ImageNet s0 | 0.0354 [0.027,0.064] | 0.110 | 0.552 | 0.33 |
| resnet56 CIFAR-100 | 0.004-0.005 | 0.009 | 0.03 | 0.40-0.44 |
| resnet56 CIFAR-10 | 0.0004-0.0006 | 0.0007 | 0.004 | 0.5-0.7 (tiny absolute) |
| resnet18 / vgg16 CIFAR | <=0.0006 | | up to ~1.0 | 0.1-0.9 (tiny absolute) |

On ResNet-50 the floor (~0.017-0.022, almost identical in all 32 layers) is 2/3 of the signal at keep 0.5 and
the curves between 0.9 and 0.3 are nearly flat for most block-internal layers. ResNet-18 has the same floor but
its curves rise steeply (KL(.1) 0.55), so the floor is a small part of the signal there; on CIFAR it is
negligible in absolute terms.

### 1b. The greedy turns the floor into a fixed "opening cost" and starves a few layers
The greedy picks the step with the smallest dKL / dMAC. The first step of each layer (1.0 -> 0.9) pays the whole
floor for 10% of its MACs; later steps are almost free. So it keeps deepening layers it already opened instead of
opening new ones. Seed 0, keep ratios (`alloc.py`):

| target | uniform | greedy (current) |
|---|---|---|
| 44% | all 32 layers 0.62 | **19/32 layers untouched** (all 16 conv2 3x3 + the layer4 conv1s), conv1 (1x1 reduce) at 0.05-0.40: layer1.1.conv1 0.05 (3 of 64 channels), layer1.2.conv1 0.11, layer2.1/2.3/3.4.conv1 0.10 |
| 54% | 0.52 | 16 untouched, 13 layers <= 0.3, min 0.05 |
| 63% | 0.41 | 11 untouched, 13 layers <= 0.3, min 0.05; mean keep conv1 0.22 vs conv2 0.79 |

So the budget is **not** "protect sensitive layers" on R50 - it is "cut ~10 bottleneck reduce convs to a handful
of channels and leave the 3x3 convs whole". `n_sliced_layers` in the rows confirms it: 13/16/20-21 of 32 for the
budget rows vs 32 for every uniform row; `pct_kept` 91-92% (44%) vs 87.4% for uniform.

### 1c. Isolated profiling cannot see the compounding
Each point is measured with one layer cut and all others intact; LSQ+BN repair makes even 5% keep of a single
1x1 conv look cheap (layer1.1.conv1: KL(.05)=0.054 vs floor 0.017). Cutting ~10 such layers at once compounds
through the residual stream; the additive model (sum of isolated KLs) does not hold at those extremes. That
interaction is why the plan the allocator rates best (greedy sum-KL 0.67 vs uniform 0.94 at 44%) is
actually worse: 50.7±2.9 / 30.5±1.3 / 14.0±0.9 (+seq) vs 55.4 / 41.3 / 27.4 for top-score uniform.

### 1d. Seed-to-seed instability follows from the flat curves
With flat curves, small calibration noise changes which conv1 gets starved: mean |delta keep| between seeds
is 0.175 / 0.181 / 0.212 for greedy (44/54/63%), which matches the large std of the budget rows
(e.g. 54%, no seq: 28.3 / 22.4 / 26.9).

### 1e. Cost model and grid are not the cause
Checked on tv_resnet50: one channel of layer1.0.conv1 saves 2,007,040 MACs (64x1x1 in @56x56 = 200,704 +
its share of the 3x3 = 1,806,336), one channel of layer1.0.conv2 saves 2,609,152 (3x3 1,806,336 + conv3 1x1
input 802,816) - exactly the analytic values; per MAC the two are comparable, so the conv1 preference comes from
the curves, not the cost model. All plans land on target (flops_pct 56.0/46.0/37.0 for both greedy and uniform). The DP allocator does
not starve as hard (min keep 0.20, 0 untouched) because it optimizes the sum and is not myopic, but it still pays
the floor per touched layer.

### Why ResNet-18 ImageNet and CIFAR are fine
ResNet-18 has 8 sliceable layers with steep curves (KL(.1)/KL(.9) ~16x), greedy min keep 0.30 at 30-50%, so
the floor is a small part of the signal and there is no 1x1/3x3 bottleneck pair to unbalance. The CIFAR
greedy plans *also* concentrate (ResNet-56 CIFAR-10 at 50%: 4 untouched, 10 layers <= 0.3, min 0.06; budget rows
slice 12-20 of 27 layers) and still help: those teachers are heavily over-parameterized for CIFAR, so an isolated
profile of a deep cut is a good predictor of the joint cut. The R50-specific failure is the combination
(flat curves after a floor) x (the cheap-looking layer is always the 1x1 reduce conv of a bottleneck) x (1000
classes, little redundancy in early ImageNet features), so the joint cut compounds.

Correction to an earlier guess: `floor=auto` is **not** a no-op on CIFAR. The auto floor is tiny in absolute
terms (0.0000-0.0028) but the CIFAR curves are flat too, so greedy+floor moves keep ratios by mean 0.0-0.17
(max up to 0.88 on single layers) at the mild targets (`budget_diag/floor_only_cifar_diff.txt`). Both flags
therefore stay opt-in until checked on CIFAR.

## 2. Offline allocator variants (all 3 R50 seeds, `variants_out.txt`)

"untouched" = layers at keep 1.0, "spread" = mean |delta keep| across seed pairs.

| variant | 44%: untouched / min / spread / conv1 vs conv2 | 54% | 63% |
|---|---|---|---|
| greedy (current) | 19 / 0.05 / 0.175 / 0.36 vs 1.00 | 16 / 0.05 / 0.181 | 11 / 0.05 / 0.212 |
| dp | 0 / 0.20 / 0.088 / 0.54 vs 0.67 | 0 / 0.20 / 0.054 | 0 / 0.20 / 0.055 |
| greedy + floor | 9 / 0.20 / 0.160 / 0.53 vs 0.72 | 3 / 0.09 / 0.134 | 0 / 0.09 / 0.058 |
| greedy + cap 0.3 | 16 / 0.30 / 0.142 / 0.42 vs 0.94 | 10 / 0.30 / 0.180 | 3 / 0.30 / 0.114 |
| **greedy + floor + cap 0.3** | 7 / 0.30 / 0.151 / 0.53 vs 0.72 | 2 / 0.30 / **0.092** | 0 / 0.30 / **0.023** |
| dp + floor + cap 0.3 | 0 / 0.30 / 0.085 / 0.56 vs 0.67 | 0 / 0.30 / 0.053 | 0 / 0.30 / 0.030 |

The cap alone keeps the conv1-vs-conv2 imbalance (it just moves the starvation to 0.3); the floor alone still
cuts to 0.09; together they give balanced plans that keep layer4 (where KL actually rises: KL(.3) 0.14-0.30)
wider than uniform and cut layer1/2 harder, with 2-8x less seed spread.

CIFAR / R18 effect: see the correction above (floor moves CIFAR plans at mild targets); the cap 0.3 changes
CIFAR plans materially (ResNet-56 at 50%: 10 layers <= 0.3 down to 0.06 -> min 0.30). Neither was run on CIFAR
here (the local GPU was busy with another agent's job); both stay opt-in. Quick local check when the GPU is free:
`python experiments/explore_fast.py --model resnet56 --seed 0 --checkpoint <teacher> --sens_json
<CMI-dev results>/resnet56_cifar10_seed0/main_flops/suite.json --out explore_results/r50fix_cifar.json
--variants "" "floor=auto" "floor=auto,mink=0.3" "seq=all,tgt=stream,bn=none" "seq=all,tgt=stream,bn=none,floor=auto,mink=0.3"`

## 3. Fix (flags, defaults unchanged)

`src/utils/budget.py`: `condition_sensitivity`, `sensitivity_floor`; `greedy_counts` / `dp_counts` take
`floor=None|"auto"|float` and `min_keep=0.0`. Suite flags `--budget_floor {none,auto}` and `--budget_min_keep`
(recorded in the suite.json config as `budget_fix` only when used). Also `explore_fast.py` keys `floor`, `mink`.
HPC phase `seqimagenet_fix` (ResNet-50 seeds 0-2, main suite budget rows only, +seq,
profiles reused via `--sens_from`, so no re-profiling): variant A = floor auto + cap 0.3 (recommended), variant
B = floor auto only, variant C = dp + floor + cap 0.3. Uniform rows are untouched by the flags and are compared
against the existing `main_flops_seq` rows.

## 4. Uncertainty
- No ImageNet accuracy was measured locally (no ImageNet data/GPU budget here); the ranking of variants is
  offline (allocation structure + seed spread). The HPC phase is the validation.
- `floor=auto` uses min_l KL(max keep < 1) as the offset estimate; the true offset (KL of recal-only at keep 1.0)
  was not profiled. A cleaner long-term fix is to profile keep 1.0 with the same BN recal (one extra point per
  layer) or to use `--bn_recal mean`/eval-transform batches for profiling.
- Even with the fix, the additive isolated-layer model can still over-cut; the cap is a heuristic guard.
