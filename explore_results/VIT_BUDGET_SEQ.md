# Budget fix on transformers, the ViT sequential refit, and budget-fix rows in the aggregate

Branch `explore`, 2026-12-04. Inputs: the HPC results merged in `exp-dev` (11f9b52 "HPC Results", 201 suites).
Scripts and raw outputs: `explore_results/vit_budget_diag/` (`alloc.py` → `alloc_out.txt`, `seq_proxy.py` →
`seq_proxy_deit_t.txt`, `seq_proxy_deit_s.txt`). Tests: `tests/test_vit_budget_seq.py`.

## 1. Aggregator: budget-fix rows are now kept apart

`experiments/aggregate_results.py` reads the fix settings from `suite.json["config"]["budget_fix"]` = `[floor,
min_keep]` and `config["allocator"]`. The suite already stores both. For older files without them, it falls
back to the out_dir suffix `_fixA/_fixB/_fixC`. Only rows with `budget == "sens"` are renamed, because the fix
changes no other allocation. Each renamed row also stores `budget_fix`:

| suite flags | name suffix |
|---|---|
| `--budget_floor auto --budget_min_keep 0.3` (fixA) | `<config> [floor+min0.3]` |
| `--budget_floor auto` (fixB) | `<config> [floor]` |
| fixA + `--allocator dp` (fixC) | `<config> [floor+min0.3, DP]` |

The fix rows count as variants of our method. They are therefore kept out of the Holm family of the paired
tests, so the tests of every existing row stay the same.

The aggregate was regenerated: `python experiments/aggregate_results.py --roots results --out results/aggregate`.
It reads the same 201 suites as CMI-dev; CMI-dev was not modified. The fix rows come from the raw suite.jsons. In the ResNet-50 ImageNet FLOPs group, "Causal + LSQ + budget (s=1)" at 44/54/63 % reduction, mean ± sd over 3 seeds:

| row | 44 | 54 | 63 |
|---|---|---|---|
| original | 48.5 ± 0.3 | 25.8 ± 3.1 | 6.9 ± 1.0 |
| original + seq | 50.7 ± 2.9 | 30.5 ± 1.3 | 14.0 ± 0.9 |
| `[floor+min0.3]` (fixA) | 64.6 ± 0.3 | 52.3 ± 1.4 | 32.4 ± 0.7 |
| `+ seq [floor+min0.3]` | 64.5 ± 0.9 | 51.1 ± 0.6 | 31.1 ± 0.8 |
| `[floor]` (fixB) | 64.2 ± 0.5 | 51.3 ± 1.3 | 31.7 ± 0.5 |
| `+ seq [floor]` | 64.6 ± 0.5 | 50.7 ± 0.6 | 32.2 ± 0.9 |
| `[floor+min0.3, DP]` (fixC) | 64.8 ± 0.2 | 52.1 ± 0.8 | 30.5 ± 0.4 |
| `+ seq [floor+min0.3, DP]` | 64.3 ± 0.3 | 50.9 ± 0.1 | 32.0 ± 0.0 |
| FPGM + LSQ (uniform) | 59.3 ± 0.2 | 44.5 ± 0.1 | 21.4 ± 0.1 |
| ThiNet + LSQ (uniform) + seq | 56.3 ± 0.5 | 42.6 ± 0.4 | 28.0 ± 0.1 |

Regression check against the committed `summary.json` (HEAD 0f90398):

- The sources match.
- All 21 other groups are identical.
- In the ResNet-50 group, every earlier config entry and every paired test is identical.
- The teacher and timing tables are identical.
- Only the 18 new `[...]` configs were added.

Plot PNGs are byte-identical. The PDFs differ only in their embedded timestamps, so they were not committed.

## 2. Budget fix on transformers

**Wiring.** On the ViT `--budget_metric mlp` path, the flags were not passed through before. `vit_prune.mlp_counts`
called the allocators without `floor/min_keep`. The `flops` path already used `BUD.greedy_counts/dp_counts`
with the flags. `mlp_counts` now takes `floor`/`min_keep`, the suite passes `--budget_floor/--budget_min_keep`,
and the defaults are unchanged (tested).

**Offline allocation check.** `vit_budget_diag/alloc.py` replays the greedy allocator on the stored HPC profiles
(key `lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c8192`, 3 seeds). It needs no GPU and no data. The full output is in
`alloc_out.txt`. "Starved" means keep < 0.28.

- **The floor (fixB) does almost nothing on transformers.** ViT/DeiT have no BatchNorm, so the profile has
  no BN-recalibration offset. The auto floor is 1e-7 to 2e-4, while the median KL at keep 0.5 is 2e-3 to 3e-2;
  on ResNet-50 the offset was about 65 % of KL(0.5). fixB allocations equal the original ones, except for
  DeiT-S where they move by one grid step in a few blocks.
- **The failure is starvation from the additive isolated-block model, as on ResNet-50, without a floor
  artefact.** The original allocations leave 1-5 of the 12 blocks untouched and push others down to keep 0.05.
  Starved blocks, original allocator (seed 0/1/2):

  | model | at mlp 50 % | at mlp 60 % | at FLOPs 40 % |
  |---|---|---|---|
  | DeiT-T | 3/4/3 | 7/5/6 | 7/8/7 |
  | DeiT-S | 4/5/5 | 6/6/6 | 7/7/7 |
  | DeiT-B | 3/5/2 | 7/7/7 | 7/7/7 |
  | ViT-B/16 | 2/2/0 | 6/5/5 | 6/7/7 |

  ViT-B/16 starves nothing up to mlp 40 %, which is where causal + budget is the best row (80.8/80.0/78.3).
- **The spread follows the starvation.** On DeiT-S, the mean per-block keep sd across seeds is 0.019 at mlp 20 %
  but 0.194 at 60 %. The order of the near-free blocks changes with the seed: on seed 0 block 8 goes to 0.05
  while block 7 stays at 1.0. This matches the seed sd of the DeiT-S rows: 59.3 ± 2.5 at 50 % and 51.3 ± 4.7 at 60 %.
- **fixA (min keep 0.3) removes starvation everywhere.** The spread drops at the high ratios: DeiT-S mlp 60 %
  goes from 0.194 to 0.109, DeiT-T mlp 60 % from 0.048 to 0.010, and ViT-B mlp 60 % from 0.034 to 0.000. At the
  highest FLOPs ratios fixA becomes almost uniform; DeiT-T FLOPs 40 % is 0.29 in every block. At 20-30 %
  nothing changes, so the good low-ratio rows are kept.
- **Limitation: the cap does not make the budget global-ranking-like.** fixA still leaves 2-5 DeiT-S/B blocks
  untouched at 20-50 %, and those blocks get no pruning at all. On DeiT-S the global act-variance ranking
  prunes every block (71.8 / 66.9 at 50 / 60 %). Expect fixA to remove the collapse and most of the seed
  variance on DeiT-S, and not necessarily to reach the global rows. **The ImageNet numbers come from `vitfix`;
  none were measured here.**

## 3. Why the sequential refit hurts on transformers

**The ImageNet signature** (HPC, mean of 3 seeds). The damage grows with model width and with the pruning ratio.

- DeiT-T (D=192): the refit helps the global rows, e.g. act-var mlp 60 % goes 48.8 → 52.1.
- DeiT-S (D=384): it hurts, e.g. act-var global mlp 60 % goes 66.9 → 64.0, and budget 51.3 → 23.1.
- ViT-B/16 (D=768): it hurts the most, already at mild ratios. Act-var global mlp 30 % goes 77.9 → 74.6 and
  60 % goes 67.9 → 56.9.

The budget rows with starved blocks lose the most.

**Local proxy.** `seq_proxy.py` uses real DeiT weights and no ImageNet:

- Calibration: 2048 random-resized crops of CIFAR-10 train images at 224.
- Evaluation: 1000–2000 bicubic-resized CIFAR-10 test images.
- Metric: top-1 agreement with the unpruned teacher's 1000-way prediction, plus KL.
- Pipeline: act-variance selection → LSQ repair → refit variant.

This is a proxy; only the ranking of the variants is meaningful.

DeiT-T, agreement %:

| case | no refit | default (all, stream, 1e-3) | local target | ridge 1e-2 | ridge 1e-1 | consumers | no head refit | cls weight = 196 | token stride 4 |
|---|---|---|---|---|---|---|---|---|---|
| global 40 % | 71.7 | 75.2 | 74.1 | 74.7 | 60.1 | 74.6 | 73.4 | **75.3** | 74.9 |
| uniform 60 % | 48.5 | 58.1 | 54.9 | 57.7 | 50.0 | 57.3 | 56.3 | **58.7** | 58.1 |
| sens 50 % | 52.8 | 59.4 | 56.7 | 59.1 | 51.0 | **60.5** | 59.1 | 60.4 | 59.8 |
| sens 60 % | 37.8 | 47.6 | 45.4 | 47.7 | 42.6 | 49.0 | 44.7 | **49.8** | 47.5 |
| sens+fixA 60 % | 45.1 | 53.7 | 51.0 | 53.0 | 46.8 | 53.0 | 52.3 | **54.4** | 53.6 |

DeiT-S, agreement %:

| case | no refit | default (2048 imgs) | 512 imgs | 512 imgs, no head refit | no head refit | consumers | cls weight = 196 |
|---|---|---|---|---|---|---|---|
| global 60 % | 61.2 | 64.3 | **58.7** | 62.5 | 63.0 | 63.5 | 64.6 |
| sens 60 % | 42.6 | 47.4 | **37.4** | 42.2 | 47.2 | 48.7 | 50.9 |
| sens+fixA 60 % | 53.0 | 58.3 | **50.3** | 55.4 | 57.4 | 57.7 | 59.8 |

(The other DeiT-T cases and the full variant set are in `seq_proxy_deit_t.txt`.)

**Findings**

1. **The proxy does not reproduce the regression at 2048 images.** The default refit gains +3 to +10 points
   in every case on both models.
2. **Ruled out as the cause**, at least as a cause independent of the data:
   - the stream target: the local target is worse everywhere;
   - "ridge too small": ridge 1e-2 is neutral and 1e-1 is clearly worse;
   - refitting out_proj/fc1 beyond scope: consumers-only is within about ±1.5 of `all`;
   - token count / correlation: stride-4 subsampling is neutral.
3. **Reproduced by sample starvation.** With 512 refit images the refit falls *below* no refit (DeiT-S sens
   60 %: 37.4 vs 42.6; global 60 %: 58.7 vs 61.2). The classifier's training residual collapses from 0.19 to
   0.05, which is the signature of overfitting. Keeping the head (no head refit) recovers most of the loss
   (42.2), so most of the overfitting is in the 1000-way head fit. That fit solves (D+1)×1000 unknowns from
   only N = 2048 cls rows, while the block fits get N×197 (correlated) token rows.
4. **Why this explains ImageNet and not CIFAR or ResNet.**
   - CIFAR images produce teacher logits concentrated on a handful of classes, so 2048 proxy images are
     "many" samples. On ImageNet, 2048 images cover roughly 2 per class of a full-rank 1000-way logit target,
     so they behave like the 512-image proxy.
   - The OLS excess-error factor p/(N−p) for the head is 0.10 for DeiT-T (p=193), 0.30 for DeiT-S (385) and
     0.60 for ViT-B (769). This is the same order as the ImageNet damage.
   - Starved budget blocks give the largest student-teacher residual, which the head tries hardest to
     absorb, so the budget rows lose the most.
   - The CNN refit was run on CIFAR (10/100 classes, the low-diversity case). On ImageNet ResNet-50, the
     pooled conv features are spatially averaged and shrunk by BN, and the seq refit helped there. **No
     direct check was possible for this point.**
5. **Most promising change on the proxy: cls-token weighting** (`--seq_cls_weight`; weight = number of patch
   tokens). The classifier reads only the cls token, and uniform token weighting gives it 1/197 of every block
   fit. This weighting is best, or within 0.1 of the best, in all 9 proxy cases (up to +3.5 over the default, DeiT-S sens 60 %); it also gives the lowest KL in every case. It was **not** put
   into `vitfix`: under ImageNet-like starvation, up-weighting the 2048 cls rows can make the overfitting
   worse. Test it only after the sample-count result.

**What `vitfix` tests (each a separate out_dir and aggregate config):**

- `seq8k_fixA`: refit on 8192 images (`--seq_samples 8192 --seq_offload`; 4× the rows for every fit).
- `seq8knohead_fixA`: the same with `--seq_head keep`, so the repaired classifier is kept.
- Both run the global `actvar_lsq` row as the control that is not affected by the budget.

The prediction from this diagnosis: on DeiT-S and ViT-B the `+seq` damage shrinks with 8192 images and mostly
disappears with `keep`. **Status: not resolved on ImageNet.** The proxy shows a consistent mechanism but does
not reproduce the regression at the HPC sample count, so `vitfix` is the test.

## New flags (defaults = earlier behaviour; recorded in run_config only when used)

- `--seq_head {refit,keep}`, ViT refit: refit the classifier (default) or keep the repaired one.
- `--seq_cls_weight w`, ViT refit: weight of the cls-token rows in the block fits (default 1).
- `vit_sequential_refit(..., cls_weight, token_stride, head_ridge)` and `_LSQ.add(X, Y, w)` (row weights).
- `mlp_counts(..., floor, min_keep)`, with `--budget_floor/--budget_min_keep` passed through on the mlp path.

These two flags are appended to the recorded `seq_refit` list as `[..., head, clsw]` only when they are not at
their defaults. The aggregator then names the rows, for example `abl:seq[samples=8192,head=keep] <config>
[floor+min0.3]`.

## HPC phase `vitfix`

96 tasks: {DeiT-T, DeiT-S, DeiT-B, ViT-B/16} × seeds 0-2 × {mlp 20-60, FLOPs 20-40} × {fixA, fixB, seq8k_fixA,
seq8knohead_fixA}. The configs are `ours actvar_sens dvbp_sens` (+ `actvar_lsq` on the refit lines). Profiles
are reused with `--sens_from results/<m>_imagenet_seed<s>/vit_<metric>/suite.json`. Limits: TIME 12 h, MEM 96 G
(raised for the 8192-image CPU-offloaded streams), 12 CPUs. All other plan files and `jobs_plan_local.tsv` are
byte-identical after `make_plans.py`.

```bash
script -qec "stty rows 37 cols 200; hpc/submit_all.sh --dry-run --phase vitfix" /dev/null   # checked: 96 lines
hpc/submit_all.sh --phase vitfix
```

## Risks

- **Runtime and memory of the refit lines are unmeasured.** `calib_x` for 8192 images is 4.9 GB fp32 on the GPU,
  and the offloaded streams take about 2 × 8192 × 197 × 768 × 4 B ≈ 10 GB of host RAM for the Base models.
- With enough samples, keeping the head costs something: on the 2048-image proxy, `keep` loses 0.2-3.9 points
  against the head refit. `seq8knohead` can therefore come out below `seq8k` if 8192 images are already enough.
- The proxy is CIFAR-based. Its conclusions are about the mechanism; they are not ImageNet numbers.
- fixA does not make DeiT-S competitive with the global ranking. Untouched blocks remain at moderate ratios.
- The DeiT-T FLOPs 40 % fixA allocation is essentially uniform at keep 0.29. Expect it to sit near the
  uniform rows.
