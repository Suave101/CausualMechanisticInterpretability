# Winter campaign, day 1: results (cifarfloor, pbn_recal_variants[_seq], orderdep, stream_ablation, profilefix_clean)

Data: `explore` @ 6ed9349 (merge of the HPC data commit 9d262fa). Design: `explore_results/CAMPAIGN_WINTER.md`.
Background: `explore_results/RESULTS_PROFILEFIX_CIFARFLOOR.md`, `explore_results/REVIEW_FIX_PROFILER.md`.
All numbers below were read directly from the `suite.json` files named under each table (zero-shot top-1 %, mean ± sample std
over seeds 0–2, ddof = 1; Δ = mean ± std of the per-seed paired difference). `results/aggregate/summary.json` (683 suites,
regenerated in this commit) gives the same means for every tagged row that it contains; the orderdep and `_clean` dirs are
shadowed in the aggregate by the dirs that sort first (`main_flops`, `ablations_flops`, `*_pbn`), as CAMPAIGN_WINTER.md says, so
they are read from the files directly.

## 0. Summary

| batch | question | answer |
|---|---|---|
| cifarfloor | floor or minimum keep behind fixA's CIFAR loss at 70 %? | **The minimum keep.** Floor alone is within −0.2…+0.2 points of the original budget at 70 % on all 5 settings, with and without the refit (Table F1); fixA loses up to 5.5. |
| pbn_recal_variants[_seq] (E1) | which reference reaches `teacher_vs_ref_kl` ≤ 0.01 with no loss at 70 %? | **Only `rtrain2048`** (2048 augmented training images): KL 0.001–0.008 on all 5 settings (max over seeds 0.008), and at 70 % without the refit it gains 0.0 to +2.3 points over the legacy budget everywhere. With the refit it gains on 4/5 and loses 0.4 ± 0.5 on ResNet-56/C10 (one seed −1.0). `rtrain320` misses the KL criterion on 3/5 settings (0.014–0.031); the clean-image variants `reval2048`/`reval5120` barely move the KL (0.07–0.48) and keep the 70 % losses. |
| | does any variant make pbn the single CNN default? | **Yes, with `rtrain2048` on CIFAR** (criterion met; one small, within-noise refit loss on ResNet-56/C10). The re-estimation data still differ by family: augmented training images on CIFAR, the existing evaluation-transform reference on ImageNet (the `train` option is CIFAR-only). |
| orderdep (E4b) | does `--fixed_data` close the 0.7-point gap? | **Yes.** Fresh legacy reruns reproduce both paper rows bit-identically (rows and profiles), drawing the base profile first gives the main suite's numbers exactly (draw history is the only cause), and with `--fixed_data` the two suites are bit-identical. Per seed the legacy gap is up to 3.7 points (ResNet-56), larger than the 0.7 between means. |
| stream_ablation (E14) | stream vs local target | **Stream wins**: local costs 0.2/0.5/4.3 (ResNet-56 C10), 0.7/2.4/3.7 (ResNet-56 C100), 0.0/0.0/0.2 (ResNet-18 C10) points at 30/50/70 %. Every stream row equals the profilefix `main_flops_seq_pbn` row exactly. |
| profilefix_clean (E4a) | do clean reruns reproduce pbn? | **CIFAR: bit-identical** (30/30 suites, rows and profiles, on a different A100 partition). **ResNet-50: within 0.05** (66.2/53.3/32.2 vs 66.2/53.2/32.2; the 53.2→53.3 is rounding of 53.247→53.255). **DeiT: not bit-identical** on H200 (profiles differ by ≤ 2.7e-3 KL); DeiT-B rows within 0.6, DeiT-S within 0.5 except seed 0 at 50 % MLP without minimum keep (+2.7, +5.1 with refit). |

## 1. Completeness and provenance

| batch | plan lines | logs | exit 0 | outputs (`hpc/check_plans.py --status`) | partition | commit |
|---|---|---|---|---|---|---|
| cifarfloor | 30 | 30 | 30 | 30/30 | gpu2 | 5d4753a |
| pbn_recal_variants | 60 | 60 | 60 | 60/60 | gpu1 | 5d4753a |
| pbn_recal_variants_seq | 60 | 60 | 60 | 60/60 | gpu1 | 5d4753a |
| orderdep | 30 | 30 | 30 | 30/30 | gpu2 | 5d4753a |
| stream_ablation | 18 | 18 | 18 | 18/18 | gpu1 | 5d4753a |
| profilefix_clean_cifar | 30 | 30 | 30 | 30/30 | gpu1 | 5d4753a |
| profilefix_clean_imagenet | 30 | 30 | 30 | 30/30 | h200 | 5d4753a |

Logs: `logs/cmi_{cifarfloor_341508, pbn_recal_variants_341509, pbn_recal_variants_seq_341510, orderdep_341511, stream_ablation_341512,
profilefix_clean_cifar_341513, profilefix_clean_imagenet_341514}_*.out` (258 files, 258 `exit code 0` lines). `grep -i -E
"traceback|out of memory|killed|nan|REQUIRE_CLEAN|error"` matches none of them.

**Clean-commit check (E4a).** All 60 profilefix_clean logs print `=== git 5d4753a2…` and `=== clean tree at campaign-w1`. The
guard in `hpc/run_array.sbatch` (`git status --porcelain --untracked-files=no -- . ':(exclude)results' ':(exclude)logs'`) found
**0 dirty tracked code files** in every task. The raw count on the `=== git` line (`git status --porcelain | wc -l`, which includes
untracked files and the results being written by sibling tasks) ranges from 36 to 332; it is not a code-dirtiness count. The guard does
not see *untracked* files outside results/ and logs/.

**campaign-w1 = 5d4753a vs c6a2b59.** `campaign-w1` resolves to 5d4753a, a merge (parents 9e1193c "HPC Data" and c6a2b59) made by the
author. `git diff c6a2b59 5d4753a -- . ':(exclude)results' ':(exclude)logs'` is empty: src/, experiments/, hpc/, tests/ and every other
non-result file are identical to c6a2b59; the merge only adds the results/logs of 9e1193c. The `submit_all.sh` `--phase` guard
(2d838f1) is *not* in campaign-w1; between 5d4753a and 6ed9349 the only code change is `hpc/submit_all.sh` (+13/−1).

## Tables

### Table F1. cifarfloor: floor only vs original vs floor + min keep 0.3, ours (Causal + LSQ + budget (s=1)), 70 % FLOPs reduction

| setting | refit | original | floor only (fixB) | Δ floor | floor+min0.3 (fixA) | Δ floor+min0.3 |
|---|---|---|---|---|---|---|
| ResNet-56 C10 | yes | 84.7±0.2 | 84.5±0.2 | -0.2±0.3 | 80.8±0.5 | -3.9±0.5 |
| ResNet-56 C10 | no | 63.3±2.5 | 63.0±2.2 | -0.2±0.4 | 60.1±3.6 | -3.1±3.3 |
| VGG-16 C10 | yes | 90.5±0.2 | 90.5±0.2 | -0.0±0.1 | 90.1±0.2 | -0.3±0.3 |
| VGG-16 C10 | no | 87.0±0.3 | 87.1±0.2 | 0.1±0.2 | 87.0±0.6 | 0.0±0.8 |
| ResNet-18 C10 | yes | 91.6±0.2 | 91.5±0.3 | -0.1±0.2 | 90.1±0.3 | -1.5±0.3 |
| ResNet-18 C10 | no | 87.2±0.7 | 87.1±0.9 | -0.1±0.2 | 85.6±0.6 | -1.6±1.0 |
| ResNet-56 C100 | yes | 44.1±1.4 | 43.9±1.3 | -0.1±0.6 | 38.5±0.3 | -5.5±1.3 |
| ResNet-56 C100 | no | 14.3±1.3 | 14.5±1.4 | 0.2±0.4 | 11.4±1.1 | -2.9±2.3 |
| VGG-16 C100 | yes | 53.0±0.7 | 53.0±0.7 | 0.0±0.0 | 53.0±0.7 | 0.0±0.0 |
| VGG-16 C100 | no | 50.6±1.0 | 50.6±1.0 | 0.0±0.0 | 50.6±1.0 | 0.0±0.0 |

Sources: `results/<setting>_seed{0,1,2}/main_flops[_seq]{,_fixB,_fixA}/suite.json`, row `Causal + LSQ + budget (s=1)`, target 70; Δ = mean ± std of the per-seed paired difference.

### Table F2. floor only − original, all budgeted configs (s=1, s=0.3, Causal + budget), all targets: range of mean Δ per setting

| setting | refit | min mean Δ | max mean Δ | largest |Δ| config/target |
|---|---|---|---|---|
| ResNet-56 C10 | yes | -0.2 | +0.2 | -0.2 (Causal + LSQ + budget (s=1), 70 %) |
| ResNet-56 C10 | no | -0.2 | +0.7 | +0.7 (Causal + budget, 50 %) |
| VGG-16 C10 | yes | -0.1 | +0.1 | -0.1 (Causal + LSQ + budget (s=0.3), 30 %) |
| VGG-16 C10 | no | -0.2 | +0.1 | -0.2 (Causal + LSQ + budget (s=0.3), 30 %) |
| ResNet-18 C10 | yes | -0.1 | +0.1 | -0.1 (Causal + LSQ + budget (s=1), 70 %) |
| ResNet-18 C10 | no | -0.1 | +0.2 | +0.2 (Causal + LSQ + budget (s=0.3), 50 %) |
| ResNet-56 C100 | yes | -0.9 | +0.4 | -0.9 (Causal + budget, 50 %) |
| ResNet-56 C100 | no | -1.9 | +4.1 | +4.1 (Causal + LSQ + budget (s=0.3), 30 %) |
| VGG-16 C100 | yes | -0.1 | +0.4 | +0.4 (Causal + LSQ + budget (s=1), 50 %) |
| VGG-16 C100 | no | +0.0 | +0.6 | +0.6 (Causal + LSQ + budget (s=0.3), 30 %) |

Sources: as Table F1, all three budgeted rows of `main_flops[_seq]_fixB` against `main_flops[_seq]`.

### Table R1. Reference shift: teacher_vs_ref_kl, mean [min–max] over seeds 0–2, and ref_acc − teacher_acc (points) on the 512 KL images

| setting | clean320 (pbn) | train320 | eval2048 | train2048 | eval5120 |
|---|---|---|---|---|---|
| ResNet-56 C10 | 0.138 [0.115–0.173], -2.4 | 0.014 [0.011–0.018], -0.5 | 0.107 [0.079–0.140], -1.4 | 0.002 [0.001–0.003], -0.2 | 0.102 [0.074–0.134], -1.4 |
| VGG-16 C10 | 0.104 [0.075–0.128], -2.7 | 0.006 [0.004–0.008], -0.1 | 0.075 [0.054–0.089], -2.4 | 0.001 [0.001–0.001], +0.0 | 0.074 [0.053–0.088], -2.3 |
| ResNet-18 C10 | 0.125 [0.106–0.155], -3.4 | 0.006 [0.005–0.006], -0.2 | 0.102 [0.086–0.128], -2.7 | 0.001 [0.001–0.002], +0.1 | 0.099 [0.084–0.125], -2.6 |
| ResNet-56 C100 | 0.509 [0.459–0.592], -7.2 | 0.031 [0.026–0.033], -1.3 | 0.474 [0.433–0.554], -6.2 | 0.007 [0.007–0.008], +0.1 | 0.480 [0.441–0.559], -6.6 |
| VGG-16 C100 | 0.343 [0.341–0.345], -3.8 | 0.020 [0.017–0.022], +0.1 | 0.313 [0.301–0.326], -3.3 | 0.007 [0.007–0.007], +0.0 | 0.311 [0.297–0.325], -3.4 |

Sources: `results/<setting>_seed{0,1,2}/main_flops_pbn{,_rtrain320,_reval2048,_rtrain2048,_reval5120}/suite.json` → `profile_diag[<key>]` (`teacher_vs_ref_kl`, `ref_acc`, `teacher_acc`). The `_seq` twins reuse the profile and carry the same values.

### Table R2a. Ours at 70 % reduction without refit: legacy budget vs unified profiler per reference (Δ = paired difference vs legacy)

| setting | legacy | clean320 (pbn) | train320 | eval2048 | train2048 | eval5120 |
|---|---|---|---|---|---|---|
| ResNet-56 C10 | 63.3±2.5 | 60.3±8.5 (-3.0±6.4) | 65.8±2.1 (2.6±0.6) | 62.9±6.3 (-0.4±4.3) | 65.6±4.0 (2.3±2.0) | 63.1±6.3 (-0.2±4.3) |
| VGG-16 C10 | 87.0±0.3 | 87.3±0.6 (0.3±0.5) | 87.5±0.3 (0.5±0.1) | 87.6±0.2 (0.6±0.2) | 87.8±0.3 (0.8±0.5) | 87.6±0.2 (0.6±0.1) |
| ResNet-18 C10 | 87.2±0.7 | 87.7±0.2 (0.5±0.9) | 87.6±0.1 (0.5±0.9) | 87.8±0.4 (0.7±0.7) | 87.2±0.4 (0.0±0.8) | 87.8±0.4 (0.7±0.7) |
| ResNet-56 C100 | 14.3±1.3 | 12.4±3.1 (-1.9±1.8) | 15.4±1.0 (1.1±0.9) | 12.2±3.1 (-2.1±1.8) | 15.0±0.9 (0.7±0.6) | 12.1±3.1 (-2.2±1.8) |
| VGG-16 C100 | 50.6±1.0 | 48.8±2.9 (-1.8±3.6) | 51.6±1.2 (1.0±0.9) | 49.6±2.9 (-1.0±3.5) | 51.8±1.0 (1.1±1.0) | 49.9±2.8 (-0.7±3.3) |

Sources: `results/<setting>_seed{0,1,2}/main_flops[_pbn[_<variant>]]/suite.json`, row `Causal + LSQ + budget (s=1)`, target 70.

### Table R2b. Ours at 70 % reduction with refit: legacy budget vs unified profiler per reference (Δ = paired difference vs legacy)

| setting | legacy | clean320 (pbn) | train320 | eval2048 | train2048 | eval5120 |
|---|---|---|---|---|---|---|
| ResNet-56 C10 | 84.7±0.2 | 83.4±3.2 (-1.3±3.0) | 84.5±0.9 (-0.3±0.7) | 84.2±1.6 (-0.6±1.4) | 84.3±0.7 (-0.4±0.5) | 84.0±1.6 (-0.7±1.4) |
| VGG-16 C10 | 90.5±0.2 | 90.8±0.6 (0.3±0.7) | 90.7±0.2 (0.2±0.4) | 90.9±0.3 (0.4±0.3) | 90.8±0.2 (0.3±0.3) | 90.9±0.3 (0.4±0.4) |
| ResNet-18 C10 | 91.6±0.2 | 91.6±0.1 (0.0±0.3) | 91.8±0.1 (0.2±0.2) | 91.8±0.2 (0.2±0.2) | 91.7±0.1 (0.1±0.3) | 91.8±0.2 (0.2±0.2) |
| ResNet-56 C100 | 44.1±1.4 | 41.7±2.4 (-2.4±1.1) | 44.9±1.1 (0.9±0.6) | 41.3±1.9 (-2.8±0.7) | 44.5±1.6 (0.4±0.9) | 41.7±2.1 (-2.4±0.9) |
| VGG-16 C100 | 53.0±0.7 | 53.0±2.7 (0.0±2.2) | 54.8±1.2 (1.8±1.5) | 52.8±4.2 (-0.2±3.7) | 54.8±1.1 (1.8±1.4) | 53.0±4.3 (0.0±3.9) |

Sources: `results/<setting>_seed{0,1,2}/main_flops_seq[_pbn[_<variant>]]/suite.json`, row `Causal + LSQ + budget (s=1)`, target 70.

### Table R3. All targets, `train2048` (the variant that passes) vs legacy

| setting | refit | legacy 30/50/70 | train2048 30/50/70 | Δ 30/50/70 |
|---|---|---|---|---|
| ResNet-56 C10 | yes | 92.3±0.2 / 90.1±0.2 / 84.7±0.2 | 93.0±0.1 / 91.1±0.3 / 84.3±0.7 | 0.7±0.0 / 1.0±0.4 / -0.4±0.5 |
| ResNet-56 C10 | no | 89.0±0.9 / 82.5±0.7 / 63.3±2.5 | 90.4±0.6 / 85.3±1.6 / 65.6±4.0 | 1.4±0.7 / 2.8±2.2 / 2.3±2.0 |
| VGG-16 C10 | yes | 92.9±0.0 / 92.5±0.2 / 90.5±0.2 | 93.2±0.1 / 92.7±0.1 / 90.8±0.2 | 0.4±0.1 / 0.2±0.2 / 0.3±0.3 |
| VGG-16 C10 | no | 91.6±0.4 / 90.9±0.2 / 87.0±0.3 | 92.2±0.2 / 91.4±0.3 / 87.8±0.3 | 0.5±0.3 / 0.5±0.2 / 0.8±0.5 |
| ResNet-18 C10 | yes | 94.6±0.0 / 93.5±0.5 / 91.6±0.2 | 94.6±0.0 / 94.0±0.1 / 91.7±0.1 | 0.0±0.1 / 0.6±0.6 / 0.1±0.3 |
| ResNet-18 C10 | no | 93.1±0.1 / 91.0±1.3 / 87.2±0.7 | 93.1±0.7 / 92.6±0.4 / 87.2±0.4 | -0.0±0.7 / 1.6±1.5 / 0.0±0.8 |
| ResNet-56 C100 | yes | 68.4±0.2 / 62.9±0.5 / 44.1±1.4 | 68.7±0.5 / 63.6±0.8 / 44.5±1.6 | 0.3±0.2 / 0.8±0.6 / 0.4±0.9 |
| ResNet-56 C100 | no | 57.8±3.7 / 40.6±5.8 / 14.3±1.3 | 60.4±1.8 / 44.7±2.5 / 15.0±0.9 | 2.6±1.9 / 4.1±3.4 / 0.7±0.6 |
| VGG-16 C100 | yes | 70.5±0.4 / 66.8±0.4 / 53.0±0.7 | 70.9±0.3 / 67.1±0.2 / 54.8±1.1 | 0.3±0.2 / 0.3±0.6 / 1.8±1.4 |
| VGG-16 C100 | no | 66.3±0.2 / 61.9±0.9 / 50.6±1.0 | 66.8±0.5 / 62.4±0.6 / 51.8±1.0 | 0.5±0.3 / 0.5±0.4 / 1.1±1.0 |

Sources: `results/<setting>_seed{0,1,2}/main_flops[_seq]{,_pbn_rtrain2048}/suite.json`.

### Table O1. orderdep: ours / ablation base row, 30/50/70 %, mean ± std over seeds 0–2

| run | ResNet-56 C10 | VGG-16 C10 | row |
|---|---|---|---|
| main_flops (paper, main) | 89.0±0.9 / 82.5±0.7 / 63.3±2.5 | 91.6±0.4 / 90.9±0.2 / 87.0±0.3 | `main_flops` `Causal + LSQ + budget (s=1)` |
| ablations_flops (paper, ablation base) | 89.3±0.3 / 83.2±0.6 / 63.2±4.4 | 91.3±0.4 / 90.5±0.3 / 86.6±0.3 | `ablations_flops` `abl:reserve_share=1.0` |
| od_main: legacy, main suite | 89.0±0.9 / 82.5±0.7 / 63.3±2.5 | 91.6±0.4 / 90.9±0.2 / 87.0±0.3 | `main_flops_od_main` `Causal + LSQ + budget (s=1)` |
| od_alloc: legacy, base profile drawn first | 89.0±0.9 / 82.5±0.7 / 63.3±2.5 | 91.6±0.4 / 90.9±0.2 / 87.0±0.3 | `ablations_flops_od_alloc` `abl:allocator=greedy` |
| od_cwrs: legacy, paper ablation history | 89.3±0.3 / 83.2±0.6 / 63.2±4.4 | 91.3±0.4 / 90.5±0.3 / 86.6±0.3 | `ablations_flops_od_cwrs` `abl:reserve_share=1.0` |
| od_main_fd: --fixed_data, main | 87.6±2.8 / 81.2±1.5 / 62.2±2.6 | 91.8±0.5 / 90.9±0.4 / 86.8±0.5 | `main_flops_od_main_fd` `Causal + LSQ + budget (s=1)` |
| od_cwrs_fd: --fixed_data, ablation history | 87.6±2.8 / 81.2±1.5 / 62.2±2.6 | 91.8±0.5 / 90.9±0.4 / 86.8±0.5 | `ablations_flops_od_cwrs_fd` `abl:reserve_share=1.0` |

Sources: `results/{resnet56,vgg16}_cifar10_seed{0,1,2}/<dir>/suite.json`.

### Table O2. orderdep identities (max |Δ zs_acc| over 3 seeds × 3 targets; base-profile identity over 3 seeds)

| comparison | ResNet-56 C10 | VGG-16 C10 |
|---|---|---|
| od_main vs main_flops (rerun = paper main) | 0.00, profiles 3/3 identical | 0.00, profiles 3/3 identical |
| od_cwrs vs ablations_flops (rerun = paper ablation) | 0.00, profiles 3/3 identical | 0.00, profiles 3/3 identical |
| od_alloc vs od_main (draw history only) | 0.00, profiles 3/3 identical | 0.00, profiles 3/3 identical |
| od_main vs od_cwrs (the gap) | 3.69, profiles 0/3 identical | 1.01, profiles 0/3 identical |
| od_main_fd vs od_cwrs_fd (fixed data) | 0.00, profiles 3/3 identical | 0.00, profiles 3/3 identical |
| od_main_fd vs od_main (fixed vs legacy draw) | 4.12, profiles 0/3 identical | 0.51, profiles 0/3 identical |

### Table S1. stream_ablation: refit target stream vs local (unified profiler, clean 320 reference, with refit), mean ± std over seeds 0–2

| setting | stream 30/50/70 | local 30/50/70 | local − stream 30/50/70 |
|---|---|---|---|
| ResNet-56 C10 | 93.0±0.1 / 90.5±0.6 / 83.4±3.2 | 92.8±0.0 / 90.0±0.5 / 79.1±3.8 | -0.2±0.1 / -0.5±0.2 / -4.3±0.7 |
| ResNet-56 C100 | 68.5±0.6 / 62.9±0.3 / 41.7±2.4 | 67.8±0.8 / 60.5±0.8 / 38.0±2.4 | -0.7±0.4 / -2.4±0.6 / -3.7±0.2 |
| ResNet-18 C10 | 94.6±0.2 / 93.2±0.3 / 91.6±0.1 | 94.6±0.2 / 93.3±0.2 / 91.5±0.2 | -0.0±0.0 / 0.0±0.0 / -0.2±0.1 |

Sources: `results/<setting>_seed{0,1,2}/main_flops_seq_pbn_tgt{stream,local}/suite.json`. Every stream row equals `main_flops_seq_pbn` (profilefix) exactly (max |Δ| 0.00).

### Table C1. profilefix_clean vs profilefix (ours, all targets)

| setting | dir | profilefix | clean | max |Δ| (seed) | profiles identical |
|---|---|---|---|---|---|
| resnet56_cifar10 | main_flops_pbn | 90.1±1.0 / 83.8±2.0 / 60.3±8.5 | 90.1±1.0 / 83.8±2.0 / 60.3±8.5 | 0.00 | 3/3 |
| resnet56_cifar10 | main_flops_seq_pbn | 93.0±0.1 / 90.5±0.6 / 83.4±3.2 | 93.0±0.1 / 90.5±0.6 / 83.4±3.2 | 0.00 | 3/3 |
| vgg16_cifar10 | main_flops_pbn | 92.1±0.1 / 91.2±0.3 / 87.3±0.6 | 92.1±0.1 / 91.2±0.3 / 87.3±0.6 | 0.00 | 3/3 |
| vgg16_cifar10 | main_flops_seq_pbn | 93.3±0.1 / 92.7±0.1 / 90.8±0.6 | 93.3±0.1 / 92.7±0.1 / 90.8±0.6 | 0.00 | 3/3 |
| resnet18_cifar10 | main_flops_pbn | 92.7±0.2 / 90.2±1.4 / 87.7±0.2 | 92.7±0.2 / 90.2±1.4 / 87.7±0.2 | 0.00 | 3/3 |
| resnet18_cifar10 | main_flops_seq_pbn | 94.6±0.2 / 93.2±0.3 / 91.6±0.1 | 94.6±0.2 / 93.2±0.3 / 91.6±0.1 | 0.00 | 3/3 |
| resnet56_cifar100 | main_flops_pbn | 58.0±1.5 / 39.7±3.7 / 12.4±3.1 | 58.0±1.5 / 39.7±3.7 / 12.4±3.1 | 0.00 | 3/3 |
| resnet56_cifar100 | main_flops_seq_pbn | 68.5±0.6 / 62.9±0.3 / 41.7±2.4 | 68.5±0.6 / 62.9±0.3 / 41.7±2.4 | 0.00 | 3/3 |
| vgg16_cifar100 | main_flops_pbn | 66.5±0.6 / 61.3±0.9 / 48.8±2.9 | 66.5±0.6 / 61.3±0.9 / 48.8±2.9 | 0.00 | 3/3 |
| vgg16_cifar100 | main_flops_seq_pbn | 70.8±0.3 / 66.7±0.3 / 53.0±2.7 | 70.8±0.3 / 66.7±0.3 / 53.0±2.7 | 0.00 | 3/3 |
| tv_resnet50_imagenet | main_flops_pbn | 66.2±0.3 / 53.2±0.4 / 32.2±0.3 | 66.2±0.3 / 53.3±0.4 / 32.2±0.3 | 0.01 (seed 2, 54 %) | 0/3 |
| tv_resnet50_imagenet | main_flops_seq_pbn | 66.5±0.2 / 52.2±0.2 / 31.6±0.7 | 66.5±0.2 / 52.2±0.2 / 31.7±0.7 | 0.05 (seed 1, 63 %) | 0/3 |
| deit_s_imagenet | vit_mlp_pbn | 78.5±0.1 / 75.9±0.2 / 70.3±0.4 / 59.2±1.2 / 50.6±2.9 | 78.5±0.1 / 75.9±0.2 / 70.3±0.4 / 60.2±2.8 / 50.5±2.8 | 2.72 (seed 0, 50 %) | 0/3 |
| deit_s_imagenet | vit_mlp_pbn_min03 | 78.5±0.1 / 76.0±0.2 / 70.6±0.4 / 65.6±1.5 / 59.6±0.8 | 78.5±0.1 / 76.0±0.2 / 70.6±0.4 / 65.8±1.2 / 59.6±0.8 | 0.48 (seed 0, 50 %) | 0/3 |
| deit_s_imagenet | vit_mlp_seq_pbn | 78.4±0.1 / 73.6±0.2 / 59.9±0.9 / 33.7±5.3 / 21.4±4.9 | 78.4±0.1 / 73.6±0.2 / 59.9±0.9 / 35.4±8.2 / 21.2±4.7 | 5.08 (seed 0, 50 %) | 0/3 |
| deit_s_imagenet | vit_mlp_seq_pbn_min03 | 78.4±0.1 / 73.7±0.3 / 61.6±0.8 / 51.9±2.1 / 46.3±2.2 | 78.4±0.1 / 73.7±0.3 / 61.6±0.8 / 52.3±1.4 / 46.3±2.2 | 1.31 (seed 0, 50 %) | 0/3 |
| deit_b_imagenet | vit_mlp_pbn | 81.8±0.0 / 81.4±0.0 / 80.1±0.1 / 75.9±0.3 / 60.9±2.7 | 81.8±0.0 / 81.4±0.0 / 80.1±0.1 / 76.1±0.2 / 60.8±2.7 | 0.42 (seed 1, 50 %) | 0/3 |
| deit_b_imagenet | vit_mlp_pbn_min03 | 81.8±0.0 / 81.4±0.1 / 79.9±0.1 / 76.2±0.1 / 72.2±0.2 | 81.8±0.0 / 81.4±0.0 / 79.9±0.1 / 76.2±0.1 / 72.2±0.2 | 0.07 (seed 1, 30 %) | 0/3 |
| deit_b_imagenet | vit_mlp_seq_pbn | 81.8±0.0 / 81.6±0.1 / 80.4±0.0 / 76.1±0.5 / 60.3±2.7 | 81.8±0.0 / 81.6±0.1 / 80.4±0.0 / 76.3±0.2 / 60.3±2.7 | 0.56 (seed 1, 50 %) | 0/3 |
| deit_b_imagenet | vit_mlp_seq_pbn_min03 | 81.8±0.0 / 81.6±0.1 / 80.3±0.0 / 76.2±0.1 / 71.1±0.2 | 81.8±0.0 / 81.6±0.1 / 80.3±0.0 / 76.2±0.2 / 71.1±0.2 | 0.17 (seed 0, 50 %) | 0/3 |

Sources: `results/<setting>_seed{0,1,2}/<dir>{,_clean}/suite.json`; targets 30/50/70 (CIFAR), 44/54/63 (ResNet-50), MLP 20/30/40/50/60 (DeiT).


## 2. Reading of each batch

**cifarfloor.** Table F1 settles the attribution. At 70 % the floor-only budget (fixB) differs from the original budget by −0.2 to +0.2
points (means of paired differences) on all five settings with and without the refit, while floor + min keep 0.3 (fixA) loses 3.9 / 0.3 /
1.5 / 5.5 / 0.0 points with the refit and 3.1 / 0.0 / 1.6 / 2.9 / 0.0 without. Over all three budgeted rows and all targets (Table F2) the floor alone
moves means by at most 0.2 points on the CIFAR-10 settings with the refit (0.9 on ResNet-56/C100, 0.4 on VGG-16/C100); without the refit
by at most 0.7 on CIFAR-10 and −1.9 to +4.1 on ResNet-56/C100, where the seed std of the original rows is up to 5.8. VGG-16/C100 is unchanged at 70 % by either correction. Conclusion: the CIFAR loss of fixA comes
from the minimum keep; the floor (estimated offset ≤ 0.005 on CIFAR) is harmless.

**pbn_recal_variants (E1).** Table R1: the reference shift is caused by re-estimating BatchNorm on *clean* images, not by the number of
images. Clean evaluation images barely help even at 5120 images (KL 0.074–0.48), while 320 augmented training images already cut the KL
by ~10–25× (0.006–0.031) and 2048 augmented images bring it to 0.001–0.008 with the reference's accuracy within 0.2 points of the teacher.
Success criterion (CAMPAIGN_WINTER.md): KL ≤ 0.01 and no loss at 70 % against `main_flops` `Causal + LSQ + budget (s=1)`.
- `rtrain2048`: KL max 0.008 → passes; 70 % without refit Δ = +2.3 / +0.8 / 0.0 / +0.7 / +1.1 → passes on all 5 settings. With the refit
  Δ = −0.4 ± 0.5 / +0.3 / +0.1 / +0.4 / +1.8; the ResNet-56/C10 loss comes from seed 1 (84.50 → 83.49; seeds 0/2: −0.29/+0.05), inside the
  seed spread of the profilefix pbn row (std 3.2) but not zero.
- `rtrain320`: accuracy as good as rtrain2048 (Δ at 70 % +2.6/+0.5/+0.5/+1.1/+1.0 without refit; −0.3/+0.2/+0.2/+0.9/+1.8 with), but KL
  0.014 (ResNet-56 C10), 0.031 (ResNet-56 C100) and 0.020 (VGG-16 C100) → fails the KL criterion.
- `reval2048`, `reval5120`: fail both (ResNet-56/C100 at 70 % with refit −2.8 and −2.4, like the original pbn's −2.4).
At 30/50 %, rtrain2048 is at or above the legacy budget everywhere (Table R3; largest gains without the refit on ResNet-56: +2.8 C10 and
+4.1 C100 at 50 %). Verdict: pbn with `--profile_recal_data train --profile_recal_images 2048` can be the CNN default on CIFAR. It is a
single *profiler*, but not a single *re-estimation recipe*: ImageNet keeps its evaluation-transform reference (KL 0.021–0.022; the
`train` option errors on ImageNet), so a fully uniform recipe needs an ImageNet augmented-recal run (code + batch, not planned).

**orderdep (E4b).** Tables O1–O2. (i) `od_main` = `main_flops` and `od_cwrs` = `ablations_flops` exactly (rows and base profiles), so
the 0.7-point gap reproduces in fresh processes of the same code. (ii) `od_alloc`, whose base profile is drawn first in an ablation
process, equals `od_main` exactly: the history of loader draws is the only cause. (iii) With `--fixed_data`, main and ablation history give
bit-identical rows and profiles. Caveats: per seed the legacy gap is larger than the mean gap (max |Δ| 3.7 points on ResNet-56, 1.0 on
VGG-16), and the fixed draw is just another draw: on ResNet-56 it is 1.4/1.3/1.1 points below the legacy main row (per seed up to 4.1).
Calibration-draw variance of the legacy profiler is therefore of the order of the seed std on ResNet-56.

**stream_ablation (E14).** Table S1. On the two ResNet-56 settings the stream target is worth 0.2–0.7 points at 30 %, 0.5–2.4 at 50 % and
3.7–4.3 at 70 % (std of the paired difference ≤ 0.7, every seed in the same direction). On CIFAR ResNet-18 the two targets are equal
within 0.2. The earlier one-teacher local run (0.4/1.4/5.1 on ResNet-56/C10) had the same direction and a similar size at 70 %. Note: these
runs use the unified profiler with the original clean-320 reference (the profilefix pbn profile), not rtrain2048.

**profilefix_clean (E4a).** Table C1. The CIFAR reruns ran on gpu1 (A100-SXM4) where profilefix ran on gpu2 (gpu05/gpu06, A100-PCIe);
all 30 CIFAR suites are bit-identical to profilefix (rows and profiles). The ImageNet reruns ran on h200, a different GPU architecture:
profiles differ in the 3rd–4th significant digit (max abs 2.7e-3 KL on ResNet-50, 1.5e-3 on DeiT; teacher_vs_ref_kl 0.02193 vs
0.02193/0.02142 vs 0.02143/0.02120 vs 0.02119), and the rows follow: ResNet-50 within 0.05, DeiT-B within 0.56, DeiT-S within 0.5 at every
cell except seed 0 at 50 % MLP without a minimum keep (vit_mlp_pbn 60.65 → 63.37; vit_mlp_seq_pbn 39.73 → 44.81). That cell is the
starvation regime the paper already describes (no min keep); with min keep 0.3 it moves ≤ 1.3. Within each process the four DeiT dirs
share one bit-identical profile, as before. So: bit-identical where the hardware class is the same (A100→A100), within noise on H200
except one unstable no-min-keep cell. The paper's "bit-identical in all 36 pairs of independent processes" statement (same partition)
is not contradicted; a cross-architecture claim would be.

## 3. Consequences for the paper and for the remaining batches

- E1 resolved positively → the CIFAR default can switch to pbn + rtrain2048; Table `tab:headline` can be regenerated from
  `main_flops[_seq]_pbn_rtrain2048`. The 14-rule CIFAR tables, components, ablations and KD20 still use the legacy profiler.
- cifarfloor → "the minimum keep causes the CIFAR loss" is now measured.
- orderdep → the 0.7-point gap is reproduced and explained; `--fixed_data` removes it.
- stream_ablation → the [LOCAL] one-teacher claim can be replaced by the 3-seed numbers.
- Recommended changes to later batches: `minkeep_sweep_cifar` and `seeds_extra_cifar` should use the rtrain2048 reference
  (`--profile_recal_data train --profile_recal_images 2048`), otherwise they measure the old clean-320 reference whose 70 % losses are
  already explained. `rules_pbn`, `r18_imagenet`, `minkeep_sweep_imagenet` are ImageNet and unaffected (the `train` option is CIFAR-only).
  A CIFAR rule suite with rtrain2048 (the `rules_pbn` analogue for CIFAR, ~13 rules × 5 settings × 3 seeds) is the missing piece for
  making the CIFAR selection tables consistent with the new default; it is not planned yet.
