# Unified sensitivity profiler (`--profile_ref bnrecal`) and the `profilefix` / `cifarfloor` batches

Status: design note for uncommitted working-tree changes on `explore` (base 5720541). Sources are cited per
statement. **[inferred]** marks reasoning that is not directly shown by code or a stored result.
No cluster results exist yet for either batch.

## 1. What was wrong with the old profiler

`profile_layer_sensitivity` (`src/utils/CausalRestructuringMethod.py`, `reference="teacher"`, the paper behaviour):

- **Shared offset (the "floor").** Every (layer, keep) point re-estimates *all* BN statistics on fresh batches of
  the augmented train loader and is compared by KL with the *unmodified* teacher; keep 1.0 is never measured and is
  stored as 0. The BN re-estimation alone moves the output, so every curve gets the same jump between keep 1.0 and
  the first profiled keep (docstring in `CausalRestructuringMethod.py`; diagnosis in `explore_results/R50_BUDGET.md`
  §1a). On ImageNet ResNet-50 that offset is ~0.017-0.022 in all 32 layers, about 2/3 of the signal at keep 0.5;
  the greedy allocator turns it into a per-layer "opening cost" and starves a few layers (`R50_BUDGET.md` §1a-1b).
  On CIFAR it is small in absolute terms (<= ~0.005 KL, `R50_BUDGET.md` table).
- **Offset only estimated, never measured.** The existing fix (`--budget_floor auto`, `src/utils/budget.py`)
  subtracts `min_l KL(largest keep < 1)` as an estimate; `R50_BUDGET.md` §4 lists this as an open uncertainty and
  names the cleaner fix: profile keep 1.0 with the same BN re-estimation, or use eval-transform batches.
- **Data draws depended on the run's history.** Calibration images (LSQ statistics, the profile, the sequential
  refit images) were drawn from the training loader after `seed_all(0)` only; the loader's own shuffle generator
  was not reset, so a profile could depend on what the process had drawn before (help text of `--fixed_data` in
  `experiments/experiment_restructuring_suite.py`; docstring of
  `tests/test_profiler_unified.py::test_suite_fixed_data_same_numbers_in_any_config_order`, which attributes a
  reviewer-reported 0.7-point gap to this). **Reproduced locally, at the profile level:** the suite runs its
  configs in a fixed order (ours s=1 before s=0.3, whatever the `--main_configs` order), so the s=1 profile is
  always drawn first and is identical across suites (`explore_results/profiler_fix/`: the legacy `ours` rows are
  88.22 / 79.12 / 53.87 in `legacy_ours`, `legacy_ours_rep` and `legacy_s03_ours`, `run_local.out`). The s=0.3
  profile, however, differs depending on whether ours ran before it in the same process: paper mode,
  `--main_configs s03` alone vs `--main_configs s03 ours` give different `lsq_s0.3_...` profiles
  (`tests/test_profiler_unified.py::test_suite_fixed_data_same_numbers_in_any_config_order`, synthetic data,
  random teacher). At the function level, `test_profile_independent_of_loader_history` shows the same thing.
  The 0.7-point accuracy gap itself was **not** reproduced locally; only the profile dependence was.

## 2. What the change does (all opt-in; defaults reproduce the paper)

`src/utils/CausalRestructuringMethod.py`
- `reseed_loader`, `draw_batches`: reseed the global torch RNG and the loader's generator, then take the first
  n images of one pass (small loader: overlapping fallback).
- `profile_layer_sensitivity(..., reference, recal_loader, data_seed, diag)`. With `reference="bnrecal"`:
  `recal_batches` batches are drawn **once** (seeded) and reused for every point; the KL images are the next
  `num_samples` images of the same pass (disjoint when the loader is large enough); the reference is the teacher
  after the **same** BN re-estimation with nothing pruned. Keep 1.0 is then 0 by construction, so the shared
  offset is removed at the source instead of estimated afterwards. `diag` records the teacher-vs-reference KL and
  accuracies (the old offset, now measured). With `reference="teacher"` and a `data_seed`, the loaders are
  reseeded before the KL draw and before every point's re-estimation.

`experiments/experiment_restructuring_suite.py`
- `--profile_ref {teacher,bnrecal}` (default `teacher`). `bnrecal` profiles on the **validation loader**
  (eval transform; per the code comment, on ImageNet the unshuffled calibration subset) and **implies
  `--fixed_data`**. Recorded in `suite.json` `config.profile_ref`; diagnostics in `profile_diag[<key>]`.
- `--fixed_data`: `fresh()` reseeds the training loader before each calibration draw (activation stats,
  profile, seq-refit images). Recorded as `config.fixed_data`.
- Profile cache keys get a suffix (`_refbnrecal` or `_fixed`), so `--sens_from` never mixes these profiles with
  the paper's.
- Unrelated to the profiler but in the same diff: `--seq_stream_weight {div,g2}` (post-BN, g^2-weighted stream
  refit, `src/utils/seqlsq.py::_fit_post_bn`, tests in `tests/test_seqlsq_g2.py`), `--seq_head_ridge`,
  `--dump_kept` (used by `experiments/vit_kept_unit_stats.py`), and seq-refit time is now timed as `"seq"`
  separately from `"repair"`.

`experiments/aggregate_results.py`
- Rows of `profile_ref` runs with budget `"sens"` get the suffix ` [profile:bnrecal]` (before any budget-fix tag)
  and, like the `[floor...]` variants, are kept out of the paired-test family (`is_fix_variant`).

## 3. The batches (`hpc/make_plans.py`, `hpc/config.sh`; opt-in, not in `PHASES`)

### `cifarfloor` — `hpc/plans/cifarfloor.txt` (30 tasks)
Question (comment in `make_plans.py`): is the CIFAR loss of fixA (floor + min keep 0.3, batch `cifarfix`) caused
by the floor or by the min keep? The paper reports that fixA costs up to 5.5 points at 70% on CIFAR and states
that attributing this to the min keep "is a hypothesis, not a measurement" because only the combined correction
was run (`results/restructuring_paper.tex`, §`sec:results-cifarfix`).
Design: 5 CIFAR settings x seeds 0-2 x {no seq, seq}; `--main_configs ours s03 budget` with
`--budget_floor auto` only (= fixB); paper profiles reused (`--sens_from .../main_flops/suite.json`); out_dirs
`main_flops_fixB` / `main_flops_seq_fixB`; rows tagged `[floor]`. Resources: 2 h / 60G / 12 CPUs
(`hpc/config.sh`). Supporting evidence that the floor alone is not a no-op on CIFAR:
`explore_results/budget_diag/floor_only_cifar_diff.txt` (mean |dkeep| up to ~0.18, single layers up to 0.88 at
mild targets; `R50_BUDGET.md` "Correction to an earlier guess").

### `profilefix` — `hpc/plans/profilefix.txt` (60 tasks)
Question: does removing the offset at the source (unified profiler) recover what fixA does on ImageNet without
the CIFAR cost, i.e. with **no** floor and **no** min keep? **[inferred from the plan design and comments]**
- CIFAR: 5 settings x seeds 0-2 x {no seq, seq}, `--main_configs ours --profile_ref bnrecal`
  (30 tasks; out_dirs `main_flops_pbn`, `main_flops_seq_pbn`).
- ResNet-50 ImageNet: seeds 0-2 x {no seq, seq}, targets 44 54 63 (6 tasks; same out_dir pattern).
- DeiT-S / DeiT-B (`--suite vit --budget_metric mlp`): seeds 0-2 x {`pbn`, `pbn_min03` (+`--budget_min_keep 0.3`)}
  x {no seq, seq} (24 tasks; out_dirs `vit_mlp*_pbn*`). Transformers have no BN, so for them the change is the
  seeded eval-transform data rather than offset removal **[inferred from the code: no BN to re-estimate]**.
- The seq line reuses the no-seq line's profile via `--sens_from .../*_pbn/suite.json` when it exists, else
  re-profiles (deterministic, same numbers). Resources: 6 h / 60G / 12 CPUs; timing rationale in `hpc/config.sh`.

## 4. Expected outcomes and how to read the results

Run `experiments/aggregate_results.py` over the new out_dirs; compare within the same (model, dataset, seed,
target):
- `cifarfloor`: `<config> [floor]` vs the original row (no fix) vs `[floor+min0.3]` (cifarfix).
  If `[floor]` matches the original at 70% while `[floor+min0.3]` loses, the min keep caused the CIFAR loss
  (the paper's hypothesis). If `[floor]` also loses, the floor itself hurts on CIFAR. Expected: the former
  **[inferred: the paper's hypothesis, untested]**.
- `profilefix`: `... [profile:bnrecal]` vs the original and vs `[floor+min0.3]`. Success criteria
  **[inferred]**: on ResNet-50 close to fixA (paper: 64.6/52.3/32.4% vs 48.5/25.8/6.9% original); on CIFAR no
  loss vs the original budget at 70%. Check `profile_diag.teacher_vs_ref_kl` per run to see the offset that was
  removed. ViT: compare `pbn` and `pbn_min03` with vitfix's fixA/fixB rows.
- Local smoke evidence (ResNet-56 / CIFAR-10 seed 0 only, one seed, `explore_results/profiler_fix/run_local.out`,
  `ours` row at 30/50/70%):

  | run | acc | note |
  |---|---|---|
  | legacy_ours | 88.22 / 79.12 / 53.87 | paper profiler |
  | fixed_ours | 88.01 / 82.51 / 62.35 | `--fixed_data` only (different draws) |
  | bnrecal_ours (= _rep) | 89.56 / 83.15 / 55.39 | unified profiler, bit-identical on repeat |
  | legacy_fixA / fixB / minkeep | 88.50/81.77/55.90 · 88.28/79.75/53.87 · 89.17/81.77/55.90 | legacy profile reused |
  | legacy_ours_seq / bnrecal_ours_seq | 92.50/89.32/81.63 · 92.96/90.52/82.28 | with seq refit |
  | topscore_uniform | 88.91 / 80.12 / 57.11 | uniform baseline |

  `fixed_ours` vs `legacy_ours` (+3.4 / +8.5 at 50/70% from a change of calibration draws alone) suggests the
  CIFAR budget rows are sensitive to which images are drawn **[inferred; one seed]**; read cluster differences
  of a few points with that variance in mind and use the 3-seed means.

## 5. Open issues / uncertainty

- **Test history:** the first version of the suite-level test asserted that the legacy *s=1* profile differs
  between `--main_configs ours` and `--main_configs s03 ours`. It failed: because of the fixed config order that
  profile is always drawn first. The assertion now compares the *s=0.3* profile (alone vs after ours), which does
  depend on the history and passes; the `--fixed_data` / `bnrecal` assertions are unchanged.
- `bnrecal_ours` diag on ResNet-56/CIFAR-10: teacher_vs_ref_kl 0.141, teacher acc 0.941 vs reference 0.912 on 512
  KL images, 320 recal images (`profiler_fix/bnrecal_ours/suite.json`). That is far larger than the legacy floor
  on this model (~0.0005, `R50_BUDGET.md`), so the reference itself is a visibly degraded model; whether a larger
  recal set (HPC uses a larger eval batch size, so more recal images **[inferred]**) shrinks this is unmeasured.
- No ImageNet / transformer result for the unified profiler exists yet; everything in §4 beyond the one-seed
  local table is expectation.
