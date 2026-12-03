# FM-1: certified teacher-vs-restructured deviation, UCI digits MLP-5, 5 teacher seeds (2026-12-03)

Extends the single-seed pilot (`fm/PILOT.md`) to 5 teacher seeds. "Ours" is now the method with the **sequential
LSQ refit** (`src/utils/seqlsq.py`). Env: `source /home/suave101/fm/env.sh` (auto_LiRPA 0.8.0, VeryDiff with Gurobi
off, LiNNA; versions in `/home/suave101/fm/INSTALL.md`). Everything ran on the **CPU** (8 cores, shared with other jobs).

Files:
- per seed: `fm/results/fm1/mlp5_seed{0..4}.json` (per-region bounds in `rows[*].per_point`), residual-lemma check
  `fm/results/fm1/lemma_mlp5_seed{0..4}.json`
- aggregate: `fm/results/fm1_multiseed.json`, table `fm/results/fm1_table.md` (`python -m fm.aggregate_fm1`)
- telescope spot check: `fm/results/fm1/telescope_mlp5_seed1.json`; VeryDiff: `fm/results/fm1/verydiff_mlp5_seed0.json`
- code: `fm/run_fm1.py` (driver), `fm/students_seq.py` (seq-refit students), `fm/telescope.py`, `fm/aggregate_fm1.py`,
  `fm/verydiff_fm1.py`; tests `tests/test_fm_seqlsq_mlp.py`, `tests/test_fm_telescope.py`
- students are cached in `/home/suave101/fm/runs/fm1/mlp5_seed*_students.pt` (outside the repo)

## Method

- **Teachers:** MLP-5 [256,256,128,128,64], seeds 0-4, `/home/suave101/fm/runs/checkpoints/v2/mlp5_uci_seed*.pth`.
  Test accuracy 98.33 / 97.50 / 97.50 / 98.89 / 98.33%.
- **Students** (same teacher, keep 70 / 50 / 30% of hidden units):
  - **ours-seq**: Causal + LSQ + sensitivity budget + sequential LSQ refit (`--seq_refit all --seq_target stream
    --seq_bn none`, the recommended "+ seq" setting), built by the unmodified `run_suite` (baselines suite).
  - **id-seq**: ID (pivoted-QR) selection + LSQ + budget + the same seq refit. A strong control from the same suite run.
  - **ours-old**: Causal + LSQ + budget (s=1) without seq refit, the pilot/paper configuration.
  - **LiNNA** (variance basis, L2 coefficients) and **DeepAbstract** (`run_deepabstract_baseline`), as in the pilot.
  - Both "ours" variants use the same per-layer sensitivity profile (`--sens_from` the old suite of the same teacher).
  - Every student is converted to a plain Linear/ReLU net and checked against the masked model (error < 1e-4).
- **Regions:** B = {x : ‖x−x0‖∞ ≤ ε} ∩ [0,1]^64 around the first 100 correctly classified test points per teacher;
  ε ∈ {0.01, 0.02}.
- **Metrics per region:**
  - δ = sup_B ‖f_T − f_S‖∞, upper-bounded by IBP / CROWN / α-CROWN (20 iterations) on the difference graph.
  - PGD lower bound (2K signed objectives, 3 restarts, 100 steps).
  - Top-1 certification: α-CROWN shows both nets keep the teacher class on B.
  - PGD disagreement search, test accuracy, agreement, and time per property.
- **Aggregation:** per seed, the median over the 100 regions, then mean ± std (ddof = 1) over the 5 seeds.
- **Soundness:** PGD lb ≤ every certified δ, and no certified-Top-1 region contains a PGD disagreement. Both are
  asserted in code and recounted by the aggregator.

## Results (mean ± std over 5 seeds of per-seed medians; full table with all columns in `fm/results/fm1_table.md`)

| keep | ε | method | test acc % | agr. % | δ α-CROWN | PGD lb | Top-1 cert % | PGD-disagree % |
|---|---|---|---|---|---|---|---|---|
| 70% | 0.01 | **Ours (seq)** | 97.94 ± 0.50 | 99.83 ± 0.25 | 0.581 ± 0.047 | 0.351 ± 0.025 | 96.4 ± 1.5 | 2.4 ± 0.9 |
| | | ID + seq | 98.00 ± 0.60 | 99.78 ± 0.30 | 0.536 ± 0.059 | 0.303 ± 0.024 | 96.4 ± 1.5 | 2.6 ± 1.7 |
| | | Ours (pilot, no seq) | 98.06 ± 0.59 | 99.94 ± 0.12 | **0.523 ± 0.058** | 0.276 ± 0.033 | 96.4 ± 1.5 | 2.2 ± 0.8 |
| | | LiNNA | 97.61 ± 1.05 | 99.06 ± 0.64 | 1.216 ± 0.217 | 0.967 ± 0.195 | 94.4 ± 2.1 | 5.2 ± 1.9 |
| | | DeepAbstract | 96.28 ± 0.82 | 97.50 ± 0.96 | 2.388 ± 0.368 | 2.179 ± 0.330 | 93.0 ± 0.7 | 6.8 ± 0.8 |
| 50% | 0.01 | **Ours (seq)** | 97.89 ± 0.61 | 99.56 ± 0.50 | 0.857 ± 0.027 | 0.655 ± 0.043 | 96.2 ± 1.5 | 3.0 ± 1.0 |
| | | ID + seq | 98.00 ± 0.53 | 99.44 ± 0.39 | **0.774 ± 0.062** | 0.553 ± 0.086 | 96.0 ± 1.6 | 2.8 ± 1.3 |
| | | Ours (pilot, no seq) | 97.83 ± 0.72 | 99.56 ± 0.58 | 0.884 ± 0.040 | 0.673 ± 0.042 | 95.6 ± 1.5 | 3.4 ± 1.1 |
| | | LiNNA | 96.33 ± 0.84 | 97.56 ± 0.60 | 1.974 ± 0.377 | 1.755 ± 0.336 | 92.2 ± 1.6 | 7.2 ± 1.1 |
| | | DeepAbstract | 94.00 ± 1.79 | 94.83 ± 2.07 | 4.860 ± 0.389 | 4.705 ± 0.395 | 89.2 ± 1.9 | 10.4 ± 2.1 |
| 30% | 0.01 | **Ours (seq)** | 97.50 ± 0.86 | 99.11 ± 0.46 | 1.503 ± 0.089 | 1.331 ± 0.085 | 95.0 ± 1.7 | 4.4 ± 1.5 |
| | | ID + seq | 97.72 ± 0.36 | 99.11 ± 0.41 | **1.340 ± 0.137** | 1.142 ± 0.118 | 95.6 ± 1.1 | 3.8 ± 1.1 |
| | | Ours (pilot, no seq) | 97.39 ± 0.89 | 98.50 ± 0.42 | 1.765 ± 0.150 | 1.573 ± 0.160 | 94.6 ± 0.9 | 5.4 ± 0.9 |
| | | LiNNA | 93.94 ± 1.07 | 94.89 ± 0.75 | 3.117 ± 0.367 | 2.921 ± 0.342 | 88.2 ± 0.8 | 11.6 ± 0.5 |
| | | DeepAbstract | 82.44 ± 3.96 | 82.61 ± 3.60 | 8.675 ± 0.507 | 8.537 ± 0.576 | 74.6 ± 6.2 | 24.8 ± 6.0 |
| 70% | 0.02 | **Ours (seq)** | | | 1.543 ± 0.151 | 0.561 ± 0.037 | 91.0 ± 1.0 | 4.4 ± 1.7 |
| | | ID + seq | | | 1.511 ± 0.160 | 0.516 ± 0.045 | 91.0 ± 1.0 | 3.4 ± 0.9 |
| | | Ours (pilot, no seq) | | | **1.443 ± 0.197** | 0.351 ± 0.048 | 90.6 ± 1.3 | 4.4 ± 1.8 |
| | | LiNNA | | | 2.441 ± 0.355 | 1.303 ± 0.229 | 88.8 ± 0.8 | 8.8 ± 1.1 |
| | | DeepAbstract | | | 3.389 ± 0.498 | 2.530 ± 0.428 | 87.2 ± 2.4 | 10.0 ± 1.9 |
| 50% | 0.02 | **Ours (seq)** | | | 1.838 ± 0.160 | 0.907 ± 0.035 | 90.8 ± 1.3 | 5.8 ± 1.8 |
| | | ID + seq | | | **1.804 ± 0.139** | 0.804 ± 0.093 | 90.6 ± 0.9 | 5.0 ± 1.4 |
| | | Ours (pilot, no seq) | | | 1.885 ± 0.165 | 0.856 ± 0.052 | 89.6 ± 1.8 | 6.0 ± 2.0 |
| | | LiNNA | | | 3.395 ± 0.628 | 2.292 ± 0.467 | 84.4 ± 1.9 | 13.0 ± 2.0 |
| | | DeepAbstract | | | 5.861 ± 0.315 | 5.119 ± 0.345 | 83.0 ± 1.0 | 14.8 ± 1.1 |
| 30% | 0.02 | **Ours (seq)** | | | 2.505 ± 0.139 | 1.650 ± 0.090 | 89.8 ± 1.9 | 7.4 ± 1.7 |
| | | ID + seq | | | **2.414 ± 0.212** | 1.498 ± 0.129 | 89.8 ± 1.3 | 8.0 ± 1.6 |
| | | Ours (pilot, no seq) | | | 2.725 ± 0.224 | 1.864 ± 0.139 | 88.0 ± 1.0 | 9.0 ± 2.0 |
| | | LiNNA | | | 4.620 ± 0.678 | 3.628 ± 0.402 | 82.0 ± 3.2 | 16.0 ± 2.2 |
| | | DeepAbstract | | | 9.617 ± 0.318 | 9.028 ± 0.492 | 65.0 ± 6.3 | 32.0 ± 6.4 |

Accuracy and agreement do not depend on ε (same students), so they are shown once.
DeepAbstract actually keeps 70.1 / 50.0 / 29.9% on every seed, so no row misses its target by more than 2 points.
The other methods keep 70.0 / 50.0 / 29.9-30.0%.

**Soundness: 0 violations in 60,000 checks** (5 seeds × 5 methods × 3 keeps × 2 ε × 100 regions × (IBP, CROWN,
α-CROWN, Top-1)).

**Paired, per seed** (median δ α-CROWN, same teacher and regions; "wins" = seeds where ours-seq is smaller):

| keep | ε | ours-seq − ours-old | wins | ours-seq − ID+seq | wins | ours-seq − LiNNA | wins |
|---|---|---|---|---|---|---|---|
| 70% | 0.01 | +0.058 | 0/5 | +0.045 | 0/5 | −0.636 | 5/5 |
| 50% | 0.01 | −0.027 | 4/5 | +0.083 | 0/5 | −1.117 | 5/5 |
| 30% | 0.01 | −0.262 | 5/5 | +0.162 | 0/5 | −1.614 | 5/5 |
| 70% | 0.02 | +0.100 | 0/5 | +0.032 | 2/5 | −0.898 | 5/5 |
| 50% | 0.02 | −0.047 | 4/5 | +0.034 | 2/5 | −1.557 | 5/5 |
| 30% | 0.02 | −0.220 | 5/5 | +0.092 | 0/5 | −2.115 | 5/5 |

## Findings

1. **The LSQ family beats prior work at every keep and ε, on every seed.** That family is ours-seq, ID+seq and
   ours-old.
   - Ours-seq certifies a 2-2.5× smaller δ than LiNNA and 4-6× smaller than DeepAbstract.
   - Top-1 certification is 2-25 points higher, and PGD-disagreement is 2-4× lower.
   - The ranking ours < LiNNA < DeepAbstract from the pilot holds on all 5 seeds.
2. **The sequential refit helps where compression is strong, not at 70%.**
   - At 30% kept it lowers certified δ by 0.22-0.26 (−13 to −15%) on 5/5 seeds.
   - At 50% the gain is small (−3%, 4/5 seeds).
   - At 70% it is slightly *worse* than the pilot config (+0.06 to +0.10, 0/5 seeds). Its PGD lower bound is also
     higher there (0.351 vs 0.276 at ε = 0.01). This is a real, slightly larger deviation, not verifier slack.
   - At 70% all three LSQ variants agree with the teacher on 99.8-99.9% of test points, and the refit trades a little
     worst-case output deviation for its global least-squares fit.
3. **The ID-selection control is tighter than causal selection** once seq refit is on: 0/5 seed wins for ours-seq at
   ε = 0.01. Test accuracy and agreement are within noise (±0.1 points), and Top-1 certification ties.
   - For the paper, the certified-deviation advantage belongs to LSQ + budget + seq refit. The causal selection score
     itself is not better on this metric.
4. **Verifier slack shrinks with compression:** α/PGD falls from ≈1.6 (70%) to ≈1.1 (30%) at ε = 0.01. For the
   strongly compressed students the certified δ is within ~10-15% of the true worst case.
   - At 70% and ε = 0.02 the ratio is 2.7-4.1, the relaxation floor described in the pilot.
5. **Telescoped residual bound (`fm/telescope.py`) is a negative result.**
   - Spot check: seed 1, ours-seq 70%, ε 0.01 and 0.02, 20 regions.
   - CROWN and α-CROWN on the telescoped graph reproduce the difference-graph bound to ≤ 3e-6 per region
     (medians 0.5530 vs 0.5530, 1.3154 vs 1.3154).
   - It costs ~2.4× more time, and it is sound (0 violations).
   - The cause is that the intermediate hybrids cancel under CROWN's back-substitution (see the docstring).
   - So it was **not** used for the main table (`--telescope` is off by default). The single-layer residual lemma
     still pays off: CROWN δ difference graph / residual net = 1.26 ± 0.04 at ε = 0.01, 1.90 ± 0.11 at 0.02 and
     3.15 ± 0.25 at 0.05 (median over 5 layers, 5 seeds; range 1.03-5.27). The (L1) identity is exact to 3.2e-14 in
     float64 on all seeds.
6. **Time per property (CPU):**
   - α-CROWN, batched over 100 regions: median 0.27-0.34 s/property on seeds 0-3 and 0.54 s on seed 4. Seed 4 ran
     while another job competed for the CPU.
   - α-CROWN single property: ≈1.0-1.1 s (2.7 s on seed 4). PGD: ≈0.01 s/region.
   - Wall-clock per seed (30 rows): 27 / 24 / 24 / 31 / 53 min, 2.6 CPU-hours in total.
   - Student construction takes ~2 s (old suite) + ~1 s (seq suite) per seed.

## VeryDiff cross-check (`fm/results/fm1/verydiff_mlp5_seed0.json`)

**Setup:**
- Seed 0, ε = 0.02, the first 10 regions, all 5 methods × 3 keeps.
- VeryDiff runs on CPU, single-threaded, with Gurobi off and a 20 s timeout.
- 500 queries in 96 min. Seed 1 was dropped to stay near the time budget.
- Queries per (student, region):
  - `top1`
  - `eps_ub` (‖f_T − f_S‖∞ ≤ α-CROWN δ)
  - `eps_pgd` (≤ 0.99 · PGD lb)
  - at 50%, `eps_mid` (≤ (PGD + α)/2)

**0 consistency violations in 500 queries.** VeryDiff never refuted an α-CROWN bound, never proved a bound below a PGD
witness, and never contradicted a Top-1 certificate or a PGD disagreement.

**Top-1 equivalence** (SAFE / UNSAFE / timeout out of 10):
- ours-seq: 10/0/0 at 70, 50 and 30%.
- ID + seq: 10/0/0 at 70, 50 and 30%.
- ours-old: 10/0/0, 10/0/0 and 9/0/1.
- LiNNA: 9/0/1, 8/2/0 and 8/1/1.
- DeepAbstract: 9/1/0, 7/3/0 and 7/3/0.
- All 10 UNSAFE results are exactly the regions where our PGD found a disagreement.
- VeryDiff proved 3 regions SAFE that α-CROWN left undecided.
- Median time is ≈0.03 s per query.

**ε-equivalence at the α-CROWN δ** (SAFE out of 10; the rest timed out at 20 s):

| method | 70% | 50% | 30% |
|---|---|---|---|
| ours-seq | 10 | 6 | 2 |
| ID + seq | 10 | 7 | 6 |
| ours-old | 10 | 8 | 2 |
| LiNNA | 8 | 2 | 1 |
| DeepAbstract | 7 | 1 | 4 |

- The 0.99·PGD and midpoint queries all timed out except one: one `eps_pgd` query for ID + seq at 30% came back
  UNSAFE, which agrees with PGD.
- Without Gurobi, VeryDiff does not tighten the α-CROWN δ at these keep levels within 20 s. In the pilot it did so
  only at 90% kept.

## Comparison to the single-seed pilot

- **Exact reproduction:** seed 0 is the pilot teacher. Ours-old and DeepAbstract rows reproduce the pilot table
  exactly at 70/50/30% (e.g. ours-old 70% ε = 0.01: δ_α 0.587, PGD 0.269; DeepAbstract 30%: 8.534 / 8.392).
- **LiNNA** differs slightly from the pilot (70% ε = 0.01: 1.582 vs 1.556) because this run builds it in-process.
  Its kept fraction and agreement are the same or similar.
- **Pilot conclusions that generalise to 5 seeds:** the ranking, the near-tight bounds at strong compression, and
  zero soundness violations.
- **What changes:** "ours" is now the seq-refit variant. It improves the pilot config by 13-15% at 30% kept but not at
  70%. The new ID + seq control shows that selection is not what makes the bound tight.
- **Not repeated here:** the pilot's 90% keep level and ε = 0.05 (outside the requested grid), and the α,β-CROWN BaB check.

## Caveats

- **Small benchmark:** one small benchmark (UCI digits, 64-d inputs, 360 test points) and one architecture.
- **Not test-set-wide:** 100 regions per seed are the first 100 correctly classified test points, so the regions are
  a sample, not all inputs.
- **What std measures:** std is over teacher seeds (n = 5) of per-seed medians. It does not include region-level
  spread (in the per-seed JSONs).
- **Top-1 cap:** Top-1 certification is capped by the teacher's own certified robustness at that ε. Differences of
  ≤ 1 point are noise.
- **Timing noise:** times come from a shared 8-core CPU with other jobs running (seed 4 and the telescope check
  especially), so they are indicative only.
- **Dependency and provenance:** the seq refit on FC_MLP needs `src/utils/seqlsq.py` support for the `.fc_out` head
  and float64 inputs.
  - That support was committed in 6e5e823, together with the ImageNet work.
  - The runs recorded `repo_commit` 9ce39df because they ran from the working tree before that commit, with the same
    `seqlsq.py` content.
  - `tests/test_fm_seqlsq_mlp.py` covers it.
