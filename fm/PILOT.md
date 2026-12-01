# FM-1 pilot: certified teacher-student deviation, UCI digits MLP-5 (2026-12-01)

Env and versions: `/home/suave101/fm/INSTALL.md` (auto_LiRPA 0.8.0 @ e393035, alpha-beta-CROWN @ b58d83c,
VeryDiff @ 0868455 with Gurobi off, LiNNA @ d993294, torch 2.11.0+cu130, RTX A1000).
Raw data: `fm/results/*.json` (per-point bounds in `rows[*].per_point`). Full table: `fm/results/pilot_table.md`.

## Setup

- **Teacher:** MLP-5 [256,256,128,128,64], seed 0, trained with `experiments/experiment_mlp_suite.train_mlp_teacher` (paper recipe). Test accuracy 98.33%. Checkpoint: `/home/suave101/fm/runs/checkpoints/v2/mlp5_uci_seed0.pth` (sha 4f57918b61a5).
- **Students:** built by the unmodified `run_suite` (main suite, units budget) at 90/70/50/30% of units kept.
  - Ours = "Causal + LSQ + budget (s=1)".
  - DeepAbstract = `run_deepabstract_baseline`.
  - LiNNA (variance basis, L2 coefficients) added as the direct LSQ-style prior work.
  - FC_MLP has no BN, so the captured models are the deployed students. Each is converted to a plain Linear/ReLU net, checked against `forward_with_mask` (max error < 1e-4), and the comparison uses the plain nets.
- **Regions:** B = {x : ‖x−x0‖∞ ≤ ε} ∩ [0,1]^64 around the first 100 correctly classified test points, with ε ∈ {0.01, 0.02, 0.05} (1/2/5% of the input range).
- **Bounds:**
  - δ = sup_B ‖f_T − f_S‖∞, upper-bounded by IBP, CROWN and α-CROWN (20 iterations) on the difference graph D = f_T − f_S.
  - PGD lower bound: 2K signed objectives, 3 restarts, 100 steps.
- **Top-1 criterion (ours, sound):** α-CROWN shows that *both* nets keep the teacher's class c on all of B, using the C matrix over [f_T, f_S].
  - This criterion is capped by the teacher's own certified robustness (98/92/35% at the three ε).
  - A PGD disagreement search marks regions that are provably not equivalent.
- **Soundness check:** PGD lb ≤ every certified δ, and no certified-Top-1 region contains a found disagreement. Both are asserted in code. **Violations: 0 / 3,600 (δ) and 0 / 3,600 (Top-1).**

## Main table (medians over 100 regions; α = α-CROWN)

| keep | ε | method | agr. % | δ α-CROWN | PGD lb | Top-1 cert % | PGD-disagree % |
|---|---|---|---|---|---|---|---|
| 90% | 0.01 | **Ours** | 100.00 | 0.381 | 0.030 | 98 | 0 |
| | | LiNNA | 100.00 | 0.367 | 0.000 | 98 | 0 |
| | | DeepAbstract (80.9% kept) | 98.89 | 1.201 | 0.934 | 97 | 3 |
| 70% | 0.01 | **Ours** | 100.00 | **0.587** | 0.269 | **98** | 1 |
| | | LiNNA | 99.44 | 1.556 | 1.287 | 96 | 4 |
| | | DeepAbstract | 97.78 | 2.919 | 2.645 | 93 | 7 |
| 50% | 0.01 | **Ours** | 99.44 | **0.904** | 0.658 | **98** | 2 |
| | | LiNNA | 98.33 | 2.547 | 2.289 | 90 | 10 |
| | | DeepAbstract | 96.11 | 4.645 | 4.446 | 91 | 9 |
| 30% | 0.01 | **Ours** | 98.61 | **1.901** | 1.657 | **96** | 4 |
| | | LiNNA | 94.72 | 3.633 | 3.276 | 85 | 14 |
| | | DeepAbstract | 86.39 | 8.534 | 8.392 | 79 | 21 |
| 70% | 0.02 | **Ours** | 100.00 | **1.693** | 0.357 | **92** | 4 |
| | | LiNNA | 99.44 | 3.085 | 1.726 | 90 | 8 |
| | | DeepAbstract | 97.78 | 4.132 | 3.200 | 84 | 13 |
| 50% | 0.02 | **Ours** | 99.44 | **2.081** | 0.824 | **92** | 3 |
| | | LiNNA | 98.33 | 4.321 | 3.103 | 83 | 13 |
| | | DeepAbstract | 96.11 | 5.928 | 4.939 | 82 | 15 |
| 30% | 0.02 | **Ours** | 98.61 | **3.025** | 1.953 | **87** | 6 |
| | | LiNNA | 94.72 | 5.486 | 4.155 | 79 | 17 |
| | | DeepAbstract | 86.39 | 9.624 | 8.878 | 73 | 24 |
| 50% | 0.05 | **Ours** | 99.44 | 11.647 | 1.374 | 34 | 21 |
| | | LiNNA | 98.33 | 17.467 | 6.194 | 18 | 40 |
| | | DeepAbstract | 96.11 | 15.663 | 6.619 | 26 | 39 |

At ε = 0.05 the certified δ (11–17) far exceeds the PGD lower bound for every method, so the bound is dominated by relaxation looseness there. Treat ε = 0.05 as out of range for the difference-graph method.

**Timings.** Batched over 100 properties on the A1000, a property takes:
- CROWN: 2–4 ms
- α-CROWN: 0.1–3 s
- PGD: about 13 ms per point

A single property including `BoundedModule` construction takes CROWN 0.5–2 s and α-CROWN 10–20 s (20 iterations, GPU). The single-property cost is dominated by overhead, so batch the regions.

Each (student, ε) row ran in 3–5 min. The whole pilot took 100 min on the GPU, plus 18 min of CPU for LiNNA.

## Findings

1. **Ranking:** ours < LiNNA < DeepAbstract in certified δ at every keep level ≤ 70% and ε ≤ 0.02, with about 2–4× smaller δ than DeepAbstract.
   - It mirrors the ranking by agreement, as the brief predicted.
   - At 90% kept, ours and LiNNA tie: LiNNA's 10% removal drops only units it can reproduce exactly (PGD lb = 0).
2. **The difference graph has a relaxation floor.** LiNNA-90% is *functionally identical* to the teacher on B (PGD lb = 0), yet α-CROWN certifies only δ ≈ 0.37 at ε = 0.01.
   - Independent relaxation of the two branches loses their correlation (ReluDiff's motivation).
   - Consequence: for small deviations the certified δ measures the verifier, not the student. Ours-90% has PGD 0.03 but certified 0.38.
   - The paper needs a differential verifier for this regime (next point).
3. **VeryDiff (differential zonotopes, Gurobi off)** removes most of that slack. ε = 0.02, first 10 regions, 30 s timeout:
   - **Top-1 equivalence:**
     - ours-90% and ours-50%: SAFE 10/10, about 0.03 s each. α-CROWN certified only ≈ 92% at this ε, which is the teacher-robustness cap.
     - DeepAbstract-90%: 9/10 SAFE, 1 timeout.
     - DeepAbstract-50%: 7 SAFE / **3 UNSAFE**. The 3 counterexamples are exactly the regions where our PGD found disagreements.
   - **ε-equivalence:**
     - ours-90%: VeryDiff proves ‖f_T−f_S‖∞ ≤ (PGD + α-CROWN)/2 on 10/10 regions, about 0.01 s each, so it is strictly tighter than α-CROWN.
     - ours-50%: it proves δ_α on 8/10 regions; the midpoint times out.
     - DeepAbstract: it proves δ_α on 10/10 at 90% kept but only 1/10 at 50% kept (the rest timed out).
   - **No contradictions with CROWN or PGD** (0 consistency violations). Files: `fm/results/verydiff_{ours,da}_eps0.02.json`.
4. **α,β-CROWN BaB (CPU, 60 s cap)** decided the 3 DeepAbstract-50% / ε = 0.02 regions that α-CROWN left undecided. All 3 came back verified: "unsat", meaning the region where the class changes is empty. Each took 4–7 s. File: `fm/results/abcrown_da50_eps0.02.json`.
   - The pipeline runs end to end, from block-diagonal ONNX through VNNLIB to abcrown.

## Residual lemma check (`python -m fm.lemma_check`; `fm/results/lemma_check.json`)

**Setup.** Each MLP-5 layer l was restructured alone with the repo's LSQ (`build_restructured_model`, fold "lsq"), keeping a random 50% of units. The check compares teacher and student pre-activations of layer l+1 on all 360 test points, in float64.

- **(L1) exact for any ridge:** y − y' = W(h − A h_K − c) with max error 4e-15 to 3e-14, on all 5 layers and ridge ∈ {1e-3, 1e-6, 0}.
- **(L2) the brief's form**, y − y' = W_R(h_R − A_RK h_K − c_R):
  - It holds only when the kept rows of the repair are the identity (A_KK = I, c_K = 0), i.e. at ridge 0.
  - With the pipeline's ridge λ = 1e-3·tr(Σ_KK)/|K|, the kept rows add W_K((I − A_KK)h_K − c_K). That term is 2–9% of the difference: max |W_K r_K| is 3e-3 to 8e-2 against a total max difference of 0.18–2.5.
  - At ridge 0, L2 is exact (≤ 8e-10) on layers 1–4.
  - Layer 0 shows a residual of 8.6e-4 even at ridge 0. Cause: 7 kept units are dead (constant 0) on the 2,048 calibration samples, so A_kk = 0 for them, yet they fire on some test inputs.
- **Conditions:**
  1. Single restructured layer, or the first restructured layer, so the kept units' activations equal the teacher's. Verified: difference exactly 0.
  2. No BN between l and l+1, or the check is pre-recalibration.
  3. For the dropped-only form: ridge = 0 and Σ_KK nonsingular, i.e. no kept unit is constant on the calibration set.
  - Otherwise, state the lemma with the full residual (L1), which needs none of these.
- **The lemma pays off for certification.** CROWN on the teacher-only residual net x ↦ W r(x) gives a δ 1.04–5.3× smaller than CROWN on the difference graph for the same one-layer student. The ratio grows with depth and ε, e.g. layer 3 at ε = 0.05: 1.47 against 7.98.

## MNIST-scale timing probe (`fm/results/mnist_timing.json`; CPU, 3 threads)

- **Setup:** teacher 784-[100]×5-10, trained for 2 epochs (94.1% accuracy). Student: 50% of units kept, top-variance selection + LSQ (agreement 95.1%). 5 properties.
- **Single-property time:** CROWN about 0.04 s, α-CROWN 0.9–1.1 s.
- **δ median:** 0.53 / 0.72 / 1.15 at ε = 0.002 / 0.005 / 0.01 (PGD 0.52 / 0.61 / 0.82). Top-1 certified 100% on these 5 points.

MNIST MLP queries are cheap: the planned 7,200-query grid is about 2 GPU-hours with batching.
