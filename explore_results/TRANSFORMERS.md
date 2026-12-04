# Training-free restructuring of vision transformers (ViT / DeiT on ImageNet-1k)

Status (2026-12-03): the pipeline, unit tests, local smoke runs and HPC plans are done. **No ImageNet numbers yet.**
Those come from the `vit` / `vitseq` phases on the cluster (commands at the end).

## 1. What we compare against

Both methods prune **MLP hidden neurons** of ViT/DeiT (fc1 rows plus fc2 columns), physically and without retraining:

| Method | Selection | Compensation | Allocation |
|---|---|---|---|
| VBP (Berisha et al., ICCV 2025, arXiv 2507.12988) | lowest activation variance | mean shift: `b2 += W2[:,P] mu_P` (no weight update) | global ranking over all MLPs |
| DVBP + OB²C (Lee, Choo, Jeon, ECCV 2026, arXiv 2608.17657) | hybrid `(1-p) var + p denoised var`; the denoised variance is the covariance diagonal after hard-thresholding eigenvalues at the Marchenko–Pastur edge (noise from the median eigenvalue, Gavish–Donoho; aspect ratio d/N with N = **images**) | OB²C: OBC on the centred covariance `C`, plus the optimal bias `(W - Ŵ) mu` | global ranking, p = pruning ratio |

Their protocol: timm DeiT-T/S/B weights (the official DeiT checkpoints); **8192 calibration images** from ImageNet-train at a fixed seed, no augmentation; ImageNet-val top-1 measured right after pruning; baselines re-run locally; pruning ratios 20–80% (paper figures/tables at 30/40/50/60%). They also report Swin and ConvNeXt, which we don't cover.

**Published numbers we can cite (from the text; verified in the arXiv HTML):**

- **DVBP:** at 50% MLP pruning it retains ≈80% of the original top-1 on Tiny models and >90% on Small/Base models.
- **DVBP vs VBP:** gains on Swin-S of +2.28 (40%), +7.33 (50%) and +25.49 (60%); +29.46 on ConvNeXt-T at 50%.
- **DVBP ablation:** OB²C adds ≈14 points on DeiT-T and 4–7 points on the other models, and denoising adds 1–2 points.
- **VBP abstract:** DeiT-B keeps >70% of its original accuracy straight after pruning at 35% MACs↓, and 99% after 10 fine-tuning epochs.

**TODO before writing the comparison:** transcribe DVBP Table 1 (DeiT-T/S/B × ratios, top-1 for Magnitude, SNIP, VBP and DVBP), Table 2 (params/MACs at 50%) and Table 5 (ablation) from the PDF. They are images in the HTML, so they were not extracted. Also take VBP's DeiT table. Mark every transcribed number [V-PDF].

Mapping onto our suite (`--suite vit`, rows in `VIT_CONFIGS` of `experiments/experiment_restructuring_suite.py`):

| Row id | Selection | Repair | Budget | Role |
|---|---|---|---|---|
| `vbp` | actvar | meanshift | global | **VBP re-implementation** |
| `dvbp` | dvbp (hybrid denoised variance) | lsq | global | **DVBP + OB²C re-implementation** (see the equivalence note below) |
| `ours` | causal | lsq | sens | our method |
| `causal_global`, `causal_uniform` | causal | lsq | global / uniform | is it the score or the allocation? |
| `actvar_lsq`, `actvar_sens`, `dvbp_sens` | actvar / dvbp | lsq | global / sens | crosses: their score + our repair/budget |
| `causal_mask`, `causal_meanshift` | causal | none / meanshift | sens | repair ablation (A = 0, bias only) |
| `l1`, `l1_mask`, `taylor`, `taylor_mask`, `random`, `id` | – | lsq / none | – | the usual selectors; Taylor-FO is the structured SNIP analogue DVBP compares against |

**OB²C = our LSQ repair.** By the Schur complement, OB²C's update restricted to the kept columns K,
`W − W_{:,P} [(C⁻¹)_PP]⁻¹ (C⁻¹)_{P,:}`, equals `W_K + W_P C_PK C_KK⁻¹ = (W A)_K` with `A = C_{:,K} C_KK⁻¹`. Its bias `(W − Ŵ) mu` equals our offset `W (mu − A mu_K)`. The only difference is our ridge (1e-3 relative to the trace on `C_KK`). So the `dvbp` row is DVBP + OB²C up to that ridge. The `vbp` row is VBP's mean shift exactly (`src/utils/vit_prune.py: apply_mean_shift`).

## 2. Design (what is new for transformers)

- **`src/models/vit.py` `TorchvisionViT`** (HookedModel interface):
  - **Models.** torchvision `vit_b_16`/`vit_b_32`/`vit_l_16` (IMAGENET1K_V1) and `deit_t`/`deit_s`/`deit_b`. The DeiT models load the official DeiT checkpoints from dl.fbaipublicfiles.com (hash-checked) and convert timm keys to torchvision keys (`timm_to_torchvision`), so the runs don't need timm. DeiT is evaluated with bicubic resize 256 / crop 224, its reference transform; ViT uses bilinear.
  - **Unit layers.** Two per block: the MLP hidden neurons (prunable and sliceable; producer fc1, consumer fc2), then the fc2 output channels (the residual stream; coupled, never sliced). Attention heads are not units, which is the VBP/DVBP MLP-only protocol.
  - **Shape convention.** Token activations (B, T, C) appear as (B, C, T, 1). Every conv-style helper (masks, batched causal ablation scores, pooled mean/covariance, fingerprints) therefore works unchanged, and statistics are pooled over images × tokens, as in VBP/DVBP.
  - **No BN.** LayerNorm needs no recalibration.
  - **MACs.** `structure.CostModel` counts Linear MACs × tokens. The parts that are not `nn.Linear` module calls (qkv, QKᵀ, AV, out_proj) come analytically from `extra_cost()`.
  - **Measured.** DeiT-T 1.254 GMACs / 5.72M params; DeiT-S 4.599 G / 22.05M; ViT-B/DeiT-B 17.57 G / 86.6M. These match the published 1.3 / 4.6 / 17.6 G.
- **`src/utils/vit_prune.py`:**
  - VBP mean shift.
  - DVBP hybrid score: MP median by quadrature, eigenvalue thresholding at the MP edge, per-layer cache over p.
  - Global top-k allocation (`global_counts`, for both an MLP ratio and a FLOPs target).
  - `mlp_counts`: per-layer counts for an MLP ratio under the uniform or sensitivity allocators.
  - `vit_sequential_refit`, the transformer version of `src/utils/seqlsq.py`. Block by block on the student's actual (pruned) residual stream, it solves out_proj, fc1 and fc2 by least squares against the teacher, then the classifier against the teacher logits. With `target=stream`, the residual-stream producers absorb the drift of the residual input, so the target is the teacher's (half-)block output. With `scope=all`, every module from the first pruned block on is refit; with `consumers`, only fc2 of pruned blocks plus the head. `--seq_offload` keeps the streams on the CPU.
- **Suite** (`experiments/experiment_restructuring_suite.py`):
  - New options: `--suite vit`; `--budget_metric mlp` (target = % of MLP hidden neurons removed, the VBP/DVBP "pruning ratio"); `--budgets global` and `--repairs meanshift`, also usable in `--suite baselines`, where row names now say "mean-shift" / "(global)"; `--vit_configs` subset; `--seq_offload`.
  - Behaviour: no BN recal for ViTs; the conv-only selectors (BN, HRank, CHIP) are excluded; the sequential refit dispatches to `vit_sequential_refit`.
  - Existing configs and row names are unchanged.

## 3. Verification

`tests/test_vit.py` (12 tests: 10 on a tiny random ViT, CPU float64, plus 2 optional timm cross-checks):

| Test | Checks |
|---|---|
| `test_wrapper_exact_and_structure` | the block-wise forward and the all-ones mask equal `VisionTransformer.forward` (1e-12); the hand-written attention used by the refit equals `nn.MultiheadAttention` |
| `test_ablation_fast_matches_slow` | batched causal ablation scores equal single-unit ablations |
| `test_cost_model_matches_counted_and_sliced` | analytic MACs; the cost model of the kept counts equals the MACs counted on the physically sliced model |
| `test_lsq_exact_unpruned_beats_mask_and_slice_equals_mask` | LSQ is exact when unpruned; error ordering **LSQ < mean-shift < mask**; sliced model == masked model (1e-10) |
| `test_mean_shift_exact_for_constant_units` | VBP's compensation is exact for constant units |
| `test_sequential_refit` | no-op when unpruned; both scopes beat the independent LSQ repair by more than 2× on held-out inputs; slicing stays exact after the refit; offload gives the same result |
| `test_sequential_refit_exact_when_dropped_units_are_dead` | exact recovery when the pruned units never fire |
| `test_timm_key_conversion_matches_reference_forward` | timm → torchvision conversion matches a from-scratch timm-style forward |
| `test_timm_conversion_against_timm[deit_t/deit_s]` | optional (skipped without timm): converted random timm DeiT == timm |
| `test_dvbp_denoising` | MP median (Gavish–Donoho 0.6528 at β = 1); pure noise gives 0 denoised variance; a rank-1 signal is recovered; hybrid mixing |
| `test_global_and_mlp_counts` | global top-k matches the threshold; FLOPs bisection lands within one neuron; uniform and sensitivity mlp counts |

**Real weights** (one-off, local, timm 1.0.31): `TorchvisionViT("deit_t"/"deit_s", pretrained=True)` against timm `deit_*_patch16_224` with the same official checkpoint, on 4 random images. DeiT-T: max |Δlogit| 0.0. DeiT-S: 2.0e-6 (fp32). Argmax is identical.

**Local smoke** (DeiT-T official weights, `--smoke --synthetic_data`: 16 random "images" for scores, 128 for statistics, 16 for eval, so the accuracies are meaningless and only the plumbing is tested). Output in `explore_results/smoke_vit/` (git-ignored):

- `vit_mlp`: all 16 configs × {30, 50}%, 32 rows.
- `vit_mlp_seq`: 4 configs with `--seq_refit all`, profiles reused via `--sens_from`.
- `vit_flops`: 3 configs × {20, 40}% FLOPs; hit 80.0 / 60.0% of the MACs.
- `baselines_mlp`: actvar/L1 × global/uniform × mean-shift/LSQ.

Across all 50 rows: sliced == masked (max |Δlogit| 6.6e-6), every row passes the sanity check (accuracy vs agreement), and every row is physically sliced. MLP 50% on DeiT-T gives 72.2% of the MACs and 69.0% of the params.

**Causal-score cost** (local RTX A1000, DeiT-T, fp16 autocast): 0.65 ms per unit-image for a first-block neuron and 0.10 ms for a last-block one. The full 256-image score is ≈15 min on the A1000. Extrapolated to an A100: DeiT-T/S a few minutes, DeiT-B/ViT-B ≈0.5–1.5 h. This is the largest fixed cost per task, cached in `$CMI_CACHE_DIR` per model+seed.

## 4. HPC phases

Defined in `hpc/make_plans.py` (`VIT_*`) and `hpc/config.sh`; existing plan files are unchanged.

- **`vit` (24 tasks):** {deit_t, deit_s, deit_b, vit_b_16} × calibration seeds 0–2 × {`--budget_metric mlp --targets 20 30 40 50 60`, `--budget_metric flops --targets 20 30 40`}. Common flags: `--imagenet_calib 8192 --calib_samples 8192` (DVBP's 8192 images), `--amp`. Output: `results/<model>_imagenet_seed<s>/vit_{mlp,flops}/suite.json`.
- **`vitseq` (24 tasks):** the same runs with the recommended refit `--seq_refit all --seq_target stream --seq_ridge 1e-3 --seq_samples 2048` on 12 configs. The mask and mean-shift rows are dropped because the refit re-solves fc2 anyway. Profiles are reused from `vit_*/suite.json` (`--sens_from`), and the phase depends on `vit` (afterok). Output: `vit_{mlp,flops}_seq/`.
- **Resources:** TIME 1-00:00:00, MEM 60G, 12 CPUs, 1 A100-40GB per task. The time is UNMEASURED on the cluster; the estimate is 2–6 h for the Base models. Tasks resume from their suite.json after a requeue.

Exact cluster commands (login node, from `$PROJECT_DIR`, after this commit is on the cluster):

```bash
git fetch && git checkout explore && git pull          # or however the explore branch reaches the cluster
uv sync                                                 # no new runtime dependency (timm is NOT needed)
hpc/prefetch_weights.sh --vit                           # DeiT-T/S/B (22+88+346 MB) + ViT-B/16 (346 MB) into $TORCH_HOME
hpc/prefetch_weights.sh --vit --check
script -qec "stty rows 37 cols 200; hpc/submit_all.sh --dry-run --phase vit --phase vitseq" /dev/null
hpc/submit_all.sh --phase vit --phase vitseq            # 24 + 24 array tasks; vitseq waits for vit (afterok)
# first measurement only (recommended): run one DeiT-S line before the whole array
hpc/submit_all.sh --phase vit --lines 7
```

`uv sync` removes packages that aren't in uv.lock. Locally, timm is installed in the venv only for the optional cross-check test. To keep it there, re-run `uv pip install timm==1.0.31` after a sync; the test skips without it.

## 5. Risks and open points

- **Fidelity of the DVBP re-implementation.**
  - It comes from the paper text: MP edge `σ²(1+√(d/N))²`, noise from the median eigenvalue, N = number of images.
  - Their code (github.com/geontackee/DVBP_OB2C) was not read: the raw-file paths I guessed returned 404. Before the comparison, read `dvbp_ob2c/online_cov.py` and `ob2c.py`, or run their `main.py` once on DeiT-S at 50%.
  - Our numbers should land near their Table 1. If not, theirs are the reference.
  - Our activation statistics include the cls token (pooled over all 197 tokens); check what they pool.
- **VBP details.** The global ranking and mean-into-fc2-bias are from the DVBP paper's description of VBP. VBP's own code/paper (arXiv 2507.12988) was not re-read here: check for any per-layer normalisation of the variance.
- **Ridge.** OB²C has no ridge; our LSQ uses ridge 1e-3 × mean diagonal. With 8192 × 197 tokens that should be negligible, but `dvbp` is "DVBP + OB²C (ridge 1e-3)" until checked.
- **Concurrent cache race.** The mlp and flops tasks of the same model+seed may run concurrently and both compute the (identical) causal-score cache. That wastes ≤1.5 h of GPU on the Base models; the outputs are the same.
- **Refit memory.** The refit holds two residual streams of `seq_samples` images on the GPU: 2048 × 197 × 768 fp32 ≈ 1.2 GB each for the Base models. That is fine on a 40 GB A100; use `--seq_offload` on smaller GPUs.
- **Smoke vs ImageNet.** The smoke used random inputs, so it says nothing about accuracy. The first real numbers come from the cluster; the DeiT-S line (`--lines 7`) is the quick check (teacher should be 79.9% top-1).
