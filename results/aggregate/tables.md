# Aggregated results

## deit_b / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.3 ± 0.0 [80] | 77.7 ± 0.0 [70] | 56.1 ± 1.2 [60] | 3 | ours |
| Causal + LSQ (global) | 76.6 ± 0.2 [80] | 73.5 ± 0.1 [70] | 67.9 ± 0.3 [60] | 3 | 1 |
| Top-score + LSQ (uniform) | 76.3 ± 0.0 [80] | 72.2 ± 0.1 [70] | 66.2 ± 0.3 [60] | 3 | 1 |
| Causal + mask + budget | 73.9 ± 0.8 [80] | 30.0 ± 4.2 [70] | 1.5 ± 0.8 [60] | 3 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 79.2 ± 0.1 [80] | 71.8 ± 0.1 [70] | 42.5 ± 0.5 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 80.9 ± 0.0 [80] | 77.3 ± 0.1 [70] | 67.7 ± 0.2 [60] | 3 | 1 |
| Act-variance + LSQ (global) | 80.9 ± 0.0 [80] | 77.3 ± 0.0 [70] | 60.8 ± 0.1 [60] | 3 | 1 |
| Act-variance + LSQ (budget) | 81.5 ± 0.1 [80] | 77.9 ± 0.1 [70] | 57.2 ± 1.5 [60] | 3 | 0.156 |
| DVBP score + LSQ (budget) | 81.4 ± 0.0 [80] | 77.9 ± 0.1 [70] | 57.4 ± 1.4 [60] | 3 | 0.156 |
| Causal + mean-shift + budget | 79.9 ± 0.1 [80] | 72.1 ± 0.1 [70] | 43.5 ± 1.7 [60] | 3 | 0.105 |
| L1-norm + mask (global) | 20.5 ± 0.0 [80] | 0.5 ± 0.0 [70] | 0.1 ± 0.0 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) | 78.4 ± 0.1 [80] | 74.1 ± 0.0 [70] | 65.4 ± 0.1 [60] | 3 | 1 |
| Taylor-FO + mask (global) | 71.7 ± 0.4 [80] | 62.1 ± 0.3 [70] | 34.6 ± 1.0 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) | 77.0 ± 0.2 [80] | 73.9 ± 0.3 [70] | 69.3 ± 0.1 [60] | 3 | 1 |
| Random + LSQ (uniform) | 76.9 ± 0.1 [80] | 71.9 ± 0.1 [70] | 62.5 ± 0.8 [60] | 3 | 1 |
| ID (QR) + LSQ (uniform) | 76.9 ± 0.1 [80] | 72.5 ± 0.2 [70] | 65.6 ± 0.1 [60] | 3 | 1 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 81.3 ± 0.1 [80] | 77.6 ± 0.2 [70] | 68.9 ± 0.5 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 81.4 ± 0.0 [80] | 77.7 ± 0.2 [70] | 68.0 ± 0.6 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 81.4 ± 0.0 [80] | 77.7 ± 0.2 [70] | 68.1 ± 0.4 [60] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 81.3 ± 0.0 [80] | 77.7 ± 0.0 [70] | 56.1 ± 1.2 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 81.5 ± 0.1 [80] | 77.9 ± 0.1 [70] | 57.2 ± 1.5 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 81.4 ± 0.0 [80] | 77.9 ± 0.1 [70] | 57.4 ± 1.4 [60] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 81.5 ± 0.1 [80] | 78.1 ± 0.1 [70] | 53.8 ± 0.4 [60] | 3 | 1 |
| Causal + LSQ (global) + seq | 76.0 ± 0.1 [80] | 72.4 ± 0.1 [70] | 65.9 ± 0.1 [60] | 3 | 1 |
| Top-score + LSQ (uniform) + seq | 75.7 ± 0.2 [80] | 70.7 ± 0.1 [70] | 63.1 ± 0.0 [60] | 3 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 81.4 ± 0.0 [80] | 78.5 ± 0.2 [70] | 67.4 ± 0.1 [60] | 3 | 0.156 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 81.3 ± 0.0 [80] | 78.3 ± 0.1 [70] | 70.2 ± 0.1 [60] | 3 | 0.875 |
| Act-variance + LSQ (global) + seq | 81.4 ± 0.0 [80] | 78.5 ± 0.2 [70] | 67.4 ± 0.1 [60] | 3 | 0.156 |
| Act-variance + LSQ (budget) + seq | 81.6 ± 0.0 [80] | 78.5 ± 0.2 [70] | 58.0 ± 0.7 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) + seq | 81.6 ± 0.0 [80] | 78.5 ± 0.2 [70] | 58.0 ± 0.8 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 77.8 ± 0.1 [80] | 71.2 ± 0.4 [70] | 57.7 ± 0.3 [60] | 3 | 0.875 |
| Taylor-FO + LSQ (global) + seq | 76.4 ± 0.1 [80] | 72.6 ± 0.3 [70] | 66.5 ± 0.3 [60] | 3 | 1 |
| Random + LSQ (uniform) + seq | 76.0 ± 0.0 [80] | 69.5 ± 0.4 [70] | 57.4 ± 0.2 [60] | 3 | 0.875 |
| ID (QR) + LSQ (uniform) + seq | 77.1 ± 0.1 [80] | 72.6 ± 0.2 [70] | 65.3 ± 0.2 [60] | 3 | 1 |

### Ablations (deit_b / ImageNet — FLOPs reduction (%))

| Ablation | 20 | 30 | 40 |
|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 81.6 ± 0.0 | 78.9 ± 0.2 | 71.4 ± 0.4 |
| seq[samples=8192] Act-variance + LSQ (global) | 81.6 ± 0.0 | 79.5 ± 0.1 | 70.8 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 81.7 ± 0.0 | 79.2 ± 0.1 | 72.1 ± 0.3 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 81.7 ± 0.0 | 79.3 ± 0.1 | 72.1 ± 0.2 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 81.7 ± 0.1 | 78.9 ± 0.2 | 71.9 ± 0.4 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 81.6 ± 0.0 | 79.5 ± 0.1 | 71.2 ± 0.1 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 81.7 ± 0.1 | 79.3 ± 0.1 | 72.6 ± 0.2 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 81.7 ± 0.0 | 79.3 ± 0.0 | 72.6 ± 0.2 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 9 | -0.90 | 0.751 | 1 | 0.91 | 1 |
| Top-score + LSQ (uniform) | 9 | +0.18 | 0.945 | 1 | 0.887 | 1 |
| Causal + mask + budget | 9 | +36.61 | 0.00113 | 0.0282 | 0.00391 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 9 | +7.24 | 0.00277 | 0.0664 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 9 | -3.57 | 0.114 | 1 | 0.91 | 1 |
| Act-variance + LSQ (global) | 9 | -1.28 | 0.183 | 1 | 0.91 | 1 |
| Act-variance + LSQ (budget) | 9 | -0.43 | 0.0488 | 0.878 | 0.00781 | 0.156 |
| DVBP score + LSQ (budget) | 9 | -0.49 | 0.0546 | 0.928 | 0.00781 | 0.156 |
| Causal + mean-shift + budget | 9 | +6.57 | 0.0037 | 0.085 | 0.00391 | 0.105 |
| L1-norm + mask (global) | 9 | +64.70 | 3.92e-08 | 1.06e-06 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) | 9 | -0.92 | 0.674 | 1 | 0.91 | 1 |
| Taylor-FO + mask (global) | 9 | +15.62 | 1.85e-05 | 0.000482 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) | 9 | -1.69 | 0.574 | 1 | 0.91 | 1 |
| Random + LSQ (uniform) | 9 | +1.32 | 0.519 | 1 | 0.91 | 1 |
| ID (QR) + LSQ (uniform) | 9 | +0.06 | 0.979 | 1 | 0.91 | 1 |
| Causal + LSQ + budget (s=1) + seq | 9 | +0.61 | 0.225 | 1 | 0.91 | 1 |
| Causal + LSQ (global) + seq | 9 | +0.30 | 0.909 | 1 | 0.91 | 1 |
| Top-score + LSQ (uniform) + seq | 9 | +1.89 | 0.423 | 1 | 0.652 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 9 | -4.04 | 0.0579 | 0.928 | 0.00781 | 0.156 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 9 | -4.86 | 0.0687 | 0.962 | 0.0547 | 0.875 |
| Act-variance + LSQ (global) + seq | 9 | -4.04 | 0.0579 | 0.928 | 0.00781 | 0.156 |
| Act-variance + LSQ (budget) + seq | 9 | -0.96 | 0.00834 | 0.183 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) + seq | 9 | -0.97 | 0.00872 | 0.183 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 9 | +2.85 | 0.0437 | 0.83 | 0.0547 | 0.875 |
| Taylor-FO + LSQ (global) + seq | 9 | -0.11 | 0.967 | 1 | 0.91 | 1 |
| Random + LSQ (uniform) + seq | 9 | +4.13 | 0.0197 | 0.395 | 0.0547 | 0.875 |
| ID (QR) + LSQ (uniform) + seq | 9 | +0.09 | 0.971 | 1 | 0.91 | 1 |

## deit_b / ImageNet — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | 50 | 60 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.7 ± 0.1 [87] | 81.4 ± 0.1 [81] | 80.0 ± 0.0 [75] | 76.2 ± 0.3 [68] | 63.6 ± 1.7 [62] | 3 | ours |
| Causal + LSQ (global) | 78.4 ± 0.2 [87] | 76.9 ± 0.1 [81] | 75.0 ± 0.0 [75] | 72.8 ± 0.2 [68] | 69.4 ± 0.2 [62] | 3 | 0.938 |
| Top-score + LSQ (uniform) | 78.5 ± 0.2 [87] | 76.6 ± 0.1 [81] | 74.2 ± 0.1 [75] | 71.3 ± 0.1 [68] | 67.6 ± 0.2 [62] | 3 | 0.137 |
| Causal + mask + budget | 79.3 ± 0.2 [87] | 75.2 ± 1.3 [81] | 56.8 ± 4.0 [75] | 21.2 ± 3.6 [68] | 3.4 ± 1.0 [62] | 3 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 81.2 ± 0.0 [87] | 79.6 ± 0.1 [81] | 76.6 ± 0.0 [75] | 68.9 ± 0.2 [68] | 50.6 ± 0.3 [62] | 3 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 81.7 ± 0.0 [87] | 81.1 ± 0.1 [81] | 79.4 ± 0.0 [75] | 76.2 ± 0.1 [68] | 70.4 ± 0.2 [62] | 3 | 1 |
| Act-variance + LSQ (global) | 81.7 ± 0.0 [87] | 81.2 ± 0.0 [81] | 79.5 ± 0.0 [75] | 76.0 ± 0.0 [68] | 66.0 ± 0.1 [62] | 3 | 1 |
| Act-variance + LSQ (budget) | 81.7 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.2 ± 0.0 [75] | 76.5 ± 0.3 [68] | 64.6 ± 0.8 [62] | 3 | 0.123 |
| DVBP score + LSQ (budget) | 81.8 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.1 ± 0.0 [75] | 76.5 ± 0.2 [68] | 64.7 ± 0.8 [62] | 3 | 0.0128 |
| Causal + mean-shift + budget | 81.2 ± 0.1 [87] | 80.0 ± 0.2 [81] | 77.2 ± 0.2 [75] | 69.0 ± 0.5 [68] | 52.1 ± 0.4 [62] | 3 | 0.00165 |
| L1-norm + mask (global) | 49.9 ± 0.0 [87] | 24.3 ± 0.0 [81] | 1.9 ± 0.0 [75] | 0.4 ± 0.0 [68] | 0.2 ± 0.0 [62] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) | 80.2 ± 0.0 [87] | 78.8 ± 0.1 [81] | 76.5 ± 0.0 [75] | 73.0 ± 0.0 [68] | 67.6 ± 0.0 [62] | 3 | 0.812 |
| Taylor-FO + mask (global) | 76.3 ± 0.3 [87] | 72.5 ± 0.4 [81] | 66.8 ± 0.3 [75] | 59.5 ± 0.4 [68] | 42.4 ± 0.8 [62] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) | 78.7 ± 0.1 [87] | 77.3 ± 0.1 [81] | 75.3 ± 0.3 [75] | 73.3 ± 0.3 [68] | 70.4 ± 0.2 [62] | 3 | 1 |
| Random + LSQ (uniform) | 79.4 ± 0.0 [87] | 77.3 ± 0.3 [81] | 74.5 ± 0.2 [75] | 70.6 ± 0.2 [68] | 64.7 ± 0.2 [62] | 3 | 0.0214 |
| ID (QR) + LSQ (uniform) | 79.1 ± 0.1 [87] | 77.2 ± 0.0 [81] | 74.9 ± 0.1 [75] | 71.6 ± 0.2 [68] | 67.2 ± 0.1 [62] | 3 | 0.181 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 81.7 ± 0.1 [87] | 81.4 ± 0.1 [81] | 79.9 ± 0.1 [75] | 76.2 ± 0.1 [68] | 72.3 ± 0.2 [62] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 81.7 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.0 ± 0.0 [75] | 76.1 ± 0.0 [68] | 71.9 ± 0.5 [62] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 81.8 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.1 ± 0.0 [75] | 76.2 ± 0.1 [68] | 72.0 ± 0.4 [62] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 81.7 ± 0.1 [87] | 81.4 ± 0.1 [81] | 80.0 ± 0.0 [75] | 76.2 ± 0.3 [68] | 63.6 ± 1.7 [62] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 81.7 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.2 ± 0.0 [75] | 76.5 ± 0.3 [68] | 64.6 ± 0.8 [62] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 81.8 ± 0.0 [87] | 81.5 ± 0.0 [81] | 80.1 ± 0.0 [75] | 76.5 ± 0.2 [68] | 64.7 ± 0.8 [62] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 81.8 ± 0.0 [87] | 81.4 ± 0.0 [81] | 80.1 ± 0.1 [75] | 75.9 ± 0.3 [68] | 60.9 ± 2.7 [62] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] [min0.3] | 81.8 ± 0.0 [87] | 81.4 ± 0.1 [81] | 79.9 ± 0.1 [75] | 76.2 ± 0.1 [68] | 72.2 ± 0.2 [62] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 81.8 ± 0.0 [87] | 81.6 ± 0.0 [81] | 80.4 ± 0.1 [75] | 76.5 ± 0.3 [68] | 62.5 ± 1.7 [62] | 3 | 1 |
| Causal + LSQ (global) + seq | 78.0 ± 0.1 [87] | 76.4 ± 0.1 [81] | 74.2 ± 0.2 [75] | 71.7 ± 0.2 [68] | 67.7 ± 0.2 [62] | 3 | 0.181 |
| Top-score + LSQ (uniform) + seq | 78.3 ± 0.2 [87] | 76.1 ± 0.2 [81] | 73.2 ± 0.1 [75] | 69.6 ± 0.0 [68] | 65.0 ± 0.2 [62] | 3 | 0.00977 |
| VBP (Act-variance + mean-shift, global) + seq | 81.8 ± 0.0 [87] | 81.5 ± 0.1 [81] | 80.2 ± 0.1 [75] | 77.6 ± 0.2 [68] | 71.1 ± 0.2 [62] | 3 | 0.00769 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 81.8 ± 0.0 [87] | 81.5 ± 0.1 [81] | 80.0 ± 0.1 [75] | 77.3 ± 0.1 [68] | 72.3 ± 0.1 [62] | 3 | 0.0698 |
| Act-variance + LSQ (global) + seq | 81.8 ± 0.0 [87] | 81.5 ± 0.1 [81] | 80.2 ± 0.1 [75] | 77.6 ± 0.2 [68] | 71.1 ± 0.2 [62] | 3 | 0.00769 |
| Act-variance + LSQ (budget) + seq | 81.8 ± 0.1 [87] | 81.7 ± 0.0 [81] | 80.6 ± 0.1 [75] | 77.3 ± 0.3 [68] | 65.3 ± 1.3 [62] | 3 | 0.00244 |
| DVBP score + LSQ (budget) + seq | 81.9 ± 0.1 [87] | 81.7 ± 0.1 [81] | 80.6 ± 0.0 [75] | 77.2 ± 0.3 [68] | 65.4 ± 1.1 [62] | 3 | 0.00244 |
| L1-norm + LSQ (uniform) + seq | 80.1 ± 0.0 [87] | 78.1 ± 0.0 [81] | 74.7 ± 0.1 [75] | 69.5 ± 0.5 [68] | 61.0 ± 0.3 [62] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 78.3 ± 0.1 [87] | 76.7 ± 0.1 [81] | 74.5 ± 0.2 [75] | 71.7 ± 0.2 [68] | 68.0 ± 0.2 [62] | 3 | 0.388 |
| Random + LSQ (uniform) + seq | 79.1 ± 0.0 [87] | 76.6 ± 0.4 [81] | 72.7 ± 0.4 [75] | 67.7 ± 0.5 [68] | 60.2 ± 0.2 [62] | 3 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 79.2 ± 0.2 [87] | 77.3 ± 0.1 [81] | 74.9 ± 0.2 [75] | 71.7 ± 0.2 [68] | 66.9 ± 0.2 [62] | 3 | 0.181 |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 81.8 ± 0.0 [87] | 81.6 ± 0.1 [81] | 80.4 ± 0.0 [75] | 76.1 ± 0.5 [68] | 60.3 ± 2.7 [62] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] [min0.3] | 81.8 ± 0.0 [87] | 81.6 ± 0.1 [81] | 80.3 ± 0.0 [75] | 76.2 ± 0.1 [68] | 71.1 ± 0.2 [62] | 3 |  |

### Ablations (deit_b / ImageNet — units kept (%))

| Ablation | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 81.9 ± 0.0 | 81.7 ± 0.0 | 80.7 ± 0.1 | 77.7 ± 0.1 | 74.0 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (global) | 81.8 ± 0.0 | 81.7 ± 0.0 | 80.7 ± 0.1 | 78.8 ± 0.1 | 73.7 ± 0.1 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 81.9 ± 0.0 | 81.8 ± 0.1 | 81.0 ± 0.1 | 78.1 ± 0.0 | 74.9 ± 0.1 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 81.9 ± 0.0 | 81.8 ± 0.0 | 81.0 ± 0.1 | 78.1 ± 0.0 | 74.9 ± 0.1 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 81.9 ± 0.0 | 81.7 ± 0.0 | 80.7 ± 0.1 | 77.8 ± 0.1 | 74.3 ± 0.2 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 81.8 ± 0.0 | 81.7 ± 0.1 | 80.8 ± 0.1 | 78.8 ± 0.1 | 73.9 ± 0.1 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 81.9 ± 0.0 | 81.8 ± 0.0 | 81.0 ± 0.1 | 78.2 ± 0.0 | 75.1 ± 0.2 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 81.9 ± 0.0 | 81.8 ± 0.0 | 81.0 ± 0.1 | 78.2 ± 0.1 | 75.2 ± 0.2 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 15 | +2.12 | 0.0696 | 0.417 | 0.188 | 0.938 |
| Top-score + LSQ (uniform) | 15 | +2.96 | 0.00863 | 0.127 | 0.0125 | 0.137 |
| Causal + mask + budget | 15 | +29.44 | 0.000451 | 0.00948 | 6.1e-05 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 15 | +5.22 | 0.000719 | 0.0129 | 6.1e-05 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 15 | -1.17 | 0.152 | 0.608 | 0.72 | 1 |
| Act-variance + LSQ (global) | 15 | -0.28 | 0.419 | 0.839 | 0.359 | 1 |
| Act-variance + LSQ (budget) | 15 | -0.29 | 0.0469 | 0.375 | 0.0103 | 0.123 |
| DVBP score + LSQ (budget) | 15 | -0.34 | 0.0396 | 0.373 | 0.000854 | 0.0128 |
| Causal + mean-shift + budget | 15 | +4.68 | 0.000892 | 0.0152 | 6.1e-05 | 0.00165 |
| L1-norm + mask (global) | 15 | +61.29 | 1.54e-09 | 4.16e-08 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) | 15 | +1.36 | 0.0946 | 0.473 | 0.135 | 0.812 |
| Taylor-FO + mask (global) | 15 | +13.10 | 4.62e-07 | 1.2e-05 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) | 15 | +1.61 | 0.185 | 0.608 | 0.303 | 1 |
| Random + LSQ (uniform) | 15 | +3.30 | 0.000277 | 0.0061 | 0.00153 | 0.0214 |
| ID (QR) + LSQ (uniform) | 15 | +2.61 | 0.00985 | 0.128 | 0.0181 | 0.181 |
| Causal + LSQ + budget (s=1) + seq | 15 | +0.04 | 0.795 | 0.839 | 0.33 | 1 |
| Causal + LSQ (global) + seq | 15 | +2.99 | 0.00845 | 0.127 | 0.0215 | 0.181 |
| Top-score + LSQ (uniform) + seq | 15 | +4.15 | 0.000204 | 0.00469 | 0.00061 | 0.00977 |
| VBP (Act-variance + mean-shift, global) + seq | 15 | -1.85 | 0.0339 | 0.373 | 0.000427 | 0.00769 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 15 | -2.00 | 0.0484 | 0.375 | 0.00537 | 0.0698 |
| Act-variance + LSQ (global) + seq | 15 | -1.85 | 0.0339 | 0.373 | 0.000427 | 0.00769 |
| Act-variance + LSQ (budget) + seq | 15 | -0.75 | 0.000513 | 0.0103 | 0.000122 | 0.00244 |
| DVBP score + LSQ (budget) + seq | 15 | -0.76 | 0.000678 | 0.0129 | 0.000122 | 0.00244 |
| L1-norm + LSQ (uniform) + seq | 15 | +3.92 | 3.22e-06 | 7.73e-05 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 15 | +2.75 | 0.015 | 0.181 | 0.0554 | 0.388 |
| Random + LSQ (uniform) + seq | 15 | +5.35 | 5.98e-07 | 1.49e-05 | 6.1e-05 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 15 | +2.61 | 0.00776 | 0.124 | 0.0181 | 0.181 |

## deit_s / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 74.8 ± 0.1 [80] | 59.6 ± 2.5 [70] | 47.3 ± 5.1 [60] | 3 | ours |
| Causal + LSQ (global) | 72.0 ± 0.1 [80] | 66.8 ± 0.0 [70] | 56.9 ± 0.3 [60] | 3 | 0.711 |
| Top-score + LSQ (uniform) | 73.1 ± 0.3 [80] | 67.3 ± 0.3 [70] | 55.8 ± 0.5 [60] | 3 | 0.711 |
| Causal + mask + budget | 46.3 ± 4.9 [80] | 19.2 ± 6.6 [70] | 11.8 ± 5.3 [60] | 3 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 74.5 ± 0.0 [80] | 66.5 ± 0.1 [70] | 43.3 ± 0.4 [60] | 3 | 1 |
| DVBP + OB2C (denoised var + LSQ, global) | 75.7 ± 0.1 [80] | 71.2 ± 0.1 [70] | 62.2 ± 0.1 [60] | 3 | 0.105 |
| Act-variance + LSQ (global) | 75.9 ± 0.1 [80] | 72.0 ± 0.0 [70] | 62.3 ± 0.1 [60] | 3 | 0.105 |
| Act-variance + LSQ (budget) | 74.6 ± 0.1 [80] | 59.2 ± 1.8 [70] | 47.6 ± 5.4 [60] | 3 | 1 |
| DVBP score + LSQ (budget) | 74.6 ± 0.2 [80] | 59.3 ± 1.9 [70] | 47.7 ± 5.5 [60] | 3 | 1 |
| Causal + mean-shift + budget | 67.3 ± 0.2 [80] | 45.5 ± 2.5 [70] | 32.1 ± 5.6 [60] | 3 | 0.105 |
| L1-norm + mask (global) | 36.6 ± 0.0 [80] | 4.4 ± 0.0 [70] | 0.4 ± 0.0 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) | 72.8 ± 0.0 [80] | 63.6 ± 0.1 [70] | 45.4 ± 0.1 [60] | 3 | 1 |
| Taylor-FO + mask (global) | 63.7 ± 1.3 [80] | 47.9 ± 1.3 [70] | 28.7 ± 1.5 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) | 72.6 ± 0.2 [80] | 68.2 ± 0.2 [70] | 60.9 ± 0.3 [60] | 3 | 0.711 |
| Random + LSQ (uniform) | 72.4 ± 0.1 [80] | 63.6 ± 1.0 [70] | 46.1 ± 1.7 [60] | 3 | 1 |
| ID (QR) + LSQ (uniform) | 74.3 ± 0.1 [80] | 69.3 ± 0.1 [70] | 57.2 ± 0.2 [60] | 3 | 0.711 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 74.8 ± 0.1 [80] | 66.2 ± 1.5 [70] | 55.9 ± 0.9 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 74.6 ± 0.2 [80] | 66.2 ± 1.4 [70] | 56.7 ± 1.0 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 74.5 ± 0.2 [80] | 66.1 ± 1.4 [70] | 56.9 ± 0.8 [60] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 74.8 ± 0.1 [80] | 59.6 ± 2.5 [70] | 47.8 ± 4.4 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 74.6 ± 0.1 [80] | 59.2 ± 1.8 [70] | 48.0 ± 4.9 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 74.6 ± 0.2 [80] | 59.3 ± 1.9 [70] | 48.1 ± 4.8 [60] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 71.0 ± 0.4 [80] | 34.6 ± 6.1 [70] | 21.9 ± 7.6 [60] | 3 | 0.105 |
| Causal + LSQ (global) + seq | 70.8 ± 0.1 [80] | 62.3 ± 0.2 [70] | 44.4 ± 0.3 [60] | 3 | 1 |
| Top-score + LSQ (uniform) + seq | 72.3 ± 0.2 [80] | 63.1 ± 0.2 [70] | 45.8 ± 0.3 [60] | 3 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 75.7 ± 0.1 [80] | 70.5 ± 0.2 [70] | 58.2 ± 0.3 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 75.4 ± 0.1 [80] | 69.6 ± 0.2 [70] | 57.3 ± 0.0 [60] | 3 | 0.105 |
| Act-variance + LSQ (global) + seq | 75.7 ± 0.1 [80] | 70.5 ± 0.2 [70] | 58.2 ± 0.3 [60] | 3 | 0.105 |
| Act-variance + LSQ (budget) + seq | 72.0 ± 0.5 [80] | 40.2 ± 5.2 [70] | 27.9 ± 8.7 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) + seq | 71.9 ± 0.5 [80] | 40.3 ± 5.4 [70] | 27.8 ± 8.7 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 68.6 ± 0.1 [80] | 51.1 ± 0.1 [70] | 26.8 ± 0.6 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 70.9 ± 0.1 [80] | 63.9 ± 0.2 [70] | 51.4 ± 0.4 [60] | 3 | 1 |
| Random + LSQ (uniform) + seq | 68.7 ± 0.3 [80] | 52.3 ± 0.2 [70] | 28.2 ± 1.1 [60] | 3 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 74.2 ± 0.1 [80] | 67.1 ± 0.3 [70] | 52.5 ± 0.1 [60] | 3 | 1 |

### Ablations (deit_s / ImageNet — FLOPs reduction (%))

| Ablation | 20 | 30 | 40 |
|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 72.8 ± 0.3 | 61.6 ± 3.1 | 52.9 ± 1.3 |
| seq[samples=8192] Act-variance + LSQ (global) | 76.3 ± 0.1 | 72.2 ± 0.1 | 63.1 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 73.6 ± 0.5 | 64.0 ± 2.9 | 57.3 ± 1.2 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 73.6 ± 0.5 | 64.2 ± 2.8 | 57.5 ± 1.1 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 73.2 ± 0.2 | 63.8 ± 2.6 | 55.7 ± 1.0 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 76.4 ± 0.1 | 72.9 ± 0.1 | 64.7 ± 0.2 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 73.9 ± 0.4 | 66.1 ± 1.8 | 60.3 ± 0.8 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 73.9 ± 0.4 | 66.1 ± 1.9 | 60.3 ± 0.8 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 9 | -4.67 | 0.061 | 0.549 | 0.0547 | 0.711 |
| Top-score + LSQ (uniform) | 9 | -4.81 | 0.0332 | 0.352 | 0.0547 | 0.711 |
| Causal + mask + budget | 9 | +34.80 | 2.46e-07 | 6.39e-06 | 0.00391 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 9 | -0.83 | 0.664 | 1 | 0.82 | 1 |
| DVBP + OB2C (denoised var + LSQ, global) | 9 | -9.13 | 0.00432 | 0.0734 | 0.00391 | 0.105 |
| Act-variance + LSQ (global) | 9 | -9.48 | 0.00376 | 0.0677 | 0.00391 | 0.105 |
| Act-variance + LSQ (budget) | 9 | +0.08 | 0.701 | 1 | 0.734 | 1 |
| DVBP score + LSQ (budget) | 9 | +0.05 | 0.79 | 1 | 0.734 | 1 |
| Causal + mean-shift + budget | 9 | +12.29 | 6.58e-06 | 0.000165 | 0.00391 | 0.105 |
| L1-norm + mask (global) | 9 | +46.76 | 1e-07 | 2.71e-06 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) | 9 | -0.03 | 0.98 | 1 | 1 | 1 |
| Taylor-FO + mask (global) | 9 | +13.79 | 9.58e-06 | 0.00023 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) | 9 | -6.67 | 0.0293 | 0.352 | 0.0547 | 0.711 |
| Random + LSQ (uniform) | 9 | -0.10 | 0.943 | 1 | 0.91 | 1 |
| ID (QR) + LSQ (uniform) | 9 | -6.37 | 0.0115 | 0.149 | 0.0547 | 0.711 |
| Causal + LSQ + budget (s=1) + seq | 9 | +18.08 | 0.00113 | 0.0259 | 0.00391 | 0.105 |
| Causal + LSQ (global) + seq | 9 | +1.42 | 0.352 | 1 | 0.426 | 1 |
| Top-score + LSQ (uniform) + seq | 9 | +0.16 | 0.91 | 1 | 1 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 9 | -7.53 | 0.00457 | 0.0734 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 9 | -6.90 | 0.00567 | 0.0793 | 0.00391 | 0.105 |
| Act-variance + LSQ (global) + seq | 9 | -7.53 | 0.00457 | 0.0734 | 0.00391 | 0.105 |
| Act-variance + LSQ (budget) + seq | 9 | +13.91 | 0.00136 | 0.0272 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) + seq | 9 | +13.89 | 0.00137 | 0.0272 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 9 | +11.71 | 0.00115 | 0.0259 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 9 | -1.49 | 0.387 | 1 | 0.301 | 1 |
| Random + LSQ (uniform) + seq | 9 | +10.82 | 0.00125 | 0.0263 | 0.00391 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 9 | -4.03 | 0.0319 | 0.352 | 0.164 | 1 |

## deit_s / ImageNet — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | 50 | 60 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 78.6 ± 0.0 [88] | 76.0 ± 0.2 [82] | 69.9 ± 0.5 [76] | 59.3 ± 2.5 [70] | 51.3 ± 4.7 [64] | 3 | ours |
| Causal + LSQ (global) | 74.8 ± 0.1 [88] | 72.7 ± 0.1 [82] | 70.1 ± 0.2 [76] | 66.6 ± 0.1 [70] | 61.4 ± 0.2 [64] | 3 | 1 |
| Top-score + LSQ (uniform) | 76.2 ± 0.1 [88] | 73.9 ± 0.2 [82] | 71.0 ± 0.1 [76] | 67.0 ± 0.2 [70] | 60.9 ± 0.2 [64] | 3 | 1 |
| Causal + mask + budget | 66.6 ± 2.5 [88] | 50.7 ± 1.8 [82] | 35.0 ± 5.7 [76] | 19.4 ± 7.1 [70] | 13.9 ± 4.9 [64] | 3 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 77.2 ± 0.0 [88] | 75.2 ± 0.1 [82] | 72.0 ± 0.1 [76] | 66.1 ± 0.1 [70] | 54.5 ± 0.3 [64] | 3 | 0.704 |
| DVBP + OB2C (denoised var + LSQ, global) | 77.9 ± 0.0 [88] | 76.3 ± 0.0 [82] | 74.1 ± 0.1 [76] | 71.0 ± 0.1 [70] | 66.1 ± 0.0 [64] | 3 | 0.142 |
| Act-variance + LSQ (global) | 77.9 ± 0.0 [88] | 76.5 ± 0.1 [82] | 74.5 ± 0.1 [76] | 71.8 ± 0.0 [70] | 66.9 ± 0.1 [64] | 3 | 0.0967 |
| Act-variance + LSQ (budget) | 78.6 ± 0.0 [88] | 75.9 ± 0.0 [82] | 69.5 ± 0.7 [76] | 59.1 ± 1.8 [70] | 50.9 ± 5.1 [64] | 3 | 0.217 |
| DVBP score + LSQ (budget) | 78.5 ± 0.0 [88] | 75.9 ± 0.1 [82] | 69.5 ± 0.7 [76] | 59.1 ± 2.0 [70] | 50.9 ± 5.2 [64] | 3 | 0.196 |
| Causal + mean-shift + budget | 76.5 ± 0.1 [88] | 70.0 ± 0.4 [82] | 58.3 ± 2.1 [76] | 45.1 ± 2.4 [70] | 36.6 ± 5.7 [64] | 3 | 0.00165 |
| L1-norm + mask (global) | 57.0 ± 0.0 [88] | 42.9 ± 0.0 [82] | 20.7 ± 0.0 [76] | 4.3 ± 0.0 [70] | 1.2 ± 0.0 [64] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) | 76.6 ± 0.0 [88] | 73.9 ± 0.1 [82] | 70.1 ± 0.0 [76] | 63.2 ± 0.0 [70] | 53.1 ± 0.0 [64] | 3 | 1 |
| Taylor-FO + mask (global) | 73.4 ± 0.2 [88] | 67.3 ± 1.5 [82] | 56.8 ± 2.1 [76] | 47.3 ± 0.9 [70] | 36.8 ± 2.2 [64] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) | 75.2 ± 0.2 [88] | 73.2 ± 0.2 [82] | 71.1 ± 0.2 [76] | 68.1 ± 0.2 [70] | 64.1 ± 0.4 [64] | 3 | 1 |
| Random + LSQ (uniform) | 76.4 ± 0.1 [88] | 73.7 ± 0.3 [82] | 69.8 ± 0.2 [76] | 63.4 ± 1.4 [70] | 53.1 ± 1.5 [64] | 3 | 1 |
| ID (QR) + LSQ (uniform) | 77.0 ± 0.0 [88] | 75.0 ± 0.1 [82] | 72.6 ± 0.0 [76] | 69.0 ± 0.1 [70] | 62.6 ± 0.2 [64] | 3 | 0.294 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 78.6 ± 0.1 [88] | 76.1 ± 0.1 [82] | 70.7 ± 0.4 [76] | 66.0 ± 1.7 [70] | 59.5 ± 1.1 [64] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 78.5 ± 0.0 [88] | 75.9 ± 0.0 [82] | 70.2 ± 0.2 [76] | 66.1 ± 1.5 [70] | 60.0 ± 0.9 [64] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 78.5 ± 0.0 [88] | 75.9 ± 0.1 [82] | 70.2 ± 0.1 [76] | 66.2 ± 1.5 [70] | 60.2 ± 1.0 [64] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 78.6 ± 0.1 [88] | 76.0 ± 0.2 [82] | 70.0 ± 0.4 [76] | 59.3 ± 2.5 [70] | 52.6 ± 3.6 [64] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 78.5 ± 0.0 [88] | 75.9 ± 0.0 [82] | 69.7 ± 0.6 [76] | 59.1 ± 1.8 [70] | 52.9 ± 3.2 [64] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 78.5 ± 0.0 [88] | 75.9 ± 0.1 [82] | 69.6 ± 0.6 [76] | 59.1 ± 2.0 [70] | 52.8 ± 3.3 [64] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 78.5 ± 0.1 [88] | 75.9 ± 0.2 [82] | 70.3 ± 0.4 [76] | 59.2 ± 1.2 [70] | 50.6 ± 2.9 [64] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] [min0.3] | 78.5 ± 0.1 [88] | 76.0 ± 0.2 [82] | 70.6 ± 0.4 [76] | 65.6 ± 1.5 [70] | 59.6 ± 0.8 [64] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 78.4 ± 0.1 [88] | 73.8 ± 0.4 [82] | 57.8 ± 2.5 [76] | 34.1 ± 5.9 [70] | 23.1 ± 7.5 [64] | 3 | 0.00165 |
| Causal + LSQ (global) + seq | 74.5 ± 0.2 [88] | 71.8 ± 0.1 [82] | 68.0 ± 0.1 [76] | 61.8 ± 0.1 [70] | 52.3 ± 0.1 [64] | 3 | 1 |
| Top-score + LSQ (uniform) + seq | 76.3 ± 0.1 [88] | 73.4 ± 0.2 [82] | 69.2 ± 0.4 [76] | 62.7 ± 0.2 [70] | 52.9 ± 0.1 [64] | 3 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 77.7 ± 0.1 [88] | 76.2 ± 0.1 [82] | 73.9 ± 0.1 [76] | 70.3 ± 0.2 [70] | 64.0 ± 0.2 [64] | 3 | 0.164 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 77.7 ± 0.1 [88] | 76.1 ± 0.0 [82] | 73.4 ± 0.1 [76] | 69.3 ± 0.2 [70] | 62.8 ± 0.3 [64] | 3 | 0.164 |
| Act-variance + LSQ (global) + seq | 77.7 ± 0.1 [88] | 76.2 ± 0.1 [82] | 73.9 ± 0.1 [76] | 70.3 ± 0.2 [70] | 64.0 ± 0.2 [64] | 3 | 0.164 |
| Act-variance + LSQ (budget) + seq | 78.4 ± 0.1 [88] | 74.2 ± 0.4 [82] | 60.3 ± 2.2 [76] | 39.7 ± 4.9 [70] | 27.7 ± 8.3 [64] | 3 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 78.4 ± 0.1 [88] | 74.3 ± 0.4 [82] | 60.4 ± 2.2 [76] | 39.8 ± 5.0 [70] | 27.9 ± 8.4 [64] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 75.6 ± 0.1 [88] | 70.7 ± 0.2 [82] | 62.8 ± 0.3 [76] | 50.3 ± 0.2 [70] | 35.2 ± 0.4 [64] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 74.6 ± 0.1 [88] | 71.9 ± 0.0 [82] | 68.3 ± 0.1 [76] | 63.6 ± 0.4 [70] | 56.9 ± 0.6 [64] | 3 | 1 |
| Random + LSQ (uniform) + seq | 75.4 ± 0.1 [88] | 70.4 ± 0.0 [82] | 62.8 ± 0.3 [76] | 52.5 ± 1.4 [70] | 37.8 ± 0.5 [64] | 3 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 77.2 ± 0.1 [88] | 75.1 ± 0.1 [82] | 71.6 ± 0.1 [76] | 66.8 ± 0.3 [70] | 58.6 ± 0.2 [64] | 3 | 0.479 |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 78.4 ± 0.1 [88] | 73.6 ± 0.2 [82] | 59.9 ± 0.9 [76] | 33.7 ± 5.3 [70] | 21.4 ± 4.9 [64] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] [min0.3] | 78.4 ± 0.1 [88] | 73.7 ± 0.3 [82] | 61.6 ± 0.8 [76] | 51.9 ± 2.1 [70] | 46.3 ± 2.2 [64] | 3 |  |

### Ablations (deit_s / ImageNet — units kept (%))

| Ablation | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 78.7 ± 0.0 | 75.1 ± 0.3 | 66.0 ± 0.7 | 61.5 ± 3.2 | 55.1 ± 2.3 |
| seq[samples=8192] Act-variance + LSQ (global) | 77.9 ± 0.1 | 76.7 ± 0.0 | 74.9 ± 0.0 | 72.0 ± 0.2 | 67.3 ± 0.1 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 78.7 ± 0.0 | 75.3 ± 0.4 | 67.6 ± 0.8 | 63.9 ± 2.9 | 58.7 ± 2.3 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 78.7 ± 0.1 | 75.4 ± 0.4 | 67.7 ± 0.9 | 64.1 ± 2.9 | 58.8 ± 2.2 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 78.7 ± 0.1 | 75.2 ± 0.2 | 67.4 ± 0.6 | 63.8 ± 2.6 | 58.0 ± 2.0 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 77.9 ± 0.0 | 76.8 ± 0.1 | 75.2 ± 0.1 | 72.7 ± 0.2 | 68.4 ± 0.1 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 78.7 ± 0.0 | 75.5 ± 0.3 | 68.8 ± 0.6 | 66.0 ± 1.9 | 61.7 ± 1.4 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 78.8 ± 0.1 | 75.5 ± 0.3 | 68.8 ± 0.7 | 66.1 ± 1.9 | 61.7 ± 1.5 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 15 | -2.12 | 0.204 | 1 | 0.277 | 1 |
| Top-score + LSQ (uniform) | 15 | -2.80 | 0.0727 | 0.582 | 0.252 | 1 |
| Causal + mask + budget | 15 | +29.88 | 5.54e-08 | 1.39e-06 | 6.1e-05 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 15 | -1.98 | 0.0588 | 0.529 | 0.0782 | 0.704 |
| DVBP + OB2C (denoised var + LSQ, global) | 15 | -6.05 | 0.00367 | 0.0624 | 0.00836 | 0.142 |
| Act-variance + LSQ (global) | 15 | -6.48 | 0.00307 | 0.0552 | 0.00537 | 0.0967 |
| Act-variance + LSQ (budget) | 15 | +0.24 | 0.0184 | 0.203 | 0.0181 | 0.217 |
| DVBP score + LSQ (budget) | 15 | +0.24 | 0.0155 | 0.197 | 0.0151 | 0.196 |
| Causal + mean-shift + budget | 15 | +9.72 | 3.55e-06 | 8.51e-05 | 6.1e-05 | 0.00165 |
| L1-norm + mask (global) | 15 | +41.81 | 6.28e-09 | 1.69e-07 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) | 15 | -0.34 | 0.678 | 1 | 0.847 | 1 |
| Taylor-FO + mask (global) | 15 | +10.67 | 4.02e-08 | 1.05e-06 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) | 15 | -3.34 | 0.0839 | 0.588 | 0.252 | 1 |
| Random + LSQ (uniform) | 15 | -0.24 | 0.773 | 1 | 0.762 | 1 |
| ID (QR) + LSQ (uniform) | 15 | -4.24 | 0.0152 | 0.197 | 0.0267 | 0.294 |
| Causal + LSQ + budget (s=1) + seq | 15 | +13.57 | 0.00063 | 0.0132 | 6.1e-05 | 0.00165 |
| Causal + LSQ (global) + seq | 15 | +1.34 | 0.161 | 0.966 | 0.208 | 1 |
| Top-score + LSQ (uniform) + seq | 15 | +0.15 | 0.861 | 1 | 0.561 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 15 | -5.39 | 0.00416 | 0.0666 | 0.0103 | 0.164 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 15 | -4.85 | 0.00496 | 0.0694 | 0.0103 | 0.164 |
| Act-variance + LSQ (global) + seq | 15 | -5.39 | 0.00416 | 0.0666 | 0.0103 | 0.164 |
| Act-variance + LSQ (budget) + seq | 15 | +10.93 | 0.000717 | 0.0143 | 6.1e-05 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 15 | +10.86 | 0.000744 | 0.0143 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 15 | +8.11 | 2.04e-05 | 0.000449 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 15 | -0.05 | 0.97 | 1 | 0.955 | 1 |
| Random + LSQ (uniform) + seq | 15 | +7.23 | 6.44e-06 | 0.000148 | 6.1e-05 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 15 | -2.83 | 0.03 | 0.3 | 0.0479 | 0.479 |

## deit_t / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.6 ± 0.1 [80] | 52.5 ± 1.7 [70] | 30.0 ± 2.3 [60] | 3 | ours |
| Causal + LSQ (global) | 64.6 ± 0.1 [80] | 56.4 ± 0.4 [70] | 38.1 ± 0.8 [60] | 3 | 0.105 |
| Top-score + LSQ (uniform) | 64.4 ± 0.1 [80] | 53.1 ± 0.3 [70] | 26.6 ± 0.3 [60] | 3 | 0.852 |
| Causal + mask + budget | 32.1 ± 4.4 [80] | 15.1 ± 2.4 [70] | 4.1 ± 1.4 [60] | 3 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 61.4 ± 0.1 [80] | 37.4 ± 0.4 [70] | 13.4 ± 0.1 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 64.8 ± 0.1 [80] | 54.0 ± 0.1 [70] | 33.2 ± 0.2 [60] | 3 | 0.105 |
| Act-variance + LSQ (global) | 65.3 ± 0.1 [80] | 54.9 ± 0.3 [70] | 32.4 ± 0.3 [60] | 3 | 0.105 |
| Act-variance + LSQ (budget) | 61.2 ± 0.1 [80] | 48.3 ± 1.8 [70] | 24.0 ± 2.3 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) | 61.0 ± 0.1 [80] | 48.1 ± 2.0 [70] | 23.9 ± 2.1 [60] | 3 | 0.105 |
| Causal + mean-shift + budget | 55.0 ± 0.8 [80] | 40.6 ± 1.2 [70] | 19.7 ± 1.5 [60] | 3 | 0.105 |
| L1-norm + mask (global) | 20.7 ± 0.0 [80] | 1.6 ± 0.0 [70] | 0.4 ± 0.0 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) | 56.1 ± 0.0 [80] | 29.5 ± 0.2 [70] | 6.1 ± 0.0 [60] | 3 | 0.105 |
| Taylor-FO + mask (global) | 59.3 ± 0.3 [80] | 35.6 ± 2.6 [70] | 7.0 ± 0.7 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) | 64.9 ± 0.2 [80] | 57.5 ± 0.2 [70] | 39.1 ± 0.2 [60] | 3 | 0.105 |
| Random + LSQ (uniform) | 58.5 ± 0.1 [80] | 42.8 ± 1.0 [70] | 15.9 ± 0.9 [60] | 3 | 0.105 |
| ID (QR) + LSQ (uniform) | 63.8 ± 0.1 [80] | 51.1 ± 0.1 [70] | 25.1 ± 0.2 [60] | 3 | 0.492 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 63.6 ± 0.1 [80] | 51.8 ± 0.3 [70] | 28.2 ± 0.4 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 61.1 ± 0.2 [80] | 46.3 ± 0.6 [70] | 25.2 ± 0.2 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 60.9 ± 0.1 [80] | 46.3 ± 0.4 [70] | 25.0 ± 0.1 [60] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 63.6 ± 0.1 [80] | 52.5 ± 1.7 [70] | 30.0 ± 2.3 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 61.2 ± 0.1 [80] | 48.3 ± 1.8 [70] | 24.0 ± 2.3 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 61.0 ± 0.1 [80] | 48.1 ± 2.0 [70] | 23.9 ± 2.1 [60] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 61.4 ± 0.3 [80] | 44.4 ± 4.8 [70] | 18.8 ± 2.7 [60] | 3 | 0.105 |
| Causal + LSQ (global) + seq | 64.6 ± 0.2 [80] | 55.4 ± 0.3 [70] | 34.2 ± 0.2 [60] | 3 | 0.105 |
| Top-score + LSQ (uniform) + seq | 64.2 ± 0.2 [80] | 51.8 ± 0.1 [70] | 28.2 ± 0.3 [60] | 3 | 0.852 |
| VBP (Act-variance + mean-shift, global) + seq | 65.7 ± 0.1 [80] | 57.0 ± 0.1 [70] | 36.3 ± 0.2 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 65.2 ± 0.2 [80] | 56.2 ± 0.1 [70] | 37.2 ± 0.1 [60] | 3 | 0.105 |
| Act-variance + LSQ (global) + seq | 65.7 ± 0.1 [80] | 57.0 ± 0.1 [70] | 36.3 ± 0.2 [60] | 3 | 0.105 |
| Act-variance + LSQ (budget) + seq | 60.9 ± 0.4 [80] | 45.4 ± 3.6 [70] | 21.4 ± 2.4 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) + seq | 61.0 ± 0.3 [80] | 45.4 ± 3.5 [70] | 21.3 ± 2.5 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 55.2 ± 0.2 [80] | 31.1 ± 0.6 [70] | 12.4 ± 0.4 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 64.5 ± 0.4 [80] | 56.5 ± 0.3 [70] | 37.1 ± 0.4 [60] | 3 | 0.105 |
| Random + LSQ (uniform) + seq | 57.5 ± 0.4 [80] | 40.9 ± 0.9 [70] | 18.2 ± 0.8 [60] | 3 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 64.3 ± 0.1 [80] | 53.5 ± 0.1 [70] | 33.0 ± 0.4 [60] | 3 | 0.105 |

### Ablations (deit_t / ImageNet — FLOPs reduction (%))

| Ablation | 20 | 30 | 40 |
|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 62.6 ± 0.3 | 49.4 ± 0.3 | 35.0 ± 0.1 |
| seq[samples=8192] Act-variance + LSQ (global) | 66.2 ± 0.0 | 58.7 ± 0.1 | 41.1 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 62.2 ± 0.2 | 50.2 ± 0.2 | 38.6 ± 0.1 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 62.2 ± 0.3 | 50.3 ± 0.3 | 38.6 ± 0.0 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 62.1 ± 0.3 | 48.9 ± 0.5 | 32.0 ± 0.4 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 65.9 ± 0.1 | 57.9 ± 0.1 | 39.9 ± 0.4 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 61.7 ± 0.2 | 49.8 ± 0.4 | 37.7 ± 0.1 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 61.7 ± 0.2 | 49.8 ± 0.4 | 37.7 ± 0.1 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 9 | -4.34 | 0.00474 | 0.0324 | 0.00391 | 0.105 |
| Top-score + LSQ (uniform) | 9 | +0.64 | 0.46 | 0.648 | 0.734 | 0.852 |
| Causal + mask + budget | 9 | +31.58 | 1.36e-07 | 3.54e-06 | 0.00391 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 9 | +11.30 | 0.00132 | 0.0159 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 9 | -2.00 | 0.00884 | 0.0442 | 0.00391 | 0.105 |
| Act-variance + LSQ (global) | 9 | -2.17 | 0.00134 | 0.0159 | 0.00391 | 0.105 |
| Act-variance + LSQ (budget) | 9 | +4.20 | 6.4e-05 | 0.00134 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) | 9 | +4.36 | 6.01e-05 | 0.00132 | 0.00391 | 0.105 |
| Causal + mean-shift + budget | 9 | +10.26 | 1.25e-07 | 3.37e-06 | 0.00391 | 0.105 |
| L1-norm + mask (global) | 9 | +41.11 | 1.09e-06 | 2.72e-05 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) | 9 | +18.14 | 0.000157 | 0.00299 | 0.00391 | 0.105 |
| Taylor-FO + mask (global) | 9 | +14.69 | 0.000851 | 0.0119 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) | 9 | -5.15 | 0.00317 | 0.0254 | 0.00391 | 0.105 |
| Random + LSQ (uniform) | 9 | +9.61 | 0.000109 | 0.00219 | 0.00391 | 0.105 |
| ID (QR) + LSQ (uniform) | 9 | +2.04 | 0.0482 | 0.145 | 0.164 | 0.492 |
| Causal + LSQ + budget (s=1) + seq | 9 | +7.17 | 0.0011 | 0.0143 | 0.00391 | 0.105 |
| Causal + LSQ (global) + seq | 9 | -2.72 | 0.0027 | 0.0243 | 0.00391 | 0.105 |
| Top-score + LSQ (uniform) + seq | 9 | +0.59 | 0.324 | 0.648 | 0.426 | 0.852 |
| VBP (Act-variance + mean-shift, global) + seq | 9 | -4.29 | 0.000517 | 0.00827 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 9 | -4.20 | 0.00209 | 0.0209 | 0.00391 | 0.105 |
| Act-variance + LSQ (global) + seq | 9 | -4.29 | 0.000517 | 0.00827 | 0.00391 | 0.105 |
| Act-variance + LSQ (budget) + seq | 9 | +6.09 | 0.000252 | 0.00453 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) + seq | 9 | +6.13 | 0.000272 | 0.00462 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 9 | +15.77 | 4.59e-05 | 0.00106 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 9 | -3.99 | 0.00463 | 0.0324 | 0.00391 | 0.105 |
| Random + LSQ (uniform) + seq | 9 | +9.78 | 1.07e-05 | 0.000257 | 0.00391 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 9 | -1.58 | 0.0256 | 0.103 | 0.0117 | 0.105 |

## deit_t / ImageNet — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | 50 | 60 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 70.1 ± 0.0 [89] | 66.8 ± 0.2 [83] | 61.7 ± 0.7 [78] | 56.6 ± 1.9 [72] | 44.7 ± 0.4 [67] | 3 | ours |
| Causal + LSQ (global) | 68.9 ± 0.1 [89] | 66.5 ± 0.2 [83] | 63.2 ± 0.1 [78] | 58.9 ± 0.2 [72] | 51.9 ± 0.5 [67] | 3 | 0.511 |
| Top-score + LSQ (uniform) | 69.9 ± 0.1 [89] | 66.8 ± 0.1 [83] | 62.5 ± 0.1 [78] | 56.2 ± 0.3 [72] | 46.6 ± 0.5 [67] | 3 | 1 |
| Causal + mask + budget | 60.0 ± 2.0 [89] | 42.6 ± 1.7 [83] | 27.6 ± 1.5 [78] | 19.2 ± 2.7 [72] | 10.7 ± 0.6 [67] | 3 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 69.0 ± 0.0 [89] | 65.4 ± 0.1 [83] | 57.6 ± 0.1 [78] | 43.1 ± 0.1 [72] | 26.9 ± 1.0 [67] | 3 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 69.4 ± 0.1 [89] | 67.1 ± 0.0 [83] | 63.0 ± 0.1 [78] | 57.2 ± 0.2 [72] | 48.5 ± 0.2 [67] | 3 | 0.723 |
| Act-variance + LSQ (global) | 69.4 ± 0.1 [89] | 67.3 ± 0.1 [83] | 63.6 ± 0.1 [78] | 57.6 ± 0.0 [72] | 48.8 ± 0.2 [67] | 3 | 0.318 |
| Act-variance + LSQ (budget) | 69.6 ± 0.1 [89] | 65.1 ± 0.2 [83] | 59.1 ± 0.5 [78] | 53.0 ± 1.6 [72] | 40.1 ± 0.0 [67] | 3 | 0.00165 |
| DVBP score + LSQ (budget) | 69.5 ± 0.1 [89] | 65.1 ± 0.3 [83] | 59.0 ± 0.6 [78] | 52.9 ± 1.7 [72] | 39.7 ± 0.2 [67] | 3 | 0.00165 |
| Causal + mean-shift + budget | 67.5 ± 0.3 [89] | 60.6 ± 0.6 [83] | 52.6 ± 0.9 [78] | 45.8 ± 1.5 [72] | 33.6 ± 1.6 [67] | 3 | 0.00165 |
| L1-norm + mask (global) | 46.5 ± 0.0 [89] | 30.0 ± 0.0 [83] | 14.5 ± 0.0 [78] | 3.6 ± 0.0 [72] | 0.8 ± 0.0 [67] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) | 67.1 ± 0.0 [89] | 60.8 ± 0.0 [83] | 52.0 ± 0.0 [78] | 36.2 ± 0.2 [72] | 19.8 ± 0.0 [67] | 3 | 0.00165 |
| Taylor-FO + mask (global) | 68.4 ± 0.1 [89] | 63.9 ± 0.2 [83] | 55.1 ± 1.2 [78] | 42.0 ± 2.1 [72] | 25.1 ± 1.8 [67] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) | 68.7 ± 0.1 [89] | 66.5 ± 0.2 [83] | 63.6 ± 0.1 [78] | 59.7 ± 0.1 [72] | 52.7 ± 0.4 [67] | 3 | 0.33 |
| Random + LSQ (uniform) | 66.6 ± 0.1 [89] | 62.5 ± 0.2 [83] | 55.9 ± 0.3 [78] | 47.1 ± 0.4 [72] | 31.3 ± 4.0 [67] | 3 | 0.00165 |
| ID (QR) + LSQ (uniform) | 69.4 ± 0.0 [89] | 66.2 ± 0.1 [83] | 61.7 ± 0.2 [78] | 54.7 ± 0.1 [72] | 43.9 ± 0.2 [67] | 3 | 0.092 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 70.1 ± 0.0 [89] | 66.8 ± 0.2 [83] | 62.2 ± 0.5 [78] | 56.0 ± 0.3 [72] | 47.8 ± 0.4 [67] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 69.6 ± 0.1 [89] | 65.1 ± 0.2 [83] | 59.6 ± 0.9 [78] | 51.3 ± 0.3 [72] | 41.1 ± 0.5 [67] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 69.5 ± 0.1 [89] | 65.1 ± 0.3 [83] | 59.5 ± 0.9 [78] | 51.1 ± 0.4 [72] | 41.1 ± 0.3 [67] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 70.1 ± 0.0 [89] | 66.8 ± 0.2 [83] | 61.7 ± 0.7 [78] | 56.6 ± 1.9 [72] | 44.7 ± 0.4 [67] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 69.6 ± 0.1 [89] | 65.1 ± 0.2 [83] | 59.1 ± 0.5 [78] | 53.0 ± 1.6 [72] | 40.1 ± 0.0 [67] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 69.5 ± 0.1 [89] | 65.1 ± 0.3 [83] | 59.0 ± 0.6 [78] | 52.9 ± 1.7 [72] | 39.7 ± 0.2 [67] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 69.9 ± 0.1 [89] | 65.7 ± 0.3 [83] | 59.1 ± 1.1 [78] | 50.4 ± 4.8 [72] | 31.3 ± 3.4 [67] | 3 | 0.00165 |
| Causal + LSQ (global) + seq | 68.8 ± 0.1 [89] | 66.4 ± 0.1 [83] | 63.1 ± 0.2 [78] | 58.1 ± 0.2 [72] | 50.3 ± 0.2 [67] | 3 | 0.757 |
| Top-score + LSQ (uniform) + seq | 69.8 ± 0.0 [89] | 66.7 ± 0.1 [83] | 62.1 ± 0.2 [78] | 55.3 ± 0.1 [72] | 45.2 ± 0.1 [67] | 3 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 69.5 ± 0.0 [89] | 67.3 ± 0.1 [83] | 64.2 ± 0.1 [78] | 59.3 ± 0.1 [72] | 52.1 ± 0.2 [67] | 3 | 0.0698 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 69.5 ± 0.0 [89] | 67.1 ± 0.1 [83] | 63.7 ± 0.1 [78] | 58.9 ± 0.2 [72] | 51.5 ± 0.1 [67] | 3 | 0.092 |
| Act-variance + LSQ (global) + seq | 69.5 ± 0.0 [89] | 67.3 ± 0.1 [83] | 64.2 ± 0.1 [78] | 59.3 ± 0.1 [72] | 52.1 ± 0.2 [67] | 3 | 0.0698 |
| Act-variance + LSQ (budget) + seq | 69.6 ± 0.1 [89] | 65.4 ± 0.7 [83] | 58.8 ± 1.0 [78] | 50.8 ± 3.9 [72] | 33.8 ± 3.7 [67] | 3 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 69.6 ± 0.1 [89] | 65.3 ± 0.6 [83] | 58.8 ± 1.0 [78] | 50.7 ± 3.9 [72] | 33.9 ± 3.6 [67] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 67.2 ± 0.1 [89] | 60.7 ± 0.1 [83] | 51.0 ± 0.0 [78] | 37.1 ± 0.4 [72] | 23.1 ± 0.2 [67] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 68.5 ± 0.2 [89] | 66.2 ± 0.2 [83] | 63.0 ± 0.2 [78] | 58.7 ± 0.2 [72] | 51.7 ± 0.4 [67] | 3 | 0.831 |
| Random + LSQ (uniform) + seq | 66.3 ± 0.3 [89] | 61.5 ± 0.1 [83] | 54.6 ± 0.4 [78] | 45.3 ± 0.1 [72] | 32.4 ± 1.0 [67] | 3 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 69.6 ± 0.0 [89] | 66.6 ± 0.1 [83] | 62.3 ± 0.1 [78] | 56.4 ± 0.1 [72] | 47.6 ± 0.2 [67] | 3 | 1 |

### Ablations (deit_t / ImageNet — units kept (%))

| Ablation | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 70.1 ± 0.1 | 66.3 ± 0.2 | 61.2 ± 0.6 | 53.6 ± 0.6 | 46.2 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (global) | 69.7 ± 0.0 | 67.6 ± 0.1 | 64.9 ± 0.0 | 60.8 ± 0.1 | 54.6 ± 0.1 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 69.8 ± 0.0 | 66.0 ± 0.3 | 61.0 ± 0.7 | 53.7 ± 0.6 | 47.6 ± 0.1 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 69.8 ± 0.1 | 66.0 ± 0.4 | 61.0 ± 0.7 | 53.7 ± 0.6 | 47.7 ± 0.1 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 69.9 ± 0.1 | 65.9 ± 0.2 | 60.9 ± 0.5 | 53.3 ± 0.5 | 45.2 ± 0.4 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 69.6 ± 0.0 | 67.4 ± 0.1 | 64.5 ± 0.1 | 60.0 ± 0.0 | 53.6 ± 0.0 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 69.6 ± 0.1 | 65.6 ± 0.4 | 60.5 ± 0.8 | 53.3 ± 0.6 | 46.8 ± 0.1 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 69.6 ± 0.0 | 65.6 ± 0.4 | 60.5 ± 0.9 | 53.4 ± 0.6 | 46.9 ± 0.1 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 15 | -1.90 | 0.0369 | 0.258 | 0.073 | 0.511 |
| Top-score + LSQ (uniform) | 15 | -0.40 | 0.217 | 0.623 | 0.389 | 1 |
| Causal + mask + budget | 15 | +27.95 | 5.89e-08 | 1.53e-06 | 6.1e-05 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 15 | +7.61 | 0.000971 | 0.0165 | 6.1e-05 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 15 | -1.07 | 0.0375 | 0.258 | 0.121 | 0.723 |
| Act-variance + LSQ (global) | 15 | -1.36 | 0.0135 | 0.121 | 0.0353 | 0.318 |
| Act-variance + LSQ (budget) | 15 | +2.59 | 1.38e-05 | 0.000303 | 6.1e-05 | 0.00165 |
| DVBP score + LSQ (budget) | 15 | +2.76 | 1.7e-05 | 0.000357 | 6.1e-05 | 0.00165 |
| Causal + mean-shift + budget | 15 | +7.94 | 2.85e-07 | 7.12e-06 | 6.1e-05 | 0.00165 |
| L1-norm + mask (global) | 15 | +40.89 | 4.64e-10 | 1.25e-08 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) | 15 | +12.80 | 5.95e-05 | 0.00113 | 6.1e-05 | 0.00165 |
| Taylor-FO + mask (global) | 15 | +9.07 | 0.000282 | 0.00507 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) | 15 | -2.24 | 0.0265 | 0.212 | 0.0413 | 0.33 |
| Random + LSQ (uniform) | 15 | +7.31 | 7.94e-06 | 0.000183 | 6.1e-05 | 0.00165 |
| ID (QR) + LSQ (uniform) | 15 | +0.79 | 0.0113 | 0.113 | 0.00836 | 0.092 |
| Causal + LSQ + budget (s=1) + seq | 15 | +4.71 | 0.00354 | 0.0496 | 6.1e-05 | 0.00165 |
| Causal + LSQ (global) + seq | 15 | -1.36 | 0.0612 | 0.306 | 0.151 | 0.757 |
| Top-score + LSQ (uniform) + seq | 15 | +0.15 | 0.569 | 0.623 | 0.978 | 1 |
| VBP (Act-variance + mean-shift, global) + seq | 15 | -2.50 | 0.00548 | 0.0713 | 0.00537 | 0.0698 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 15 | -2.16 | 0.00999 | 0.11 | 0.00836 | 0.092 |
| Act-variance + LSQ (global) + seq | 15 | -2.50 | 0.00548 | 0.0713 | 0.00537 | 0.0698 |
| Act-variance + LSQ (budget) + seq | 15 | +4.31 | 0.00129 | 0.0193 | 6.1e-05 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 15 | +4.33 | 0.00113 | 0.0181 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 15 | +12.17 | 2.36e-05 | 0.000472 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 15 | -1.65 | 0.0667 | 0.306 | 0.208 | 0.831 |
| Random + LSQ (uniform) + seq | 15 | +7.97 | 4.72e-07 | 1.13e-05 | 6.1e-05 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 15 | -0.54 | 0.208 | 0.623 | 0.57 | 1 |

## MLP-3 / UCI digits — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 96.7 ± 0.6 [70] | 96.6 ± 0.7 [50] | 96.2 ± 0.7 [30] | 5 | ours |
| Causal + LSQ + budget (s=0.3) | 96.6 ± 0.7 [70] | 96.6 ± 0.7 [50] | 96.7 ± 0.9 [30] | 5 | 1 |
| Causal + LSQ | 96.6 ± 0.6 [70] | 96.6 ± 0.7 [50] | 96.4 ± 0.8 [30] | 5 | 1 |
| Causal + budget | 96.5 ± 0.8 [70] | 96.1 ± 1.1 [50] | 93.2 ± 1.4 [30] | 5 | 0.0719 |
| Causal (fold) | 96.5 ± 1.0 [70] | 95.1 ± 1.3 [50] | 91.3 ± 2.2 [30] | 5 | 0.0719 |
| Top-score + LSQ (uniform) | 96.6 ± 0.9 [70] | 96.6 ± 0.7 [50] | 96.4 ± 0.5 [30] | 5 | 1 |
| k-means + LSQ | 96.8 ± 0.7 [70] | 96.3 ± 0.3 [50] | 96.4 ± 0.7 [30] | 5 | 1 |
| Random + LSQ | 96.6 ± 0.6 [70] | 96.3 ± 0.7 [50] | 96.3 ± 0.8 [30] | 5 | 1 |
| L1-norm + LSQ (uniform) | 96.8 ± 0.7 [70] | 96.6 ± 0.7 [50] | 96.3 ± 0.8 [30] | 5 | 1 |
| L1-norm + mask (uniform) | 96.1 ± 1.3 [70] | 91.8 ± 2.7 [50] | 78.8 ± 7.3 [30] | 5 | 0.0404 |
| L1-norm + LSQ (budget) | 96.6 ± 0.7 [70] | 96.8 ± 0.5 [50] | 96.5 ± 0.5 [30] | 5 | 1 |
| L1-norm + mask (budget) | 96.2 ± 0.9 [70] | 89.6 ± 6.2 [50] | 69.3 ± 19.2 [30] | 5 | 0.0425 |
| Taylor-FO + LSQ (uniform) | 96.7 ± 0.7 [70] | 96.5 ± 0.6 [50] | 96.1 ± 0.8 [30] | 5 | 1 |
| Taylor-FO + mask (uniform) | 95.6 ± 1.1 [70] | 83.9 ± 8.7 [50] | 54.2 ± 21.4 [30] | 5 | 0.00281 |
| Taylor-FO + LSQ (budget) | 96.7 ± 0.7 [70] | 96.6 ± 0.5 [50] | 96.2 ± 0.4 [30] | 5 | 1 |
| Taylor-FO + mask (budget) | 95.6 ± 0.8 [70] | 80.8 ± 6.6 [50] | 48.8 ± 21.3 [30] | 5 | 0.00281 |
| FPGM + LSQ (uniform) | 96.7 ± 0.7 [70] | 96.6 ± 0.8 [50] | 96.7 ± 0.8 [30] | 5 | 0.965 |
| FPGM + mask (uniform) | 96.2 ± 1.5 [70] | 91.0 ± 4.5 [50] | 78.3 ± 3.6 [30] | 5 | 0.0457 |
| FPGM + LSQ (budget) | 96.7 ± 0.7 [70] | 96.9 ± 0.5 [50] | 96.6 ± 0.5 [30] | 5 | 0.504 |
| FPGM + mask (budget) | 95.0 ± 1.6 [70] | 83.8 ± 7.2 [50] | 72.4 ± 8.1 [30] | 5 | 0.00281 |
| Act-variance + LSQ (uniform) | 96.8 ± 0.8 [70] | 96.3 ± 0.8 [50] | 95.8 ± 0.7 [30] | 5 | 1 |
| Act-variance + mask (uniform) | 94.3 ± 2.4 [70] | 88.3 ± 4.1 [50] | 57.7 ± 9.3 [30] | 5 | 0.0254 |
| Act-variance + LSQ (budget) | 96.6 ± 0.7 [70] | 96.8 ± 0.6 [50] | 96.0 ± 0.4 [30] | 5 | 1 |
| Act-variance + mask (budget) | 94.7 ± 1.5 [70] | 86.6 ± 3.2 [50] | 55.1 ± 20.3 [30] | 5 | 0.00281 |
| Act-energy + LSQ (uniform) | 96.4 ± 0.8 [70] | 95.8 ± 0.6 [50] | 95.3 ± 0.5 [30] | 5 | 0.281 |
| Act-energy + mask (uniform) | 95.1 ± 0.6 [70] | 76.6 ± 8.5 [50] | 34.9 ± 13.8 [30] | 5 | 0.0254 |
| Act-energy + LSQ (budget) | 96.7 ± 0.5 [70] | 96.4 ± 0.8 [50] | 95.6 ± 0.9 [30] | 5 | 1 |
| Act-energy + mask (budget) | 95.3 ± 1.2 [70] | 74.8 ± 13.0 [50] | 32.3 ± 25.4 [30] | 5 | 0.005 |
| Random + LSQ (uniform) | 96.6 ± 0.6 [70] | 96.3 ± 0.7 [50] | 96.3 ± 0.8 [30] | 5 | 1 |
| Random + mask (uniform) | 90.5 ± 4.8 [70] | 77.8 ± 13.7 [50] | 55.1 ± 10.0 [30] | 5 | 0.0289 |
| Random + LSQ (budget) | 96.6 ± 0.7 [70] | 96.5 ± 0.6 [50] | 96.3 ± 0.8 [30] | 5 | 1 |
| Random + mask (budget) | 88.7 ± 3.6 [70] | 74.8 ± 8.5 [50] | 51.8 ± 17.5 [30] | 5 | 0.00281 |
| ID (QR) + LSQ (uniform) | 96.7 ± 0.6 [70] | 96.7 ± 0.7 [50] | 96.8 ± 0.6 [30] | 5 | 0.39 |
| ID (QR) + mask (uniform) | 95.5 ± 0.9 [70] | 90.0 ± 2.4 [50] | 78.9 ± 8.1 [30] | 5 | 0.0254 |
| ID (QR) + LSQ (budget) | 96.7 ± 0.6 [70] | 96.7 ± 0.6 [50] | 96.7 ± 0.5 [30] | 5 | 1 |
| ID (QR) + mask (budget) | 96.2 ± 1.4 [70] | 89.5 ± 6.6 [50] | 80.0 ± 8.8 [30] | 5 | 0.0568 |
| ThiNet + LSQ (uniform) | 96.6 ± 0.8 [70] | 96.2 ± 0.6 [50] | 95.6 ± 0.6 [30] | 5 | 0.519 |
| ThiNet + mask (uniform) | 96.2 ± 0.2 [70] | 92.2 ± 2.2 [50] | 73.8 ± 7.8 [30] | 5 | 0.0339 |
| ThiNet + LSQ (budget) | 96.6 ± 0.7 [70] | 96.7 ± 0.6 [50] | 95.8 ± 0.4 [30] | 5 | 1 |
| ThiNet + mask (budget) | 96.6 ± 1.0 [70] | 92.7 ± 3.2 [50] | 62.9 ± 15.7 [30] | 5 | 0.0741 |
| Top-score + mask (uniform) | 96.0 ± 1.3 [70] | 89.7 ± 2.4 [50] | 68.6 ± 16.5 [30] | 5 | 0.0339 |
| Top-score + LSQ (budget) | 96.7 ± 0.6 [70] | 96.6 ± 0.7 [50] | 96.2 ± 0.7 [30] | 5 | 1 |
| Top-score + mask (budget) | 96.4 ± 1.0 [70] | 86.9 ± 5.7 [50] | 63.1 ± 12.8 [30] | 5 | 0.0833 |
| k-means + LSQ (uniform) | 96.8 ± 0.7 [70] | 96.3 ± 0.3 [50] | 96.4 ± 0.7 [30] | 5 | 1 |
| k-means + mask (uniform) | 96.1 ± 0.8 [70] | 89.1 ± 4.1 [50] | 74.6 ± 14.7 [30] | 5 | 0.0457 |
| k-means + LSQ (budget) | 96.7 ± 0.6 [70] | 96.6 ± 0.7 [50] | 96.2 ± 0.6 [30] | 5 | 1 |
| k-means + mask (budget) | 95.9 ± 1.1 [70] | 91.3 ± 3.2 [50] | 70.1 ± 16.5 [30] | 5 | 0.005 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 15 | -0.13 | 0.22 | 1 | 0.153 | 1 |
| Causal + LSQ | 15 | -0.04 | 0.698 | 1 | 0.67 | 1 |
| Causal + budget | 15 | +1.22 | 0.0073 | 0.212 | 0.00257 | 0.0719 |
| Causal (fold) | 15 | +2.20 | 0.00241 | 0.0964 | 0.00258 | 0.0719 |
| Top-score + LSQ (uniform) | 15 | -0.04 | 0.685 | 1 | 0.67 | 1 |
| k-means + LSQ | 15 | +0.00 | 1 | 1 | 0.86 | 1 |
| Random + LSQ | 15 | +0.09 | 0.417 | 1 | 0.62 | 1 |
| L1-norm + LSQ (uniform) | 15 | -0.06 | 0.51 | 1 | 0.68 | 1 |
| L1-norm + mask (uniform) | 15 | +7.57 | 0.00453 | 0.154 | 0.00123 | 0.0404 |
| L1-norm + LSQ (budget) | 15 | -0.13 | 0.22 | 1 | 0.257 | 1 |
| L1-norm + mask (budget) | 15 | +11.46 | 0.0149 | 0.358 | 0.00133 | 0.0425 |
| Taylor-FO + LSQ (uniform) | 15 | +0.09 | 0.494 | 1 | 0.527 | 1 |
| Taylor-FO + mask (uniform) | 15 | +18.59 | 0.00499 | 0.165 | 6.1e-05 | 0.00281 |
| Taylor-FO + LSQ (budget) | 15 | +0.00 | 1 | 1 | 1 | 1 |
| Taylor-FO + mask (budget) | 15 | +21.44 | 0.00312 | 0.115 | 6.1e-05 | 0.00281 |
| FPGM + LSQ (uniform) | 15 | -0.17 | 0.0951 | 1 | 0.0483 | 0.965 |
| FPGM + mask (uniform) | 15 | +8.00 | 0.00192 | 0.0787 | 0.00152 | 0.0457 |
| FPGM + LSQ (budget) | 15 | -0.24 | 0.00989 | 0.257 | 0.0229 | 0.504 |
| FPGM + mask (budget) | 15 | +12.76 | 0.000529 | 0.0233 | 6.1e-05 | 0.00281 |
| Act-variance + LSQ (uniform) | 15 | +0.20 | 0.159 | 1 | 0.177 | 1 |
| Act-variance + mask (uniform) | 15 | +16.41 | 0.00248 | 0.0968 | 0.000652 | 0.0254 |
| Act-variance + LSQ (budget) | 15 | +0.04 | 0.728 | 1 | 0.878 | 1 |
| Act-variance + mask (budget) | 15 | +17.70 | 0.00507 | 0.165 | 6.1e-05 | 0.00281 |
| Act-energy + LSQ (uniform) | 15 | +0.65 | 0.00499 | 0.165 | 0.0117 | 0.281 |
| Act-energy + mask (uniform) | 15 | +27.65 | 0.00153 | 0.0657 | 0.000652 | 0.0254 |
| Act-energy + LSQ (budget) | 15 | +0.28 | 0.105 | 1 | 0.159 | 1 |
| Act-energy + mask (budget) | 15 | +29.06 | 0.00271 | 0.103 | 0.000122 | 0.005 |
| Random + LSQ (uniform) | 15 | +0.09 | 0.417 | 1 | 0.62 | 1 |
| Random + mask (uniform) | 15 | +22.04 | 0.000265 | 0.0119 | 0.000803 | 0.0289 |
| Random + LSQ (budget) | 15 | +0.04 | 0.685 | 1 | 0.778 | 1 |
| Random + mask (budget) | 15 | +24.72 | 0.000164 | 0.00752 | 6.1e-05 | 0.00281 |
| ID (QR) + LSQ (uniform) | 15 | -0.24 | 0.0267 | 0.56 | 0.0169 | 0.39 |
| ID (QR) + mask (uniform) | 15 | +8.37 | 0.00153 | 0.0657 | 0.000652 | 0.0254 |
| ID (QR) + LSQ (budget) | 15 | -0.19 | 0.0271 | 0.56 | 0.0569 | 1 |
| ID (QR) + mask (budget) | 15 | +7.94 | 0.00385 | 0.139 | 0.00196 | 0.0568 |
| ThiNet + LSQ (uniform) | 15 | +0.41 | 0.0217 | 0.477 | 0.0247 | 0.519 |
| ThiNet + mask (uniform) | 15 | +9.11 | 0.00607 | 0.182 | 0.000975 | 0.0339 |
| ThiNet + LSQ (budget) | 15 | +0.11 | 0.442 | 1 | 0.437 | 1 |
| ThiNet + mask (budget) | 15 | +12.44 | 0.0162 | 0.372 | 0.00285 | 0.0741 |
| Top-score + mask (uniform) | 15 | +11.74 | 0.00881 | 0.238 | 0.000967 | 0.0339 |
| Top-score + LSQ (budget) | 15 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 15 | +14.35 | 0.00399 | 0.14 | 0.00333 | 0.0833 |
| k-means + LSQ (uniform) | 15 | +0.00 | 1 | 1 | 0.86 | 1 |
| k-means + mask (uniform) | 15 | +9.91 | 0.00765 | 0.214 | 0.00147 | 0.0457 |
| k-means + LSQ (budget) | 15 | +0.02 | 0.582 | 1 | 1 | 1 |
| k-means + mask (budget) | 15 | +10.74 | 0.0128 | 0.32 | 0.000122 | 0.005 |

## MLP-3 / UCI digits — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 5 | 10 | 20 | 30 | 50 | 80 | n | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| DeepAbstract | 24.9 ± 1.5 [1] | 38.2 ± 8.3 [3] | 66.7 ± 4.4 [8] | 81.0 ± 4.8 [14] | 91.7 ± 1.8 [32] | 96.4 ± 0.9 [68] | 5 | 0.000104 |
| Causal (fold) | 10.7 ± 1.4 [1] | 22.2 ± 10.2 [3] | 60.9 ± 6.7 [8] | 77.2 ± 6.2 [15] | 91.8 ± 1.9 [32] | 96.3 ± 0.8 [67] | 5 | 7.97e-05 |
| Causal + budget | 10.7 ± 1.4 [1] | 26.8 ± 9.2 [3] | 59.4 ± 11.7 [8] | 83.5 ± 2.7 [14] | 92.2 ± 2.0 [32] | 96.6 ± 0.7 [68] | 5 | 0.00014 |
| Causal + LSQ | 32.2 ± 2.7 [1] | 79.7 ± 5.7 [3] | 94.3 ± 0.9 [8] | 95.8 ± 0.3 [15] | 96.4 ± 0.6 [32] | 96.6 ± 0.7 [67] | 5 | 0.548 |
| Causal + LSQ + budget (s=0.3) | 32.2 ± 2.7 [1] | 78.9 ± 6.4 [3] | 95.1 ± 1.3 [9] | 95.7 ± 0.8 [15] | 96.6 ± 0.7 [32] | 96.6 ± 0.7 [68] | 5 | 1 |
| Causal + LSQ + budget (s=1) | 42.4 ± 5.8 [1] | 84.9 ± 0.9 [3] | 94.4 ± 1.0 [9] | 95.6 ± 0.6 [15] | 96.3 ± 0.5 [32] | 96.7 ± 0.6 [69] | 5 | ours |
| Top-score + LSQ (uniform) | 42.4 ± 5.8 [1] | 82.8 ± 4.3 [3] | 94.6 ± 0.8 [8] | 95.3 ± 0.5 [14] | 96.4 ± 0.5 [32] | 96.5 ± 0.8 [68] | 5 | 1 |
| k-means + LSQ | 29.6 ± 8.3 [1] | 79.1 ± 2.2 [3] | 93.6 ± 0.8 [8] | 95.5 ± 0.8 [14] | 96.4 ± 0.6 [32] | 96.7 ± 0.7 [68] | 5 | 0.0141 |
| Random + LSQ | 24.8 ± 11.9 [1] | 66.1 ± 13.1 [3] | 93.2 ± 1.4 [8] | 95.1 ± 0.4 [14] | 96.0 ± 0.9 [32] | 96.6 ± 0.5 [68] | 5 | 0.00498 |
| L1-norm + LSQ (uniform) | 35.3 ± 4.2 [1] | 77.2 ± 1.9 [3] | 95.2 ± 1.0 [8] | 95.6 ± 1.0 [14] | 96.2 ± 0.9 [32] | 96.8 ± 0.6 [68] | 5 | 0.838 |
| L1-norm + mask (uniform) | 10.7 ± 1.8 [1] | 16.0 ± 6.9 [3] | 29.4 ± 10.9 [8] | 54.3 ± 11.5 [14] | 80.9 ± 6.9 [32] | 96.2 ± 1.2 [68] | 5 | 0.000104 |
| L1-norm + LSQ (budget) | 42.3 ± 3.2 [1] | 76.9 ± 2.0 [3] | 95.5 ± 1.0 [9] | 96.1 ± 0.8 [15] | 96.3 ± 0.7 [32] | 96.6 ± 0.7 [69] | 5 | 1 |
| L1-norm + mask (budget) | 10.7 ± 1.5 [1] | 14.3 ± 6.9 [3] | 28.9 ± 17.2 [9] | 55.7 ± 15.2 [15] | 72.7 ± 16.9 [32] | 96.0 ± 1.1 [69] | 5 | 7.81e-05 |
| Taylor-FO + LSQ (uniform) | 44.2 ± 6.2 [1] | 82.6 ± 4.6 [3] | 95.0 ± 0.6 [8] | 96.1 ± 0.6 [14] | 96.2 ± 0.7 [32] | 96.6 ± 0.7 [68] | 5 | 1 |
| Taylor-FO + mask (uniform) | 12.0 ± 3.0 [1] | 14.7 ± 2.9 [3] | 18.4 ± 5.1 [8] | 29.4 ± 8.1 [14] | 57.2 ± 23.9 [32] | 95.1 ± 1.3 [68] | 5 | 7.6e-05 |
| Taylor-FO + LSQ (budget) | 50.2 ± 9.2 [1] | 83.1 ± 4.6 [3] | 94.1 ± 1.4 [9] | 95.9 ± 0.7 [15] | 96.3 ± 0.3 [32] | 96.7 ± 0.7 [69] | 5 | 1 |
| Taylor-FO + mask (budget) | 12.3 ± 4.3 [1] | 13.4 ± 3.1 [3] | 23.2 ± 8.9 [9] | 26.4 ± 8.3 [15] | 49.5 ± 20.6 [32] | 95.0 ± 0.9 [69] | 5 | 8.75e-08 |
| FPGM + LSQ (uniform) | 36.3 ± 5.8 [1] | 78.9 ± 3.7 [3] | 95.5 ± 1.1 [8] | 95.7 ± 0.6 [14] | 96.6 ± 0.8 [32] | 96.7 ± 0.6 [68] | 5 | 1 |
| FPGM + mask (uniform) | 10.8 ± 1.6 [1] | 18.0 ± 7.1 [3] | 33.1 ± 13.3 [8] | 41.1 ± 5.9 [14] | 77.4 ± 6.7 [32] | 95.8 ± 1.9 [68] | 5 | 8.98e-05 |
| FPGM + LSQ (budget) | 42.9 ± 7.4 [1] | 78.9 ± 3.7 [3] | 95.0 ± 1.2 [9] | 95.9 ± 0.8 [15] | 96.4 ± 0.7 [32] | 96.7 ± 0.6 [69] | 5 | 1 |
| FPGM + mask (budget) | 12.9 ± 4.0 [1] | 16.1 ± 7.9 [3] | 30.8 ± 8.5 [9] | 44.9 ± 12.8 [15] | 76.9 ± 6.6 [32] | 94.8 ± 2.0 [69] | 5 | 8.75e-08 |
| Act-variance + LSQ (uniform) | 46.0 ± 6.2 [1] | 81.7 ± 0.9 [3] | 93.8 ± 1.1 [8] | 94.3 ± 0.6 [14] | 95.8 ± 0.7 [32] | 96.6 ± 0.8 [68] | 5 | 0.198 |
| Act-variance + mask (uniform) | 9.9 ± 0.4 [1] | 16.2 ± 7.1 [3] | 31.3 ± 7.4 [8] | 39.8 ± 14.2 [14] | 58.7 ± 10.3 [32] | 94.0 ± 2.4 [68] | 5 | 7.6e-05 |
| Act-variance + LSQ (budget) | 55.1 ± 8.0 [1] | 81.7 ± 0.9 [3] | 93.7 ± 1.4 [9] | 95.1 ± 0.8 [15] | 96.2 ± 0.6 [32] | 96.7 ± 0.6 [69] | 5 | 1 |
| Act-variance + mask (budget) | 10.1 ± 0.2 [1] | 17.7 ± 6.1 [3] | 30.7 ± 12.8 [9] | 34.8 ± 15.2 [15] | 58.6 ± 17.0 [32] | 94.9 ± 1.7 [69] | 5 | 8.75e-08 |
| Act-energy + LSQ (uniform) | 42.6 ± 11.9 [1] | 79.2 ± 3.9 [3] | 93.1 ± 1.4 [8] | 94.3 ± 1.1 [14] | 95.3 ± 0.4 [32] | 96.5 ± 0.8 [68] | 5 | 0.0437 |
| Act-energy + mask (uniform) | 9.6 ± 1.3 [1] | 10.2 ± 0.2 [3] | 14.3 ± 4.2 [8] | 15.7 ± 7.1 [14] | 37.8 ± 13.2 [32] | 94.3 ± 0.9 [68] | 5 | 7.6e-05 |
| Act-energy + LSQ (budget) | 50.9 ± 8.9 [1] | 80.6 ± 4.1 [3] | 93.7 ± 1.3 [9] | 94.3 ± 0.9 [15] | 95.7 ± 0.9 [32] | 96.6 ± 0.5 [69] | 5 | 1 |
| Act-energy + mask (budget) | 9.5 ± 1.6 [1] | 10.1 ± 0.4 [3] | 16.6 ± 3.6 [9] | 14.6 ± 4.3 [15] | 38.8 ± 25.5 [32] | 95.6 ± 1.0 [69] | 5 | 8.81e-05 |
| Random + LSQ (uniform) | 24.8 ± 11.9 [1] | 66.1 ± 13.1 [3] | 93.2 ± 1.4 [8] | 95.1 ± 0.4 [14] | 96.0 ± 0.9 [32] | 96.6 ± 0.5 [68] | 5 | 0.00498 |
| Random + mask (uniform) | 11.7 ± 3.9 [1] | 10.2 ± 0.3 [3] | 27.7 ± 9.7 [8] | 31.9 ± 9.2 [14] | 52.3 ± 11.7 [32] | 87.4 ± 4.2 [68] | 5 | 7.6e-05 |
| Random + LSQ (budget) | 29.9 ± 8.2 [1] | 69.3 ± 15.2 [3] | 93.1 ± 1.2 [9] | 95.3 ± 0.5 [15] | 96.3 ± 0.5 [32] | 96.6 ± 0.6 [69] | 5 | 0.0187 |
| Random + mask (budget) | 10.8 ± 1.9 [1] | 10.3 ± 0.2 [3] | 19.0 ± 8.9 [9] | 28.7 ± 13.4 [15] | 61.1 ± 13.3 [32] | 85.7 ± 5.4 [69] | 5 | 7.6e-05 |
| ID (QR) + LSQ (uniform) | 47.1 ± 7.0 [1] | 89.3 ± 1.3 [3] | 96.1 ± 0.7 [8] | 96.6 ± 0.6 [14] | 96.7 ± 1.0 [32] | 96.7 ± 0.6 [68] | 5 | 0.00925 |
| ID (QR) + mask (uniform) | 10.6 ± 1.1 [1] | 13.2 ± 3.4 [3] | 41.2 ± 13.2 [8] | 61.1 ± 13.1 [14] | 77.8 ± 9.9 [32] | 95.1 ± 1.3 [68] | 5 | 7.6e-05 |
| ID (QR) + LSQ (budget) | 62.8 ± 6.6 [1] | 89.2 ± 1.5 [3] | 96.2 ± 0.4 [9] | 96.7 ± 0.8 [15] | 96.8 ± 0.5 [32] | 96.7 ± 0.6 [69] | 5 | 0.000434 |
| ID (QR) + mask (budget) | 10.1 ± 0.2 [1] | 13.5 ± 4.1 [3] | 36.3 ± 13.7 [9] | 64.9 ± 8.6 [15] | 79.4 ± 2.8 [32] | 95.8 ± 1.3 [69] | 5 | 8.43e-05 |
| ThiNet + LSQ (uniform) | 46.2 ± 6.1 [1] | 84.9 ± 2.5 [3] | 93.6 ± 0.5 [8] | 94.7 ± 0.4 [14] | 95.6 ± 0.6 [32] | 96.5 ± 0.9 [68] | 5 | 1 |
| ThiNet + mask (uniform) | 9.8 ± 0.9 [1] | 10.7 ± 1.0 [3] | 15.0 ± 3.8 [8] | 35.2 ± 9.7 [14] | 77.6 ± 5.4 [32] | 95.5 ± 0.6 [68] | 5 | 7.6e-05 |
| ThiNet + LSQ (budget) | 54.1 ± 5.3 [1] | 84.8 ± 2.5 [3] | 94.2 ± 0.7 [9] | 94.9 ± 0.5 [15] | 96.0 ± 0.4 [32] | 96.7 ± 0.6 [69] | 5 | 1 |
| ThiNet + mask (budget) | 9.9 ± 1.1 [1] | 10.7 ± 1.0 [3] | 14.5 ± 3.9 [9] | 33.6 ± 12.8 [15] | 64.7 ± 12.9 [32] | 96.3 ± 0.9 [69] | 5 | 8.98e-05 |
| Top-score + mask (uniform) | 10.1 ± 0.2 [1] | 14.9 ± 5.1 [3] | 24.8 ± 9.3 [8] | 43.3 ± 18.3 [14] | 71.7 ± 16.0 [32] | 95.9 ± 1.0 [68] | 5 | 7.6e-05 |
| Top-score + LSQ (budget) | 53.0 ± 3.2 [1] | 84.9 ± 0.9 [3] | 94.4 ± 1.0 [9] | 95.5 ± 0.7 [15] | 96.2 ± 0.5 [32] | 96.7 ± 0.5 [69] | 5 | 1 |
| Top-score + mask (budget) | 10.7 ± 1.2 [1] | 12.9 ± 4.7 [3] | 29.4 ± 4.7 [9] | 42.2 ± 18.2 [15] | 64.6 ± 13.9 [32] | 96.6 ± 0.9 [69] | 5 | 0.000104 |
| k-means + LSQ (uniform) | 29.6 ± 8.3 [1] | 79.1 ± 2.2 [3] | 93.6 ± 0.8 [8] | 95.5 ± 0.8 [14] | 96.4 ± 0.6 [32] | 96.7 ± 0.7 [68] | 5 | 0.0141 |
| k-means + mask (uniform) | 10.0 ± 0.3 [1] | 12.2 ± 3.7 [3] | 22.9 ± 8.5 [8] | 40.6 ± 21.2 [14] | 81.8 ± 7.0 [32] | 95.6 ± 0.2 [68] | 5 | 7.6e-05 |
| k-means + LSQ (budget) | 48.3 ± 7.5 [1] | 78.2 ± 2.8 [3] | 93.7 ± 1.0 [9] | 95.8 ± 0.9 [15] | 96.4 ± 0.7 [32] | 96.7 ± 0.6 [69] | 5 | 1 |
| k-means + mask (budget) | 10.1 ± 0.2 [1] | 12.6 ± 3.5 [3] | 22.6 ± 2.8 [9] | 48.3 ± 20.0 [15] | 72.6 ± 14.6 [32] | 95.8 ± 1.2 [69] | 5 | 8.43e-05 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| DeepAbstract | 30 | +18.56 | 9.03e-07 | 2.35e-05 | 3.78e-06 | 0.000104 |
| Causal (fold) | 30 | +25.20 | 7.23e-07 | 1.95e-05 | 2.34e-06 | 7.97e-05 |
| Causal + budget | 30 | +23.53 | 1.55e-06 | 3.88e-05 | 5.6e-06 | 0.00014 |
| Causal + LSQ | 30 | +2.54 | 0.0125 | 0.227 | 0.0366 | 0.548 |
| Causal + LSQ + budget (s=0.3) | 30 | +2.52 | 0.0185 | 0.278 | 0.0776 | 1 |
| Top-score + LSQ (uniform) | 30 | +0.37 | 0.292 | 1 | 0.626 | 1 |
| k-means + LSQ | 30 | +3.24 | 0.0135 | 0.23 | 0.000704 | 0.0141 |
| Random + LSQ | 30 | +6.44 | 0.00202 | 0.0484 | 0.000216 | 0.00498 |
| L1-norm + LSQ (uniform) | 30 | +2.34 | 0.012 | 0.227 | 0.0599 | 0.838 |
| L1-norm + mask (uniform) | 30 | +37.14 | 1.4e-08 | 4.2e-07 | 3.79e-06 | 0.000104 |
| L1-norm + LSQ (budget) | 30 | +1.09 | 0.115 | 1 | 0.627 | 1 |
| L1-norm + mask (budget) | 30 | +38.66 | 1.13e-08 | 3.5e-07 | 2.23e-06 | 7.81e-05 |
| Taylor-FO + LSQ (uniform) | 30 | -0.06 | 0.945 | 1 | 0.492 | 1 |
| Taylor-FO + mask (uniform) | 30 | +47.24 | 5.9e-10 | 2.36e-08 | 1.73e-06 | 7.6e-05 |
| Taylor-FO + LSQ (budget) | 30 | -1.00 | 0.334 | 1 | 0.532 | 1 |
| Taylor-FO + mask (budget) | 30 | +48.41 | 2.24e-10 | 9.4e-09 | 1.86e-09 | 8.75e-08 |
| FPGM + LSQ (uniform) | 30 | +1.76 | 0.0256 | 0.358 | 0.396 | 1 |
| FPGM + mask (uniform) | 30 | +39.02 | 2.66e-09 | 9.85e-08 | 3e-06 | 8.98e-05 |
| FPGM + LSQ (budget) | 30 | +0.76 | 0.253 | 1 | 0.695 | 1 |
| FPGM + mask (budget) | 30 | +38.97 | 3.46e-09 | 1.22e-07 | 1.86e-09 | 8.75e-08 |
| Act-variance + LSQ (uniform) | 30 | +0.33 | 0.68 | 1 | 0.0124 | 0.198 |
| Act-variance + mask (uniform) | 30 | +43.40 | 9.23e-11 | 4.06e-09 | 1.73e-06 | 7.6e-05 |
| Act-variance + LSQ (budget) | 30 | -1.35 | 0.25 | 1 | 0.706 | 1 |
| Act-variance + mask (budget) | 30 | +43.93 | 2.48e-10 | 1.02e-08 | 1.86e-09 | 8.75e-08 |
| Act-energy + LSQ (uniform) | 30 | +1.54 | 0.124 | 1 | 0.00257 | 0.0437 |
| Act-energy + mask (uniform) | 30 | +54.74 | 5.73e-11 | 2.58e-09 | 1.73e-06 | 7.6e-05 |
| Act-energy + LSQ (budget) | 30 | -0.27 | 0.8 | 1 | 0.14 | 1 |
| Act-energy + mask (budget) | 30 | +54.20 | 1.75e-10 | 7.54e-09 | 2.84e-06 | 8.81e-05 |
| Random + LSQ (uniform) | 30 | +6.44 | 0.00202 | 0.0484 | 0.000216 | 0.00498 |
| Random + mask (uniform) | 30 | +48.18 | 1.05e-11 | 4.92e-10 | 1.73e-06 | 7.6e-05 |
| Random + LSQ (budget) | 30 | +4.96 | 0.00538 | 0.108 | 0.00104 | 0.0187 |
| Random + mask (budget) | 30 | +49.12 | 4.1e-11 | 1.89e-09 | 1.73e-06 | 7.6e-05 |
| ID (QR) + LSQ (uniform) | 30 | -2.03 | 0.00241 | 0.053 | 0.00044 | 0.00925 |
| ID (QR) + mask (uniform) | 30 | +35.23 | 9.84e-09 | 3.15e-07 | 1.73e-06 | 7.6e-05 |
| ID (QR) + LSQ (budget) | 30 | -4.69 | 0.00259 | 0.0544 | 1.81e-05 | 0.000434 |
| ID (QR) + mask (budget) | 30 | +35.04 | 1.77e-08 | 5.14e-07 | 2.55e-06 | 8.43e-05 |
| ThiNet + LSQ (uniform) | 30 | -0.20 | 0.778 | 1 | 0.287 | 1 |
| ThiNet + mask (uniform) | 30 | +44.42 | 5.74e-09 | 1.89e-07 | 1.92e-06 | 7.6e-05 |
| ThiNet + LSQ (budget) | 30 | -1.72 | 0.0919 | 1 | 0.543 | 1 |
| ThiNet + mask (budget) | 30 | +46.77 | 1.27e-09 | 4.84e-08 | 2.99e-06 | 8.98e-05 |
| Top-score + mask (uniform) | 30 | +41.60 | 3.38e-09 | 1.22e-07 | 1.73e-06 | 7.6e-05 |
| Top-score + LSQ (budget) | 30 | -1.73 | 0.0457 | 0.595 | 0.102 | 1 |
| Top-score + mask (budget) | 30 | +42.32 | 9.86e-10 | 3.85e-08 | 3.7e-06 | 0.000104 |
| k-means + LSQ (uniform) | 30 | +3.24 | 0.0135 | 0.23 | 0.000704 | 0.0141 |
| k-means + mask (uniform) | 30 | +41.20 | 1.8e-08 | 5.14e-07 | 1.73e-06 | 7.6e-05 |
| k-means + LSQ (budget) | 30 | +0.20 | 0.851 | 1 | 0.271 | 1 |
| k-means + mask (budget) | 30 | +41.39 | 5.51e-09 | 1.87e-07 | 2.56e-06 | 8.43e-05 |

## MLP-5 / UCI digits — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 98.0 ± 0.6 [70] | 98.1 ± 0.6 [50] | 97.9 ± 0.6 [30] | 5 | ours |
| Causal + LSQ + budget (s=0.3) | 98.1 ± 0.6 [70] | 98.1 ± 0.6 [50] | 97.9 ± 0.7 [30] | 5 | 1 |
| Causal + LSQ | 97.9 ± 0.7 [70] | 97.8 ± 0.6 [50] | 97.8 ± 0.7 [30] | 5 | 1 |
| Causal + budget | 98.1 ± 0.5 [70] | 97.5 ± 0.6 [50] | 96.1 ± 1.2 [30] | 5 | 0.351 |
| Causal (fold) | 97.7 ± 0.5 [70] | 96.9 ± 0.4 [50] | 93.7 ± 2.5 [30] | 5 | 0.064 |
| Top-score + LSQ (uniform) | 98.0 ± 0.5 [70] | 98.1 ± 0.6 [50] | 97.8 ± 0.6 [30] | 5 | 1 |
| k-means + LSQ | 97.9 ± 0.7 [70] | 97.6 ± 0.7 [50] | 97.4 ± 0.8 [30] | 5 | 0.485 |
| Random + LSQ | 98.1 ± 0.6 [70] | 97.7 ± 0.8 [50] | 97.7 ± 0.7 [30] | 5 | 1 |
| L1-norm + LSQ (uniform) | 98.2 ± 0.6 [70] | 98.1 ± 0.6 [50] | 97.9 ± 0.4 [30] | 5 | 1 |
| L1-norm + mask (uniform) | 97.4 ± 1.0 [70] | 95.7 ± 1.0 [50] | 80.0 ± 6.2 [30] | 5 | 0.0736 |
| L1-norm + LSQ (budget) | 98.0 ± 0.6 [70] | 98.1 ± 0.5 [50] | 98.1 ± 0.7 [30] | 5 | 1 |
| L1-norm + mask (budget) | 98.0 ± 0.6 [70] | 93.9 ± 1.2 [50] | 74.3 ± 6.2 [30] | 5 | 0.0878 |
| Taylor-FO + LSQ (uniform) | 98.0 ± 0.7 [70] | 98.0 ± 0.5 [50] | 97.7 ± 0.8 [30] | 5 | 1 |
| Taylor-FO + mask (uniform) | 97.6 ± 0.6 [70] | 83.8 ± 8.6 [50] | 42.9 ± 8.4 [30] | 5 | 0.0734 |
| Taylor-FO + LSQ (budget) | 98.0 ± 0.6 [70] | 97.9 ± 0.7 [50] | 97.7 ± 0.6 [30] | 5 | 1 |
| Taylor-FO + mask (budget) | 97.8 ± 0.5 [70] | 81.8 ± 11.3 [50] | 45.2 ± 13.9 [30] | 5 | 0.0661 |
| FPGM + LSQ (uniform) | 98.1 ± 0.6 [70] | 98.1 ± 0.4 [50] | 98.0 ± 0.5 [30] | 5 | 1 |
| FPGM + mask (uniform) | 97.4 ± 0.7 [70] | 93.9 ± 3.0 [50] | 80.4 ± 7.6 [30] | 5 | 0.0391 |
| FPGM + LSQ (budget) | 98.1 ± 0.6 [70] | 98.1 ± 0.6 [50] | 98.1 ± 0.6 [30] | 5 | 1 |
| FPGM + mask (budget) | 97.9 ± 0.6 [70] | 91.9 ± 4.0 [50] | 64.4 ± 11.4 [30] | 5 | 0.0861 |
| Act-variance + LSQ (uniform) | 97.9 ± 0.5 [70] | 97.9 ± 0.8 [50] | 97.1 ± 0.6 [30] | 5 | 1 |
| Act-variance + mask (uniform) | 96.2 ± 0.6 [70] | 91.6 ± 2.2 [50] | 64.7 ± 15.4 [30] | 5 | 0.0279 |
| Act-variance + LSQ (budget) | 97.9 ± 0.5 [70] | 97.9 ± 0.6 [50] | 97.8 ± 0.6 [30] | 5 | 1 |
| Act-variance + mask (budget) | 97.7 ± 0.9 [70] | 90.4 ± 4.5 [50] | 59.2 ± 14.8 [30] | 5 | 0.0579 |
| Act-energy + LSQ (uniform) | 97.9 ± 0.6 [70] | 97.8 ± 0.8 [50] | 96.8 ± 1.0 [30] | 5 | 0.485 |
| Act-energy + mask (uniform) | 95.9 ± 1.2 [70] | 87.3 ± 3.1 [50] | 28.6 ± 13.6 [30] | 5 | 0.00281 |
| Act-energy + LSQ (budget) | 97.9 ± 0.5 [70] | 97.6 ± 0.6 [50] | 97.8 ± 0.8 [30] | 5 | 1 |
| Act-energy + mask (budget) | 97.9 ± 0.6 [70] | 91.2 ± 2.4 [50] | 44.9 ± 18.3 [30] | 5 | 0.0734 |
| Random + LSQ (uniform) | 98.1 ± 0.6 [70] | 97.7 ± 0.8 [50] | 97.7 ± 0.7 [30] | 5 | 1 |
| Random + mask (uniform) | 90.1 ± 8.0 [70] | 75.4 ± 16.2 [50] | 54.4 ± 21.2 [30] | 5 | 0.00281 |
| Random + LSQ (budget) | 98.1 ± 0.7 [70] | 97.9 ± 0.6 [50] | 97.7 ± 0.6 [30] | 5 | 1 |
| Random + mask (budget) | 93.3 ± 1.3 [70] | 83.7 ± 7.0 [50] | 61.0 ± 26.0 [30] | 5 | 0.00281 |
| ID (QR) + LSQ (uniform) | 98.0 ± 0.6 [70] | 98.0 ± 0.6 [50] | 97.8 ± 0.5 [30] | 5 | 1 |
| ID (QR) + mask (uniform) | 96.8 ± 0.5 [70] | 91.4 ± 1.5 [50] | 84.3 ± 1.9 [30] | 5 | 0.0279 |
| ID (QR) + LSQ (budget) | 98.0 ± 0.6 [70] | 98.0 ± 0.6 [50] | 98.0 ± 0.5 [30] | 5 | 1 |
| ID (QR) + mask (budget) | 98.1 ± 0.3 [70] | 94.6 ± 1.9 [50] | 87.3 ± 3.8 [30] | 5 | 0.0861 |
| ThiNet + LSQ (uniform) | 98.0 ± 0.5 [70] | 97.8 ± 0.9 [50] | 97.7 ± 0.6 [30] | 5 | 1 |
| ThiNet + mask (uniform) | 97.7 ± 0.7 [70] | 95.1 ± 1.4 [50] | 72.9 ± 7.9 [30] | 5 | 0.0575 |
| ThiNet + LSQ (budget) | 98.0 ± 0.6 [70] | 98.1 ± 0.5 [50] | 97.7 ± 0.6 [30] | 5 | 1 |
| ThiNet + mask (budget) | 97.9 ± 0.7 [70] | 96.3 ± 0.8 [50] | 65.7 ± 13.9 [30] | 5 | 0.0878 |
| Top-score + mask (uniform) | 97.9 ± 0.4 [70] | 96.1 ± 1.3 [50] | 84.2 ± 5.7 [30] | 5 | 0.0736 |
| Top-score + LSQ (budget) | 98.0 ± 0.6 [70] | 98.1 ± 0.6 [50] | 97.9 ± 0.6 [30] | 5 | 1 |
| Top-score + mask (budget) | 97.9 ± 0.5 [70] | 94.7 ± 1.7 [50] | 75.2 ± 14.9 [30] | 5 | 0.0736 |
| k-means + LSQ (uniform) | 97.9 ± 0.7 [70] | 97.6 ± 0.7 [50] | 97.4 ± 0.8 [30] | 5 | 0.485 |
| k-means + mask (uniform) | 96.2 ± 1.2 [70] | 88.6 ± 5.3 [50] | 59.3 ± 12.5 [30] | 5 | 0.0279 |
| k-means + LSQ (budget) | 98.1 ± 0.6 [70] | 97.9 ± 0.6 [50] | 97.7 ± 0.6 [30] | 5 | 1 |
| k-means + mask (budget) | 97.8 ± 0.8 [70] | 93.9 ± 2.5 [50] | 69.0 ± 11.3 [30] | 5 | 0.0624 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 15 | -0.04 | 0.582 | 1 | 0.854 | 1 |
| Causal + LSQ | 15 | +0.13 | 0.0894 | 1 | 0.0715 | 1 |
| Causal + budget | 15 | +0.76 | 0.0139 | 0.377 | 0.0141 | 0.351 |
| Causal (fold) | 15 | +1.89 | 0.00596 | 0.22 | 0.00178 | 0.064 |
| Top-score + LSQ (uniform) | 15 | +0.04 | 0.634 | 1 | 0.531 | 1 |
| k-means + LSQ | 15 | +0.35 | 0.018 | 0.449 | 0.0202 | 0.485 |
| Random + LSQ | 15 | +0.17 | 0.108 | 1 | 0.134 | 1 |
| L1-norm + LSQ (uniform) | 15 | -0.06 | 0.271 | 1 | 0.34 | 1 |
| L1-norm + mask (uniform) | 15 | +6.94 | 0.0086 | 0.275 | 0.00235 | 0.0736 |
| L1-norm + LSQ (budget) | 15 | -0.09 | 0.265 | 1 | 0.357 | 1 |
| L1-norm + mask (budget) | 15 | +9.26 | 0.00646 | 0.226 | 0.00325 | 0.0878 |
| Taylor-FO + LSQ (uniform) | 15 | +0.09 | 0.353 | 1 | 0.472 | 1 |
| Taylor-FO + mask (uniform) | 15 | +23.20 | 0.00281 | 0.124 | 0.00216 | 0.0734 |
| Taylor-FO + LSQ (budget) | 15 | +0.11 | 0.189 | 1 | 0.202 | 1 |
| Taylor-FO + mask (budget) | 15 | +23.06 | 0.00284 | 0.124 | 0.00189 | 0.0661 |
| FPGM + LSQ (uniform) | 15 | -0.06 | 0.384 | 1 | 0.774 | 1 |
| FPGM + mask (uniform) | 15 | +7.39 | 0.00545 | 0.207 | 0.000978 | 0.0391 |
| FPGM + LSQ (budget) | 15 | -0.09 | 0.136 | 1 | 0.393 | 1 |
| FPGM + mask (budget) | 15 | +13.20 | 0.00743 | 0.245 | 0.00297 | 0.0861 |
| Act-variance + LSQ (uniform) | 15 | +0.33 | 0.0634 | 1 | 0.0925 | 1 |
| Act-variance + mask (uniform) | 15 | +13.83 | 0.006 | 0.22 | 0.000652 | 0.0279 |
| Act-variance + LSQ (budget) | 15 | +0.11 | 0.233 | 1 | 0.223 | 1 |
| Act-variance + mask (budget) | 15 | +15.54 | 0.00714 | 0.243 | 0.00152 | 0.0579 |
| Act-energy + LSQ (uniform) | 15 | +0.48 | 0.0144 | 0.377 | 0.0202 | 0.485 |
| Act-energy + mask (uniform) | 15 | +27.39 | 0.00494 | 0.193 | 6.1e-05 | 0.00281 |
| Act-energy + LSQ (budget) | 15 | +0.20 | 0.159 | 1 | 0.121 | 1 |
| Act-energy + mask (budget) | 15 | +19.96 | 0.0106 | 0.319 | 0.00221 | 0.0734 |
| Random + LSQ (uniform) | 15 | +0.17 | 0.108 | 1 | 0.134 | 1 |
| Random + mask (uniform) | 15 | +24.69 | 0.000503 | 0.0226 | 6.1e-05 | 0.00281 |
| Random + LSQ (budget) | 15 | +0.07 | 0.301 | 1 | 0.388 | 1 |
| Random + mask (budget) | 15 | +18.65 | 0.00292 | 0.124 | 6.1e-05 | 0.00281 |
| ID (QR) + LSQ (uniform) | 15 | +0.04 | 0.433 | 1 | 0.234 | 1 |
| ID (QR) + mask (uniform) | 15 | +7.13 | 0.000162 | 0.00745 | 0.000653 | 0.0279 |
| ID (QR) + LSQ (budget) | 15 | -0.02 | 0.792 | 1 | 1 | 1 |
| ID (QR) + mask (budget) | 15 | +4.67 | 0.00365 | 0.146 | 0.00298 | 0.0861 |
| ThiNet + LSQ (uniform) | 15 | +0.15 | 0.292 | 1 | 0.325 | 1 |
| ThiNet + mask (uniform) | 15 | +9.43 | 0.00969 | 0.3 | 0.00147 | 0.0575 |
| ThiNet + LSQ (budget) | 15 | +0.06 | 0.334 | 1 | 0.395 | 1 |
| ThiNet + mask (budget) | 15 | +11.31 | 0.0222 | 0.506 | 0.00335 | 0.0878 |
| Top-score + mask (uniform) | 15 | +5.22 | 0.0115 | 0.322 | 0.0023 | 0.0736 |
| Top-score + LSQ (budget) | 15 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 15 | +8.69 | 0.022 | 0.506 | 0.00234 | 0.0736 |
| k-means + LSQ (uniform) | 15 | +0.35 | 0.018 | 0.449 | 0.0202 | 0.485 |
| k-means + mask (uniform) | 15 | +16.63 | 0.00301 | 0.124 | 0.000648 | 0.0279 |
| k-means + LSQ (budget) | 15 | +0.09 | 0.173 | 1 | 0.121 | 1 |
| k-means + mask (budget) | 15 | +11.09 | 0.0108 | 0.319 | 0.00169 | 0.0624 |

## MLP-5 / UCI digits — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 5 | 10 | 20 | 30 | 50 | 80 | n | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| DeepAbstract | 24.2 ± 4.5 [1] | 33.3 ± 5.2 [2] | 71.0 ± 8.0 [6] | 84.4 ± 5.0 [12] | 94.1 ± 1.8 [28] | 97.2 ± 0.3 [66] | 5 | 7.94e-05 |
| Causal (fold) | 9.9 ± 0.2 [1] | 21.1 ± 9.2 [2] | 59.7 ± 14.2 [6] | 77.3 ± 13.0 [12] | 93.2 ± 2.6 [28] | 97.7 ± 0.7 [63] | 5 | 9.21e-05 |
| Causal + budget | 9.9 ± 0.2 [1] | 18.6 ± 7.8 [2] | 55.7 ± 14.7 [6] | 84.2 ± 5.6 [11] | 95.1 ± 2.3 [27] | 98.1 ± 0.7 [65] | 5 | 0.000224 |
| Causal + LSQ | 41.9 ± 6.6 [1] | 89.3 ± 2.1 [2] | 96.4 ± 0.4 [6] | 97.3 ± 0.5 [12] | 98.0 ± 0.6 [28] | 97.9 ± 0.7 [63] | 5 | 0.109 |
| Causal + LSQ + budget (s=0.3) | 41.9 ± 6.6 [1] | 93.2 ± 1.1 [2] | 97.2 ± 0.5 [6] | 97.7 ± 0.6 [12] | 98.1 ± 0.7 [27] | 98.0 ± 0.6 [62] | 5 | 1 |
| Causal + LSQ + budget (s=1) | 50.3 ± 6.1 [1] | 90.8 ± 3.1 [3] | 97.2 ± 0.5 [7] | 97.6 ± 0.5 [12] | 97.8 ± 0.5 [26] | 98.0 ± 0.6 [64] | 5 | ours |
| Top-score + LSQ (uniform) | 50.3 ± 6.1 [1] | 90.1 ± 2.6 [2] | 95.6 ± 1.3 [6] | 97.3 ± 0.8 [12] | 97.8 ± 0.7 [28] | 98.1 ± 0.5 [66] | 5 | 0.0795 |
| k-means + LSQ | 39.3 ± 4.7 [1] | 87.8 ± 2.1 [2] | 94.2 ± 1.2 [6] | 96.3 ± 1.0 [12] | 97.3 ± 1.0 [28] | 97.8 ± 0.7 [66] | 5 | 0.00228 |
| Random + LSQ | 26.9 ± 11.0 [1] | 78.7 ± 11.1 [2] | 94.2 ± 1.0 [6] | 96.8 ± 0.8 [12] | 97.5 ± 0.9 [28] | 98.1 ± 0.6 [66] | 5 | 0.00101 |
| L1-norm + LSQ (uniform) | 41.7 ± 6.7 [1] | 88.7 ± 4.3 [2] | 96.3 ± 1.0 [6] | 97.3 ± 0.4 [12] | 97.8 ± 0.5 [28] | 98.0 ± 0.6 [66] | 5 | 0.0491 |
| L1-norm + mask (uniform) | 9.9 ± 0.2 [1] | 11.9 ± 4.4 [2] | 23.9 ± 7.6 [6] | 46.0 ± 8.8 [12] | 79.2 ± 5.4 [28] | 97.6 ± 1.0 [66] | 5 | 9.21e-05 |
| L1-norm + LSQ (budget) | 41.7 ± 6.7 [1] | 89.0 ± 1.4 [3] | 96.8 ± 0.9 [6] | 97.6 ± 0.4 [12] | 97.9 ± 0.7 [26] | 98.2 ± 0.6 [64] | 5 | 0.391 |
| L1-norm + mask (budget) | 9.9 ± 0.2 [1] | 11.9 ± 4.4 [3] | 18.1 ± 4.4 [6] | 39.3 ± 9.5 [12] | 71.3 ± 6.6 [26] | 97.7 ± 0.4 [64] | 5 | 9.49e-05 |
| Taylor-FO + LSQ (uniform) | 48.8 ± 3.2 [1] | 84.6 ± 2.4 [2] | 95.7 ± 0.7 [6] | 97.1 ± 0.5 [12] | 97.7 ± 0.9 [28] | 97.9 ± 0.6 [66] | 5 | 0.00933 |
| Taylor-FO + mask (uniform) | 10.1 ± 0.6 [1] | 9.9 ± 0.2 [2] | 15.3 ± 7.6 [6] | 21.5 ± 11.1 [12] | 39.4 ± 7.3 [28] | 97.1 ± 1.2 [66] | 5 | 9.49e-05 |
| Taylor-FO + LSQ (budget) | 48.8 ± 3.2 [1] | 83.8 ± 7.6 [3] | 96.1 ± 0.6 [6] | 97.3 ± 0.8 [12] | 97.6 ± 0.9 [26] | 97.9 ± 0.7 [64] | 5 | 0.00602 |
| Taylor-FO + mask (budget) | 10.1 ± 0.6 [1] | 12.1 ± 5.1 [3] | 16.4 ± 8.6 [6] | 19.2 ± 7.6 [12] | 35.4 ± 8.2 [26] | 96.0 ± 1.3 [64] | 5 | 9.21e-05 |
| FPGM + LSQ (uniform) | 41.2 ± 10.8 [1] | 85.4 ± 4.6 [2] | 96.4 ± 0.8 [6] | 97.7 ± 0.4 [12] | 98.0 ± 0.5 [28] | 97.9 ± 0.6 [66] | 5 | 0.0491 |
| FPGM + mask (uniform) | 8.2 ± 3.8 [1] | 12.8 ± 4.5 [2] | 16.1 ± 4.4 [6] | 41.4 ± 6.2 [12] | 76.5 ± 7.8 [28] | 97.6 ± 0.6 [66] | 5 | 9.3e-05 |
| FPGM + LSQ (budget) | 41.2 ± 10.8 [1] | 85.2 ± 3.7 [3] | 97.3 ± 0.8 [6] | 97.6 ± 0.3 [12] | 98.1 ± 0.7 [26] | 98.0 ± 0.6 [64] | 5 | 0.274 |
| FPGM + mask (budget) | 8.2 ± 3.8 [1] | 13.5 ± 4.7 [3] | 21.7 ± 5.7 [6] | 39.3 ± 4.5 [12] | 60.8 ± 15.7 [26] | 97.7 ± 0.4 [64] | 5 | 9.49e-05 |
| Act-variance + LSQ (uniform) | 60.5 ± 7.6 [1] | 83.7 ± 2.9 [2] | 93.2 ± 0.8 [6] | 95.3 ± 0.5 [12] | 96.9 ± 0.7 [28] | 97.9 ± 0.6 [66] | 5 | 0.454 |
| Act-variance + mask (uniform) | 10.1 ± 0.5 [1] | 11.7 ± 4.3 [2] | 24.3 ± 9.0 [6] | 26.0 ± 8.6 [12] | 62.2 ± 11.7 [28] | 95.8 ± 0.5 [66] | 5 | 7.94e-05 |
| Act-variance + LSQ (budget) | 60.5 ± 7.6 [1] | 86.3 ± 4.4 [3] | 95.0 ± 0.7 [6] | 96.6 ± 0.7 [12] | 97.6 ± 0.6 [26] | 97.8 ± 0.6 [64] | 5 | 0.512 |
| Act-variance + mask (budget) | 10.1 ± 0.5 [1] | 11.7 ± 5.7 [3] | 17.9 ± 8.1 [6] | 27.9 ± 7.8 [12] | 51.2 ± 8.4 [26] | 96.8 ± 1.1 [64] | 5 | 7.94e-05 |
| Act-energy + LSQ (uniform) | 50.3 ± 3.6 [1] | 85.8 ± 2.9 [2] | 92.4 ± 1.6 [6] | 93.9 ± 1.5 [12] | 96.7 ± 1.1 [28] | 97.9 ± 0.5 [66] | 5 | 0.00544 |
| Act-energy + mask (uniform) | 9.9 ± 0.2 [1] | 11.5 ± 3.7 [2] | 10.2 ± 0.3 [6] | 14.2 ± 4.6 [12] | 26.3 ± 13.4 [28] | 95.9 ± 1.0 [66] | 5 | 7.94e-05 |
| Act-energy + LSQ (budget) | 50.3 ± 3.6 [1] | 87.9 ± 3.6 [3] | 94.4 ± 1.1 [6] | 96.2 ± 0.6 [12] | 97.6 ± 0.9 [26] | 97.7 ± 0.7 [64] | 5 | 0.0215 |
| Act-energy + mask (budget) | 9.9 ± 0.2 [1] | 10.1 ± 0.2 [3] | 10.1 ± 0.6 [6] | 12.6 ± 3.9 [12] | 34.0 ± 15.3 [26] | 96.7 ± 1.4 [64] | 5 | 7.94e-05 |
| Random + LSQ (uniform) | 26.9 ± 11.0 [1] | 78.7 ± 11.1 [2] | 94.2 ± 1.0 [6] | 96.8 ± 0.8 [12] | 97.5 ± 0.9 [28] | 98.1 ± 0.6 [66] | 5 | 0.00101 |
| Random + mask (uniform) | 9.9 ± 0.2 [1] | 9.9 ± 0.2 [2] | 10.8 ± 2.1 [6] | 12.2 ± 4.1 [12] | 51.7 ± 14.8 [28] | 87.1 ± 7.9 [66] | 5 | 7.94e-05 |
| Random + LSQ (budget) | 26.9 ± 11.0 [1] | 76.8 ± 10.9 [3] | 95.2 ± 0.4 [6] | 96.4 ± 2.7 [12] | 97.6 ± 0.6 [26] | 97.8 ± 0.5 [64] | 5 | 0.000958 |
| Random + mask (budget) | 9.9 ± 0.2 [1] | 9.9 ± 0.2 [3] | 10.1 ± 0.5 [6] | 10.4 ± 0.6 [12] | 60.9 ± 18.8 [26] | 88.1 ± 9.5 [64] | 5 | 7.94e-05 |
| ID (QR) + LSQ (uniform) | 60.8 ± 8.0 [1] | 93.2 ± 2.1 [2] | 96.9 ± 0.8 [6] | 97.6 ± 0.9 [12] | 97.9 ± 0.5 [28] | 98.0 ± 0.6 [66] | 5 | 0.512 |
| ID (QR) + mask (uniform) | 9.9 ± 0.2 [1] | 10.3 ± 0.8 [2] | 28.8 ± 5.3 [6] | 59.3 ± 13.9 [12] | 83.4 ± 1.6 [28] | 96.5 ± 0.8 [66] | 5 | 7.94e-05 |
| ID (QR) + LSQ (budget) | 60.8 ± 8.0 [1] | 94.6 ± 1.3 [3] | 97.1 ± 0.9 [6] | 97.9 ± 0.4 [12] | 98.1 ± 0.6 [26] | 98.0 ± 0.6 [64] | 5 | 0.0546 |
| ID (QR) + mask (budget) | 9.9 ± 0.2 [1] | 9.9 ± 0.2 [3] | 16.1 ± 4.8 [6] | 43.8 ± 9.3 [12] | 83.5 ± 4.4 [26] | 97.2 ± 0.6 [64] | 5 | 7.94e-05 |
| ThiNet + LSQ (uniform) | 54.7 ± 9.0 [1] | 86.8 ± 2.5 [2] | 93.8 ± 1.6 [6] | 96.3 ± 0.7 [12] | 97.5 ± 0.6 [28] | 97.8 ± 0.6 [66] | 5 | 0.391 |
| ThiNet + mask (uniform) | 10.0 ± 0.3 [1] | 8.4 ± 3.3 [2] | 10.3 ± 1.2 [6] | 16.5 ± 4.2 [12] | 68.9 ± 9.1 [28] | 97.4 ± 0.7 [66] | 5 | 9.21e-05 |
| ThiNet + LSQ (budget) | 54.7 ± 9.0 [1] | 88.3 ± 3.2 [3] | 96.0 ± 1.0 [6] | 97.1 ± 0.4 [12] | 97.9 ± 0.6 [26] | 98.1 ± 0.6 [64] | 5 | 0.512 |
| ThiNet + mask (budget) | 10.0 ± 0.3 [1] | 9.9 ± 0.2 [3] | 11.4 ± 2.3 [6] | 15.9 ± 7.5 [12] | 51.1 ± 14.3 [26] | 97.8 ± 0.5 [64] | 5 | 9.21e-05 |
| Top-score + mask (uniform) | 9.9 ± 0.2 [1] | 11.1 ± 5.2 [2] | 18.8 ± 7.9 [6] | 34.1 ± 15.2 [12] | 82.9 ± 7.9 [28] | 97.8 ± 0.4 [66] | 5 | 9.49e-05 |
| Top-score + LSQ (budget) | 50.3 ± 6.1 [1] | 91.5 ± 2.7 [3] | 97.0 ± 0.5 [6] | 97.6 ± 0.4 [12] | 97.9 ± 0.6 [26] | 98.0 ± 0.6 [64] | 5 | 1 |
| Top-score + mask (budget) | 9.9 ± 0.2 [1] | 11.2 ± 2.3 [3] | 16.9 ± 3.1 [6] | 22.9 ± 12.3 [12] | 66.4 ± 22.4 [26] | 97.8 ± 0.6 [64] | 5 | 0.000146 |
| k-means + LSQ (uniform) | 39.3 ± 4.7 [1] | 87.8 ± 2.1 [2] | 94.2 ± 1.2 [6] | 96.3 ± 1.0 [12] | 97.3 ± 1.0 [28] | 97.8 ± 0.7 [66] | 5 | 0.00228 |
| k-means + mask (uniform) | 9.9 ± 0.2 [1] | 9.9 ± 0.2 [2] | 14.1 ± 3.8 [6] | 23.0 ± 10.0 [12] | 59.3 ± 9.2 [28] | 95.7 ± 1.0 [66] | 5 | 7.94e-05 |
| k-means + LSQ (budget) | 39.3 ± 4.7 [1] | 86.9 ± 3.3 [3] | 95.8 ± 1.0 [6] | 97.0 ± 0.9 [12] | 97.7 ± 0.7 [26] | 97.9 ± 0.7 [64] | 5 | 0.00124 |
| k-means + mask (budget) | 9.9 ± 0.2 [1] | 9.9 ± 0.2 [3] | 11.9 ± 6.1 [6] | 22.8 ± 3.8 [12] | 59.9 ± 15.2 [26] | 96.6 ± 1.1 [64] | 5 | 8.75e-08 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| DeepAbstract | 30 | +21.26 | 2.86e-06 | 7.43e-05 | 1.73e-06 | 7.94e-05 |
| Causal (fold) | 30 | +28.82 | 8.45e-07 | 2.28e-05 | 2.73e-06 | 9.21e-05 |
| Causal + budget | 30 | +28.38 | 2.89e-06 | 7.43e-05 | 8.97e-06 | 0.000224 |
| Causal + LSQ | 30 | +1.81 | 0.0592 | 0.415 | 0.0109 | 0.109 |
| Causal + LSQ + budget (s=0.3) | 30 | +0.96 | 0.327 | 1 | 0.613 | 1 |
| Top-score + LSQ (uniform) | 30 | +0.44 | 0.00699 | 0.119 | 0.00723 | 0.0795 |
| k-means + LSQ | 30 | +3.19 | 0.0043 | 0.0817 | 0.000114 | 0.00228 |
| Random + LSQ | 30 | +6.60 | 0.00223 | 0.049 | 4.37e-05 | 0.00101 |
| L1-norm + LSQ (uniform) | 30 | +1.99 | 0.0141 | 0.197 | 0.00351 | 0.0491 |
| L1-norm + mask (uniform) | 30 | +43.86 | 3.73e-09 | 1.16e-07 | 2.74e-06 | 9.21e-05 |
| L1-norm + LSQ (budget) | 30 | +1.76 | 0.0215 | 0.247 | 0.0552 | 0.391 |
| L1-norm + mask (budget) | 30 | +47.25 | 1.05e-09 | 3.69e-08 | 3.18e-06 | 9.49e-05 |
| Taylor-FO + LSQ (uniform) | 30 | +1.67 | 0.00232 | 0.049 | 0.000583 | 0.00933 |
| Taylor-FO + mask (uniform) | 30 | +56.40 | 3.21e-11 | 1.41e-09 | 3.16e-06 | 9.49e-05 |
| Taylor-FO + LSQ (budget) | 30 | +1.71 | 0.0114 | 0.171 | 0.000354 | 0.00602 |
| Taylor-FO + mask (budget) | 30 | +57.10 | 1.71e-11 | 7.86e-10 | 2.56e-06 | 9.21e-05 |
| FPGM + LSQ (uniform) | 30 | +2.52 | 0.0177 | 0.229 | 0.00361 | 0.0491 |
| FPGM + mask (uniform) | 30 | +46.53 | 2.28e-09 | 7.3e-08 | 3e-06 | 9.3e-05 |
| FPGM + LSQ (budget) | 30 | +2.41 | 0.0206 | 0.247 | 0.0304 | 0.274 |
| FPGM + mask (budget) | 30 | +48.44 | 1.72e-10 | 6.37e-09 | 3.51e-06 | 9.49e-05 |
| Act-variance + LSQ (uniform) | 30 | +0.70 | 0.527 | 1 | 0.0756 | 0.454 |
| Act-variance + mask (uniform) | 30 | +50.30 | 1.34e-10 | 5.37e-09 | 1.73e-06 | 7.94e-05 |
| Act-variance + LSQ (budget) | 30 | -0.32 | 0.736 | 1 | 0.116 | 0.512 |
| Act-variance + mask (budget) | 30 | +52.72 | 5.25e-11 | 2.21e-09 | 1.92e-06 | 7.94e-05 |
| Act-energy + LSQ (uniform) | 30 | +2.44 | 0.00104 | 0.0249 | 0.000302 | 0.00544 |
| Act-energy + mask (uniform) | 30 | +60.63 | 1.93e-11 | 8.67e-10 | 1.73e-06 | 7.94e-05 |
| Act-energy + LSQ (budget) | 30 | +1.29 | 0.0247 | 0.247 | 0.00143 | 0.0215 |
| Act-energy + mask (budget) | 30 | +59.74 | 3.59e-11 | 1.55e-09 | 1.73e-06 | 7.94e-05 |
| Random + LSQ (uniform) | 30 | +6.60 | 0.00223 | 0.049 | 4.37e-05 | 0.00101 |
| Random + mask (uniform) | 30 | +58.35 | 9.92e-12 | 4.66e-10 | 1.73e-06 | 7.94e-05 |
| Random + LSQ (budget) | 30 | +6.83 | 0.00175 | 0.0402 | 3.99e-05 | 0.000958 |
| Random + mask (budget) | 30 | +57.06 | 6.96e-11 | 2.85e-09 | 1.73e-06 | 7.94e-05 |
| ID (QR) + LSQ (uniform) | 30 | -2.11 | 0.0518 | 0.415 | 0.102 | 0.512 |
| ID (QR) + mask (uniform) | 30 | +40.58 | 1.57e-08 | 4.4e-07 | 1.73e-06 | 7.94e-05 |
| ID (QR) + LSQ (budget) | 30 | -2.44 | 0.0247 | 0.247 | 0.00455 | 0.0546 |
| ID (QR) + mask (budget) | 30 | +45.21 | 1.09e-08 | 3.15e-07 | 1.92e-06 | 7.94e-05 |
| ThiNet + LSQ (uniform) | 30 | +0.81 | 0.388 | 1 | 0.0489 | 0.391 |
| ThiNet + mask (uniform) | 30 | +53.37 | 1.14e-09 | 3.88e-08 | 2.56e-06 | 9.21e-05 |
| ThiNet + LSQ (budget) | 30 | -0.06 | 0.945 | 1 | 0.106 | 0.512 |
| ThiNet + mask (budget) | 30 | +55.92 | 1.55e-10 | 5.9e-09 | 2.6e-06 | 9.21e-05 |
| Top-score + mask (uniform) | 30 | +46.17 | 9.95e-09 | 2.98e-07 | 3.33e-06 | 9.49e-05 |
| Top-score + LSQ (budget) | 30 | -0.09 | 0.603 | 1 | 0.689 | 1 |
| Top-score + mask (budget) | 30 | +51.11 | 1.16e-09 | 3.88e-08 | 5.6e-06 | 0.000146 |
| k-means + LSQ (uniform) | 30 | +3.19 | 0.0043 | 0.0817 | 0.000114 | 0.00228 |
| k-means + mask (uniform) | 30 | +53.30 | 1.43e-10 | 5.58e-09 | 1.73e-06 | 7.94e-05 |
| k-means + LSQ (budget) | 30 | +2.86 | 0.0102 | 0.163 | 5.92e-05 | 0.00124 |
| k-means + mask (budget) | 30 | +53.45 | 2.58e-10 | 9.29e-09 | 1.86e-09 | 8.75e-08 |

## ResNet-18 / CIFAR-10 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 93.1 ± 0.1 [70] | 91.0 ± 1.3 [50] | 87.2 ± 0.7 [30] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 92.2 ± 0.2 [70] | 89.9 ± 0.5 [50] | 80.2 ± 1.3 [30] | 3 | 0.363 |
| Causal + LSQ | 92.1 ± 0.2 [70] | 88.8 ± 0.4 [50] | 77.3 ± 0.6 [30] | 3 | 0.363 |
| Causal + budget | 89.9 ± 0.2 [70] | 82.5 ± 1.6 [50] | 60.0 ± 2.6 [30] | 3 | 0.363 |
| Causal (fold) | 88.8 ± 0.4 [70] | 77.4 ± 0.8 [50] | 52.7 ± 5.5 [30] | 3 | 0.363 |
| Top-score + LSQ (uniform) | 93.2 ± 0.4 [70] | 91.5 ± 0.3 [50] | 85.1 ± 0.7 [30] | 3 | 0.852 |
| k-means + LSQ | 91.8 ± 0.2 [70] | 90.1 ± 0.5 [50] | 81.1 ± 0.6 [30] | 3 | 0.363 |
| Random + LSQ | 91.9 ± 0.3 [70] | 89.4 ± 0.7 [50] | 79.3 ± 1.3 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 93.2 ± 0.3 [70] | 91.4 ± 0.6 [50] | 85.6 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 92.2 ± 0.3 [70] | 89.6 ± 0.1 [50] | 77.5 ± 1.2 [30] | 3 |  |
| Causal + budget [floor+min0.3] | 90.0 ± 0.0 [70] | 82.4 ± 1.3 [50] | 51.3 ± 5.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 93.2 ± 0.4 [70] | 90.9 ± 1.1 [50] | 87.1 ± 0.9 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 92.2 ± 0.2 [70] | 90.1 ± 0.3 [50] | 80.2 ± 1.3 [30] | 3 |  |
| Causal + budget [floor] | 90.0 ± 0.0 [70] | 82.5 ± 1.6 [50] | 60.0 ± 2.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 92.7 ± 0.2 [70] | 90.2 ± 1.4 [50] | 87.7 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval2048] | 92.6 ± 0.3 [70] | 91.2 ± 0.8 [50] | 87.8 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval5120] | 92.6 ± 0.3 [70] | 91.2 ± 0.8 [50] | 87.8 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train2048] | 93.1 ± 0.7 [70] | 92.6 ± 0.4 [50] | 87.2 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train320] | 93.2 ± 0.8 [70] | 92.5 ± 0.3 [50] | 87.6 ± 0.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 94.6 ± 0.0 [70] | 93.5 ± 0.5 [50] | 91.6 ± 0.2 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 94.4 ± 0.0 [70] | 93.6 ± 0.1 [50] | 90.4 ± 1.0 [30] | 3 | 0.363 |
| Causal + LSQ + seq | 94.2 ± 0.1 [70] | 93.2 ± 0.1 [50] | 88.8 ± 0.5 [30] | 3 | 0.363 |
| Causal + budget + seq | 94.4 ± 0.1 [70] | 93.6 ± 0.1 [50] | 89.9 ± 0.4 [30] | 3 | 0.363 |
| Causal (fold) + seq | 94.2 ± 0.1 [70] | 93.2 ± 0.1 [50] | 88.6 ± 0.6 [30] | 3 | 0.363 |
| Top-score + LSQ (uniform) + seq | 94.2 ± 0.0 [70] | 93.3 ± 0.2 [50] | 90.1 ± 0.3 [30] | 3 | 0.363 |
| k-means + LSQ + seq | 94.1 ± 0.0 [70] | 92.8 ± 0.3 [50] | 88.9 ± 0.3 [30] | 3 | 0.363 |
| Random + LSQ + seq | 94.1 ± 0.0 [70] | 92.9 ± 0.1 [50] | 88.9 ± 0.1 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 94.4 ± 0.1 [70] | 93.5 ± 0.2 [50] | 90.1 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 94.4 ± 0.1 [70] | 93.5 ± 0.2 [50] | 88.9 ± 0.7 [30] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 94.4 ± 0.1 [70] | 93.5 ± 0.1 [50] | 88.7 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 94.5 ± 0.2 [70] | 93.5 ± 0.5 [50] | 91.5 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 94.5 ± 0.1 [70] | 93.7 ± 0.0 [50] | 90.4 ± 1.0 [30] | 3 |  |
| Causal + budget + seq [floor] | 94.4 ± 0.1 [70] | 93.6 ± 0.1 [50] | 89.9 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 94.6 ± 0.2 [70] | 93.2 ± 0.3 [50] | 91.6 ± 0.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval2048] | 94.6 ± 0.1 [70] | 93.7 ± 0.2 [50] | 91.8 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval5120] | 94.6 ± 0.1 [70] | 93.7 ± 0.2 [50] | 91.8 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train2048] | 94.6 ± 0.0 [70] | 94.0 ± 0.1 [50] | 91.7 ± 0.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train320] | 94.6 ± 0.1 [70] | 93.9 ± 0.2 [50] | 91.8 ± 0.1 [30] | 3 |  |
| L1-norm + LSQ (uniform) | 92.7 ± 0.3 [70] | 91.1 ± 0.1 [50] | 83.8 ± 1.1 [30] | 3 | 0.438 |
| L1-norm + mask (uniform) | 91.8 ± 0.3 [70] | 88.3 ± 0.7 [50] | 74.3 ± 0.8 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) | 92.7 ± 0.6 [70] | 90.5 ± 1.4 [50] | 86.5 ± 0.9 [30] | 3 | 0.363 |
| L1-norm + mask (budget) | 92.0 ± 0.7 [70] | 88.0 ± 2.3 [50] | 79.9 ± 2.3 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (uniform) | 92.1 ± 0.1 [70] | 89.7 ± 0.2 [50] | 80.5 ± 0.8 [30] | 3 | 0.363 |
| BN-|gamma| + mask (uniform) | 90.9 ± 0.1 [70] | 85.4 ± 0.5 [50] | 66.3 ± 1.4 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (budget) | 92.5 ± 0.1 [70] | 89.0 ± 1.1 [50] | 81.8 ± 1.0 [30] | 3 | 0.363 |
| BN-|gamma| + mask (budget) | 91.6 ± 0.0 [70] | 85.0 ± 2.3 [50] | 67.6 ± 2.2 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (uniform) | 92.9 ± 0.3 [70] | 91.0 ± 0.1 [50] | 84.8 ± 0.6 [30] | 3 | 0.438 |
| Taylor-FO + mask (uniform) | 92.3 ± 0.1 [70] | 88.4 ± 0.1 [50] | 75.1 ± 2.0 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) | 93.1 ± 0.1 [70] | 90.5 ± 1.4 [50] | 86.8 ± 0.6 [30] | 3 | 0.438 |
| Taylor-FO + mask (budget) | 92.8 ± 0.3 [70] | 88.0 ± 2.2 [50] | 79.5 ± 1.3 [30] | 3 | 0.363 |
| HRank + LSQ (uniform) | 92.7 ± 0.3 [70] | 89.8 ± 0.5 [50] | 80.8 ± 0.8 [30] | 3 | 0.363 |
| HRank + mask (uniform) | 91.6 ± 0.4 [70] | 86.1 ± 0.6 [50] | 70.0 ± 1.1 [30] | 3 | 0.363 |
| HRank + LSQ (budget) | 92.5 ± 0.5 [70] | 89.0 ± 0.7 [50] | 81.3 ± 0.4 [30] | 3 | 0.363 |
| HRank + mask (budget) | 91.3 ± 0.5 [70] | 85.0 ± 1.4 [50] | 65.8 ± 4.4 [30] | 3 | 0.363 |
| CHIP + LSQ (uniform) | 93.0 ± 0.3 [70] | 90.8 ± 0.4 [50] | 83.1 ± 0.8 [30] | 3 | 0.438 |
| CHIP + mask (uniform) | 92.2 ± 0.4 [70] | 88.0 ± 0.1 [50] | 74.5 ± 0.6 [30] | 3 | 0.363 |
| CHIP + LSQ (budget) | 93.1 ± 0.2 [70] | 90.5 ± 0.7 [50] | 86.0 ± 0.8 [30] | 3 | 0.438 |
| CHIP + mask (budget) | 92.5 ± 0.2 [70] | 88.0 ± 1.4 [50] | 78.7 ± 0.3 [30] | 3 | 0.363 |
| FPGM + LSQ (uniform) | 92.4 ± 0.3 [70] | 90.9 ± 0.1 [50] | 83.5 ± 1.1 [30] | 3 | 0.438 |
| FPGM + mask (uniform) | 91.5 ± 0.3 [70] | 88.7 ± 0.4 [50] | 72.6 ± 0.3 [30] | 3 | 0.363 |
| FPGM + LSQ (budget) | 92.7 ± 0.7 [70] | 90.6 ± 1.3 [50] | 86.3 ± 0.8 [30] | 3 | 0.363 |
| FPGM + mask (budget) | 92.1 ± 0.6 [70] | 87.8 ± 1.8 [50] | 79.4 ± 1.8 [30] | 3 | 0.363 |
| Act-variance + LSQ (uniform) | 92.1 ± 0.3 [70] | 89.7 ± 0.2 [50] | 82.4 ± 0.6 [30] | 3 | 0.363 |
| Act-variance + mask (uniform) | 90.5 ± 0.3 [70] | 85.5 ± 0.1 [50] | 70.7 ± 0.9 [30] | 3 | 0.363 |
| Act-variance + LSQ (budget) | 92.3 ± 0.4 [70] | 89.0 ± 1.0 [50] | 83.2 ± 0.9 [30] | 3 | 0.363 |
| Act-variance + mask (budget) | 91.4 ± 0.4 [70] | 85.6 ± 1.6 [50] | 71.7 ± 3.8 [30] | 3 | 0.363 |
| Act-energy + LSQ (uniform) | 92.0 ± 0.2 [70] | 89.8 ± 0.3 [50] | 82.3 ± 0.2 [30] | 3 | 0.363 |
| Act-energy + mask (uniform) | 90.4 ± 0.2 [70] | 85.8 ± 0.2 [50] | 71.4 ± 0.4 [30] | 3 | 0.363 |
| Act-energy + LSQ (budget) | 92.3 ± 0.3 [70] | 89.5 ± 1.3 [50] | 84.8 ± 0.9 [30] | 3 | 0.363 |
| Act-energy + mask (budget) | 91.3 ± 0.4 [70] | 86.2 ± 1.1 [50] | 75.3 ± 0.5 [30] | 3 | 0.363 |
| Random + LSQ (uniform) | 91.9 ± 0.3 [70] | 89.4 ± 0.7 [50] | 79.3 ± 1.3 [30] | 3 | 0.363 |
| Random + mask (uniform) | 89.8 ± 1.2 [70] | 83.4 ± 3.4 [50] | 64.1 ± 3.4 [30] | 3 | 0.363 |
| Random + LSQ (budget) | 92.2 ± 0.2 [70] | 88.5 ± 1.4 [50] | 82.4 ± 1.9 [30] | 3 | 0.363 |
| Random + mask (budget) | 91.4 ± 0.7 [70] | 82.9 ± 3.7 [50] | 70.6 ± 3.4 [30] | 3 | 0.363 |
| ID (QR) + LSQ (uniform) | 92.1 ± 0.3 [70] | 90.3 ± 0.1 [50] | 83.8 ± 0.9 [30] | 3 | 0.363 |
| ID (QR) + mask (uniform) | 90.7 ± 0.1 [70] | 86.6 ± 0.5 [50] | 72.5 ± 1.2 [30] | 3 | 0.363 |
| ID (QR) + LSQ (budget) | 92.4 ± 0.3 [70] | 89.9 ± 0.9 [50] | 85.0 ± 0.4 [30] | 3 | 0.363 |
| ID (QR) + mask (budget) | 91.6 ± 0.4 [70] | 86.8 ± 1.0 [50] | 75.5 ± 1.7 [30] | 3 | 0.363 |
| ThiNet + LSQ (uniform) | 92.3 ± 0.3 [70] | 90.4 ± 0.2 [50] | 84.1 ± 0.6 [30] | 3 | 0.363 |
| ThiNet + mask (uniform) | 91.3 ± 0.4 [70] | 87.9 ± 0.4 [50] | 76.3 ± 0.3 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) | 92.5 ± 0.3 [70] | 90.2 ± 0.9 [50] | 87.0 ± 0.9 [30] | 3 | 0.363 |
| ThiNet + mask (budget) | 91.8 ± 0.4 [70] | 88.0 ± 0.9 [50] | 81.6 ± 1.4 [30] | 3 | 0.363 |
| Top-score + mask (uniform) | 92.8 ± 0.1 [70] | 89.6 ± 0.4 [50] | 77.2 ± 0.2 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) | 93.1 ± 0.1 [70] | 91.0 ± 1.3 [50] | 87.2 ± 0.7 [30] | 3 | 1 |
| Top-score + mask (budget) | 92.7 ± 0.1 [70] | 89.1 ± 2.0 [50] | 81.4 ± 0.9 [30] | 3 | 0.363 |
| k-means + LSQ (uniform) | 91.8 ± 0.2 [70] | 90.1 ± 0.5 [50] | 81.1 ± 0.6 [30] | 3 | 0.363 |
| k-means + mask (uniform) | 90.4 ± 0.5 [70] | 85.9 ± 1.2 [50] | 69.6 ± 1.2 [30] | 3 | 0.363 |
| k-means + LSQ (budget) | 92.5 ± 0.6 [70] | 89.2 ± 1.0 [50] | 83.4 ± 1.6 [30] | 3 | 0.363 |
| k-means + mask (budget) | 91.7 ± 0.6 [70] | 85.2 ± 1.3 [50] | 71.2 ± 4.8 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) [floor+min0.3] | 92.8 ± 0.6 [70] | 91.0 ± 0.4 [50] | 84.3 ± 0.9 [30] | 3 |  |
| L1-norm + mask (budget) [floor+min0.3] | 92.0 ± 0.8 [70] | 88.5 ± 0.9 [50] | 75.2 ± 0.7 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 92.2 ± 0.5 [70] | 89.8 ± 0.5 [50] | 80.8 ± 0.6 [30] | 3 |  |
| BN-|gamma| + mask (budget) [floor+min0.3] | 91.1 ± 0.8 [70] | 86.0 ± 1.0 [50] | 67.3 ± 1.5 [30] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 93.0 ± 0.1 [70] | 91.2 ± 0.7 [50] | 85.2 ± 0.3 [30] | 3 |  |
| Taylor-FO + mask (budget) [floor+min0.3] | 92.6 ± 0.0 [70] | 88.4 ± 1.3 [50] | 76.0 ± 1.9 [30] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 92.7 ± 0.3 [70] | 89.7 ± 0.7 [50] | 81.1 ± 0.6 [30] | 3 |  |
| HRank + mask (budget) [floor+min0.3] | 92.0 ± 0.3 [70] | 86.1 ± 1.2 [50] | 70.8 ± 1.2 [30] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 92.9 ± 0.4 [70] | 90.9 ± 0.6 [50] | 83.6 ± 0.8 [30] | 3 |  |
| CHIP + mask (budget) [floor+min0.3] | 92.3 ± 0.2 [70] | 88.2 ± 0.9 [50] | 74.9 ± 0.6 [30] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 92.7 ± 0.8 [70] | 90.9 ± 0.3 [50] | 84.1 ± 1.1 [30] | 3 |  |
| FPGM + mask (budget) [floor+min0.3] | 91.8 ± 0.9 [70] | 88.2 ± 0.8 [50] | 74.0 ± 0.8 [30] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 92.2 ± 0.4 [70] | 89.8 ± 0.0 [50] | 82.6 ± 0.7 [30] | 3 |  |
| Act-variance + mask (budget) [floor+min0.3] | 91.1 ± 0.7 [70] | 86.5 ± 0.3 [50] | 71.4 ± 0.8 [30] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 92.2 ± 0.4 [70] | 89.9 ± 0.2 [50] | 83.0 ± 0.5 [30] | 3 |  |
| Act-energy + mask (budget) [floor+min0.3] | 91.1 ± 0.6 [70] | 86.5 ± 0.2 [50] | 72.5 ± 0.4 [30] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 92.2 ± 0.3 [70] | 89.1 ± 0.6 [50] | 79.8 ± 1.4 [30] | 3 |  |
| Random + mask (budget) [floor+min0.3] | 91.2 ± 0.6 [70] | 84.0 ± 2.7 [50] | 64.8 ± 2.8 [30] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 92.3 ± 0.4 [70] | 90.4 ± 0.4 [50] | 84.0 ± 0.7 [30] | 3 |  |
| ID (QR) + mask (budget) [floor+min0.3] | 91.2 ± 0.6 [70] | 87.1 ± 0.5 [50] | 73.1 ± 1.4 [30] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 92.4 ± 0.4 [70] | 90.6 ± 0.2 [50] | 84.6 ± 0.3 [30] | 3 |  |
| ThiNet + mask (budget) [floor+min0.3] | 91.4 ± 0.7 [70] | 88.2 ± 0.3 [50] | 77.3 ± 0.3 [30] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 93.2 ± 0.3 [70] | 91.4 ± 0.6 [50] | 85.6 ± 0.6 [30] | 3 |  |
| Top-score + mask (budget) [floor+min0.3] | 92.7 ± 0.3 [70] | 89.5 ± 1.1 [50] | 78.0 ± 0.2 [30] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 92.3 ± 0.5 [70] | 89.6 ± 0.9 [50] | 81.5 ± 0.5 [30] | 3 |  |
| k-means + mask (budget) [floor+min0.3] | 91.3 ± 0.6 [70] | 85.5 ± 1.5 [50] | 69.9 ± 3.1 [30] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 94.3 ± 0.1 [70] | 93.3 ± 0.0 [50] | 90.2 ± 0.3 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) + seq | 94.6 ± 0.1 [70] | 93.4 ± 0.5 [50] | 91.6 ± 0.2 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (uniform) + seq | 94.4 ± 0.2 [70] | 93.4 ± 0.1 [50] | 89.4 ± 0.2 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (budget) + seq | 94.6 ± 0.0 [70] | 93.4 ± 0.4 [50] | 90.5 ± 0.5 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (uniform) + seq | 94.2 ± 0.1 [70] | 93.2 ± 0.1 [50] | 89.9 ± 0.1 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 94.6 ± 0.0 [70] | 93.4 ± 0.4 [50] | 91.5 ± 0.3 [30] | 3 | 0.363 |
| HRank + LSQ (uniform) + seq | 94.0 ± 0.0 [70] | 92.5 ± 0.3 [50] | 88.0 ± 0.4 [30] | 3 | 0.363 |
| HRank + LSQ (budget) + seq | 94.3 ± 0.1 [70] | 92.7 ± 0.2 [50] | 89.9 ± 0.5 [30] | 3 | 0.363 |
| CHIP + LSQ (uniform) + seq | 94.1 ± 0.2 [70] | 92.9 ± 0.0 [50] | 88.6 ± 0.1 [30] | 3 | 0.363 |
| CHIP + LSQ (budget) + seq | 94.4 ± 0.0 [70] | 93.1 ± 0.2 [50] | 90.8 ± 0.3 [30] | 3 | 0.363 |
| FPGM + LSQ (uniform) + seq | 94.3 ± 0.1 [70] | 93.5 ± 0.0 [50] | 90.2 ± 0.6 [30] | 3 | 0.363 |
| FPGM + LSQ (budget) + seq | 94.6 ± 0.1 [70] | 93.5 ± 0.4 [50] | 91.7 ± 0.5 [30] | 3 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 94.4 ± 0.0 [70] | 93.3 ± 0.1 [50] | 89.5 ± 0.2 [30] | 3 | 0.363 |
| Act-variance + LSQ (budget) + seq | 94.5 ± 0.1 [70] | 93.4 ± 0.5 [50] | 91.4 ± 0.3 [30] | 3 | 0.363 |
| Act-energy + LSQ (uniform) + seq | 94.3 ± 0.1 [70] | 93.2 ± 0.0 [50] | 89.7 ± 0.3 [30] | 3 | 0.363 |
| Act-energy + LSQ (budget) + seq | 94.5 ± 0.1 [70] | 93.4 ± 0.4 [50] | 91.7 ± 0.2 [30] | 3 | 0.363 |
| Random + LSQ (uniform) + seq | 94.1 ± 0.0 [70] | 92.9 ± 0.1 [50] | 88.9 ± 0.1 [30] | 3 | 0.363 |
| Random + LSQ (budget) + seq | 94.3 ± 0.1 [70] | 93.1 ± 0.2 [50] | 90.7 ± 0.3 [30] | 3 | 0.363 |
| ID (QR) + LSQ (uniform) + seq | 94.4 ± 0.1 [70] | 93.5 ± 0.1 [50] | 90.3 ± 0.5 [30] | 3 | 0.363 |
| ID (QR) + LSQ (budget) + seq | 94.5 ± 0.1 [70] | 93.6 ± 0.3 [50] | 91.9 ± 0.1 [30] | 3 | 0.363 |
| ThiNet + LSQ (uniform) + seq | 94.4 ± 0.1 [70] | 93.6 ± 0.1 [50] | 90.7 ± 0.0 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) + seq | 94.6 ± 0.1 [70] | 93.5 ± 0.4 [50] | 92.0 ± 0.4 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) + seq | 94.6 ± 0.0 [70] | 93.5 ± 0.5 [50] | 91.6 ± 0.2 [30] | 3 | 0.363 |
| k-means + LSQ (uniform) + seq | 94.1 ± 0.0 [70] | 92.8 ± 0.3 [50] | 88.9 ± 0.3 [30] | 3 | 0.363 |
| k-means + LSQ (budget) + seq | 94.4 ± 0.1 [70] | 93.0 ± 0.1 [50] | 90.9 ± 0.1 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 94.3 ± 0.0 [70] | 93.2 ± 0.2 [50] | 89.0 ± 0.4 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 94.4 ± 0.0 [70] | 93.1 ± 0.3 [50] | 91.0 ± 0.0 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.2 [70] | 93.5 ± 0.2 [50] | 90.5 ± 0.3 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.1 [70] | 93.4 ± 0.2 [50] | 89.6 ± 0.1 [30] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.2 [70] | 93.4 ± 0.2 [50] | 90.2 ± 0.2 [30] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 94.2 ± 0.2 [70] | 92.7 ± 0.3 [50] | 88.2 ± 0.5 [30] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 94.3 ± 0.1 [70] | 93.1 ± 0.1 [50] | 88.8 ± 0.4 [30] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.2 [70] | 93.5 ± 0.1 [50] | 90.6 ± 0.5 [30] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.2 [70] | 93.5 ± 0.1 [50] | 89.7 ± 0.2 [30] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.1 [70] | 93.5 ± 0.1 [50] | 90.0 ± 0.2 [30] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 94.3 ± 0.2 [70] | 93.1 ± 0.1 [50] | 89.0 ± 0.2 [30] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.1 [70] | 93.7 ± 0.2 [50] | 90.5 ± 0.5 [30] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 94.5 ± 0.2 [70] | 93.5 ± 0.3 [50] | 90.9 ± 0.1 [30] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 94.4 ± 0.1 [70] | 93.5 ± 0.2 [50] | 90.1 ± 0.3 [30] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 94.2 ± 0.2 [70] | 93.1 ± 0.1 [50] | 89.3 ± 0.3 [30] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 94.3 ± 0.1 [70] | 93.1 ± 0.3 [50] | 89.2 ± 0.3 [30] | 3 |  |

### Ablations (ResNet-18 / CIFAR-10 — FLOPs reduction (%))

| Ablation | 30 | 50 | 70 |
|---|---|---|---|
| seq[target=local] Causal + LSQ + budget (s=1) [profile:bnrecal] | 94.6 ± 0.2 | 93.3 ± 0.2 | 91.5 ± 0.2 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +3.00 | 0.0217 | 0.327 | 0.00781 | 0.363 |
| Causal + LSQ | 9 | +4.39 | 0.0149 | 0.327 | 0.00391 | 0.363 |
| Causal + budget | 9 | +12.96 | 0.00776 | 0.303 | 0.00391 | 0.363 |
| Causal (fold) | 9 | +17.47 | 0.00501 | 0.246 | 0.00391 | 0.363 |
| Top-score + LSQ (uniform) | 9 | +0.45 | 0.388 | 0.777 | 0.426 | 0.852 |
| k-means + LSQ | 9 | +2.73 | 0.0119 | 0.327 | 0.00391 | 0.363 |
| Random + LSQ | 9 | +3.54 | 0.0122 | 0.327 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=1) + seq | 9 | -2.80 | 0.000362 | 0.0289 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | -2.37 | 0.000432 | 0.0315 | 0.00391 | 0.363 |
| Causal + LSQ + seq | 9 | -1.65 | 0.000748 | 0.0464 | 0.00391 | 0.363 |
| Causal + budget + seq | 9 | -2.22 | 0.000287 | 0.0244 | 0.00391 | 0.363 |
| Causal (fold) + seq | 9 | -1.61 | 0.00102 | 0.0603 | 0.00391 | 0.363 |
| Top-score + LSQ (uniform) + seq | 9 | -2.10 | 0.000539 | 0.0372 | 0.00391 | 0.363 |
| k-means + LSQ + seq | 9 | -1.51 | 0.000597 | 0.0394 | 0.00391 | 0.363 |
| Random + LSQ + seq | 9 | -1.53 | 0.000819 | 0.05 | 0.00391 | 0.363 |
| L1-norm + LSQ (uniform) | 9 | +1.25 | 0.0796 | 0.45 | 0.0547 | 0.438 |
| L1-norm + mask (uniform) | 9 | +5.60 | 0.0161 | 0.327 | 0.00391 | 0.363 |
| L1-norm + LSQ (budget) | 9 | +0.52 | 0.00435 | 0.226 | 0.0117 | 0.363 |
| L1-norm + mask (budget) | 9 | +3.79 | 0.00493 | 0.246 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (uniform) | 9 | +2.97 | 0.0162 | 0.327 | 0.00781 | 0.363 |
| BN-|gamma| + mask (uniform) | 9 | +9.59 | 0.0109 | 0.327 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (budget) | 9 | +2.67 | 0.00964 | 0.321 | 0.00391 | 0.363 |
| BN-|gamma| + mask (budget) | 9 | +9.01 | 0.0125 | 0.327 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (uniform) | 9 | +0.85 | 0.0852 | 0.45 | 0.0547 | 0.438 |
| Taylor-FO + mask (uniform) | 9 | +5.13 | 0.02 | 0.327 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (budget) | 9 | +0.28 | 0.0805 | 0.45 | 0.0547 | 0.438 |
| Taylor-FO + mask (budget) | 9 | +3.67 | 0.0104 | 0.323 | 0.00781 | 0.363 |
| HRank + LSQ (uniform) | 9 | +2.66 | 0.0249 | 0.327 | 0.0195 | 0.363 |
| HRank + mask (uniform) | 9 | +7.86 | 0.0109 | 0.327 | 0.00391 | 0.363 |
| HRank + LSQ (budget) | 9 | +2.85 | 0.00853 | 0.307 | 0.00391 | 0.363 |
| HRank + mask (budget) | 9 | +9.69 | 0.0141 | 0.327 | 0.00391 | 0.363 |
| CHIP + LSQ (uniform) | 9 | +1.44 | 0.07 | 0.45 | 0.0977 | 0.438 |
| CHIP + mask (uniform) | 9 | +5.52 | 0.0166 | 0.327 | 0.00391 | 0.363 |
| CHIP + LSQ (budget) | 9 | +0.53 | 0.0626 | 0.45 | 0.0703 | 0.438 |
| CHIP + mask (budget) | 9 | +4.04 | 0.00924 | 0.321 | 0.00391 | 0.363 |
| FPGM + LSQ (uniform) | 9 | +1.46 | 0.0563 | 0.45 | 0.0547 | 0.438 |
| FPGM + mask (uniform) | 9 | +6.13 | 0.0197 | 0.327 | 0.00391 | 0.363 |
| FPGM + LSQ (budget) | 9 | +0.56 | 0.0122 | 0.327 | 0.0117 | 0.363 |
| FPGM + mask (budget) | 9 | +3.96 | 0.00546 | 0.251 | 0.00391 | 0.363 |
| Act-variance + LSQ (uniform) | 9 | +2.38 | 0.00676 | 0.276 | 0.00781 | 0.363 |
| Act-variance + mask (uniform) | 9 | +8.16 | 0.00502 | 0.246 | 0.00391 | 0.363 |
| Act-variance + LSQ (budget) | 9 | +2.22 | 0.00399 | 0.212 | 0.00391 | 0.363 |
| Act-variance + mask (budget) | 9 | +7.50 | 0.00918 | 0.321 | 0.00391 | 0.363 |
| Act-energy + LSQ (uniform) | 9 | +2.39 | 0.00808 | 0.307 | 0.00781 | 0.363 |
| Act-energy + mask (uniform) | 9 | +7.89 | 0.00457 | 0.233 | 0.00391 | 0.363 |
| Act-energy + LSQ (budget) | 9 | +1.55 | 0.000343 | 0.0278 | 0.00391 | 0.363 |
| Act-energy + mask (budget) | 9 | +6.13 | 0.00343 | 0.189 | 0.00391 | 0.363 |
| Random + LSQ (uniform) | 9 | +3.54 | 0.0122 | 0.327 | 0.00391 | 0.363 |
| Random + mask (uniform) | 9 | +11.32 | 0.00604 | 0.26 | 0.00391 | 0.363 |
| Random + LSQ (budget) | 9 | +2.69 | 0.00354 | 0.191 | 0.00391 | 0.363 |
| Random + mask (budget) | 9 | +8.75 | 0.00491 | 0.246 | 0.00391 | 0.363 |
| ID (QR) + LSQ (uniform) | 9 | +1.69 | 0.00928 | 0.321 | 0.0117 | 0.363 |
| ID (QR) + mask (uniform) | 9 | +7.15 | 0.00574 | 0.253 | 0.00391 | 0.363 |
| ID (QR) + LSQ (budget) | 9 | +1.32 | 0.00126 | 0.0717 | 0.00391 | 0.363 |
| ID (QR) + mask (budget) | 9 | +5.81 | 0.00555 | 0.251 | 0.00391 | 0.363 |
| ThiNet + LSQ (uniform) | 9 | +1.48 | 0.0149 | 0.327 | 0.0195 | 0.363 |
| ThiNet + mask (uniform) | 9 | +5.24 | 0.00656 | 0.276 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) | 9 | +0.53 | 0.0306 | 0.327 | 0.0391 | 0.363 |
| ThiNet + mask (budget) | 9 | +3.30 | 0.00119 | 0.0688 | 0.00391 | 0.363 |
| Top-score + mask (uniform) | 9 | +3.89 | 0.0352 | 0.327 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 9 | +2.70 | 0.0116 | 0.327 | 0.00391 | 0.363 |
| k-means + LSQ (uniform) | 9 | +2.73 | 0.0119 | 0.327 | 0.00391 | 0.363 |
| k-means + mask (uniform) | 9 | +8.45 | 0.00667 | 0.276 | 0.00391 | 0.363 |
| k-means + LSQ (budget) | 9 | +2.05 | 0.0083 | 0.307 | 0.00391 | 0.363 |
| k-means + mask (budget) | 9 | +7.72 | 0.0109 | 0.327 | 0.00391 | 0.363 |
| L1-norm + LSQ (uniform) + seq | 9 | -2.22 | 0.000287 | 0.0244 | 0.00391 | 0.363 |
| L1-norm + LSQ (budget) + seq | 9 | -2.78 | 0.000362 | 0.0289 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | -1.99 | 0.000185 | 0.0164 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (budget) + seq | 9 | -2.41 | 0.000105 | 0.00976 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -2.04 | 0.000373 | 0.0289 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 9 | -2.76 | 0.000339 | 0.0278 | 0.00391 | 0.363 |
| HRank + LSQ (uniform) + seq | 9 | -1.08 | 0.0014 | 0.0784 | 0.00391 | 0.363 |
| HRank + LSQ (budget) + seq | 9 | -1.87 | 0.000197 | 0.0174 | 0.00391 | 0.363 |
| CHIP + LSQ (uniform) + seq | 9 | -1.46 | 0.000627 | 0.0401 | 0.00391 | 0.363 |
| CHIP + LSQ (budget) + seq | 9 | -2.36 | 0.000328 | 0.0272 | 0.00391 | 0.363 |
| FPGM + LSQ (uniform) + seq | 9 | -2.27 | 0.000264 | 0.0227 | 0.00391 | 0.363 |
| FPGM + LSQ (budget) + seq | 9 | -2.84 | 0.000375 | 0.0289 | 0.00391 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 9 | -1.99 | 0.000167 | 0.0153 | 0.00391 | 0.363 |
| Act-variance + LSQ (budget) + seq | 9 | -2.67 | 0.000513 | 0.0359 | 0.00391 | 0.363 |
| Act-energy + LSQ (uniform) + seq | 9 | -1.96 | 0.000178 | 0.016 | 0.00391 | 0.363 |
| Act-energy + LSQ (budget) + seq | 9 | -2.80 | 0.000556 | 0.0378 | 0.00391 | 0.363 |
| Random + LSQ (uniform) + seq | 9 | -1.53 | 0.000819 | 0.05 | 0.00391 | 0.363 |
| Random + LSQ (budget) + seq | 9 | -2.28 | 0.000379 | 0.0289 | 0.00391 | 0.363 |
| ID (QR) + LSQ (uniform) + seq | 9 | -2.34 | 0.000171 | 0.0156 | 0.00391 | 0.363 |
| ID (QR) + LSQ (budget) + seq | 9 | -2.91 | 0.00057 | 0.0382 | 0.00391 | 0.363 |
| ThiNet + LSQ (uniform) + seq | 9 | -2.48 | 0.000244 | 0.0212 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) + seq | 9 | -2.97 | 0.000484 | 0.0348 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) + seq | 9 | -2.80 | 0.000362 | 0.0289 | 0.00391 | 0.363 |
| k-means + LSQ (uniform) + seq | 9 | -1.51 | 0.000597 | 0.0394 | 0.00391 | 0.363 |
| k-means + LSQ (budget) + seq | 9 | -2.36 | 0.000658 | 0.0415 | 0.00391 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 9 | -1.75 | 0.00039 | 0.0289 | 0.00391 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 9 | -2.44 | 0.000484 | 0.0348 | 0.00391 | 0.363 |

## ResNet-18 / CIFAR-10 — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 10 | 20 | 30 | 50 | 80 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| DeepAbstract | 15.0 ± 0.6 [11] | 21.8 ± 1.5 [21] | 33.2 ± 3.8 [31] | 68.7 ± 4.1 [51] | 90.4 ± 0.4 [80] | 3 | 0.000488 |
| Causal (fold) | 12.3 ± 2.2 [11] | 22.9 ± 3.2 [21] | 35.7 ± 2.1 [31] | 64.9 ± 2.0 [51] | 89.2 ± 0.4 [80] | 3 | 0.000488 |
| Causal + budget | 19.5 ± 0.9 [16] | 33.2 ± 2.5 [28] | 54.5 ± 2.5 [39] | 79.6 ± 1.3 [58] | 92.6 ± 0.2 [86] | 3 | 0.000488 |
| Causal + LSQ | 13.5 ± 1.7 [11] | 28.0 ± 1.3 [21] | 47.2 ± 3.6 [31] | 78.9 ± 1.4 [51] | 91.3 ± 0.3 [80] | 3 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 19.9 ± 2.4 [11] | 39.8 ± 5.5 [23] | 61.1 ± 2.0 [32] | 86.5 ± 0.9 [53] | 92.9 ± 0.2 [84] | 3 | 0.000488 |
| Causal + LSQ + budget (s=1) | 25.6 ± 2.6 [12] | 49.6 ± 0.5 [21] | 70.9 ± 0.9 [26] | 88.9 ± 0.5 [51] | 93.0 ± 0.2 [86] | 3 | ours |
| Top-score + LSQ (uniform) | 19.5 ± 1.1 [11] | 42.8 ± 4.2 [21] | 62.9 ± 1.1 [31] | 85.0 ± 0.8 [51] | 92.8 ± 0.4 [80] | 3 | 0.000488 |
| k-means + LSQ | 16.3 ± 2.3 [11] | 24.2 ± 2.6 [21] | 43.4 ± 2.0 [31] | 78.1 ± 1.3 [51] | 91.1 ± 0.7 [80] | 3 | 0.000488 |
| Random + LSQ | 13.8 ± 0.9 [11] | 16.0 ± 1.8 [21] | 26.5 ± 4.8 [31] | 68.6 ± 1.2 [51] | 88.7 ± 1.1 [80] | 3 | 0.000488 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| DeepAbstract | 15 | +19.76 | 4.16e-05 | 0.00025 | 6.1e-05 | 0.000488 |
| Causal (fold) | 15 | +20.58 | 7.37e-06 | 5.9e-05 | 6.1e-05 | 0.000488 |
| Causal + budget | 15 | +9.69 | 5.92e-05 | 0.00025 | 6.1e-05 | 0.000488 |
| Causal + LSQ | 15 | +13.80 | 2.17e-05 | 0.000152 | 6.1e-05 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 15 | +5.51 | 0.000503 | 0.000503 | 0.000305 | 0.000488 |
| Top-score + LSQ (uniform) | 15 | +4.98 | 7.86e-05 | 0.00025 | 0.000122 | 0.000488 |
| k-means + LSQ | 15 | +14.97 | 6.96e-05 | 0.00025 | 6.1e-05 | 0.000488 |
| Random + LSQ | 15 | +22.86 | 4.37e-05 | 0.00025 | 6.1e-05 | 0.000488 |

## ResNet-56 / CIFAR-100 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 57.8 ± 3.7 [70] | 40.6 ± 5.8 [50] | 14.3 ± 1.3 [30] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 50.2 ± 5.8 [70] | 33.7 ± 5.4 [50] | 10.0 ± 0.9 [30] | 3 | 0.363 |
| Causal + LSQ | 44.2 ± 0.4 [70] | 20.7 ± 0.5 [50] | 6.8 ± 0.8 [30] | 3 | 0.363 |
| Causal + budget | 49.8 ± 0.8 [70] | 23.1 ± 3.2 [50] | 6.0 ± 0.8 [30] | 3 | 0.363 |
| Causal (fold) | 32.2 ± 1.2 [70] | 9.6 ± 0.4 [50] | 3.0 ± 0.3 [30] | 3 | 0.363 |
| Top-score + LSQ (uniform) | 52.4 ± 1.1 [70] | 33.2 ± 0.7 [50] | 11.4 ± 1.3 [30] | 3 | 0.363 |
| k-means + LSQ | 44.0 ± 1.0 [70] | 22.2 ± 1.7 [50] | 7.3 ± 1.2 [30] | 3 | 0.363 |
| Random + LSQ | 44.1 ± 2.1 [70] | 20.8 ± 1.3 [50] | 6.0 ± 0.3 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 60.4 ± 1.6 [70] | 44.8 ± 3.6 [50] | 11.4 ± 1.1 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 53.4 ± 2.1 [70] | 31.4 ± 2.8 [50] | 6.6 ± 0.8 [30] | 3 |  |
| Causal + budget [floor+min0.3] | 48.7 ± 1.4 [70] | 17.9 ± 2.7 [50] | 2.9 ± 0.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 60.0 ± 2.0 [70] | 41.6 ± 4.6 [50] | 14.5 ± 1.4 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 54.3 ± 2.1 [70] | 32.3 ± 6.0 [50] | 10.0 ± 0.9 [30] | 3 |  |
| Causal + budget [floor] | 49.9 ± 1.5 [70] | 21.2 ± 3.1 [50] | 6.0 ± 0.8 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 58.0 ± 1.5 [70] | 39.7 ± 3.7 [50] | 12.4 ± 3.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval2048] | 57.9 ± 1.4 [70] | 38.6 ± 4.4 [50] | 12.2 ± 3.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval5120] | 58.0 ± 1.5 [70] | 38.4 ± 4.5 [50] | 12.1 ± 3.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train2048] | 60.4 ± 1.8 [70] | 44.7 ± 2.5 [50] | 15.0 ± 0.9 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train320] | 60.4 ± 1.6 [70] | 43.9 ± 3.0 [50] | 15.4 ± 1.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 68.4 ± 0.2 [70] | 62.9 ± 0.5 [50] | 44.1 ± 1.4 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 67.6 ± 1.2 [70] | 62.3 ± 1.3 [50] | 42.0 ± 1.4 [30] | 3 | 0.363 |
| Causal + LSQ + seq | 63.4 ± 0.4 [70] | 51.4 ± 0.4 [50] | 34.7 ± 0.7 [30] | 3 | 0.363 |
| Causal + budget + seq | 68.3 ± 0.4 [70] | 62.5 ± 0.7 [50] | 42.8 ± 1.7 [30] | 3 | 0.363 |
| Causal (fold) + seq | 63.2 ± 0.3 [70] | 51.0 ± 0.3 [50] | 34.1 ± 0.6 [30] | 3 | 0.363 |
| Top-score + LSQ (uniform) + seq | 63.3 ± 0.6 [70] | 53.5 ± 0.1 [50] | 38.4 ± 0.1 [30] | 3 | 0.363 |
| k-means + LSQ + seq | 61.9 ± 0.3 [70] | 50.0 ± 0.6 [50] | 33.9 ± 0.8 [30] | 3 | 0.363 |
| Random + LSQ + seq | 61.8 ± 0.5 [70] | 51.0 ± 0.9 [50] | 33.0 ± 0.6 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 68.3 ± 0.3 [70] | 61.7 ± 0.8 [50] | 38.5 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 67.8 ± 0.8 [70] | 60.0 ± 0.6 [50] | 34.6 ± 0.2 [30] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 68.1 ± 0.5 [70] | 58.8 ± 1.0 [50] | 33.9 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 68.2 ± 0.3 [70] | 62.9 ± 0.8 [50] | 43.9 ± 1.3 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 68.0 ± 0.6 [70] | 61.8 ± 1.8 [50] | 42.0 ± 1.4 [30] | 3 |  |
| Causal + budget + seq [floor] | 68.4 ± 0.6 [70] | 61.6 ± 1.0 [50] | 42.8 ± 1.7 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 68.5 ± 0.6 [70] | 62.9 ± 0.3 [50] | 41.7 ± 2.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval2048] | 68.5 ± 0.6 [70] | 62.3 ± 0.8 [50] | 41.3 ± 1.9 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval5120] | 68.7 ± 0.7 [70] | 62.2 ± 0.9 [50] | 41.7 ± 2.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train2048] | 68.7 ± 0.5 [70] | 63.6 ± 0.8 [50] | 44.5 ± 1.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train320] | 68.8 ± 0.5 [70] | 63.5 ± 0.5 [50] | 44.9 ± 1.1 [30] | 3 |  |
| L1-norm + LSQ (uniform) | 48.7 ± 2.1 [70] | 26.0 ± 3.1 [50] | 8.5 ± 1.3 [30] | 3 | 0.363 |
| L1-norm + mask (uniform) | 44.1 ± 2.4 [70] | 20.1 ± 0.9 [50] | 5.7 ± 0.7 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) | 57.5 ± 2.6 [70] | 40.9 ± 2.1 [50] | 12.5 ± 0.7 [30] | 3 | 1 |
| L1-norm + mask (budget) | 57.2 ± 2.4 [70] | 39.0 ± 2.1 [50] | 9.2 ± 1.5 [30] | 3 | 0.602 |
| BN-|gamma| + LSQ (uniform) | 44.7 ± 0.3 [70] | 21.0 ± 0.7 [50] | 5.5 ± 0.9 [30] | 3 | 0.363 |
| BN-|gamma| + mask (uniform) | 36.8 ± 0.4 [70] | 13.7 ± 1.0 [50] | 3.5 ± 0.5 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (budget) | 51.1 ± 2.3 [70] | 30.9 ± 2.5 [50] | 7.2 ± 1.5 [30] | 3 | 0.363 |
| BN-|gamma| + mask (budget) | 50.5 ± 2.1 [70] | 29.0 ± 2.4 [50] | 4.8 ± 1.0 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (uniform) | 50.9 ± 1.4 [70] | 29.6 ± 1.4 [50] | 8.7 ± 1.3 [30] | 3 | 0.363 |
| Taylor-FO + mask (uniform) | 47.5 ± 1.3 [70] | 23.4 ± 1.8 [50] | 5.6 ± 0.3 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) | 57.5 ± 3.0 [70] | 39.4 ± 4.1 [50] | 12.3 ± 1.6 [30] | 3 | 0.602 |
| Taylor-FO + mask (budget) | 58.1 ± 3.3 [70] | 38.9 ± 3.8 [50] | 9.9 ± 0.6 [30] | 3 | 0.602 |
| HRank + LSQ (uniform) | 48.0 ± 1.2 [70] | 28.1 ± 1.9 [50] | 10.2 ± 0.7 [30] | 3 | 0.363 |
| HRank + mask (uniform) | 43.3 ± 1.5 [70] | 23.2 ± 1.9 [50] | 7.2 ± 1.2 [30] | 3 | 0.363 |
| HRank + LSQ (budget) | 55.7 ± 1.9 [70] | 36.5 ± 2.5 [50] | 13.2 ± 1.5 [30] | 3 | 0.602 |
| HRank + mask (budget) | 56.6 ± 0.9 [70] | 36.4 ± 1.7 [50] | 11.5 ± 1.0 [30] | 3 | 0.383 |
| CHIP + LSQ (uniform) | 48.8 ± 1.2 [70] | 28.6 ± 1.7 [50] | 11.6 ± 0.3 [30] | 3 | 0.363 |
| CHIP + mask (uniform) | 43.9 ± 1.5 [70] | 23.3 ± 2.0 [50] | 9.1 ± 0.5 [30] | 3 | 0.363 |
| CHIP + LSQ (budget) | 57.1 ± 2.6 [70] | 39.7 ± 4.6 [50] | 15.4 ± 0.6 [30] | 3 | 1 |
| CHIP + mask (budget) | 58.0 ± 3.0 [70] | 39.4 ± 3.7 [50] | 13.5 ± 1.3 [30] | 3 | 1 |
| FPGM + LSQ (uniform) | 48.6 ± 1.7 [70] | 26.1 ± 2.5 [50] | 7.9 ± 1.5 [30] | 3 | 0.363 |
| FPGM + mask (uniform) | 43.6 ± 1.7 [70] | 21.0 ± 2.3 [50] | 5.5 ± 1.4 [30] | 3 | 0.363 |
| FPGM + LSQ (budget) | 56.5 ± 3.1 [70] | 38.8 ± 1.7 [50] | 11.3 ± 1.1 [30] | 3 | 0.602 |
| FPGM + mask (budget) | 56.8 ± 2.8 [70] | 38.2 ± 2.2 [50] | 9.5 ± 1.4 [30] | 3 | 0.383 |
| Act-variance + LSQ (uniform) | 46.7 ± 1.3 [70] | 27.4 ± 0.8 [50] | 10.7 ± 0.3 [30] | 3 | 0.363 |
| Act-variance + mask (uniform) | 42.0 ± 1.2 [70] | 21.9 ± 0.4 [50] | 7.2 ± 0.5 [30] | 3 | 0.363 |
| Act-variance + LSQ (budget) | 54.3 ± 1.0 [70] | 35.9 ± 1.5 [50] | 11.5 ± 1.9 [30] | 3 | 0.363 |
| Act-variance + mask (budget) | 53.7 ± 0.9 [70] | 34.6 ± 1.1 [50] | 9.0 ± 1.9 [30] | 3 | 0.363 |
| Act-energy + LSQ (uniform) | 46.2 ± 1.1 [70] | 27.2 ± 0.6 [50] | 11.2 ± 0.7 [30] | 3 | 0.363 |
| Act-energy + mask (uniform) | 41.9 ± 1.2 [70] | 22.1 ± 0.8 [50] | 8.0 ± 1.1 [30] | 3 | 0.363 |
| Act-energy + LSQ (budget) | 54.2 ± 1.3 [70] | 34.4 ± 1.2 [50] | 11.0 ± 0.9 [30] | 3 | 0.363 |
| Act-energy + mask (budget) | 53.5 ± 1.0 [70] | 32.1 ± 1.0 [50] | 8.9 ± 1.1 [30] | 3 | 0.363 |
| Random + LSQ (uniform) | 44.1 ± 2.1 [70] | 20.8 ± 1.3 [50] | 6.0 ± 0.3 [30] | 3 | 0.363 |
| Random + mask (uniform) | 38.8 ± 1.9 [70] | 14.2 ± 1.5 [50] | 4.2 ± 0.1 [30] | 3 | 0.363 |
| Random + LSQ (budget) | 52.7 ± 5.1 [70] | 28.0 ± 1.0 [50] | 8.1 ± 0.9 [30] | 3 | 0.363 |
| Random + mask (budget) | 51.9 ± 5.0 [70] | 25.7 ± 2.1 [50] | 6.0 ± 1.4 [30] | 3 | 0.363 |
| ID (QR) + LSQ (uniform) | 47.3 ± 0.5 [70] | 28.1 ± 1.6 [50] | 10.9 ± 0.4 [30] | 3 | 0.363 |
| ID (QR) + mask (uniform) | 42.2 ± 0.1 [70] | 21.9 ± 1.5 [50] | 8.2 ± 0.4 [30] | 3 | 0.363 |
| ID (QR) + LSQ (budget) | 54.7 ± 0.7 [70] | 36.1 ± 1.4 [50] | 11.4 ± 0.8 [30] | 3 | 0.363 |
| ID (QR) + mask (budget) | 53.9 ± 0.6 [70] | 35.3 ± 1.3 [50] | 8.7 ± 0.7 [30] | 3 | 0.363 |
| ThiNet + LSQ (uniform) | 48.6 ± 0.6 [70] | 29.5 ± 2.1 [50] | 10.8 ± 0.5 [30] | 3 | 0.363 |
| ThiNet + mask (uniform) | 44.4 ± 1.3 [70] | 24.5 ± 1.4 [50] | 7.6 ± 0.3 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) | 55.7 ± 1.4 [70] | 38.2 ± 0.7 [50] | 13.4 ± 1.4 [30] | 3 | 0.645 |
| ThiNet + mask (budget) | 55.1 ± 1.5 [70] | 36.4 ± 0.4 [50] | 11.5 ± 1.6 [30] | 3 | 0.363 |
| Top-score + mask (uniform) | 49.1 ± 0.4 [70] | 26.8 ± 0.9 [50] | 7.8 ± 1.5 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) | 57.8 ± 3.7 [70] | 40.6 ± 5.8 [50] | 14.3 ± 1.3 [30] | 3 | 1 |
| Top-score + mask (budget) | 57.7 ± 2.7 [70] | 39.8 ± 4.5 [50] | 12.1 ± 1.0 [30] | 3 | 0.602 |
| k-means + LSQ (uniform) | 44.0 ± 1.0 [70] | 22.2 ± 1.7 [50] | 7.3 ± 1.2 [30] | 3 | 0.363 |
| k-means + mask (uniform) | 38.4 ± 1.1 [70] | 15.7 ± 0.6 [50] | 5.2 ± 1.2 [30] | 3 | 0.363 |
| k-means + LSQ (budget) | 53.3 ± 0.8 [70] | 34.3 ± 0.8 [50] | 12.8 ± 0.7 [30] | 3 | 0.383 |
| k-means + mask (budget) | 52.9 ± 1.3 [70] | 32.8 ± 1.5 [50] | 9.3 ± 1.3 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) [floor+min0.3] | 59.6 ± 3.0 [70] | 40.2 ± 4.3 [50] | 8.5 ± 1.3 [30] | 3 |  |
| L1-norm + mask (budget) [floor+min0.3] | 59.4 ± 2.2 [70] | 37.4 ± 2.3 [50] | 5.7 ± 0.7 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 54.3 ± 1.5 [70] | 33.4 ± 2.3 [50] | 5.5 ± 1.0 [30] | 3 |  |
| BN-|gamma| + mask (budget) [floor+min0.3] | 53.0 ± 1.5 [70] | 27.5 ± 2.8 [50] | 3.3 ± 0.5 [30] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 60.3 ± 1.5 [70] | 42.7 ± 3.7 [50] | 8.8 ± 1.0 [30] | 3 |  |
| Taylor-FO + mask (budget) [floor+min0.3] | 60.5 ± 2.0 [70] | 41.2 ± 2.5 [50] | 5.8 ± 0.6 [30] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 57.4 ± 1.3 [70] | 38.7 ± 1.0 [50] | 10.2 ± 0.8 [30] | 3 |  |
| HRank + mask (budget) [floor+min0.3] | 57.7 ± 2.0 [70] | 35.9 ± 1.6 [50] | 7.4 ± 1.0 [30] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 59.8 ± 1.3 [70] | 41.5 ± 2.3 [50] | 11.7 ± 0.4 [30] | 3 |  |
| CHIP + mask (budget) [floor+min0.3] | 60.7 ± 1.3 [70] | 38.6 ± 1.1 [50] | 9.4 ± 0.7 [30] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 59.2 ± 2.2 [70] | 40.4 ± 3.2 [50] | 8.0 ± 1.1 [30] | 3 |  |
| FPGM + mask (budget) [floor+min0.3] | 59.1 ± 1.9 [70] | 37.9 ± 4.4 [50] | 5.6 ± 1.4 [30] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 56.4 ± 0.2 [70] | 40.2 ± 1.0 [50] | 10.7 ± 0.6 [30] | 3 |  |
| Act-variance + mask (budget) [floor+min0.3] | 55.4 ± 0.8 [70] | 36.4 ± 1.3 [50] | 7.5 ± 0.6 [30] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 55.6 ± 0.7 [70] | 39.1 ± 2.6 [50] | 11.0 ± 0.6 [30] | 3 |  |
| Act-energy + mask (budget) [floor+min0.3] | 54.8 ± 0.8 [70] | 36.2 ± 2.1 [50] | 7.8 ± 1.0 [30] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 54.5 ± 2.4 [70] | 28.8 ± 1.4 [50] | 5.8 ± 0.4 [30] | 3 |  |
| Random + mask (budget) [floor+min0.3] | 53.8 ± 1.7 [70] | 24.2 ± 2.8 [50] | 4.0 ± 0.2 [30] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 56.5 ± 0.3 [70] | 40.4 ± 1.2 [50] | 10.7 ± 0.5 [30] | 3 |  |
| ID (QR) + mask (budget) [floor+min0.3] | 55.5 ± 0.3 [70] | 36.8 ± 0.8 [50] | 8.1 ± 0.1 [30] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 56.9 ± 0.5 [70] | 41.3 ± 1.0 [50] | 10.8 ± 0.5 [30] | 3 |  |
| ThiNet + mask (budget) [floor+min0.3] | 55.8 ± 0.8 [70] | 38.5 ± 1.2 [50] | 7.8 ± 0.5 [30] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 60.4 ± 1.6 [70] | 44.8 ± 3.6 [50] | 11.4 ± 1.1 [30] | 3 |  |
| Top-score + mask (budget) [floor+min0.3] | 60.0 ± 1.5 [70] | 42.0 ± 1.7 [50] | 7.8 ± 1.3 [30] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 53.5 ± 1.4 [70] | 31.1 ± 1.9 [50] | 7.6 ± 1.4 [30] | 3 |  |
| k-means + mask (budget) [floor+min0.3] | 52.5 ± 0.8 [70] | 28.6 ± 1.7 [50] | 5.4 ± 0.8 [30] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 63.7 ± 0.2 [70] | 53.4 ± 0.4 [50] | 37.1 ± 1.2 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) + seq | 68.4 ± 0.2 [70] | 63.1 ± 0.4 [50] | 44.5 ± 2.2 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (uniform) + seq | 63.9 ± 0.3 [70] | 52.6 ± 0.4 [50] | 32.4 ± 0.5 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (budget) + seq | 68.0 ± 0.5 [70] | 61.2 ± 0.5 [50] | 36.3 ± 1.4 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (uniform) + seq | 63.2 ± 0.4 [70] | 53.3 ± 0.2 [50] | 36.8 ± 0.5 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 68.1 ± 0.2 [70] | 62.4 ± 0.4 [50] | 43.3 ± 2.3 [30] | 3 | 0.363 |
| HRank + LSQ (uniform) + seq | 60.5 ± 0.4 [70] | 49.2 ± 0.9 [50] | 34.7 ± 0.4 [30] | 3 | 0.363 |
| HRank + LSQ (budget) + seq | 67.2 ± 0.4 [70] | 61.3 ± 0.9 [50] | 43.4 ± 0.9 [30] | 3 | 0.363 |
| CHIP + LSQ (uniform) + seq | 61.1 ± 0.2 [70] | 50.5 ± 0.6 [50] | 35.2 ± 0.7 [30] | 3 | 0.363 |
| CHIP + LSQ (budget) + seq | 67.6 ± 0.3 [70] | 61.6 ± 1.2 [50] | 44.3 ± 1.4 [30] | 3 | 0.363 |
| FPGM + LSQ (uniform) + seq | 64.0 ± 0.5 [70] | 53.8 ± 0.7 [50] | 38.1 ± 0.5 [30] | 3 | 0.363 |
| FPGM + LSQ (budget) + seq | 68.4 ± 0.2 [70] | 63.2 ± 0.4 [50] | 43.8 ± 1.6 [30] | 3 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 63.2 ± 0.2 [70] | 52.5 ± 0.5 [50] | 37.4 ± 0.5 [30] | 3 | 0.363 |
| Act-variance + LSQ (budget) + seq | 68.1 ± 0.3 [70] | 62.2 ± 0.3 [50] | 43.0 ± 2.4 [30] | 3 | 0.363 |
| Act-energy + LSQ (uniform) + seq | 62.8 ± 0.3 [70] | 52.1 ± 0.5 [50] | 37.4 ± 0.4 [30] | 3 | 0.363 |
| Act-energy + LSQ (budget) + seq | 68.0 ± 0.4 [70] | 62.1 ± 0.4 [50] | 43.6 ± 1.4 [30] | 3 | 0.363 |
| Random + LSQ (uniform) + seq | 61.8 ± 0.5 [70] | 51.0 ± 0.9 [50] | 33.0 ± 0.6 [30] | 3 | 0.363 |
| Random + LSQ (budget) + seq | 67.3 ± 0.6 [70] | 59.8 ± 0.7 [50] | 39.5 ± 1.1 [30] | 3 | 0.363 |
| ID (QR) + LSQ (uniform) + seq | 63.3 ± 0.3 [70] | 53.0 ± 0.4 [50] | 38.1 ± 0.7 [30] | 3 | 0.363 |
| ID (QR) + LSQ (budget) + seq | 68.3 ± 0.2 [70] | 62.6 ± 0.2 [50] | 43.1 ± 1.3 [30] | 3 | 0.363 |
| ThiNet + LSQ (uniform) + seq | 63.7 ± 0.4 [70] | 54.1 ± 0.9 [50] | 39.0 ± 0.1 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) + seq | 68.6 ± 0.3 [70] | 62.7 ± 0.3 [50] | 44.9 ± 1.2 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) + seq | 68.4 ± 0.2 [70] | 62.9 ± 0.5 [50] | 44.1 ± 1.4 [30] | 3 | 0.363 |
| k-means + LSQ (uniform) + seq | 61.9 ± 0.3 [70] | 50.0 ± 0.6 [50] | 33.9 ± 0.8 [30] | 3 | 0.363 |
| k-means + LSQ (budget) + seq | 67.5 ± 0.4 [70] | 60.6 ± 0.7 [50] | 42.4 ± 2.3 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 61.9 ± 0.2 [70] | 50.3 ± 0.4 [50] | 33.2 ± 0.7 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 67.5 ± 0.2 [70] | 60.8 ± 0.9 [50] | 42.1 ± 1.6 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 68.5 ± 0.4 [70] | 61.7 ± 0.8 [50] | 37.5 ± 0.9 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 68.1 ± 0.1 [70] | 60.2 ± 0.2 [50] | 32.8 ± 1.2 [30] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 68.1 ± 0.1 [70] | 61.4 ± 0.5 [50] | 37.1 ± 0.6 [30] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 67.3 ± 0.1 [70] | 58.7 ± 0.3 [50] | 35.0 ± 0.3 [30] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 67.8 ± 0.4 [70] | 60.0 ± 0.7 [50] | 35.4 ± 0.4 [30] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 68.7 ± 0.4 [70] | 62.0 ± 0.7 [50] | 37.9 ± 0.4 [30] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 68.1 ± 0.1 [70] | 61.2 ± 0.6 [50] | 37.6 ± 0.6 [30] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 67.9 ± 0.3 [70] | 61.0 ± 0.8 [50] | 37.6 ± 0.3 [30] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 67.2 ± 0.7 [70] | 58.0 ± 0.6 [50] | 33.4 ± 0.7 [30] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 68.5 ± 0.2 [70] | 61.6 ± 0.5 [50] | 38.0 ± 0.5 [30] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 68.5 ± 0.3 [70] | 61.9 ± 1.0 [50] | 39.2 ± 0.3 [30] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 68.3 ± 0.3 [70] | 61.7 ± 0.8 [50] | 38.5 ± 0.3 [30] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 67.3 ± 0.2 [70] | 58.9 ± 0.1 [50] | 34.2 ± 0.4 [30] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 67.5 ± 0.3 [70] | 59.0 ± 0.7 [50] | 33.5 ± 0.6 [30] | 3 |  |

### Ablations (ResNet-56 / CIFAR-100 — FLOPs reduction (%))

| Ablation | 30 | 50 | 70 |
|---|---|---|---|
| seq[target=local] Causal + LSQ + budget (s=1) [profile:bnrecal] | 67.8 ± 0.8 | 60.5 ± 0.8 | 38.0 ± 2.4 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +6.30 | 0.00158 | 0.0555 | 0.00391 | 0.363 |
| Causal + LSQ | 9 | +13.71 | 0.000205 | 0.0129 | 0.00391 | 0.363 |
| Causal + budget | 9 | +11.27 | 0.000307 | 0.0175 | 0.00391 | 0.363 |
| Causal (fold) | 9 | +22.62 | 0.000115 | 0.00981 | 0.00391 | 0.363 |
| Top-score + LSQ (uniform) | 9 | +5.25 | 0.00298 | 0.0646 | 0.00391 | 0.363 |
| k-means + LSQ | 9 | +13.05 | 0.000375 | 0.0206 | 0.00391 | 0.363 |
| Random + LSQ | 9 | +13.96 | 0.000142 | 0.0104 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=1) + seq | 9 | -20.85 | 0.000117 | 0.00981 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | -19.72 | 0.000113 | 0.00981 | 0.00391 | 0.363 |
| Causal + LSQ + seq | 9 | -12.25 | 0.00113 | 0.0486 | 0.00391 | 0.363 |
| Causal + budget + seq | 9 | -20.28 | 0.000101 | 0.00891 | 0.00391 | 0.363 |
| Causal (fold) + seq | 9 | -11.82 | 0.00125 | 0.0514 | 0.00391 | 0.363 |
| Top-score + LSQ (uniform) + seq | 9 | -14.13 | 0.00137 | 0.0533 | 0.00391 | 0.363 |
| k-means + LSQ + seq | 9 | -11.01 | 0.00269 | 0.0646 | 0.00391 | 0.363 |
| Random + LSQ + seq | 9 | -11.01 | 0.00217 | 0.0603 | 0.00391 | 0.363 |
| L1-norm + LSQ (uniform) | 9 | +9.84 | 0.000166 | 0.0111 | 0.00391 | 0.363 |
| L1-norm + mask (uniform) | 9 | +14.27 | 0.000116 | 0.00981 | 0.00391 | 0.363 |
| L1-norm + LSQ (budget) | 9 | +0.64 | 0.481 | 1 | 0.25 | 1 |
| L1-norm + mask (budget) | 9 | +2.46 | 0.069 | 0.487 | 0.0977 | 0.602 |
| BN-|gamma| + LSQ (uniform) | 9 | +13.87 | 0.000113 | 0.00981 | 0.00391 | 0.363 |
| BN-|gamma| + mask (uniform) | 9 | +19.60 | 6.59e-05 | 0.00593 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (budget) | 9 | +7.88 | 1.11e-05 | 0.00102 | 0.00391 | 0.363 |
| BN-|gamma| + mask (budget) | 9 | +9.49 | 8.41e-06 | 0.000782 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (uniform) | 9 | +7.85 | 0.000378 | 0.0206 | 0.00391 | 0.363 |
| Taylor-FO + mask (uniform) | 9 | +12.08 | 0.000151 | 0.0107 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (budget) | 9 | +1.19 | 0.0583 | 0.487 | 0.0742 | 0.602 |
| Taylor-FO + mask (budget) | 9 | +1.98 | 0.0541 | 0.487 | 0.0586 | 0.602 |
| HRank + LSQ (uniform) | 9 | +8.81 | 0.00169 | 0.0555 | 0.00391 | 0.363 |
| HRank + mask (uniform) | 9 | +13.01 | 0.000292 | 0.0169 | 0.00391 | 0.363 |
| HRank + LSQ (budget) | 9 | +2.46 | 0.033 | 0.363 | 0.0547 | 0.602 |
| HRank + mask (budget) | 9 | +2.74 | 0.0231 | 0.303 | 0.0273 | 0.383 |
| CHIP + LSQ (uniform) | 9 | +7.94 | 0.0021 | 0.0603 | 0.00391 | 0.363 |
| CHIP + mask (uniform) | 9 | +12.16 | 0.000576 | 0.0288 | 0.00391 | 0.363 |
| CHIP + LSQ (budget) | 9 | +0.19 | 0.706 | 1 | 0.715 | 1 |
| CHIP + mask (budget) | 9 | +0.63 | 0.324 | 1 | 0.652 | 1 |
| FPGM + LSQ (uniform) | 9 | +10.07 | 0.000216 | 0.0132 | 0.00391 | 0.363 |
| FPGM + mask (uniform) | 9 | +14.22 | 8.58e-05 | 0.00763 | 0.00391 | 0.363 |
| FPGM + LSQ (budget) | 9 | +2.04 | 0.0551 | 0.487 | 0.0547 | 0.602 |
| FPGM + mask (budget) | 9 | +2.76 | 0.0293 | 0.351 | 0.0273 | 0.383 |
| Act-variance + LSQ (uniform) | 9 | +9.29 | 0.00154 | 0.0555 | 0.00391 | 0.363 |
| Act-variance + mask (uniform) | 9 | +13.86 | 0.000209 | 0.0129 | 0.00391 | 0.363 |
| Act-variance + LSQ (budget) | 9 | +3.71 | 0.00962 | 0.164 | 0.0234 | 0.363 |
| Act-variance + mask (budget) | 9 | +5.16 | 0.00163 | 0.0555 | 0.00391 | 0.363 |
| Act-energy + LSQ (uniform) | 9 | +9.36 | 0.00178 | 0.0555 | 0.00391 | 0.363 |
| Act-energy + mask (uniform) | 9 | +13.62 | 0.000381 | 0.0206 | 0.00391 | 0.363 |
| Act-energy + LSQ (budget) | 9 | +4.41 | 0.00288 | 0.0646 | 0.00391 | 0.363 |
| Act-energy + mask (budget) | 9 | +6.07 | 0.000794 | 0.0381 | 0.00391 | 0.363 |
| Random + LSQ (uniform) | 9 | +13.96 | 0.000142 | 0.0104 | 0.00391 | 0.363 |
| Random + mask (uniform) | 9 | +18.52 | 0.000122 | 0.00981 | 0.00391 | 0.363 |
| Random + LSQ (budget) | 9 | +7.96 | 0.000813 | 0.0382 | 0.00391 | 0.363 |
| Random + mask (budget) | 9 | +9.71 | 0.000756 | 0.037 | 0.00391 | 0.363 |
| ID (QR) + LSQ (uniform) | 9 | +8.79 | 0.00166 | 0.0555 | 0.00391 | 0.363 |
| ID (QR) + mask (uniform) | 9 | +13.49 | 0.000338 | 0.0189 | 0.00391 | 0.363 |
| ID (QR) + LSQ (budget) | 9 | +3.53 | 0.0102 | 0.164 | 0.0195 | 0.363 |
| ID (QR) + mask (budget) | 9 | +4.97 | 0.00208 | 0.0603 | 0.0117 | 0.363 |
| ThiNet + LSQ (uniform) | 9 | +7.95 | 0.00132 | 0.0527 | 0.00391 | 0.363 |
| ThiNet + mask (uniform) | 9 | +12.08 | 0.000244 | 0.0144 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) | 9 | +1.84 | 0.108 | 0.538 | 0.129 | 0.645 |
| ThiNet + mask (budget) | 9 | +3.27 | 0.0163 | 0.245 | 0.0195 | 0.363 |
| Top-score + mask (uniform) | 9 | +9.67 | 0.00024 | 0.0144 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 9 | +1.06 | 0.0353 | 0.363 | 0.0547 | 0.602 |
| k-means + LSQ (uniform) | 9 | +13.05 | 0.000375 | 0.0206 | 0.00391 | 0.363 |
| k-means + mask (uniform) | 9 | +17.83 | 0.000159 | 0.0108 | 0.00391 | 0.363 |
| k-means + LSQ (budget) | 9 | +4.14 | 0.0217 | 0.303 | 0.0273 | 0.383 |
| k-means + mask (budget) | 9 | +5.93 | 0.00442 | 0.0839 | 0.00781 | 0.363 |
| L1-norm + LSQ (uniform) + seq | 9 | -13.80 | 0.000993 | 0.0454 | 0.00391 | 0.363 |
| L1-norm + LSQ (budget) + seq | 9 | -21.09 | 0.000153 | 0.0107 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | -12.06 | 0.000461 | 0.0235 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (budget) + seq | 9 | -17.56 | 3.89e-05 | 0.00354 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -13.51 | 0.00118 | 0.0497 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 9 | -20.34 | 0.000133 | 0.0102 | 0.00391 | 0.363 |
| HRank + LSQ (uniform) + seq | 9 | -10.55 | 0.00693 | 0.125 | 0.00781 | 0.363 |
| HRank + LSQ (budget) + seq | 9 | -19.71 | 0.000199 | 0.0127 | 0.00391 | 0.363 |
| CHIP + LSQ (uniform) + seq | 9 | -11.33 | 0.00384 | 0.0767 | 0.00391 | 0.363 |
| CHIP + LSQ (budget) + seq | 9 | -20.23 | 0.000189 | 0.0125 | 0.00391 | 0.363 |
| FPGM + LSQ (uniform) + seq | 9 | -14.39 | 0.000987 | 0.0454 | 0.00391 | 0.363 |
| FPGM + LSQ (budget) + seq | 9 | -20.85 | 0.000121 | 0.00981 | 0.00391 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 9 | -13.44 | 0.00147 | 0.0545 | 0.00391 | 0.363 |
| Act-variance + LSQ (budget) + seq | 9 | -20.15 | 0.000133 | 0.0102 | 0.00391 | 0.363 |
| Act-energy + LSQ (uniform) + seq | 9 | -13.18 | 0.00185 | 0.0555 | 0.00391 | 0.363 |
| Act-energy + LSQ (budget) + seq | 9 | -20.34 | 0.00014 | 0.0104 | 0.00391 | 0.363 |
| Random + LSQ (uniform) + seq | 9 | -11.01 | 0.00217 | 0.0603 | 0.00391 | 0.363 |
| Random + LSQ (budget) + seq | 9 | -17.93 | 0.000124 | 0.00981 | 0.00391 | 0.363 |
| ID (QR) + LSQ (uniform) + seq | 9 | -13.89 | 0.0014 | 0.0533 | 0.00391 | 0.363 |
| ID (QR) + LSQ (budget) + seq | 9 | -20.41 | 0.000117 | 0.00981 | 0.00391 | 0.363 |
| ThiNet + LSQ (uniform) + seq | 9 | -14.68 | 0.00105 | 0.0462 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) + seq | 9 | -21.15 | 0.000133 | 0.0102 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) + seq | 9 | -20.85 | 0.000117 | 0.00981 | 0.00391 | 0.363 |
| k-means + LSQ (uniform) + seq | 9 | -11.01 | 0.00269 | 0.0646 | 0.00391 | 0.363 |
| k-means + LSQ (budget) + seq | 9 | -19.23 | 0.00019 | 0.0125 | 0.00391 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 9 | -10.86 | 0.00244 | 0.061 | 0.00391 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 9 | -19.19 | 0.000157 | 0.0108 | 0.00391 | 0.363 |

## ResNet-56 / CIFAR-10 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 89.0 ± 0.9 [70] | 82.5 ± 0.7 [50] | 63.3 ± 2.5 [30] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 85.4 ± 1.6 [70] | 76.1 ± 2.8 [50] | 55.5 ± 0.8 [30] | 3 | 0.383 |
| Causal + LSQ | 86.2 ± 0.9 [70] | 73.8 ± 0.8 [50] | 46.0 ± 1.3 [30] | 3 | 0.383 |
| Causal + budget | 83.6 ± 2.9 [70] | 63.3 ± 2.8 [50] | 37.2 ± 5.0 [30] | 3 | 0.383 |
| Causal (fold) | 80.6 ± 1.8 [70] | 59.0 ± 3.5 [50] | 30.2 ± 5.8 [30] | 3 | 0.383 |
| Top-score + LSQ (uniform) | 89.7 ± 0.5 [70] | 82.4 ± 1.2 [50] | 60.1 ± 3.0 [30] | 3 | 1 |
| k-means + LSQ | 86.2 ± 0.5 [70] | 74.6 ± 1.2 [50] | 47.4 ± 1.7 [30] | 3 | 0.383 |
| Random + LSQ | 86.6 ± 0.9 [70] | 73.5 ± 2.7 [50] | 39.9 ± 4.7 [30] | 3 | 0.383 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 89.6 ± 0.8 [70] | 84.0 ± 1.7 [50] | 60.1 ± 3.6 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 85.5 ± 1.2 [70] | 75.5 ± 0.3 [50] | 45.9 ± 0.9 [30] | 3 |  |
| Causal + budget [floor+min0.3] | 84.0 ± 2.6 [70] | 63.6 ± 2.2 [50] | 29.8 ± 5.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 89.3 ± 0.7 [70] | 83.0 ± 0.1 [50] | 63.0 ± 2.2 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 85.7 ± 1.4 [70] | 76.1 ± 2.8 [50] | 56.1 ± 1.5 [30] | 3 |  |
| Causal + budget [floor] | 83.7 ± 2.8 [70] | 64.0 ± 1.5 [50] | 37.2 ± 5.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 90.1 ± 1.0 [70] | 83.8 ± 2.0 [50] | 60.3 ± 8.5 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval2048] | 90.2 ± 1.0 [70] | 83.6 ± 2.7 [50] | 62.9 ± 6.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval5120] | 90.1 ± 1.0 [70] | 83.6 ± 2.7 [50] | 63.1 ± 6.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train2048] | 90.4 ± 0.6 [70] | 85.3 ± 1.6 [50] | 65.6 ± 4.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train320] | 90.5 ± 0.5 [70] | 85.5 ± 1.2 [50] | 65.8 ± 2.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 92.3 ± 0.2 [70] | 90.1 ± 0.2 [50] | 84.7 ± 0.2 [30] | 3 | 0.383 |
| Causal + LSQ + budget (s=0.3) + seq | 92.0 ± 0.1 [70] | 89.6 ± 0.3 [50] | 83.2 ± 1.1 [30] | 3 | 0.383 |
| Causal + LSQ + seq | 91.7 ± 0.2 [70] | 88.3 ± 0.4 [50] | 79.2 ± 0.8 [30] | 3 | 0.383 |
| Causal + budget + seq | 92.3 ± 0.3 [70] | 89.3 ± 0.2 [50] | 81.7 ± 1.0 [30] | 3 | 0.383 |
| Causal (fold) + seq | 91.7 ± 0.2 [70] | 88.4 ± 0.3 [50] | 78.5 ± 0.8 [30] | 3 | 0.383 |
| Top-score + LSQ (uniform) + seq | 92.2 ± 0.1 [70] | 89.2 ± 0.1 [50] | 80.5 ± 0.4 [30] | 3 | 0.383 |
| k-means + LSQ + seq | 91.6 ± 0.2 [70] | 87.6 ± 0.6 [50] | 76.0 ± 0.6 [30] | 3 | 0.383 |
| Random + LSQ + seq | 91.3 ± 0.1 [70] | 87.2 ± 0.5 [50] | 73.9 ± 1.7 [30] | 3 | 0.383 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 92.4 ± 0.2 [70] | 90.1 ± 0.6 [50] | 80.8 ± 0.5 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 91.9 ± 0.4 [70] | 89.3 ± 0.4 [50] | 79.0 ± 1.0 [30] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 92.1 ± 0.1 [70] | 88.8 ± 0.4 [50] | 78.3 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 92.4 ± 0.2 [70] | 90.3 ± 0.3 [50] | 84.5 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 91.9 ± 0.4 [70] | 89.5 ± 0.4 [50] | 83.2 ± 1.1 [30] | 3 |  |
| Causal + budget + seq [floor] | 92.2 ± 0.2 [70] | 89.4 ± 0.3 [50] | 81.7 ± 1.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 93.0 ± 0.1 [70] | 90.5 ± 0.6 [50] | 83.4 ± 3.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval2048] | 92.9 ± 0.2 [70] | 90.5 ± 0.4 [50] | 84.2 ± 1.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval5120] | 92.8 ± 0.1 [70] | 90.5 ± 0.4 [50] | 84.0 ± 1.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train2048] | 93.0 ± 0.1 [70] | 91.1 ± 0.3 [50] | 84.3 ± 0.7 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train320] | 93.0 ± 0.1 [70] | 91.0 ± 0.3 [50] | 84.5 ± 0.9 [30] | 3 |  |
| L1-norm + LSQ (uniform) | 89.1 ± 1.1 [70] | 80.3 ± 1.8 [50] | 47.7 ± 2.3 [30] | 3 | 0.383 |
| L1-norm + mask (uniform) | 88.1 ± 0.9 [70] | 73.4 ± 3.7 [50] | 37.4 ± 1.6 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) | 88.1 ± 1.5 [70] | 80.3 ± 2.2 [50] | 56.8 ± 2.4 [30] | 3 | 0.383 |
| L1-norm + mask (budget) | 87.7 ± 1.3 [70] | 77.4 ± 2.4 [50] | 49.0 ± 4.5 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (uniform) | 87.4 ± 0.8 [70] | 76.4 ± 1.3 [50] | 40.4 ± 0.7 [30] | 3 | 0.383 |
| BN-|gamma| + mask (uniform) | 84.9 ± 0.3 [70] | 67.2 ± 0.4 [50] | 28.7 ± 1.0 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (budget) | 86.7 ± 1.5 [70] | 75.8 ± 0.7 [50] | 46.5 ± 6.5 [30] | 3 | 0.383 |
| BN-|gamma| + mask (budget) | 85.8 ± 2.2 [70] | 70.0 ± 3.8 [50] | 38.1 ± 7.5 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (uniform) | 89.5 ± 0.3 [70] | 81.5 ± 0.4 [50] | 53.6 ± 2.9 [30] | 3 | 0.516 |
| Taylor-FO + mask (uniform) | 88.5 ± 0.1 [70] | 76.2 ± 1.6 [50] | 41.1 ± 5.2 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (budget) | 88.5 ± 1.2 [70] | 81.0 ± 0.7 [50] | 59.0 ± 5.6 [30] | 3 | 0.383 |
| Taylor-FO + mask (budget) | 88.3 ± 1.0 [70] | 78.1 ± 1.4 [50] | 53.1 ± 7.6 [30] | 3 | 0.383 |
| HRank + LSQ (uniform) | 87.5 ± 0.4 [70] | 75.4 ± 1.2 [50] | 45.9 ± 3.8 [30] | 3 | 0.383 |
| HRank + mask (uniform) | 86.1 ± 0.1 [70] | 71.0 ± 2.5 [50] | 40.2 ± 2.0 [30] | 3 | 0.383 |
| HRank + LSQ (budget) | 86.9 ± 1.2 [70] | 77.9 ± 1.0 [50] | 55.3 ± 4.3 [30] | 3 | 0.383 |
| HRank + mask (budget) | 86.8 ± 0.8 [70] | 76.9 ± 0.8 [50] | 53.0 ± 4.9 [30] | 3 | 0.383 |
| CHIP + LSQ (uniform) | 88.3 ± 0.2 [70] | 78.8 ± 1.5 [50] | 50.8 ± 3.3 [30] | 3 | 0.383 |
| CHIP + mask (uniform) | 86.6 ± 0.5 [70] | 73.8 ± 1.5 [50] | 42.9 ± 4.4 [30] | 3 | 0.383 |
| CHIP + LSQ (budget) | 88.3 ± 0.8 [70] | 80.4 ± 1.4 [50] | 59.3 ± 2.3 [30] | 3 | 0.383 |
| CHIP + mask (budget) | 88.2 ± 0.5 [70] | 79.5 ± 1.7 [50] | 56.7 ± 2.9 [30] | 3 | 0.383 |
| FPGM + LSQ (uniform) | 89.2 ± 0.6 [70] | 79.5 ± 1.1 [50] | 46.9 ± 1.2 [30] | 3 | 0.383 |
| FPGM + mask (uniform) | 87.9 ± 0.8 [70] | 73.5 ± 2.1 [50] | 36.2 ± 2.2 [30] | 3 | 0.383 |
| FPGM + LSQ (budget) | 88.0 ± 1.7 [70] | 79.6 ± 2.1 [50] | 54.1 ± 3.8 [30] | 3 | 0.383 |
| FPGM + mask (budget) | 87.8 ± 1.3 [70] | 76.3 ± 2.7 [50] | 46.2 ± 5.7 [30] | 3 | 0.383 |
| Act-variance + LSQ (uniform) | 87.6 ± 0.8 [70] | 78.2 ± 1.2 [50] | 49.2 ± 1.0 [30] | 3 | 0.383 |
| Act-variance + mask (uniform) | 85.5 ± 0.6 [70] | 71.3 ± 1.4 [50] | 38.4 ± 2.6 [30] | 3 | 0.383 |
| Act-variance + LSQ (budget) | 86.3 ± 1.6 [70] | 76.3 ± 1.0 [50] | 52.9 ± 4.6 [30] | 3 | 0.383 |
| Act-variance + mask (budget) | 85.5 ± 1.8 [70] | 74.3 ± 2.4 [50] | 48.2 ± 5.8 [30] | 3 | 0.383 |
| Act-energy + LSQ (uniform) | 87.3 ± 0.6 [70] | 78.2 ± 1.3 [50] | 48.7 ± 0.9 [30] | 3 | 0.383 |
| Act-energy + mask (uniform) | 85.4 ± 0.3 [70] | 72.2 ± 0.9 [50] | 38.9 ± 3.7 [30] | 3 | 0.383 |
| Act-energy + LSQ (budget) | 86.3 ± 1.9 [70] | 77.1 ± 1.2 [50] | 53.6 ± 3.9 [30] | 3 | 0.383 |
| Act-energy + mask (budget) | 85.5 ± 2.1 [70] | 74.8 ± 1.8 [50] | 49.6 ± 4.0 [30] | 3 | 0.383 |
| Random + LSQ (uniform) | 86.6 ± 0.9 [70] | 73.5 ± 2.7 [50] | 39.9 ± 4.7 [30] | 3 | 0.383 |
| Random + mask (uniform) | 84.8 ± 0.7 [70] | 64.5 ± 4.7 [50] | 29.4 ± 3.1 [30] | 3 | 0.383 |
| Random + LSQ (budget) | 86.2 ± 1.1 [70] | 73.4 ± 3.4 [50] | 43.9 ± 10.8 [30] | 3 | 0.383 |
| Random + mask (budget) | 85.7 ± 1.3 [70] | 67.7 ± 3.6 [50] | 36.7 ± 7.4 [30] | 3 | 0.383 |
| ID (QR) + LSQ (uniform) | 87.8 ± 0.7 [70] | 78.7 ± 1.0 [50] | 49.3 ± 2.1 [30] | 3 | 0.383 |
| ID (QR) + mask (uniform) | 85.7 ± 0.7 [70] | 71.2 ± 0.7 [50] | 37.7 ± 2.4 [30] | 3 | 0.383 |
| ID (QR) + LSQ (budget) | 86.9 ± 1.0 [70] | 77.4 ± 0.9 [50] | 53.4 ± 5.8 [30] | 3 | 0.383 |
| ID (QR) + mask (budget) | 86.0 ± 1.2 [70] | 74.5 ± 1.4 [50] | 47.7 ± 3.0 [30] | 3 | 0.383 |
| ThiNet + LSQ (uniform) | 88.2 ± 0.4 [70] | 80.5 ± 1.6 [50] | 57.6 ± 2.1 [30] | 3 | 0.383 |
| ThiNet + mask (uniform) | 86.6 ± 0.6 [70] | 76.3 ± 1.5 [50] | 48.3 ± 1.2 [30] | 3 | 0.383 |
| ThiNet + LSQ (budget) | 87.2 ± 1.4 [70] | 79.7 ± 0.1 [50] | 58.0 ± 3.5 [30] | 3 | 0.383 |
| ThiNet + mask (budget) | 86.7 ± 1.5 [70] | 78.3 ± 0.8 [50] | 54.2 ± 3.2 [30] | 3 | 0.383 |
| Top-score + mask (uniform) | 88.8 ± 0.5 [70] | 78.8 ± 1.0 [50] | 50.8 ± 4.9 [30] | 3 | 0.383 |
| Top-score + LSQ (budget) | 89.0 ± 0.9 [70] | 82.5 ± 0.7 [50] | 63.3 ± 2.5 [30] | 3 | 1 |
| Top-score + mask (budget) | 88.9 ± 0.6 [70] | 80.4 ± 0.8 [50] | 59.7 ± 3.0 [30] | 3 | 0.383 |
| k-means + LSQ (uniform) | 86.2 ± 0.5 [70] | 74.6 ± 1.2 [50] | 47.4 ± 1.7 [30] | 3 | 0.383 |
| k-means + mask (uniform) | 84.0 ± 0.2 [70] | 68.9 ± 2.3 [50] | 40.2 ± 2.3 [30] | 3 | 0.383 |
| k-means + LSQ (budget) | 86.0 ± 1.7 [70] | 74.3 ± 2.1 [50] | 53.2 ± 3.2 [30] | 3 | 0.383 |
| k-means + mask (budget) | 85.7 ± 1.6 [70] | 71.8 ± 0.3 [50] | 49.5 ± 2.0 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) [floor+min0.3] | 89.2 ± 1.0 [70] | 81.4 ± 1.2 [50] | 48.2 ± 2.9 [30] | 3 |  |
| L1-norm + mask (budget) [floor+min0.3] | 89.0 ± 0.9 [70] | 79.2 ± 1.6 [50] | 37.9 ± 1.9 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 87.4 ± 1.1 [70] | 77.4 ± 3.8 [50] | 39.0 ± 0.5 [30] | 3 |  |
| BN-|gamma| + mask (budget) [floor+min0.3] | 86.3 ± 1.8 [70] | 72.0 ± 5.6 [50] | 27.5 ± 0.9 [30] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 89.4 ± 0.8 [70] | 83.4 ± 1.5 [50] | 54.7 ± 3.2 [30] | 3 |  |
| Taylor-FO + mask (budget) [floor+min0.3] | 89.0 ± 0.9 [70] | 80.6 ± 2.3 [50] | 42.5 ± 5.5 [30] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 87.0 ± 0.9 [70] | 78.6 ± 1.3 [50] | 46.6 ± 2.5 [30] | 3 |  |
| HRank + mask (budget) [floor+min0.3] | 86.9 ± 1.3 [70] | 77.7 ± 1.5 [50] | 40.1 ± 1.4 [30] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 88.8 ± 0.3 [70] | 81.6 ± 2.0 [50] | 51.1 ± 3.2 [30] | 3 |  |
| CHIP + mask (budget) [floor+min0.3] | 88.6 ± 0.8 [70] | 79.9 ± 2.3 [50] | 43.0 ± 4.6 [30] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 88.8 ± 1.2 [70] | 80.4 ± 1.5 [50] | 48.1 ± 1.9 [30] | 3 |  |
| FPGM + mask (budget) [floor+min0.3] | 88.5 ± 1.0 [70] | 77.9 ± 0.9 [50] | 36.4 ± 1.2 [30] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 87.1 ± 1.1 [70] | 78.4 ± 1.2 [50] | 49.4 ± 1.2 [30] | 3 |  |
| Act-variance + mask (budget) [floor+min0.3] | 86.1 ± 1.4 [70] | 75.8 ± 2.0 [50] | 38.3 ± 3.2 [30] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 87.4 ± 1.2 [70] | 78.7 ± 1.9 [50] | 49.3 ± 1.0 [30] | 3 |  |
| Act-energy + mask (budget) [floor+min0.3] | 86.4 ± 1.3 [70] | 76.3 ± 2.4 [50] | 39.3 ± 3.2 [30] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 86.4 ± 1.8 [70] | 74.1 ± 3.3 [50] | 38.4 ± 4.9 [30] | 3 |  |
| Random + mask (budget) [floor+min0.3] | 85.5 ± 2.4 [70] | 69.5 ± 3.5 [50] | 27.9 ± 2.9 [30] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 87.8 ± 0.9 [70] | 79.3 ± 1.2 [50] | 49.9 ± 2.5 [30] | 3 |  |
| ID (QR) + mask (budget) [floor+min0.3] | 86.7 ± 0.6 [70] | 75.7 ± 2.2 [50] | 38.1 ± 2.6 [30] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 88.0 ± 1.2 [70] | 81.6 ± 1.6 [50] | 57.2 ± 2.6 [30] | 3 |  |
| ThiNet + mask (budget) [floor+min0.3] | 87.5 ± 1.3 [70] | 79.6 ± 1.6 [50] | 48.0 ± 0.4 [30] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 89.6 ± 0.8 [70] | 84.0 ± 1.7 [50] | 60.1 ± 3.6 [30] | 3 |  |
| Top-score + mask (budget) [floor+min0.3] | 89.5 ± 0.6 [70] | 82.2 ± 2.1 [50] | 51.4 ± 3.9 [30] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 86.3 ± 1.7 [70] | 76.3 ± 1.5 [50] | 46.8 ± 2.0 [30] | 3 |  |
| k-means + mask (budget) [floor+min0.3] | 85.8 ± 2.2 [70] | 74.0 ± 1.5 [50] | 39.6 ± 2.3 [30] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 92.1 ± 0.3 [70] | 89.4 ± 0.4 [50] | 79.9 ± 1.3 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) + seq | 92.5 ± 0.3 [70] | 90.5 ± 0.5 [50] | 84.5 ± 0.8 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (uniform) + seq | 92.1 ± 0.3 [70] | 88.9 ± 0.1 [50] | 76.6 ± 1.2 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (budget) + seq | 92.2 ± 0.5 [70] | 89.4 ± 0.4 [50] | 82.5 ± 1.4 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (uniform) + seq | 92.0 ± 0.3 [70] | 89.0 ± 0.4 [50] | 80.0 ± 1.5 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (budget) + seq | 92.1 ± 0.1 [70] | 90.0 ± 0.0 [50] | 84.4 ± 0.8 [30] | 3 | 0.383 |
| HRank + LSQ (uniform) + seq | 91.0 ± 0.3 [70] | 86.2 ± 0.2 [50] | 73.8 ± 0.5 [30] | 3 | 0.383 |
| HRank + LSQ (budget) + seq | 91.6 ± 0.4 [70] | 88.4 ± 0.3 [50] | 81.1 ± 0.4 [30] | 3 | 0.383 |
| CHIP + LSQ (uniform) + seq | 91.6 ± 0.2 [70] | 87.0 ± 0.3 [50] | 76.3 ± 1.0 [30] | 3 | 0.383 |
| CHIP + LSQ (budget) + seq | 91.9 ± 0.2 [70] | 89.3 ± 0.2 [50] | 82.5 ± 0.8 [30] | 3 | 0.383 |
| FPGM + LSQ (uniform) + seq | 92.4 ± 0.3 [70] | 89.4 ± 0.4 [50] | 79.9 ± 0.7 [30] | 3 | 0.383 |
| FPGM + LSQ (budget) + seq | 92.4 ± 0.2 [70] | 90.5 ± 0.5 [50] | 84.2 ± 1.1 [30] | 3 | 0.383 |
| Act-variance + LSQ (uniform) + seq | 91.8 ± 0.3 [70] | 88.5 ± 0.2 [50] | 78.9 ± 0.3 [30] | 3 | 0.383 |
| Act-variance + LSQ (budget) + seq | 92.2 ± 0.1 [70] | 90.0 ± 0.1 [50] | 83.5 ± 0.3 [30] | 3 | 0.383 |
| Act-energy + LSQ (uniform) + seq | 91.9 ± 0.1 [70] | 88.5 ± 0.3 [50] | 78.7 ± 0.5 [30] | 3 | 0.383 |
| Act-energy + LSQ (budget) + seq | 92.2 ± 0.2 [70] | 89.9 ± 0.2 [50] | 83.6 ± 0.5 [30] | 3 | 0.383 |
| Random + LSQ (uniform) + seq | 91.3 ± 0.1 [70] | 87.2 ± 0.5 [50] | 73.9 ± 1.7 [30] | 3 | 0.383 |
| Random + LSQ (budget) + seq | 91.8 ± 0.4 [70] | 88.6 ± 0.5 [50] | 80.2 ± 0.9 [30] | 3 | 0.383 |
| ID (QR) + LSQ (uniform) + seq | 91.9 ± 0.1 [70] | 88.7 ± 0.3 [50] | 79.1 ± 1.0 [30] | 3 | 0.383 |
| ID (QR) + LSQ (budget) + seq | 92.4 ± 0.2 [70] | 90.0 ± 0.3 [50] | 83.9 ± 0.4 [30] | 3 | 0.383 |
| ThiNet + LSQ (uniform) + seq | 92.3 ± 0.2 [70] | 89.3 ± 0.2 [50] | 80.9 ± 0.2 [30] | 3 | 0.383 |
| ThiNet + LSQ (budget) + seq | 92.5 ± 0.2 [70] | 90.2 ± 0.1 [50] | 84.4 ± 0.8 [30] | 3 | 0.383 |
| Top-score + LSQ (budget) + seq | 92.3 ± 0.2 [70] | 90.1 ± 0.2 [50] | 84.7 ± 0.2 [30] | 3 | 0.383 |
| k-means + LSQ (uniform) + seq | 91.6 ± 0.2 [70] | 87.6 ± 0.6 [50] | 76.0 ± 0.6 [30] | 3 | 0.383 |
| k-means + LSQ (budget) + seq | 91.8 ± 0.3 [70] | 89.0 ± 0.5 [50] | 81.6 ± 0.5 [30] | 3 | 0.383 |
| DeepAbstract + LSQ (uniform) + seq | 91.7 ± 0.1 [70] | 87.6 ± 0.2 [50] | 76.4 ± 0.9 [30] | 3 | 0.383 |
| DeepAbstract + LSQ (budget) + seq | 91.9 ± 0.1 [70] | 88.7 ± 0.4 [50] | 82.1 ± 0.2 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 92.6 ± 0.3 [70] | 90.4 ± 0.5 [50] | 80.1 ± 1.2 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 92.3 ± 0.5 [70] | 89.4 ± 0.8 [50] | 75.1 ± 2.2 [30] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 92.2 ± 0.3 [70] | 89.9 ± 0.8 [50] | 80.2 ± 1.4 [30] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 91.7 ± 0.6 [70] | 88.1 ± 0.5 [50] | 74.0 ± 0.7 [30] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 92.1 ± 0.3 [70] | 89.0 ± 1.0 [50] | 76.2 ± 0.5 [30] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 92.5 ± 0.3 [70] | 90.3 ± 0.3 [50] | 79.9 ± 0.6 [30] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 92.2 ± 0.1 [70] | 89.7 ± 1.0 [50] | 79.2 ± 0.1 [30] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 92.2 ± 0.2 [70] | 89.6 ± 0.9 [50] | 78.9 ± 0.4 [30] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 91.7 ± 0.4 [70] | 88.3 ± 0.9 [50] | 73.6 ± 2.9 [30] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 92.3 ± 0.2 [70] | 89.8 ± 1.0 [50] | 79.3 ± 1.0 [30] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 92.5 ± 0.3 [70] | 90.2 ± 0.7 [50] | 81.0 ± 0.2 [30] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 92.4 ± 0.2 [70] | 90.1 ± 0.6 [50] | 80.8 ± 0.5 [30] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 91.8 ± 0.2 [70] | 89.0 ± 0.8 [50] | 76.4 ± 0.2 [30] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 91.8 ± 0.1 [70] | 88.6 ± 1.4 [50] | 76.5 ± 0.9 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + KD20 | 89.0 ± 0.9 [70] → ft 93.1 ± 0.0 | 82.5 ± 0.7 [50] → ft 91.7 ± 0.4 | 63.3 ± 2.5 [30] → ft 89.4 ± 1.5 | 3 | 1 |
| Taylor-FO + LSQ (budget) + KD20 | 88.5 ± 1.2 [70] → ft 93.0 ± 0.1 | 81.0 ± 0.7 [50] → ft 91.9 ± 0.8 | 59.0 ± 5.6 [30] → ft 89.9 ± 0.9 | 3 | 0.383 |
| CHIP + LSQ (budget) + KD20 | 88.3 ± 0.8 [70] → ft 93.1 ± 0.1 | 80.4 ± 1.4 [50] → ft 91.9 ± 0.5 | 59.3 ± 2.3 [30] → ft 90.1 ± 1.1 | 3 | 0.383 |
| L1-norm + LSQ (budget) + KD20 | 88.1 ± 1.5 [70] → ft 92.8 ± 0.1 | 80.3 ± 2.2 [50] → ft 92.2 ± 0.3 | 56.8 ± 2.4 [30] → ft 89.5 ± 1.0 | 3 | 0.383 |
| ID (QR) + LSQ (budget) + KD20 | 86.9 ± 1.0 [70] → ft 93.0 ± 0.2 | 77.4 ± 0.9 [50] → ft 92.1 ± 0.3 | 53.4 ± 5.8 [30] → ft 90.2 ± 0.7 | 3 | 0.383 |

### Ablations (ResNet-56 / CIFAR-10 — FLOPs reduction (%))

| Ablation | 30 | 50 | 70 |
|---|---|---|---|
| seq[target=local] Causal + LSQ + budget (s=1) [profile:bnrecal] | 92.8 ± 0.0 | 90.0 ± 0.5 | 79.1 ± 3.8 |
| causal_weight=0.0 | 86.7 ± 1.4 | 75.5 ± 2.8 | 51.5 ± 1.9 |
| causal_weight=0.25 | 84.5 ± 1.6 | 76.4 ± 3.1 | 56.8 ± 0.8 |
| causal_weight=0.5 | 86.9 ± 1.0 | 75.3 ± 2.1 | 52.5 ± 2.7 |
| causal_weight=0.75 | 86.5 ± 1.7 | 76.8 ± 2.3 | 54.7 ± 3.7 |
| causal_weight=1.0 | 86.4 ± 2.3 | 75.0 ± 3.3 | 51.9 ± 9.5 |
| reserve_share=0.0 | 85.2 ± 4.0 | 69.6 ± 11.5 | 42.6 ± 5.6 |
| reserve_share=0.3 | 86.9 ± 1.0 | 75.3 ± 2.1 | 52.5 ± 2.7 |
| reserve_share=0.5 | 86.7 ± 1.9 | 75.6 ± 3.0 | 53.1 ± 1.1 |
| reserve_share=0.7 | 88.0 ± 1.2 | 80.7 ± 2.3 | 58.3 ± 3.9 |
| reserve_share=1.0 | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| profile_samples=64 | 88.8 ± 0.6 | 81.3 ± 1.9 | 60.5 ± 6.3 |
| profile_samples=256 | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| profile_samples=1024 | 89.5 ± 0.9 | 82.2 ± 2.9 | 60.3 ± 3.6 |
| profile_samples=4096 | 88.1 ± 0.7 | 79.8 ± 3.6 | 58.8 ± 5.5 |
| calib_samples=256 | 89.5 ± 0.6 | 82.2 ± 1.2 | 57.5 ± 6.7 |
| calib_samples=2048 | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| calib_samples=8192 | 88.1 ± 0.8 | 80.0 ± 1.1 | 62.8 ± 2.4 |
| ridge=0.0001 | 89.0 ± 0.3 | 81.7 ± 0.8 | 61.2 ± 8.3 |
| ridge=0.001 | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| ridge=0.01 | 89.0 ± 0.3 | 80.9 ± 2.5 | 63.0 ± 2.7 |
| bn_recal=full | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| bn_recal=mean | 90.2 ± 0.5 | 59.6 ± 4.4 | 17.9 ± 2.7 |
| bn_recal=none | 88.1 ± 1.0 | 66.1 ± 1.1 | 20.4 ± 6.5 |
| fold=lsq | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| fold=sqrt | 88.7 ± 1.0 | 80.0 ± 0.6 | 53.0 ± 2.9 |
| fold=none | 88.9 ± 0.8 | 81.8 ± 0.3 | 57.0 ± 6.5 |
| objective=kl | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| objective=acc | 85.0 ± 2.0 | 73.9 ± 2.8 | 53.4 ± 7.4 |
| allocator=greedy | 89.3 ± 0.3 | 83.2 ± 0.6 | 63.2 ± 4.4 |
| allocator=dp | 90.0 ± 0.2 | 83.4 ± 2.3 | 64.7 ± 3.8 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +5.93 | 0.000201 | 0.0197 | 0.00391 | 0.383 |
| Causal + LSQ | 9 | +9.55 | 0.00214 | 0.178 | 0.00391 | 0.383 |
| Causal + budget | 9 | +16.88 | 0.000688 | 0.0647 | 0.00391 | 0.383 |
| Causal (fold) | 9 | +21.66 | 0.000501 | 0.0476 | 0.00391 | 0.383 |
| Top-score + LSQ (uniform) | 9 | +0.82 | 0.306 | 0.919 | 0.359 | 1 |
| k-means + LSQ | 9 | +8.80 | 0.00211 | 0.178 | 0.00391 | 0.383 |
| Random + LSQ | 9 | +11.55 | 0.0073 | 0.227 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=1) + seq | 9 | -10.81 | 0.00451 | 0.227 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | -10.02 | 0.00506 | 0.227 | 0.00391 | 0.383 |
| Causal + LSQ + seq | 9 | -8.16 | 0.00409 | 0.227 | 0.00391 | 0.383 |
| Causal + budget + seq | 9 | -9.52 | 0.00387 | 0.227 | 0.00391 | 0.383 |
| Causal (fold) + seq | 9 | -7.95 | 0.00358 | 0.227 | 0.00391 | 0.383 |
| Top-score + LSQ (uniform) + seq | 9 | -9.08 | 0.00291 | 0.218 | 0.00391 | 0.383 |
| k-means + LSQ + seq | 9 | -6.82 | 0.00257 | 0.201 | 0.00391 | 0.383 |
| Random + LSQ + seq | 9 | -5.88 | 0.00354 | 0.227 | 0.00391 | 0.383 |
| L1-norm + LSQ (uniform) | 9 | +5.87 | 0.0445 | 0.356 | 0.0391 | 0.383 |
| L1-norm + mask (uniform) | 9 | +11.93 | 0.0126 | 0.269 | 0.00391 | 0.383 |
| L1-norm + LSQ (budget) | 9 | +3.15 | 0.00967 | 0.269 | 0.00781 | 0.383 |
| L1-norm + mask (budget) | 9 | +6.88 | 0.0101 | 0.269 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (uniform) | 9 | +10.18 | 0.0151 | 0.269 | 0.00391 | 0.383 |
| BN-|gamma| + mask (uniform) | 9 | +17.98 | 0.00395 | 0.227 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (budget) | 9 | +8.57 | 0.00521 | 0.227 | 0.00391 | 0.383 |
| BN-|gamma| + mask (budget) | 9 | +13.62 | 0.00361 | 0.227 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (uniform) | 9 | +3.36 | 0.086 | 0.356 | 0.129 | 0.516 |
| Taylor-FO + mask (uniform) | 9 | +9.68 | 0.0218 | 0.325 | 0.00781 | 0.383 |
| Taylor-FO + LSQ (budget) | 9 | +2.06 | 0.0509 | 0.356 | 0.0195 | 0.383 |
| Taylor-FO + mask (budget) | 9 | +5.09 | 0.0217 | 0.325 | 0.00391 | 0.383 |
| HRank + LSQ (uniform) | 9 | +8.61 | 0.00681 | 0.227 | 0.00391 | 0.383 |
| HRank + mask (uniform) | 9 | +12.46 | 0.00299 | 0.218 | 0.00391 | 0.383 |
| HRank + LSQ (budget) | 9 | +4.87 | 0.00075 | 0.0697 | 0.00391 | 0.383 |
| HRank + mask (budget) | 9 | +6.01 | 0.00125 | 0.109 | 0.00391 | 0.383 |
| CHIP + LSQ (uniform) | 9 | +5.59 | 0.0244 | 0.325 | 0.00781 | 0.383 |
| CHIP + mask (uniform) | 9 | +10.48 | 0.00671 | 0.227 | 0.00391 | 0.383 |
| CHIP + LSQ (budget) | 9 | +2.22 | 0.0356 | 0.356 | 0.0273 | 0.383 |
| CHIP + mask (budget) | 9 | +3.41 | 0.0234 | 0.325 | 0.00391 | 0.383 |
| FPGM + LSQ (uniform) | 9 | +6.36 | 0.039 | 0.356 | 0.0195 | 0.383 |
| FPGM + mask (uniform) | 9 | +12.33 | 0.014 | 0.269 | 0.00391 | 0.383 |
| FPGM + LSQ (budget) | 9 | +4.34 | 0.0103 | 0.269 | 0.00391 | 0.383 |
| FPGM + mask (budget) | 9 | +8.12 | 0.0112 | 0.269 | 0.00391 | 0.383 |
| Act-variance + LSQ (uniform) | 9 | +6.57 | 0.0117 | 0.269 | 0.00391 | 0.383 |
| Act-variance + mask (uniform) | 9 | +13.17 | 0.00361 | 0.227 | 0.00391 | 0.383 |
| Act-variance + LSQ (budget) | 9 | +6.41 | 0.000955 | 0.0879 | 0.00391 | 0.383 |
| Act-variance + mask (budget) | 9 | +8.90 | 0.00137 | 0.118 | 0.00391 | 0.383 |
| Act-energy + LSQ (uniform) | 9 | +6.83 | 0.0109 | 0.269 | 0.00391 | 0.383 |
| Act-energy + mask (uniform) | 9 | +12.74 | 0.00432 | 0.227 | 0.00391 | 0.383 |
| Act-energy + LSQ (budget) | 9 | +5.94 | 0.00115 | 0.101 | 0.00391 | 0.383 |
| Act-energy + mask (budget) | 9 | +8.26 | 0.000975 | 0.0887 | 0.00391 | 0.383 |
| Random + LSQ (uniform) | 9 | +11.55 | 0.0073 | 0.227 | 0.00391 | 0.383 |
| Random + mask (uniform) | 9 | +18.65 | 0.00291 | 0.218 | 0.00391 | 0.383 |
| Random + LSQ (budget) | 9 | +10.42 | 0.00783 | 0.227 | 0.00391 | 0.383 |
| Random + mask (budget) | 9 | +14.85 | 0.00293 | 0.218 | 0.00391 | 0.383 |
| ID (QR) + LSQ (uniform) | 9 | +6.33 | 0.0172 | 0.276 | 0.00391 | 0.383 |
| ID (QR) + mask (uniform) | 9 | +13.38 | 0.00407 | 0.227 | 0.00391 | 0.383 |
| ID (QR) + LSQ (budget) | 9 | +5.69 | 0.00633 | 0.227 | 0.00391 | 0.383 |
| ID (QR) + mask (budget) | 9 | +8.81 | 0.00217 | 0.178 | 0.00391 | 0.383 |
| ThiNet + LSQ (uniform) | 9 | +2.83 | 0.00961 | 0.269 | 0.0195 | 0.383 |
| ThiNet + mask (uniform) | 9 | +7.82 | 0.00422 | 0.227 | 0.00391 | 0.383 |
| ThiNet + LSQ (budget) | 9 | +3.27 | 0.00273 | 0.207 | 0.00391 | 0.383 |
| ThiNet + mask (budget) | 9 | +5.18 | 0.00194 | 0.165 | 0.00391 | 0.383 |
| Top-score + mask (uniform) | 9 | +5.43 | 0.0224 | 0.325 | 0.0195 | 0.383 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 9 | +1.92 | 0.0115 | 0.269 | 0.0195 | 0.383 |
| k-means + LSQ (uniform) | 9 | +8.80 | 0.00211 | 0.178 | 0.00391 | 0.383 |
| k-means + mask (uniform) | 9 | +13.86 | 0.00101 | 0.091 | 0.00391 | 0.383 |
| k-means + LSQ (budget) | 9 | +7.06 | 0.000302 | 0.0293 | 0.00391 | 0.383 |
| k-means + mask (budget) | 9 | +9.26 | 0.000349 | 0.0335 | 0.00391 | 0.383 |
| L1-norm + LSQ (uniform) + seq | 9 | -8.91 | 0.00249 | 0.197 | 0.00391 | 0.383 |
| L1-norm + LSQ (budget) + seq | 9 | -10.93 | 0.0037 | 0.227 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | -7.61 | 0.00113 | 0.101 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (budget) + seq | 9 | -9.79 | 0.0038 | 0.227 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -8.76 | 0.00344 | 0.227 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (budget) + seq | 9 | -10.59 | 0.00486 | 0.227 | 0.00391 | 0.383 |
| HRank + LSQ (uniform) + seq | 9 | -5.43 | 0.00369 | 0.227 | 0.00391 | 0.383 |
| HRank + LSQ (budget) + seq | 9 | -8.81 | 0.00553 | 0.227 | 0.00391 | 0.383 |
| CHIP + LSQ (uniform) + seq | 9 | -6.71 | 0.00334 | 0.223 | 0.00391 | 0.383 |
| CHIP + LSQ (budget) + seq | 9 | -9.67 | 0.00469 | 0.227 | 0.00391 | 0.383 |
| FPGM + LSQ (uniform) + seq | 9 | -9.03 | 0.00212 | 0.178 | 0.00391 | 0.383 |
| FPGM + LSQ (budget) + seq | 9 | -10.80 | 0.00356 | 0.227 | 0.00391 | 0.383 |
| Act-variance + LSQ (uniform) + seq | 9 | -8.18 | 0.00347 | 0.227 | 0.00391 | 0.383 |
| Act-variance + LSQ (budget) + seq | 9 | -10.32 | 0.00408 | 0.227 | 0.00391 | 0.383 |
| Act-energy + LSQ (uniform) + seq | 9 | -8.10 | 0.00327 | 0.223 | 0.00391 | 0.383 |
| Act-energy + LSQ (budget) + seq | 9 | -10.33 | 0.00425 | 0.227 | 0.00391 | 0.383 |
| Random + LSQ (uniform) + seq | 9 | -5.88 | 0.00354 | 0.227 | 0.00391 | 0.383 |
| Random + LSQ (budget) + seq | 9 | -8.64 | 0.00395 | 0.227 | 0.00391 | 0.383 |
| ID (QR) + LSQ (uniform) + seq | 9 | -8.32 | 0.00312 | 0.221 | 0.00391 | 0.383 |
| ID (QR) + LSQ (budget) + seq | 9 | -10.55 | 0.00386 | 0.227 | 0.00391 | 0.383 |
| ThiNet + LSQ (uniform) + seq | 9 | -9.25 | 0.00313 | 0.221 | 0.00391 | 0.383 |
| ThiNet + LSQ (budget) + seq | 9 | -10.78 | 0.00396 | 0.227 | 0.00391 | 0.383 |
| Top-score + LSQ (budget) + seq | 9 | -10.81 | 0.00451 | 0.227 | 0.00391 | 0.383 |
| k-means + LSQ (uniform) + seq | 9 | -6.82 | 0.00257 | 0.201 | 0.00391 | 0.383 |
| k-means + LSQ (budget) + seq | 9 | -9.25 | 0.0047 | 0.227 | 0.00391 | 0.383 |
| DeepAbstract + LSQ (uniform) + seq | 9 | -6.98 | 0.00317 | 0.221 | 0.00391 | 0.383 |
| DeepAbstract + LSQ (budget) + seq | 9 | -9.31 | 0.00539 | 0.227 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=1) + KD20 | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Taylor-FO + LSQ (budget) + KD20 | 9 | +2.06 | 0.0509 | 0.356 | 0.0195 | 0.383 |
| CHIP + LSQ (budget) + KD20 | 9 | +2.22 | 0.0356 | 0.356 | 0.0273 | 0.383 |
| L1-norm + LSQ (budget) + KD20 | 9 | +3.15 | 0.00967 | 0.269 | 0.00781 | 0.383 |
| ID (QR) + LSQ (budget) + KD20 | 9 | +5.69 | 0.00633 | 0.227 | 0.00391 | 0.383 |

## ResNet-56 / CIFAR-10 — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 10 | 20 | 30 | 50 | 80 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| DeepAbstract | 10.2 ± 0.6 [11] | 9.5 ± 1.3 [20] | 15.0 ± 1.3 [31] | 34.7 ± 7.4 [50] | 85.9 ± 1.0 [81] | 3 | 0.000488 |
| Causal (fold) | 10.7 ± 3.4 [11] | 11.8 ± 3.7 [20] | 12.9 ± 4.7 [29] | 36.1 ± 5.5 [50] | 83.4 ± 0.6 [80] | 3 | 0.000488 |
| Causal + budget | 13.2 ± 4.1 [13] | 19.3 ± 5.3 [23] | 30.8 ± 3.0 [37] | 50.1 ± 2.0 [57] | 84.4 ± 2.7 [88] | 3 | 0.000488 |
| Causal + LSQ | 12.6 ± 3.5 [11] | 12.5 ± 2.0 [20] | 17.1 ± 1.1 [29] | 48.3 ± 3.1 [50] | 86.6 ± 0.9 [80] | 3 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 14.0 ± 2.4 [11] | 21.7 ± 5.3 [21] | 34.0 ± 3.5 [32] | 60.8 ± 0.6 [58] | 86.7 ± 1.2 [86] | 3 | 0.0825 |
| Causal + LSQ + budget (s=1) | 15.2 ± 2.0 [11] | 22.7 ± 6.4 [22] | 35.4 ± 3.7 [35] | 63.3 ± 2.4 [59] | 88.6 ± 0.2 [88] | 3 | ours |
| Top-score + LSQ (uniform) | 10.8 ± 3.3 [11] | 14.5 ± 2.0 [20] | 27.5 ± 3.3 [31] | 67.8 ± 2.3 [50] | 90.5 ± 0.3 [81] | 3 | 0.121 |
| k-means + LSQ | 11.3 ± 1.3 [11] | 11.9 ± 1.4 [20] | 15.1 ± 1.8 [31] | 38.3 ± 8.3 [50] | 86.9 ± 0.8 [81] | 3 | 0.000488 |
| Random + LSQ | 8.9 ± 2.4 [11] | 12.2 ± 2.1 [20] | 11.6 ± 1.9 [31] | 26.3 ± 3.1 [50] | 79.5 ± 3.8 [81] | 3 | 0.000488 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| DeepAbstract | 15 | +13.99 | 0.000213 | 0.00121 | 6.1e-05 | 0.000488 |
| Causal (fold) | 15 | +14.07 | 0.000161 | 0.00113 | 6.1e-05 | 0.000488 |
| Causal + budget | 15 | +5.48 | 0.000486 | 0.00194 | 0.000122 | 0.000488 |
| Causal + LSQ | 15 | +9.64 | 0.000201 | 0.00121 | 0.000122 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 15 | +1.63 | 0.0501 | 0.1 | 0.0413 | 0.0825 |
| Top-score + LSQ (uniform) | 15 | +2.81 | 0.109 | 0.109 | 0.121 | 0.121 |
| k-means + LSQ | 15 | +12.34 | 0.000484 | 0.00194 | 6.1e-05 | 0.000488 |
| Random + LSQ | 15 | +17.33 | 0.000117 | 0.000936 | 6.1e-05 | 0.000488 |

## ResNet-18 / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 59.7 [70] | 35.6 [50] | 6.4 [30] | 1 | ours |
| Causal + LSQ + budget (s=0.3) | 53.3 [70] | 23.3 [50] | 2.5 [30] | 1 | 1 |
| Causal + LSQ | 53.7 [70] | 24.5 [50] | 1.9 [30] | 1 | 1 |
| Causal + budget | 25.5 [70] | 2.3 [50] | 0.4 [30] | 1 | 1 |
| Causal (fold) | 26.0 [70] | 1.8 [50] | 0.3 [30] | 1 | 1 |
| Top-score + LSQ (uniform) | 56.7 [70] | 34.5 [50] | 5.7 [30] | 1 | 1 |
| k-means + LSQ | 53.4 [70] | 26.7 [50] | 3.7 [30] | 1 | 1 |
| Random + LSQ | 55.0 [70] | 31.1 [50] | 3.6 [30] | 1 | 1 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 61.4 [70] | 37.9 [50] | 6.3 [30] | 1 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 55.3 [70] | 24.0 [50] | 1.9 [30] | 1 |  |
| Causal + budget [floor+min0.3] | 27.2 [70] | 2.3 [50] | 0.3 [30] | 1 |  |
| Causal + LSQ + budget (s=1) + seq | 64.5 [70] | 47.7 [50] | 16.3 [30] | 1 | 1 |
| Causal + LSQ + budget (s=0.3) + seq | 62.9 [70] | 41.8 [50] | 10.2 [30] | 1 | 1 |
| Causal + LSQ + seq | 59.3 [70] | 36.6 [50] | 7.6 [30] | 1 | 1 |
| Causal + budget + seq | 62.4 [70] | 40.1 [50] | 10.9 [30] | 1 | 1 |
| Causal (fold) + seq | 59.2 [70] | 35.2 [50] | 6.9 [30] | 1 | 1 |
| Top-score + LSQ (uniform) + seq | 59.4 [70] | 41.2 [50] | 12.1 [30] | 1 | 1 |
| k-means + LSQ + seq | 57.9 [70] | 37.4 [50] | 8.9 [30] | 1 | 1 |
| Random + LSQ + seq | 58.7 [70] | 38.4 [50] | 7.2 [30] | 1 | 1 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 64.4 [70] | 48.9 [50] | 12.9 [30] | 1 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 62.2 [70] | 42.3 [50] | 7.7 [30] | 1 |  |
| Causal + budget + seq [floor+min0.3] | 62.2 [70] | 40.1 [50] | 7.0 [30] | 1 |  |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 3 | +7.52 | 0.0943 | 0.848 | 0.25 | 1 |
| Causal + LSQ | 3 | +7.21 | 0.0701 | 0.771 | 0.25 | 1 |
| Causal + budget | 3 | +24.53 | 0.117 | 0.935 | 0.25 | 1 |
| Causal (fold) | 3 | +24.53 | 0.117 | 0.935 | 0.25 | 1 |
| Top-score + LSQ (uniform) | 3 | +1.62 | 0.147 | 0.935 | 0.25 | 1 |
| k-means + LSQ | 3 | +5.98 | 0.0803 | 0.803 | 0.25 | 1 |
| Random + LSQ | 3 | +3.99 | 0.0204 | 0.307 | 0.25 | 1 |
| Causal + LSQ + budget (s=1) + seq | 3 | -8.95 | 0.0523 | 0.628 | 0.25 | 1 |
| Causal + LSQ + budget (s=0.3) + seq | 3 | -4.39 | 0.0397 | 0.516 | 0.25 | 1 |
| Causal + LSQ + seq | 3 | -0.58 | 0.35 | 1 | 0.5 | 1 |
| Causal + budget + seq | 3 | -3.88 | 0.0219 | 0.307 | 0.25 | 1 |
| Causal (fold) + seq | 3 | +0.14 | 0.72 | 1 | 1 | 1 |
| Top-score + LSQ (uniform) + seq | 3 | -3.64 | 0.207 | 1 | 0.5 | 1 |
| k-means + LSQ + seq | 3 | -0.83 | 0.591 | 1 | 0.5 | 1 |
| Random + LSQ + seq | 3 | -0.86 | 0.512 | 1 | 0.75 | 1 |

## ResNet-50 / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 44 | 54 | 63 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 48.5 ± 0.3 [56] | 25.8 ± 3.1 [46] | 6.9 ± 1.0 [37] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 38.2 ± 3.9 [56] | 14.6 ± 1.4 [46] | 4.1 ± 0.2 [37] | 3 | 0.262 |
| Causal + LSQ | 55.1 ± 0.3 [56] | 37.3 ± 0.5 [46] | 16.3 ± 0.4 [37] | 3 | 0.262 |
| Causal + budget | 11.6 ± 1.7 [56] | 2.5 ± 0.2 [46] | 0.9 ± 0.3 [37] | 3 | 0.262 |
| Causal (fold) | 11.7 ± 0.5 [56] | 3.1 ± 0.2 [46] | 1.1 ± 0.1 [37] | 3 | 0.262 |
| Top-score + LSQ (uniform) | 57.1 ± 0.3 [56] | 42.1 ± 0.3 [46] | 23.2 ± 0.2 [37] | 3 | 0.262 |
| k-means + LSQ | 51.0 ± 0.6 [56] | 33.6 ± 0.4 [46] | 15.5 ± 0.4 [37] | 3 | 0.262 |
| Random + LSQ | 54.6 ± 0.6 [56] | 38.6 ± 0.4 [46] | 16.7 ± 0.4 [37] | 3 | 0.262 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 64.6 ± 0.3 [56] | 52.3 ± 1.4 [46] | 32.4 ± 0.7 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 61.0 ± 0.6 [56] | 43.4 ± 1.0 [46] | 20.5 ± 1.7 [37] | 3 |  |
| Causal + budget [floor+min0.3] | 21.2 ± 1.2 [56] | 5.3 ± 0.4 [46] | 2.0 ± 0.4 [37] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 64.2 ± 0.5 [56] | 51.3 ± 1.3 [46] | 31.7 ± 0.5 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 60.7 ± 0.5 [56] | 42.7 ± 0.2 [46] | 18.0 ± 2.0 [37] | 3 |  |
| Causal + budget [floor] | 22.6 ± 1.3 [56] | 5.9 ± 0.6 [46] | 2.0 ± 0.0 [37] | 3 |  |
| Causal + LSQ + budget (s=1) [floor+min0.3, DP] | 64.8 ± 0.2 [56] | 52.1 ± 0.8 [46] | 30.5 ± 0.4 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3, DP] | 61.4 ± 0.3 [56] | 45.2 ± 0.2 [46] | 20.6 ± 0.6 [37] | 3 |  |
| Causal + budget [floor+min0.3, DP] | 23.0 ± 1.3 [56] | 5.7 ± 0.9 [46] | 1.4 ± 0.1 [37] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 66.2 ± 0.3 [56] | 53.2 ± 0.4 [46] | 32.2 ± 0.3 [37] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 50.7 ± 2.9 [56] | 30.5 ± 1.3 [46] | 14.0 ± 0.9 [37] | 3 | 0.262 |
| Causal + LSQ + budget (s=0.3) + seq | 37.6 ± 2.9 [56] | 21.2 ± 1.3 [46] | 10.7 ± 0.2 [37] | 3 | 1 |
| Causal + LSQ + seq | 52.6 ± 0.2 [56] | 35.7 ± 0.3 [46] | 21.5 ± 0.0 [37] | 3 | 0.262 |
| Causal + budget + seq | 41.9 ± 2.2 [56] | 18.8 ± 1.0 [46] | 10.3 ± 0.5 [37] | 3 | 1 |
| Causal (fold) + seq | 51.4 ± 0.2 [56] | 34.2 ± 0.3 [46] | 20.2 ± 0.1 [37] | 3 | 0.262 |
| Top-score + LSQ (uniform) + seq | 55.4 ± 0.2 [56] | 41.3 ± 0.4 [46] | 27.4 ± 0.3 [37] | 3 | 0.262 |
| k-means + LSQ + seq | 48.4 ± 0.3 [56] | 32.6 ± 0.3 [46] | 20.6 ± 0.5 [37] | 3 | 0.43 |
| Random + LSQ + seq | 50.7 ± 0.8 [56] | 33.2 ± 0.4 [46] | 19.4 ± 0.4 [37] | 3 | 0.262 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 64.5 ± 0.9 [56] | 51.1 ± 0.6 [46] | 31.1 ± 0.8 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 58.8 ± 0.9 [56] | 38.8 ± 1.0 [46] | 21.2 ± 0.4 [37] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 56.8 ± 1.8 [56] | 36.8 ± 0.9 [46] | 19.7 ± 0.7 [37] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 64.6 ± 0.5 [56] | 50.7 ± 0.6 [46] | 32.2 ± 0.9 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 58.8 ± 0.8 [56] | 39.1 ± 0.4 [46] | 21.7 ± 0.2 [37] | 3 |  |
| Causal + budget + seq [floor] | 57.0 ± 1.9 [56] | 36.8 ± 0.6 [46] | 18.4 ± 0.6 [37] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3, DP] | 64.3 ± 0.3 [56] | 50.9 ± 0.1 [46] | 32.0 ± 0.0 [37] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3, DP] | 59.8 ± 0.9 [56] | 41.3 ± 0.6 [46] | 23.6 ± 0.3 [37] | 3 |  |
| Causal + budget + seq [floor+min0.3, DP] | 59.2 ± 0.5 [56] | 39.3 ± 0.4 [46] | 22.4 ± 0.6 [37] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 66.5 ± 0.2 [56] | 52.2 ± 0.2 [46] | 31.6 ± 0.7 [37] | 3 |  |
| L1-norm + LSQ (uniform) | 57.9 ± 0.2 [56] | 42.1 ± 0.1 [46] | 19.3 ± 0.1 [37] | 3 | 0.262 |
| L1-norm + LSQ (budget) | 40.0 ± 3.5 [56] | 15.2 ± 3.2 [46] | 2.4 ± 0.4 [37] | 3 | 0.262 |
| BN-|gamma| + LSQ (uniform) | 49.3 ± 0.1 [56] | 27.0 ± 0.2 [46] | 5.8 ± 0.1 [37] | 3 | 1 |
| BN-|gamma| + LSQ (budget) | 21.5 ± 1.5 [56] | 6.5 ± 0.7 [46] | 1.5 ± 0.3 [37] | 3 | 0.262 |
| Taylor-FO + LSQ (uniform) | 57.7 ± 0.5 [56] | 42.2 ± 1.3 [46] | 22.3 ± 1.3 [37] | 3 | 0.262 |
| Taylor-FO + LSQ (budget) | 48.4 ± 1.0 [56] | 23.8 ± 0.2 [46] | 6.0 ± 0.8 [37] | 3 | 1 |
| HRank + LSQ (uniform) | 48.4 ± 0.4 [56] | 32.2 ± 0.3 [46] | 14.6 ± 0.2 [37] | 3 | 0.492 |
| HRank + LSQ (budget) | 39.0 ± 0.1 [56] | 16.5 ± 2.6 [46] | 4.2 ± 0.9 [37] | 3 | 0.262 |
| CHIP + LSQ (uniform) | 54.3 ± 0.3 [56] | 38.2 ± 0.6 [46] | 17.1 ± 0.4 [37] | 3 | 0.262 |
| CHIP + LSQ (budget) | 41.0 ± 0.9 [56] | 16.2 ± 1.9 [46] | 4.1 ± 0.8 [37] | 3 | 0.262 |
| FPGM + LSQ (uniform) | 59.3 ± 0.2 [56] | 44.5 ± 0.1 [46] | 21.4 ± 0.1 [37] | 3 | 0.262 |
| FPGM + LSQ (budget) | 47.5 ± 2.2 [56] | 22.3 ± 1.3 [46] | 3.9 ± 0.5 [37] | 3 | 0.43 |
| Act-variance + LSQ (uniform) | 56.2 ± 0.1 [56] | 40.4 ± 0.3 [46] | 20.1 ± 0.4 [37] | 3 | 0.262 |
| Act-variance + LSQ (budget) | 43.7 ± 0.1 [56] | 20.4 ± 1.5 [46] | 5.9 ± 0.8 [37] | 3 | 0.262 |
| Act-energy + LSQ (uniform) | 54.7 ± 0.1 [56] | 39.2 ± 0.3 [46] | 20.6 ± 0.5 [37] | 3 | 0.262 |
| Act-energy + LSQ (budget) | 45.8 ± 0.4 [56] | 22.8 ± 1.3 [46] | 6.6 ± 1.4 [37] | 3 | 0.262 |
| Random + LSQ (uniform) | 54.6 ± 0.6 [56] | 38.6 ± 0.4 [46] | 16.7 ± 0.4 [37] | 3 | 0.262 |
| Random + LSQ (budget) | 40.0 ± 0.7 [56] | 17.2 ± 2.9 [46] | 3.0 ± 0.8 [37] | 3 | 0.262 |
| ID (QR) + LSQ (uniform) | 57.4 ± 0.1 [56] | 40.7 ± 0.1 [46] | 18.7 ± 0.5 [37] | 3 | 0.262 |
| ID (QR) + LSQ (budget) | 46.1 ± 0.7 [56] | 21.5 ± 2.2 [46] | 5.9 ± 1.1 [37] | 3 | 0.262 |
| ThiNet + LSQ (uniform) | 57.9 ± 0.2 [56] | 43.9 ± 0.3 [46] | 24.7 ± 0.2 [37] | 3 | 0.262 |
| ThiNet + LSQ (budget) | 49.2 ± 0.1 [56] | 27.5 ± 2.7 [46] | 8.0 ± 1.1 [37] | 3 | 0.262 |
| Top-score + LSQ (budget) | 48.5 ± 0.3 [56] | 25.8 ± 3.1 [46] | 6.9 ± 1.0 [37] | 3 | 1 |
| k-means + LSQ (uniform) | 51.0 ± 0.6 [56] | 33.6 ± 0.4 [46] | 15.5 ± 0.4 [37] | 3 | 0.262 |
| k-means + LSQ (budget) | 42.1 ± 0.8 [56] | 19.6 ± 4.1 [46] | 4.6 ± 1.8 [37] | 3 | 0.262 |
| L1-norm + LSQ (budget) [floor+min0.3] | 62.5 ± 0.7 [56] | 49.7 ± 1.0 [46] | 28.8 ± 0.6 [37] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 47.9 ± 2.2 [56] | 26.3 ± 2.3 [46] | 8.7 ± 0.4 [37] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 64.3 ± 0.5 [56] | 52.0 ± 2.1 [46] | 32.2 ± 1.0 [37] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 56.2 ± 0.9 [56] | 40.2 ± 1.5 [46] | 20.2 ± 0.5 [37] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 61.9 ± 0.3 [56] | 47.3 ± 1.7 [46] | 24.4 ± 1.1 [37] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 64.8 ± 0.5 [56] | 52.1 ± 0.4 [46] | 30.6 ± 0.7 [37] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 62.1 ± 0.8 [56] | 48.4 ± 1.1 [46] | 28.1 ± 0.6 [37] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 61.7 ± 0.8 [56] | 47.6 ± 1.0 [46] | 27.3 ± 0.5 [37] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 59.1 ± 0.6 [56] | 44.8 ± 2.4 [46] | 23.2 ± 0.3 [37] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 63.1 ± 0.6 [56] | 49.3 ± 2.0 [46] | 27.3 ± 0.8 [37] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 63.9 ± 0.8 [56] | 51.9 ± 0.7 [46] | 32.9 ± 0.4 [37] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 64.6 ± 0.3 [56] | 52.3 ± 1.4 [46] | 32.4 ± 0.7 [37] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 57.2 ± 0.8 [56] | 41.0 ± 1.7 [46] | 20.8 ± 0.3 [37] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 55.9 ± 0.2 [56] | 40.3 ± 0.2 [46] | 24.7 ± 0.1 [37] | 3 | 0.262 |
| L1-norm + LSQ (budget) + seq | 41.0 ± 4.0 [56] | 22.2 ± 0.4 [46] | 9.8 ± 0.8 [37] | 3 | 1 |
| BN-|gamma| + LSQ (uniform) + seq | 37.4 ± 0.2 [56] | 20.0 ± 0.2 [46] | 10.9 ± 0.2 [37] | 3 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 22.7 ± 1.2 [56] | 10.7 ± 0.8 [46] | 4.9 ± 0.6 [37] | 3 | 0.262 |
| Taylor-FO + LSQ (uniform) + seq | 55.2 ± 1.0 [56] | 40.4 ± 1.5 [46] | 26.2 ± 0.8 [37] | 3 | 0.262 |
| Taylor-FO + LSQ (budget) + seq | 49.3 ± 2.4 [56] | 29.2 ± 1.6 [46] | 13.4 ± 1.2 [37] | 3 | 0.43 |
| HRank + LSQ (uniform) + seq | 44.6 ± 0.3 [56] | 30.4 ± 0.2 [46] | 19.6 ± 0.2 [37] | 3 | 1 |
| HRank + LSQ (budget) + seq | 45.1 ± 3.7 [56] | 25.8 ± 1.3 [46] | 12.8 ± 1.2 [37] | 3 | 1 |
| CHIP + LSQ (uniform) + seq | 50.8 ± 0.5 [56] | 35.5 ± 0.2 [46] | 22.4 ± 0.2 [37] | 3 | 0.262 |
| CHIP + LSQ (budget) + seq | 43.5 ± 2.1 [56] | 24.2 ± 1.3 [46] | 11.0 ± 0.8 [37] | 3 | 1 |
| FPGM + LSQ (uniform) + seq | 57.5 ± 0.1 [56] | 42.5 ± 0.1 [46] | 26.4 ± 0.2 [37] | 3 | 0.262 |
| FPGM + LSQ (budget) + seq | 46.2 ± 3.7 [56] | 26.3 ± 0.3 [46] | 11.8 ± 1.2 [37] | 3 | 1 |
| Act-variance + LSQ (uniform) + seq | 53.9 ± 0.2 [56] | 38.7 ± 0.1 [46] | 24.9 ± 0.3 [37] | 3 | 0.262 |
| Act-variance + LSQ (budget) + seq | 45.5 ± 2.8 [56] | 26.2 ± 1.0 [46] | 12.6 ± 1.3 [37] | 3 | 1 |
| Act-energy + LSQ (uniform) + seq | 52.9 ± 0.1 [56] | 37.8 ± 0.1 [46] | 24.6 ± 0.1 [37] | 3 | 0.262 |
| Act-energy + LSQ (budget) + seq | 50.3 ± 3.0 [56] | 30.0 ± 1.1 [46] | 13.8 ± 1.5 [37] | 3 | 0.262 |
| Random + LSQ (uniform) + seq | 50.7 ± 0.8 [56] | 33.2 ± 0.4 [46] | 19.4 ± 0.4 [37] | 3 | 0.262 |
| Random + LSQ (budget) + seq | 37.5 ± 2.4 [56] | 19.3 ± 2.0 [46] | 8.4 ± 0.8 [37] | 3 | 0.93 |
| ID (QR) + LSQ (uniform) + seq | 54.5 ± 0.3 [56] | 39.1 ± 0.3 [46] | 24.6 ± 0.3 [37] | 3 | 0.262 |
| ID (QR) + LSQ (budget) + seq | 46.7 ± 2.6 [56] | 27.4 ± 1.2 [46] | 13.1 ± 1.3 [37] | 3 | 1 |
| ThiNet + LSQ (uniform) + seq | 56.3 ± 0.5 [56] | 42.6 ± 0.4 [46] | 28.0 ± 0.1 [37] | 3 | 0.262 |
| ThiNet + LSQ (budget) + seq | 53.8 ± 2.2 [56] | 33.8 ± 1.6 [46] | 15.8 ± 1.2 [37] | 3 | 0.262 |
| Top-score + LSQ (budget) + seq | 50.7 ± 2.9 [56] | 30.5 ± 1.3 [46] | 14.0 ± 0.9 [37] | 3 | 0.262 |
| k-means + LSQ (uniform) + seq | 48.4 ± 0.3 [56] | 32.6 ± 0.3 [46] | 20.6 ± 0.5 [37] | 3 | 0.43 |
| k-means + LSQ (budget) + seq | 44.7 ± 3.6 [56] | 24.4 ± 1.7 [46] | 11.1 ± 1.5 [37] | 3 | 1 |
| DeepAbstract + LSQ (uniform) + seq | 48.0 ± 0.1 [56] | 32.4 ± 0.1 [46] | 20.6 ± 0.4 [37] | 3 | 0.93 |
| DeepAbstract + LSQ (budget) + seq | 44.3 ± 2.8 [56] | 23.8 ± 1.5 [46] | 11.1 ± 1.6 [37] | 3 | 1 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 62.4 ± 0.9 [56] | 46.7 ± 1.5 [46] | 26.0 ± 0.2 [37] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 38.8 ± 2.6 [56] | 19.2 ± 2.0 [46] | 8.3 ± 0.3 [37] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 63.7 ± 0.9 [56] | 49.3 ± 1.8 [46] | 29.3 ± 0.4 [37] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 56.8 ± 1.2 [56] | 39.6 ± 0.5 [46] | 22.1 ± 0.3 [37] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 60.3 ± 0.8 [56] | 43.8 ± 1.4 [46] | 24.2 ± 0.7 [37] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 64.0 ± 0.9 [56] | 49.3 ± 1.2 [46] | 28.5 ± 0.1 [37] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 61.9 ± 1.1 [56] | 46.4 ± 1.3 [46] | 27.3 ± 0.5 [37] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 63.1 ± 0.9 [56] | 48.4 ± 0.9 [46] | 28.1 ± 0.3 [37] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 57.3 ± 2.1 [56] | 37.2 ± 2.4 [46] | 18.8 ± 0.7 [37] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 61.5 ± 1.4 [56] | 46.0 ± 1.8 [46] | 26.6 ± 0.6 [37] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 65.4 ± 0.9 [56] | 52.3 ± 0.9 [46] | 31.8 ± 0.4 [37] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 64.5 ± 0.9 [56] | 51.1 ± 0.6 [46] | 31.1 ± 0.8 [37] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 59.5 ± 1.5 [56] | 41.7 ± 0.6 [46] | 22.1 ± 0.3 [37] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 59.6 ± 1.3 [56] | 41.7 ± 1.0 [46] | 22.2 ± 0.8 [37] | 3 |  |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +8.14 | 0.000656 | 0.0249 | 0.00391 | 0.262 |
| Causal + LSQ | 9 | -9.14 | 1.01e-05 | 0.000617 | 0.00391 | 0.262 |
| Causal + budget | 9 | +22.06 | 0.00121 | 0.0401 | 0.00391 | 0.262 |
| Causal (fold) | 9 | +21.81 | 0.00131 | 0.0418 | 0.00391 | 0.262 |
| Top-score + LSQ (uniform) | 9 | -13.71 | 1.05e-05 | 0.000629 | 0.00391 | 0.262 |
| k-means + LSQ | 9 | -6.27 | 0.000564 | 0.0225 | 0.00391 | 0.262 |
| Random + LSQ | 9 | -9.53 | 3.83e-05 | 0.0021 | 0.00391 | 0.262 |
| Causal + LSQ + budget (s=1) + seq | 9 | -4.64 | 0.00136 | 0.0423 | 0.00781 | 0.262 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | +3.93 | 0.118 | 1 | 0.203 | 1 |
| Causal + LSQ + seq | 9 | -9.50 | 0.000396 | 0.0166 | 0.00391 | 0.262 |
| Causal + budget + seq | 9 | +3.42 | 0.105 | 1 | 0.129 | 1 |
| Causal (fold) + seq | 9 | -8.16 | 0.000994 | 0.0358 | 0.00391 | 0.262 |
| Top-score + LSQ (uniform) + seq | 9 | -14.27 | 0.000118 | 0.00576 | 0.00391 | 0.262 |
| k-means + LSQ + seq | 9 | -6.78 | 0.0109 | 0.218 | 0.0195 | 0.43 |
| Random + LSQ + seq | 9 | -7.37 | 0.00179 | 0.0504 | 0.00391 | 0.262 |
| L1-norm + LSQ (uniform) | 9 | -12.69 | 3.74e-06 | 0.000243 | 0.00391 | 0.262 |
| L1-norm + LSQ (budget) | 9 | +7.90 | 0.00015 | 0.00691 | 0.00391 | 0.262 |
| BN-|gamma| + LSQ (uniform) | 9 | -0.26 | 0.702 | 1 | 1 | 1 |
| BN-|gamma| + LSQ (budget) | 9 | +17.26 | 0.000683 | 0.0253 | 0.00391 | 0.262 |
| Taylor-FO + LSQ (uniform) | 9 | -13.64 | 8.49e-06 | 0.000543 | 0.00391 | 0.262 |
| Taylor-FO + LSQ (budget) | 9 | +1.04 | 0.148 | 1 | 0.25 | 1 |
| HRank + LSQ (uniform) | 9 | -4.63 | 0.00841 | 0.177 | 0.0273 | 0.492 |
| HRank + LSQ (budget) | 9 | +7.21 | 0.000208 | 0.00936 | 0.00391 | 0.262 |
| CHIP + LSQ (uniform) | 9 | -9.44 | 3.64e-05 | 0.00204 | 0.00391 | 0.262 |
| CHIP + LSQ (budget) | 9 | +6.64 | 0.000228 | 0.01 | 0.00391 | 0.262 |
| FPGM + LSQ (uniform) | 9 | -14.66 | 2.74e-06 | 0.000184 | 0.00391 | 0.262 |
| FPGM + LSQ (budget) | 9 | +2.52 | 0.00631 | 0.145 | 0.0195 | 0.43 |
| Act-variance + LSQ (uniform) | 9 | -11.77 | 9.65e-06 | 0.000599 | 0.00391 | 0.262 |
| Act-variance + LSQ (budget) | 9 | +3.77 | 0.0011 | 0.0374 | 0.00391 | 0.262 |
| Act-energy + LSQ (uniform) | 9 | -11.07 | 4.17e-05 | 0.00217 | 0.00391 | 0.262 |
| Act-energy + LSQ (budget) | 9 | +2.06 | 0.00702 | 0.154 | 0.00781 | 0.262 |
| Random + LSQ (uniform) | 9 | -9.53 | 3.83e-05 | 0.0021 | 0.00391 | 0.262 |
| Random + LSQ (budget) | 9 | +7.04 | 2.62e-05 | 0.00149 | 0.00391 | 0.262 |
| ID (QR) + LSQ (uniform) | 9 | -11.83 | 3.2e-06 | 0.000211 | 0.00391 | 0.262 |
| ID (QR) + LSQ (budget) | 9 | +2.58 | 0.00105 | 0.0369 | 0.00391 | 0.262 |
| ThiNet + LSQ (uniform) | 9 | -15.05 | 9.46e-06 | 0.000596 | 0.00391 | 0.262 |
| ThiNet + LSQ (budget) | 9 | -1.14 | 0.00175 | 0.0504 | 0.00391 | 0.262 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| k-means + LSQ (uniform) | 9 | -6.27 | 0.000564 | 0.0225 | 0.00391 | 0.262 |
| k-means + LSQ (budget) | 9 | +5.01 | 0.000113 | 0.00564 | 0.00391 | 0.262 |
| L1-norm + LSQ (uniform) + seq | 9 | -13.16 | 4.03e-05 | 0.00213 | 0.00391 | 0.262 |
| L1-norm + LSQ (budget) + seq | 9 | +2.77 | 0.15 | 1 | 0.129 | 1 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | +4.32 | 0.0965 | 1 | 0.129 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 9 | +14.34 | 0.00336 | 0.0825 | 0.00391 | 0.262 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -13.50 | 0.000135 | 0.00636 | 0.00391 | 0.262 |
| Taylor-FO + LSQ (budget) + seq | 9 | -3.52 | 0.012 | 0.218 | 0.0195 | 0.43 |
| HRank + LSQ (uniform) + seq | 9 | -4.44 | 0.109 | 1 | 0.25 | 1 |
| HRank + LSQ (budget) + seq | 9 | -0.81 | 0.626 | 1 | 0.734 | 1 |
| CHIP + LSQ (uniform) + seq | 9 | -9.14 | 0.00174 | 0.0504 | 0.00391 | 0.262 |
| CHIP + LSQ (budget) + seq | 9 | +0.82 | 0.581 | 1 | 1 | 1 |
| FPGM + LSQ (uniform) + seq | 9 | -15.07 | 1.85e-05 | 0.00107 | 0.00391 | 0.262 |
| FPGM + LSQ (budget) + seq | 9 | -0.96 | 0.495 | 1 | 0.652 | 1 |
| Act-variance + LSQ (uniform) + seq | 9 | -12.06 | 0.000232 | 0.01 | 0.00391 | 0.262 |
| Act-variance + LSQ (budget) + seq | 9 | -1.01 | 0.496 | 1 | 0.652 | 1 |
| Act-energy + LSQ (uniform) + seq | 9 | -11.31 | 0.000488 | 0.02 | 0.00391 | 0.262 |
| Act-energy + LSQ (budget) + seq | 9 | -4.30 | 0.0033 | 0.0825 | 0.00781 | 0.262 |
| Random + LSQ (uniform) + seq | 9 | -7.37 | 0.00179 | 0.0504 | 0.00391 | 0.262 |
| Random + LSQ (budget) + seq | 9 | +5.40 | 0.0218 | 0.349 | 0.0547 | 0.93 |
| ID (QR) + LSQ (uniform) + seq | 9 | -12.28 | 0.000131 | 0.0063 | 0.00391 | 0.262 |
| ID (QR) + LSQ (budget) + seq | 9 | -1.95 | 0.182 | 1 | 0.25 | 1 |
| ThiNet + LSQ (uniform) + seq | 9 | -15.20 | 6.95e-05 | 0.00354 | 0.00391 | 0.262 |
| ThiNet + LSQ (budget) + seq | 9 | -7.37 | 1.8e-05 | 0.00106 | 0.00391 | 0.262 |
| Top-score + LSQ (budget) + seq | 9 | -4.64 | 0.00136 | 0.0423 | 0.00781 | 0.262 |
| k-means + LSQ (uniform) + seq | 9 | -6.78 | 0.0109 | 0.218 | 0.0195 | 0.43 |
| k-means + LSQ (budget) + seq | 9 | +0.36 | 0.804 | 1 | 1 | 1 |
| DeepAbstract + LSQ (uniform) + seq | 9 | -6.57 | 0.0151 | 0.256 | 0.0547 | 0.93 |
| DeepAbstract + LSQ (budget) + seq | 9 | +0.69 | 0.651 | 1 | 0.734 | 1 |

## VGG-16-BN / CIFAR-100 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 66.3 ± 0.2 [70] | 61.9 ± 0.9 [50] | 50.6 ± 1.0 [30] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 64.5 ± 0.3 [70] | 58.8 ± 1.0 [50] | 45.9 ± 0.9 [30] | 3 | 0.363 |
| Causal + LSQ | 65.5 ± 0.0 [70] | 59.4 ± 0.7 [50] | 43.7 ± 0.8 [30] | 3 | 0.363 |
| Causal + budget | 57.6 ± 1.5 [70] | 38.1 ± 2.3 [50] | 12.1 ± 0.4 [30] | 3 | 0.363 |
| Causal (fold) | 54.6 ± 2.2 [70] | 31.7 ± 0.6 [50] | 10.4 ± 0.7 [30] | 3 | 0.363 |
| Top-score + LSQ (uniform) | 66.1 ± 0.7 [70] | 60.8 ± 0.8 [50] | 49.0 ± 1.4 [30] | 3 | 0.363 |
| k-means + LSQ | 64.7 ± 0.5 [70] | 57.9 ± 0.2 [50] | 44.7 ± 0.5 [30] | 3 | 0.363 |
| Random + LSQ | 65.1 ± 0.4 [70] | 58.9 ± 0.5 [50] | 46.0 ± 1.8 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 66.6 ± 0.2 [70] | 62.3 ± 0.7 [50] | 50.6 ± 1.0 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 65.1 ± 0.4 [70] | 59.2 ± 0.4 [50] | 46.2 ± 1.3 [30] | 3 |  |
| Causal + budget [floor+min0.3] | 57.9 ± 1.3 [70] | 38.1 ± 2.3 [50] | 12.1 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 66.6 ± 0.2 [70] | 62.3 ± 0.7 [50] | 50.6 ± 1.0 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 65.1 ± 0.4 [70] | 59.2 ± 0.4 [50] | 46.2 ± 1.3 [30] | 3 |  |
| Causal + budget [floor] | 57.9 ± 1.3 [70] | 38.1 ± 2.3 [50] | 12.1 ± 0.4 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 66.5 ± 0.6 [70] | 61.3 ± 0.9 [50] | 48.8 ± 2.9 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval2048] | 66.5 ± 0.5 [70] | 61.4 ± 0.9 [50] | 49.6 ± 2.9 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval5120] | 66.5 ± 0.5 [70] | 61.4 ± 0.9 [50] | 49.9 ± 2.8 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train2048] | 66.8 ± 0.5 [70] | 62.4 ± 0.6 [50] | 51.8 ± 1.0 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train320] | 66.8 ± 0.4 [70] | 62.2 ± 0.5 [50] | 51.6 ± 1.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 70.5 ± 0.4 [70] | 66.8 ± 0.4 [50] | 53.0 ± 0.7 [30] | 3 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 69.8 ± 0.2 [70] | 66.0 ± 0.7 [50] | 49.6 ± 2.2 [30] | 3 | 0.977 |
| Causal + LSQ + seq | 70.0 ± 0.2 [70] | 66.3 ± 0.4 [50] | 48.9 ± 2.7 [30] | 3 | 0.977 |
| Causal + budget + seq | 70.3 ± 0.0 [70] | 65.5 ± 0.5 [50] | 46.7 ± 2.7 [30] | 3 | 1 |
| Causal (fold) + seq | 70.0 ± 0.2 [70] | 66.1 ± 0.6 [50] | 47.4 ± 3.1 [30] | 3 | 1 |
| Top-score + LSQ (uniform) + seq | 70.2 ± 0.2 [70] | 66.1 ± 0.1 [50] | 50.9 ± 0.6 [30] | 3 | 0.363 |
| k-means + LSQ + seq | 69.9 ± 0.4 [70] | 65.3 ± 0.3 [50] | 50.9 ± 1.1 [30] | 3 | 0.363 |
| Random + LSQ + seq | 70.1 ± 0.2 [70] | 66.0 ± 0.2 [50] | 49.5 ± 4.3 [30] | 3 | 1 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 70.8 ± 0.3 [70] | 67.2 ± 0.3 [50] | 53.0 ± 0.7 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 70.2 ± 0.4 [70] | 66.2 ± 0.5 [50] | 49.9 ± 2.4 [30] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 70.1 ± 0.2 [70] | 65.5 ± 0.5 [50] | 46.7 ± 2.7 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 70.8 ± 0.3 [70] | 67.2 ± 0.3 [50] | 53.0 ± 0.7 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 70.2 ± 0.4 [70] | 66.2 ± 0.5 [50] | 49.9 ± 2.4 [30] | 3 |  |
| Causal + budget + seq [floor] | 70.1 ± 0.2 [70] | 65.5 ± 0.5 [50] | 46.7 ± 2.7 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 70.8 ± 0.3 [70] | 66.7 ± 0.3 [50] | 53.0 ± 2.7 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval2048] | 70.8 ± 0.3 [70] | 67.0 ± 0.4 [50] | 52.8 ± 4.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval5120] | 70.8 ± 0.3 [70] | 67.0 ± 0.4 [50] | 53.0 ± 4.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train2048] | 70.9 ± 0.3 [70] | 67.1 ± 0.2 [50] | 54.8 ± 1.1 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train320] | 70.8 ± 0.2 [70] | 67.4 ± 0.1 [50] | 54.8 ± 1.2 [30] | 3 |  |
| L1-norm + LSQ (uniform) | 65.5 ± 0.6 [70] | 60.3 ± 0.9 [50] | 47.9 ± 1.8 [30] | 3 | 0.363 |
| L1-norm + mask (uniform) | 63.5 ± 0.8 [70] | 51.0 ± 0.4 [50] | 24.1 ± 1.0 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) | 66.0 ± 0.9 [70] | 61.7 ± 1.2 [50] | 50.3 ± 2.0 [30] | 3 | 1 |
| L1-norm + mask (budget) | 63.1 ± 1.9 [70] | 52.2 ± 1.4 [50] | 24.1 ± 1.9 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (uniform) | 65.7 ± 0.2 [70] | 59.8 ± 0.4 [50] | 44.3 ± 1.1 [30] | 3 | 0.363 |
| BN-|gamma| + mask (uniform) | 59.7 ± 0.4 [70] | 43.6 ± 1.8 [50] | 18.1 ± 1.0 [30] | 3 | 0.363 |
| BN-|gamma| + LSQ (budget) | 64.8 ± 0.3 [70] | 59.0 ± 0.3 [50] | 45.5 ± 3.0 [30] | 3 | 0.363 |
| BN-|gamma| + mask (budget) | 60.2 ± 0.5 [70] | 46.1 ± 2.7 [50] | 19.7 ± 2.9 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (uniform) | 65.8 ± 0.7 [70] | 60.4 ± 1.1 [50] | 48.6 ± 1.3 [30] | 3 | 0.363 |
| Taylor-FO + mask (uniform) | 65.3 ± 0.6 [70] | 52.8 ± 1.7 [50] | 24.7 ± 0.8 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) | 66.1 ± 0.4 [70] | 61.4 ± 1.3 [50] | 50.1 ± 2.3 [30] | 3 | 1 |
| Taylor-FO + mask (budget) | 65.7 ± 0.8 [70] | 55.9 ± 2.4 [50] | 27.4 ± 1.7 [30] | 3 | 0.363 |
| HRank + LSQ (uniform) | 63.1 ± 0.9 [70] | 54.8 ± 0.5 [50] | 40.1 ± 0.9 [30] | 3 | 0.363 |
| HRank + mask (uniform) | 58.1 ± 1.4 [70] | 40.5 ± 1.1 [50] | 19.0 ± 0.6 [30] | 3 | 0.363 |
| HRank + LSQ (budget) | 63.6 ± 0.9 [70] | 56.1 ± 1.9 [50] | 41.3 ± 0.9 [30] | 3 | 0.363 |
| HRank + mask (budget) | 58.9 ± 1.7 [70] | 43.7 ± 2.0 [50] | 18.4 ± 1.7 [30] | 3 | 0.363 |
| CHIP + LSQ (uniform) | 64.0 ± 0.3 [70] | 55.8 ± 0.8 [50] | 39.9 ± 1.0 [30] | 3 | 0.363 |
| CHIP + mask (uniform) | 58.7 ± 0.4 [70] | 42.8 ± 0.3 [50] | 21.4 ± 0.6 [30] | 3 | 0.363 |
| CHIP + LSQ (budget) | 64.7 ± 0.8 [70] | 57.0 ± 1.4 [50] | 42.5 ± 1.1 [30] | 3 | 0.363 |
| CHIP + mask (budget) | 61.8 ± 1.8 [70] | 47.3 ± 1.6 [50] | 21.9 ± 2.1 [30] | 3 | 0.363 |
| FPGM + LSQ (uniform) | 65.2 ± 0.3 [70] | 60.5 ± 0.7 [50] | 47.7 ± 1.2 [30] | 3 | 0.363 |
| FPGM + mask (uniform) | 62.0 ± 1.3 [70] | 48.3 ± 0.4 [50] | 21.2 ± 1.8 [30] | 3 | 0.363 |
| FPGM + LSQ (budget) | 66.0 ± 0.7 [70] | 61.7 ± 0.7 [50] | 49.5 ± 1.5 [30] | 3 | 0.711 |
| FPGM + mask (budget) | 62.5 ± 1.6 [70] | 51.2 ± 0.9 [50] | 23.1 ± 1.8 [30] | 3 | 0.363 |
| Act-variance + LSQ (uniform) | 65.3 ± 0.2 [70] | 59.6 ± 0.1 [50] | 46.9 ± 1.1 [30] | 3 | 0.363 |
| Act-variance + mask (uniform) | 59.0 ± 0.4 [70] | 44.8 ± 0.8 [50] | 22.7 ± 0.7 [30] | 3 | 0.363 |
| Act-variance + LSQ (budget) | 64.7 ± 0.5 [70] | 59.0 ± 0.9 [50] | 47.2 ± 1.3 [30] | 3 | 0.363 |
| Act-variance + mask (budget) | 59.9 ± 0.2 [70] | 47.4 ± 2.9 [50] | 25.0 ± 1.2 [30] | 3 | 0.363 |
| Act-energy + LSQ (uniform) | 64.9 ± 0.4 [70] | 58.7 ± 0.4 [50] | 46.2 ± 1.1 [30] | 3 | 0.363 |
| Act-energy + mask (uniform) | 58.7 ± 0.4 [70] | 44.0 ± 0.7 [50] | 23.2 ± 0.6 [30] | 3 | 0.363 |
| Act-energy + LSQ (budget) | 65.0 ± 0.4 [70] | 59.1 ± 1.6 [50] | 47.0 ± 1.7 [30] | 3 | 0.363 |
| Act-energy + mask (budget) | 60.6 ± 0.8 [70] | 47.7 ± 3.7 [50] | 24.5 ± 1.6 [30] | 3 | 0.363 |
| Random + LSQ (uniform) | 65.1 ± 0.4 [70] | 58.9 ± 0.5 [50] | 46.0 ± 1.8 [30] | 3 | 0.363 |
| Random + mask (uniform) | 58.5 ± 0.7 [70] | 44.3 ± 1.9 [50] | 20.1 ± 4.9 [30] | 3 | 0.363 |
| Random + LSQ (budget) | 63.7 ± 1.1 [70] | 57.1 ± 2.0 [50] | 45.5 ± 4.1 [30] | 3 | 0.363 |
| Random + mask (budget) | 56.2 ± 0.6 [70] | 39.9 ± 6.0 [50] | 19.2 ± 5.8 [30] | 3 | 0.363 |
| ID (QR) + LSQ (uniform) | 65.4 ± 0.1 [70] | 60.9 ± 0.1 [50] | 49.0 ± 0.8 [30] | 3 | 0.363 |
| ID (QR) + mask (uniform) | 59.7 ± 0.4 [70] | 45.7 ± 0.8 [50] | 23.3 ± 1.8 [30] | 3 | 0.363 |
| ID (QR) + LSQ (budget) | 65.6 ± 0.8 [70] | 61.2 ± 1.0 [50] | 49.5 ± 1.2 [30] | 3 | 0.547 |
| ID (QR) + mask (budget) | 61.7 ± 0.9 [70] | 48.7 ± 2.0 [50] | 25.0 ± 2.0 [30] | 3 | 0.363 |
| ThiNet + LSQ (uniform) | 65.7 ± 0.3 [70] | 61.0 ± 0.8 [50] | 51.1 ± 0.9 [30] | 3 | 1 |
| ThiNet + mask (uniform) | 61.5 ± 0.3 [70] | 50.8 ± 1.8 [50] | 31.1 ± 1.5 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) | 65.6 ± 0.3 [70] | 60.5 ± 0.6 [50] | 50.2 ± 1.2 [30] | 3 | 0.363 |
| ThiNet + mask (budget) | 61.9 ± 0.1 [70] | 51.7 ± 1.6 [50] | 31.1 ± 2.0 [30] | 3 | 0.363 |
| Top-score + mask (uniform) | 65.6 ± 0.3 [70] | 54.9 ± 0.4 [50] | 29.5 ± 0.5 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) | 66.3 ± 0.2 [70] | 61.9 ± 0.9 [50] | 50.6 ± 1.0 [30] | 3 | 1 |
| Top-score + mask (budget) | 65.8 ± 1.0 [70] | 57.3 ± 2.1 [50] | 32.0 ± 1.3 [30] | 3 | 0.363 |
| k-means + LSQ (uniform) | 64.7 ± 0.5 [70] | 57.9 ± 0.2 [50] | 44.7 ± 0.5 [30] | 3 | 0.363 |
| k-means + mask (uniform) | 58.3 ± 0.5 [70] | 42.8 ± 0.7 [50] | 20.0 ± 1.4 [30] | 3 | 0.363 |
| k-means + LSQ (budget) | 64.4 ± 0.3 [70] | 58.0 ± 1.7 [50] | 44.6 ± 1.1 [30] | 3 | 0.363 |
| k-means + mask (budget) | 60.2 ± 0.4 [70] | 45.6 ± 3.3 [50] | 19.2 ± 1.8 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) [floor+min0.3] | 66.6 ± 0.6 [70] | 61.7 ± 0.6 [50] | 50.3 ± 2.0 [30] | 3 |  |
| L1-norm + mask (budget) [floor+min0.3] | 63.6 ± 1.5 [70] | 50.7 ± 2.1 [50] | 24.1 ± 1.9 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 65.2 ± 0.3 [70] | 59.6 ± 0.7 [50] | 45.5 ± 3.0 [30] | 3 |  |
| BN-|gamma| + mask (budget) [floor+min0.3] | 60.7 ± 0.4 [70] | 45.6 ± 3.1 [50] | 19.7 ± 2.9 [30] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 66.4 ± 0.2 [70] | 62.1 ± 0.8 [50] | 50.1 ± 2.3 [30] | 3 |  |
| Taylor-FO + mask (budget) [floor+min0.3] | 66.1 ± 1.2 [70] | 54.7 ± 1.0 [50] | 27.4 ± 1.7 [30] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 63.9 ± 1.1 [70] | 55.9 ± 0.6 [50] | 41.3 ± 0.9 [30] | 3 |  |
| HRank + mask (budget) [floor+min0.3] | 59.0 ± 1.4 [70] | 39.7 ± 4.0 [50] | 18.4 ± 1.7 [30] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 64.9 ± 0.6 [70] | 57.7 ± 0.6 [50] | 42.5 ± 1.1 [30] | 3 |  |
| CHIP + mask (budget) [floor+min0.3] | 62.3 ± 1.1 [70] | 43.3 ± 3.1 [50] | 21.9 ± 2.1 [30] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 66.3 ± 0.4 [70] | 61.9 ± 0.1 [50] | 49.5 ± 1.5 [30] | 3 |  |
| FPGM + mask (budget) [floor+min0.3] | 62.8 ± 1.4 [70] | 49.0 ± 3.2 [50] | 23.1 ± 1.8 [30] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 64.8 ± 0.2 [70] | 59.2 ± 0.7 [50] | 47.2 ± 1.3 [30] | 3 |  |
| Act-variance + mask (budget) [floor+min0.3] | 59.8 ± 0.8 [70] | 46.2 ± 2.5 [50] | 25.0 ± 1.2 [30] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 65.2 ± 0.6 [70] | 59.5 ± 1.0 [50] | 47.0 ± 1.7 [30] | 3 |  |
| Act-energy + mask (budget) [floor+min0.3] | 60.8 ± 1.0 [70] | 46.5 ± 2.1 [50] | 24.5 ± 1.6 [30] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 63.6 ± 1.9 [70] | 57.0 ± 3.0 [50] | 45.5 ± 4.1 [30] | 3 |  |
| Random + mask (budget) [floor+min0.3] | 54.6 ± 2.8 [70] | 38.4 ± 9.5 [50] | 19.2 ± 5.8 [30] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 66.1 ± 0.2 [70] | 61.3 ± 0.7 [50] | 49.5 ± 1.2 [30] | 3 |  |
| ID (QR) + mask (budget) [floor+min0.3] | 62.0 ± 0.5 [70] | 48.1 ± 2.1 [50] | 25.0 ± 2.0 [30] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 65.8 ± 0.2 [70] | 61.2 ± 0.8 [50] | 50.2 ± 1.2 [30] | 3 |  |
| ThiNet + mask (budget) [floor+min0.3] | 62.9 ± 0.1 [70] | 52.4 ± 1.1 [50] | 31.1 ± 2.0 [30] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 66.6 ± 0.2 [70] | 62.3 ± 0.7 [50] | 50.6 ± 1.0 [30] | 3 |  |
| Top-score + mask (budget) [floor+min0.3] | 66.3 ± 0.7 [70] | 56.2 ± 0.7 [50] | 32.0 ± 1.3 [30] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 64.6 ± 0.8 [70] | 58.2 ± 1.6 [50] | 44.6 ± 1.1 [30] | 3 |  |
| k-means + mask (budget) [floor+min0.3] | 60.4 ± 1.7 [70] | 43.6 ± 2.8 [50] | 19.2 ± 1.8 [30] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 70.2 ± 0.4 [70] | 66.2 ± 0.9 [50] | 50.0 ± 1.9 [30] | 3 | 0.977 |
| L1-norm + LSQ (budget) + seq | 70.3 ± 0.2 [70] | 66.4 ± 0.5 [50] | 50.8 ± 2.7 [30] | 3 | 0.547 |
| BN-|gamma| + LSQ (uniform) + seq | 70.3 ± 0.4 [70] | 65.6 ± 0.4 [50] | 44.3 ± 0.1 [30] | 3 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 70.0 ± 0.4 [70] | 65.2 ± 0.9 [50] | 44.4 ± 2.9 [30] | 3 | 1 |
| Taylor-FO + LSQ (uniform) + seq | 70.2 ± 0.3 [70] | 65.8 ± 0.4 [50] | 50.9 ± 1.0 [30] | 3 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 70.5 ± 0.2 [70] | 66.7 ± 0.7 [50] | 52.8 ± 1.8 [30] | 3 | 0.363 |
| HRank + LSQ (uniform) + seq | 67.9 ± 0.3 [70] | 57.2 ± 0.8 [50] | 36.5 ± 1.8 [30] | 3 | 1 |
| HRank + LSQ (budget) + seq | 68.7 ± 0.6 [70] | 60.0 ± 1.8 [50] | 38.8 ± 2.1 [30] | 3 | 1 |
| CHIP + LSQ (uniform) + seq | 67.6 ± 0.0 [70] | 56.6 ± 1.1 [50] | 34.0 ± 0.8 [30] | 3 | 1 |
| CHIP + LSQ (budget) + seq | 69.3 ± 0.9 [70] | 59.4 ± 2.8 [50] | 37.7 ± 2.0 [30] | 3 | 1 |
| FPGM + LSQ (uniform) + seq | 70.3 ± 0.5 [70] | 66.8 ± 0.5 [50] | 49.9 ± 1.2 [30] | 3 | 0.977 |
| FPGM + LSQ (budget) + seq | 70.4 ± 0.4 [70] | 66.8 ± 0.5 [50] | 51.4 ± 3.3 [30] | 3 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 70.1 ± 0.1 [70] | 65.9 ± 0.4 [50] | 44.8 ± 0.8 [30] | 3 | 1 |
| Act-variance + LSQ (budget) + seq | 70.1 ± 0.7 [70] | 65.7 ± 1.0 [50] | 45.3 ± 3.4 [30] | 3 | 1 |
| Act-energy + LSQ (uniform) + seq | 70.0 ± 0.4 [70] | 65.2 ± 0.4 [50] | 44.8 ± 1.3 [30] | 3 | 1 |
| Act-energy + LSQ (budget) + seq | 70.2 ± 0.5 [70] | 65.4 ± 0.8 [50] | 46.5 ± 2.6 [30] | 3 | 1 |
| Random + LSQ (uniform) + seq | 70.1 ± 0.2 [70] | 66.0 ± 0.2 [50] | 49.5 ± 4.3 [30] | 3 | 1 |
| Random + LSQ (budget) + seq | 69.8 ± 0.8 [70] | 65.1 ± 0.9 [50] | 48.8 ± 6.0 [30] | 3 | 1 |
| ID (QR) + LSQ (uniform) + seq | 70.2 ± 0.2 [70] | 66.3 ± 0.2 [50] | 47.7 ± 2.7 [30] | 3 | 1 |
| ID (QR) + LSQ (budget) + seq | 70.5 ± 0.7 [70] | 66.8 ± 0.6 [50] | 49.2 ± 3.1 [30] | 3 | 0.977 |
| ThiNet + LSQ (uniform) + seq | 70.7 ± 0.4 [70] | 67.2 ± 0.2 [50] | 54.5 ± 1.3 [30] | 3 | 0.363 |
| ThiNet + LSQ (budget) + seq | 70.5 ± 0.4 [70] | 66.8 ± 0.5 [50] | 53.9 ± 2.3 [30] | 3 | 0.363 |
| Top-score + LSQ (budget) + seq | 70.5 ± 0.4 [70] | 66.8 ± 0.4 [50] | 53.0 ± 0.7 [30] | 3 | 0.363 |
| k-means + LSQ (uniform) + seq | 69.9 ± 0.4 [70] | 65.3 ± 0.3 [50] | 50.9 ± 1.1 [30] | 3 | 0.363 |
| k-means + LSQ (budget) + seq | 70.1 ± 0.7 [70] | 66.1 ± 0.8 [50] | 52.0 ± 2.2 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 69.7 ± 0.4 [70] | 65.6 ± 0.4 [50] | 51.8 ± 1.2 [30] | 3 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 70.1 ± 0.5 [70] | 66.0 ± 0.5 [50] | 51.5 ± 0.5 [30] | 3 | 0.363 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 70.6 ± 0.5 [70] | 66.6 ± 0.6 [50] | 50.8 ± 2.7 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 70.2 ± 0.3 [70] | 65.7 ± 0.6 [50] | 44.4 ± 2.9 [30] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 70.5 ± 0.4 [70] | 67.2 ± 0.3 [50] | 52.8 ± 1.8 [30] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 68.9 ± 0.4 [70] | 60.4 ± 0.3 [50] | 38.8 ± 2.1 [30] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 69.5 ± 0.6 [70] | 60.3 ± 2.1 [50] | 37.7 ± 2.0 [30] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 70.6 ± 0.5 [70] | 67.4 ± 0.4 [50] | 51.4 ± 3.3 [30] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 70.2 ± 0.6 [70] | 66.0 ± 0.8 [50] | 45.3 ± 3.4 [30] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 70.3 ± 0.3 [70] | 66.1 ± 0.9 [50] | 46.5 ± 2.6 [30] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 69.7 ± 1.0 [70] | 65.5 ± 0.8 [50] | 48.8 ± 6.0 [30] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 70.6 ± 0.5 [70] | 67.2 ± 0.7 [50] | 49.2 ± 3.1 [30] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 70.7 ± 0.4 [70] | 67.2 ± 0.4 [50] | 53.9 ± 2.3 [30] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 70.8 ± 0.3 [70] | 67.2 ± 0.3 [50] | 53.0 ± 0.7 [30] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 70.2 ± 0.6 [70] | 66.4 ± 0.6 [50] | 52.0 ± 2.2 [30] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 70.1 ± 0.5 [70] | 66.4 ± 0.5 [50] | 51.5 ± 0.5 [30] | 3 |  |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +3.21 | 0.000232 | 0.0195 | 0.00391 | 0.363 |
| Causal + LSQ | 9 | +3.39 | 0.00694 | 0.236 | 0.00391 | 0.363 |
| Causal + budget | 9 | +23.66 | 0.000597 | 0.0401 | 0.00391 | 0.363 |
| Causal (fold) | 9 | +27.40 | 0.000186 | 0.0162 | 0.00391 | 0.363 |
| Top-score + LSQ (uniform) | 9 | +0.97 | 0.00745 | 0.246 | 0.00781 | 0.363 |
| k-means + LSQ | 9 | +3.85 | 0.000418 | 0.0301 | 0.00391 | 0.363 |
| Random + LSQ | 9 | +2.92 | 0.00107 | 0.0582 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=1) + seq | 9 | -3.83 | 4.75e-05 | 0.00423 | 0.00391 | 0.363 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | -2.22 | 0.0339 | 0.779 | 0.0391 | 0.977 |
| Causal + LSQ + seq | 9 | -2.15 | 0.0717 | 1 | 0.0391 | 0.977 |
| Causal + budget + seq | 9 | -1.22 | 0.383 | 1 | 0.301 | 1 |
| Causal (fold) + seq | 9 | -1.58 | 0.247 | 1 | 0.301 | 1 |
| Top-score + LSQ (uniform) + seq | 9 | -2.81 | 0.0032 | 0.131 | 0.0117 | 0.363 |
| k-means + LSQ + seq | 9 | -2.43 | 0.00254 | 0.115 | 0.00391 | 0.363 |
| Random + LSQ + seq | 9 | -2.27 | 0.0598 | 1 | 0.156 | 1 |
| L1-norm + LSQ (uniform) | 9 | +1.71 | 0.00125 | 0.0652 | 0.00391 | 0.363 |
| L1-norm + mask (uniform) | 9 | +13.43 | 0.00486 | 0.19 | 0.00391 | 0.363 |
| L1-norm + LSQ (budget) | 9 | +0.27 | 0.254 | 1 | 0.32 | 1 |
| L1-norm + mask (budget) | 9 | +13.17 | 0.00549 | 0.197 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (uniform) | 9 | +2.97 | 0.00972 | 0.301 | 0.00391 | 0.363 |
| BN-|gamma| + mask (uniform) | 9 | +19.15 | 0.000986 | 0.0562 | 0.00391 | 0.363 |
| BN-|gamma| + LSQ (budget) | 9 | +3.16 | 0.00128 | 0.0653 | 0.00391 | 0.363 |
| BN-|gamma| + mask (budget) | 9 | +17.59 | 0.00136 | 0.0672 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (uniform) | 9 | +1.36 | 0.00254 | 0.115 | 0.00781 | 0.363 |
| Taylor-FO + mask (uniform) | 9 | +12.01 | 0.0115 | 0.344 | 0.00391 | 0.363 |
| Taylor-FO + LSQ (budget) | 9 | +0.43 | 0.152 | 1 | 0.164 | 1 |
| Taylor-FO + mask (budget) | 9 | +9.92 | 0.0205 | 0.533 | 0.00391 | 0.363 |
| HRank + LSQ (uniform) | 9 | +6.93 | 0.000217 | 0.0184 | 0.00391 | 0.363 |
| HRank + mask (uniform) | 9 | +20.40 | 0.00034 | 0.0273 | 0.00391 | 0.363 |
| HRank + LSQ (budget) | 9 | +5.95 | 0.000353 | 0.0278 | 0.00391 | 0.363 |
| HRank + mask (budget) | 9 | +19.24 | 0.000731 | 0.0446 | 0.00391 | 0.363 |
| CHIP + LSQ (uniform) | 9 | +6.36 | 0.000887 | 0.0532 | 0.00391 | 0.363 |
| CHIP + mask (uniform) | 9 | +18.62 | 0.000351 | 0.0278 | 0.00391 | 0.363 |
| CHIP + LSQ (budget) | 9 | +4.87 | 0.00106 | 0.0582 | 0.00391 | 0.363 |
| CHIP + mask (budget) | 9 | +15.92 | 0.00201 | 0.0942 | 0.00391 | 0.363 |
| FPGM + LSQ (uniform) | 9 | +1.80 | 0.000645 | 0.0413 | 0.00391 | 0.363 |
| FPGM + mask (uniform) | 9 | +15.75 | 0.0027 | 0.115 | 0.00391 | 0.363 |
| FPGM + LSQ (budget) | 9 | +0.55 | 0.0454 | 0.953 | 0.0273 | 0.711 |
| FPGM + mask (budget) | 9 | +13.97 | 0.00424 | 0.17 | 0.00391 | 0.363 |
| Act-variance + LSQ (uniform) | 9 | +2.33 | 0.000646 | 0.0413 | 0.00391 | 0.363 |
| Act-variance + mask (uniform) | 9 | +17.42 | 0.000405 | 0.0296 | 0.00391 | 0.363 |
| Act-variance + LSQ (budget) | 9 | +2.65 | 3.47e-05 | 0.00316 | 0.00391 | 0.363 |
| Act-variance + mask (budget) | 9 | +15.51 | 0.000578 | 0.0399 | 0.00391 | 0.363 |
| Act-energy + LSQ (uniform) | 9 | +3.00 | 0.000214 | 0.0184 | 0.00391 | 0.363 |
| Act-energy + mask (uniform) | 9 | +17.60 | 0.000284 | 0.0233 | 0.00391 | 0.363 |
| Act-energy + LSQ (budget) | 9 | +2.57 | 0.000372 | 0.0279 | 0.00391 | 0.363 |
| Act-energy + mask (budget) | 9 | +15.36 | 0.000934 | 0.0551 | 0.00391 | 0.363 |
| Random + LSQ (uniform) | 9 | +2.92 | 0.00107 | 0.0582 | 0.00391 | 0.363 |
| Random + mask (uniform) | 9 | +18.64 | 0.000616 | 0.0405 | 0.00391 | 0.363 |
| Random + LSQ (budget) | 9 | +4.17 | 0.000995 | 0.0562 | 0.00391 | 0.363 |
| Random + mask (budget) | 9 | +21.20 | 0.000257 | 0.0213 | 0.00391 | 0.363 |
| ID (QR) + LSQ (uniform) | 9 | +1.17 | 0.000694 | 0.043 | 0.00391 | 0.363 |
| ID (QR) + mask (uniform) | 9 | +16.71 | 0.000567 | 0.0397 | 0.00391 | 0.363 |
| ID (QR) + LSQ (budget) | 9 | +0.82 | 0.00538 | 0.197 | 0.0195 | 0.547 |
| ID (QR) + mask (budget) | 9 | +14.47 | 0.00155 | 0.0745 | 0.00391 | 0.363 |
| ThiNet + LSQ (uniform) | 9 | +0.35 | 0.163 | 1 | 0.234 | 1 |
| ThiNet + mask (uniform) | 9 | +11.80 | 0.00059 | 0.0401 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) | 9 | +0.85 | 0.00801 | 0.256 | 0.00391 | 0.363 |
| ThiNet + mask (budget) | 9 | +11.37 | 0.000945 | 0.0551 | 0.00391 | 0.363 |
| Top-score + mask (uniform) | 9 | +9.60 | 0.0133 | 0.387 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 9 | +7.93 | 0.0216 | 0.541 | 0.00781 | 0.363 |
| k-means + LSQ (uniform) | 9 | +3.85 | 0.000418 | 0.0301 | 0.00391 | 0.363 |
| k-means + mask (uniform) | 9 | +19.25 | 0.000364 | 0.0278 | 0.00391 | 0.363 |
| k-means + LSQ (budget) | 9 | +3.95 | 0.000358 | 0.0278 | 0.00391 | 0.363 |
| k-means + mask (budget) | 9 | +17.95 | 0.00134 | 0.0672 | 0.00391 | 0.363 |
| L1-norm + LSQ (uniform) + seq | 9 | -2.52 | 0.0186 | 0.504 | 0.0391 | 0.977 |
| L1-norm + LSQ (budget) + seq | 9 | -2.93 | 0.00532 | 0.197 | 0.0195 | 0.547 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | -0.44 | 0.804 | 1 | 0.91 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 9 | -0.25 | 0.886 | 1 | 0.91 | 1 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -2.70 | 0.00513 | 0.195 | 0.0117 | 0.363 |
| Taylor-FO + LSQ (budget) + seq | 9 | -3.74 | 3.71e-05 | 0.00334 | 0.00391 | 0.363 |
| HRank + LSQ (uniform) + seq | 9 | +5.74 | 0.0384 | 0.845 | 0.0547 | 1 |
| HRank + LSQ (budget) + seq | 9 | +3.76 | 0.115 | 1 | 0.25 | 1 |
| CHIP + LSQ (uniform) + seq | 9 | +6.86 | 0.0312 | 0.75 | 0.0547 | 1 |
| CHIP + LSQ (budget) + seq | 9 | +4.15 | 0.121 | 1 | 0.25 | 1 |
| FPGM + LSQ (uniform) + seq | 9 | -2.73 | 0.0167 | 0.467 | 0.0391 | 0.977 |
| FPGM + LSQ (budget) + seq | 9 | -3.28 | 0.0025 | 0.115 | 0.0117 | 0.363 |
| Act-variance + LSQ (uniform) + seq | 9 | -0.66 | 0.696 | 1 | 0.91 | 1 |
| Act-variance + LSQ (budget) + seq | 9 | -0.78 | 0.642 | 1 | 0.652 | 1 |
| Act-energy + LSQ (uniform) + seq | 9 | -0.43 | 0.795 | 1 | 0.91 | 1 |
| Act-energy + LSQ (budget) + seq | 9 | -1.09 | 0.441 | 1 | 0.426 | 1 |
| Random + LSQ (uniform) + seq | 9 | -2.27 | 0.0598 | 1 | 0.156 | 1 |
| Random + LSQ (budget) + seq | 9 | -1.63 | 0.226 | 1 | 0.129 | 1 |
| ID (QR) + LSQ (uniform) + seq | 9 | -1.80 | 0.191 | 1 | 0.25 | 1 |
| ID (QR) + LSQ (budget) + seq | 9 | -2.58 | 0.046 | 0.953 | 0.0391 | 0.977 |
| ThiNet + LSQ (uniform) + seq | 9 | -4.52 | 1.27e-07 | 1.18e-05 | 0.00391 | 0.363 |
| ThiNet + LSQ (budget) + seq | 9 | -4.12 | 3.05e-06 | 0.000281 | 0.00391 | 0.363 |
| Top-score + LSQ (budget) + seq | 9 | -3.83 | 4.75e-05 | 0.00423 | 0.00391 | 0.363 |
| k-means + LSQ (uniform) + seq | 9 | -2.43 | 0.00254 | 0.115 | 0.00391 | 0.363 |
| k-means + LSQ (budget) + seq | 9 | -3.14 | 0.000337 | 0.0273 | 0.00781 | 0.363 |
| DeepAbstract + LSQ (uniform) + seq | 9 | -2.74 | 0.000378 | 0.028 | 0.00391 | 0.363 |
| DeepAbstract + LSQ (budget) + seq | 9 | -2.92 | 0.000614 | 0.0405 | 0.00391 | 0.363 |

## VGG-16-BN / CIFAR-10 — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 30 | 50 | 70 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 91.6 ± 0.4 [70] | 90.9 ± 0.2 [50] | 87.0 ± 0.3 [30] | 3 | ours |
| Causal + LSQ + budget (s=0.3) | 91.3 ± 0.2 [70] | 89.3 ± 0.5 [50] | 84.2 ± 0.3 [30] | 3 | 0.383 |
| Causal + LSQ | 90.5 ± 0.1 [70] | 87.6 ± 0.1 [50] | 79.8 ± 1.0 [30] | 3 | 0.383 |
| Causal + budget | 90.2 ± 0.2 [70] | 84.6 ± 0.7 [50] | 66.2 ± 3.5 [30] | 3 | 0.383 |
| Causal (fold) | 86.8 ± 0.9 [70] | 77.2 ± 0.9 [50] | 51.9 ± 1.4 [30] | 3 | 0.383 |
| Top-score + LSQ (uniform) | 90.9 ± 0.1 [70] | 88.4 ± 0.3 [50] | 82.6 ± 0.2 [30] | 3 | 0.383 |
| k-means + LSQ | 90.4 ± 0.3 [70] | 87.4 ± 0.7 [50] | 79.9 ± 0.4 [30] | 3 | 0.383 |
| Random + LSQ | 90.1 ± 0.2 [70] | 86.9 ± 1.1 [50] | 78.6 ± 0.1 [30] | 3 | 0.383 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 91.8 ± 0.3 [70] | 90.8 ± 0.6 [50] | 87.0 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor+min0.3] | 91.2 ± 0.6 [70] | 89.2 ± 0.6 [50] | 84.7 ± 0.3 [30] | 3 |  |
| Causal + budget [floor+min0.3] | 89.8 ± 0.5 [70] | 84.8 ± 0.8 [50] | 67.5 ± 2.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 91.8 ± 0.3 [70] | 90.8 ± 0.4 [50] | 87.1 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) [floor] | 91.1 ± 0.6 [70] | 89.3 ± 0.5 [50] | 84.2 ± 0.3 [30] | 3 |  |
| Causal + budget [floor] | 90.0 ± 0.4 [70] | 84.5 ± 0.9 [50] | 66.2 ± 3.5 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal] | 92.1 ± 0.1 [70] | 91.2 ± 0.3 [50] | 87.3 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval2048] | 92.1 ± 0.1 [70] | 91.3 ± 0.2 [50] | 87.6 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:eval5120] | 92.1 ± 0.1 [70] | 91.3 ± 0.2 [50] | 87.6 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train2048] | 92.2 ± 0.2 [70] | 91.4 ± 0.3 [50] | 87.8 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) [profile:bnrecal recal:train320] | 92.2 ± 0.2 [70] | 91.5 ± 0.2 [50] | 87.5 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 92.9 ± 0.0 [70] | 92.5 ± 0.2 [50] | 90.5 ± 0.2 [30] | 3 | 0.383 |
| Causal + LSQ + budget (s=0.3) + seq | 92.9 ± 0.3 [70] | 91.9 ± 0.5 [50] | 89.7 ± 0.2 [30] | 3 | 0.383 |
| Causal + LSQ + seq | 92.5 ± 0.1 [70] | 91.0 ± 0.2 [50] | 86.3 ± 0.1 [30] | 3 | 1 |
| Causal + budget + seq | 92.9 ± 0.1 [70] | 92.3 ± 0.2 [50] | 89.7 ± 0.2 [30] | 3 | 0.383 |
| Causal (fold) + seq | 92.4 ± 0.2 [70] | 91.0 ± 0.1 [50] | 86.1 ± 0.1 [30] | 3 | 1 |
| Top-score + LSQ (uniform) + seq | 92.6 ± 0.1 [70] | 90.9 ± 0.2 [50] | 86.6 ± 0.3 [30] | 3 | 1 |
| k-means + LSQ + seq | 92.3 ± 0.2 [70] | 90.6 ± 0.2 [50] | 85.7 ± 0.3 [30] | 3 | 1 |
| Random + LSQ + seq | 92.1 ± 0.1 [70] | 90.3 ± 0.2 [50] | 85.9 ± 0.2 [30] | 3 | 1 |
| Causal + LSQ + budget (s=1) + seq [floor+min0.3] | 93.0 ± 0.1 [70] | 92.5 ± 0.1 [50] | 90.1 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor+min0.3] | 92.8 ± 0.5 [70] | 91.9 ± 0.5 [50] | 89.5 ± 0.0 [30] | 3 |  |
| Causal + budget + seq [floor+min0.3] | 92.9 ± 0.3 [70] | 92.2 ± 0.3 [50] | 89.5 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [floor] | 92.9 ± 0.1 [70] | 92.5 ± 0.1 [50] | 90.5 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=0.3) + seq [floor] | 92.8 ± 0.5 [70] | 92.0 ± 0.5 [50] | 89.7 ± 0.2 [30] | 3 |  |
| Causal + budget + seq [floor] | 93.0 ± 0.1 [70] | 92.2 ± 0.1 [50] | 89.7 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal] | 93.3 ± 0.1 [70] | 92.7 ± 0.1 [50] | 90.8 ± 0.6 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval2048] | 93.2 ± 0.1 [70] | 92.8 ± 0.1 [50] | 90.9 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:eval5120] | 93.2 ± 0.1 [70] | 92.8 ± 0.1 [50] | 90.9 ± 0.3 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train2048] | 93.2 ± 0.1 [70] | 92.7 ± 0.1 [50] | 90.8 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + seq [profile:bnrecal recal:train320] | 93.3 ± 0.2 [70] | 92.9 ± 0.1 [50] | 90.7 ± 0.2 [30] | 3 |  |
| L1-norm + LSQ (uniform) | 91.2 ± 0.3 [70] | 88.8 ± 0.4 [50] | 83.4 ± 0.4 [30] | 3 | 0.383 |
| L1-norm + mask (uniform) | 89.5 ± 0.2 [70] | 81.5 ± 2.2 [50] | 61.9 ± 3.6 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) | 91.8 ± 0.5 [70] | 91.2 ± 0.2 [50] | 87.4 ± 0.6 [30] | 3 | 0.527 |
| L1-norm + mask (budget) | 90.7 ± 0.8 [70] | 87.8 ± 0.5 [50] | 72.5 ± 3.3 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (uniform) | 90.8 ± 0.1 [70] | 88.4 ± 0.2 [50] | 81.6 ± 0.5 [30] | 3 | 0.383 |
| BN-|gamma| + mask (uniform) | 88.7 ± 0.4 [70] | 80.6 ± 2.1 [50] | 59.9 ± 0.2 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (budget) | 91.5 ± 0.2 [70] | 90.3 ± 0.5 [50] | 85.7 ± 0.5 [30] | 3 | 0.383 |
| BN-|gamma| + mask (budget) | 90.7 ± 0.5 [70] | 87.6 ± 1.0 [50] | 70.4 ± 2.1 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (uniform) | 90.9 ± 0.3 [70] | 88.3 ± 0.4 [50] | 82.8 ± 0.6 [30] | 3 | 0.383 |
| Taylor-FO + mask (uniform) | 89.8 ± 0.4 [70] | 82.9 ± 0.6 [50] | 66.5 ± 2.3 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (budget) | 91.5 ± 0.4 [70] | 90.7 ± 0.3 [50] | 86.8 ± 0.6 [30] | 3 | 1 |
| Taylor-FO + mask (budget) | 90.6 ± 0.9 [70] | 88.9 ± 0.9 [50] | 75.2 ± 1.8 [30] | 3 | 0.383 |
| HRank + LSQ (uniform) | 90.0 ± 0.1 [70] | 86.1 ± 0.2 [50] | 78.1 ± 0.2 [30] | 3 | 0.383 |
| HRank + mask (uniform) | 87.3 ± 0.4 [70] | 77.7 ± 1.0 [50] | 55.1 ± 5.4 [30] | 3 | 0.383 |
| HRank + LSQ (budget) | 91.1 ± 0.3 [70] | 89.4 ± 0.2 [50] | 83.2 ± 0.1 [30] | 3 | 0.383 |
| HRank + mask (budget) | 89.4 ± 0.8 [70] | 84.1 ± 0.8 [50] | 61.9 ± 7.1 [30] | 3 | 0.383 |
| CHIP + LSQ (uniform) | 91.0 ± 0.1 [70] | 87.9 ± 0.1 [50] | 81.0 ± 0.6 [30] | 3 | 0.383 |
| CHIP + mask (uniform) | 89.2 ± 0.1 [70] | 81.2 ± 0.5 [50] | 63.3 ± 1.3 [30] | 3 | 0.383 |
| CHIP + LSQ (budget) | 91.6 ± 0.4 [70] | 90.4 ± 0.3 [50] | 86.1 ± 0.5 [30] | 3 | 0.527 |
| CHIP + mask (budget) | 90.8 ± 0.5 [70] | 87.5 ± 1.5 [50] | 74.9 ± 0.6 [30] | 3 | 0.383 |
| FPGM + LSQ (uniform) | 91.4 ± 0.1 [70] | 89.3 ± 0.1 [50] | 82.4 ± 1.0 [30] | 3 | 0.383 |
| FPGM + mask (uniform) | 89.6 ± 0.4 [70] | 81.8 ± 2.1 [50] | 58.5 ± 5.0 [30] | 3 | 0.383 |
| FPGM + LSQ (budget) | 91.8 ± 0.5 [70] | 91.2 ± 0.2 [50] | 87.4 ± 0.4 [30] | 3 | 0.383 |
| FPGM + mask (budget) | 90.6 ± 0.8 [70] | 87.8 ± 0.8 [50] | 71.2 ± 4.0 [30] | 3 | 0.383 |
| Act-variance + LSQ (uniform) | 90.7 ± 0.2 [70] | 88.1 ± 0.3 [50] | 81.6 ± 0.4 [30] | 3 | 0.383 |
| Act-variance + mask (uniform) | 88.8 ± 0.6 [70] | 82.0 ± 0.5 [50] | 65.1 ± 0.2 [30] | 3 | 0.383 |
| Act-variance + LSQ (budget) | 91.5 ± 0.4 [70] | 90.5 ± 0.2 [50] | 86.0 ± 0.3 [30] | 3 | 0.383 |
| Act-variance + mask (budget) | 90.1 ± 0.9 [70] | 87.4 ± 0.5 [50] | 71.6 ± 1.2 [30] | 3 | 0.383 |
| Act-energy + LSQ (uniform) | 90.6 ± 0.2 [70] | 87.8 ± 0.2 [50] | 81.1 ± 0.2 [30] | 3 | 0.383 |
| Act-energy + mask (uniform) | 88.6 ± 0.4 [70] | 81.2 ± 0.6 [50] | 64.1 ± 1.0 [30] | 3 | 0.383 |
| Act-energy + LSQ (budget) | 91.5 ± 0.4 [70] | 90.4 ± 0.1 [50] | 85.4 ± 0.2 [30] | 3 | 0.383 |
| Act-energy + mask (budget) | 90.1 ± 0.9 [70] | 87.4 ± 0.4 [50] | 70.7 ± 1.3 [30] | 3 | 0.383 |
| Random + LSQ (uniform) | 90.1 ± 0.2 [70] | 86.9 ± 1.1 [50] | 78.6 ± 0.1 [30] | 3 | 0.383 |
| Random + mask (uniform) | 87.6 ± 0.8 [70] | 78.6 ± 2.1 [50] | 54.9 ± 2.0 [30] | 3 | 0.383 |
| Random + LSQ (budget) | 91.1 ± 0.2 [70] | 87.9 ± 1.2 [50] | 80.8 ± 1.6 [30] | 3 | 0.383 |
| Random + mask (budget) | 89.2 ± 1.1 [70] | 81.7 ± 0.4 [50] | 57.1 ± 8.1 [30] | 3 | 0.383 |
| ID (QR) + LSQ (uniform) | 90.9 ± 0.2 [70] | 88.5 ± 0.2 [50] | 83.1 ± 0.4 [30] | 3 | 0.383 |
| ID (QR) + mask (uniform) | 89.0 ± 0.2 [70] | 82.0 ± 0.1 [50] | 65.6 ± 1.2 [30] | 3 | 0.383 |
| ID (QR) + LSQ (budget) | 91.7 ± 0.5 [70] | 90.8 ± 0.3 [50] | 86.8 ± 0.2 [30] | 3 | 1 |
| ID (QR) + mask (budget) | 90.4 ± 0.6 [70] | 88.3 ± 0.2 [50] | 74.1 ± 1.3 [30] | 3 | 0.383 |
| ThiNet + LSQ (uniform) | 90.8 ± 0.1 [70] | 88.7 ± 0.1 [50] | 83.4 ± 0.4 [30] | 3 | 0.383 |
| ThiNet + mask (uniform) | 89.4 ± 0.1 [70] | 84.6 ± 0.4 [50] | 72.8 ± 0.4 [30] | 3 | 0.383 |
| ThiNet + LSQ (budget) | 91.8 ± 0.3 [70] | 90.8 ± 0.0 [50] | 87.0 ± 0.3 [30] | 3 | 1 |
| ThiNet + mask (budget) | 90.8 ± 0.7 [70] | 88.6 ± 0.3 [50] | 77.7 ± 0.3 [30] | 3 | 0.383 |
| Top-score + mask (uniform) | 89.9 ± 0.2 [70] | 83.9 ± 1.6 [50] | 68.2 ± 1.4 [30] | 3 | 0.383 |
| Top-score + LSQ (budget) | 91.6 ± 0.4 [70] | 90.9 ± 0.2 [50] | 87.0 ± 0.3 [30] | 3 | 1 |
| Top-score + mask (budget) | 90.7 ± 0.7 [70] | 89.4 ± 0.2 [50] | 78.6 ± 0.1 [30] | 3 | 0.383 |
| k-means + LSQ (uniform) | 90.4 ± 0.3 [70] | 87.4 ± 0.7 [50] | 79.9 ± 0.4 [30] | 3 | 0.383 |
| k-means + mask (uniform) | 87.9 ± 0.4 [70] | 80.0 ± 0.3 [50] | 63.4 ± 3.2 [30] | 3 | 0.383 |
| k-means + LSQ (budget) | 91.4 ± 0.0 [70] | 90.2 ± 0.4 [50] | 84.8 ± 0.4 [30] | 3 | 0.383 |
| k-means + mask (budget) | 90.5 ± 0.6 [70] | 87.5 ± 1.3 [50] | 67.9 ± 1.3 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) [floor+min0.3] | 91.8 ± 0.3 [70] | 91.0 ± 0.5 [50] | 86.8 ± 0.7 [30] | 3 |  |
| L1-norm + mask (budget) [floor+min0.3] | 91.1 ± 0.3 [70] | 87.4 ± 0.4 [50] | 70.3 ± 2.9 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) [floor+min0.3] | 91.8 ± 0.2 [70] | 90.2 ± 0.4 [50] | 85.6 ± 0.4 [30] | 3 |  |
| BN-|gamma| + mask (budget) [floor+min0.3] | 91.0 ± 0.2 [70] | 87.4 ± 0.7 [50] | 68.9 ± 2.8 [30] | 3 |  |
| Taylor-FO + LSQ (budget) [floor+min0.3] | 91.8 ± 0.3 [70] | 90.5 ± 0.6 [50] | 86.5 ± 0.5 [30] | 3 |  |
| Taylor-FO + mask (budget) [floor+min0.3] | 91.1 ± 0.5 [70] | 88.8 ± 1.3 [50] | 74.0 ± 0.5 [30] | 3 |  |
| HRank + LSQ (budget) [floor+min0.3] | 91.4 ± 0.2 [70] | 89.3 ± 0.4 [50] | 82.6 ± 0.4 [30] | 3 |  |
| HRank + mask (budget) [floor+min0.3] | 89.9 ± 0.4 [70] | 83.5 ± 1.2 [50] | 47.6 ± 9.8 [30] | 3 |  |
| CHIP + LSQ (budget) [floor+min0.3] | 91.8 ± 0.5 [70] | 90.3 ± 0.6 [50] | 85.9 ± 0.5 [30] | 3 |  |
| CHIP + mask (budget) [floor+min0.3] | 91.0 ± 0.9 [70] | 87.3 ± 1.1 [50] | 73.5 ± 0.7 [30] | 3 |  |
| FPGM + LSQ (budget) [floor+min0.3] | 91.9 ± 0.4 [70] | 91.1 ± 0.5 [50] | 86.8 ± 0.6 [30] | 3 |  |
| FPGM + mask (budget) [floor+min0.3] | 91.0 ± 0.0 [70] | 87.8 ± 0.4 [50] | 68.4 ± 3.5 [30] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 91.8 ± 0.2 [70] | 90.5 ± 0.3 [50] | 85.7 ± 0.5 [30] | 3 |  |
| Act-variance + mask (budget) [floor+min0.3] | 91.0 ± 0.2 [70] | 87.4 ± 0.7 [50] | 72.7 ± 2.1 [30] | 3 |  |
| Act-energy + LSQ (budget) [floor+min0.3] | 91.8 ± 0.3 [70] | 90.4 ± 0.5 [50] | 85.4 ± 0.4 [30] | 3 |  |
| Act-energy + mask (budget) [floor+min0.3] | 90.9 ± 0.2 [70] | 87.2 ± 0.8 [50] | 72.0 ± 1.8 [30] | 3 |  |
| Random + LSQ (budget) [floor+min0.3] | 91.1 ± 0.4 [70] | 88.2 ± 1.5 [50] | 80.6 ± 1.9 [30] | 3 |  |
| Random + mask (budget) [floor+min0.3] | 89.5 ± 1.6 [70] | 83.2 ± 1.9 [50] | 58.8 ± 4.5 [30] | 3 |  |
| ID (QR) + LSQ (budget) [floor+min0.3] | 91.9 ± 0.4 [70] | 90.8 ± 0.5 [50] | 86.6 ± 0.2 [30] | 3 |  |
| ID (QR) + mask (budget) [floor+min0.3] | 91.0 ± 0.3 [70] | 88.0 ± 0.8 [50] | 73.7 ± 0.8 [30] | 3 |  |
| ThiNet + LSQ (budget) [floor+min0.3] | 91.8 ± 0.2 [70] | 90.6 ± 0.4 [50] | 86.8 ± 0.2 [30] | 3 |  |
| ThiNet + mask (budget) [floor+min0.3] | 91.2 ± 0.2 [70] | 88.5 ± 0.5 [50] | 78.2 ± 0.7 [30] | 3 |  |
| Top-score + LSQ (budget) [floor+min0.3] | 91.8 ± 0.3 [70] | 90.8 ± 0.6 [50] | 87.0 ± 0.6 [30] | 3 |  |
| Top-score + mask (budget) [floor+min0.3] | 91.4 ± 0.3 [70] | 89.4 ± 0.8 [50] | 77.0 ± 0.8 [30] | 3 |  |
| k-means + LSQ (budget) [floor+min0.3] | 91.9 ± 0.3 [70] | 90.1 ± 0.2 [50] | 84.2 ± 0.7 [30] | 3 |  |
| k-means + mask (budget) [floor+min0.3] | 91.3 ± 0.5 [70] | 87.6 ± 0.6 [50] | 71.0 ± 3.5 [30] | 3 |  |
| L1-norm + LSQ (uniform) + seq | 92.4 ± 0.0 [70] | 91.0 ± 0.1 [50] | 87.1 ± 0.6 [30] | 3 | 1 |
| L1-norm + LSQ (budget) + seq | 92.9 ± 0.0 [70] | 92.5 ± 0.1 [50] | 90.3 ± 0.4 [30] | 3 | 0.383 |
| BN-|gamma| + LSQ (uniform) + seq | 92.3 ± 0.1 [70] | 91.0 ± 0.2 [50] | 87.0 ± 0.2 [30] | 3 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 92.8 ± 0.1 [70] | 92.4 ± 0.3 [50] | 89.9 ± 0.2 [30] | 3 | 0.383 |
| Taylor-FO + LSQ (uniform) + seq | 92.5 ± 0.3 [70] | 90.9 ± 0.2 [50] | 86.9 ± 0.7 [30] | 3 | 1 |
| Taylor-FO + LSQ (budget) + seq | 92.9 ± 0.1 [70] | 92.5 ± 0.2 [50] | 90.6 ± 0.2 [30] | 3 | 0.383 |
| HRank + LSQ (uniform) + seq | 91.9 ± 0.1 [70] | 89.1 ± 0.2 [50] | 82.8 ± 0.4 [30] | 3 | 0.629 |
| HRank + LSQ (budget) + seq | 92.5 ± 0.1 [70] | 91.7 ± 0.2 [50] | 88.1 ± 0.2 [30] | 3 | 0.383 |
| CHIP + LSQ (uniform) + seq | 92.3 ± 0.1 [70] | 90.1 ± 0.1 [50] | 85.0 ± 0.3 [30] | 3 | 1 |
| CHIP + LSQ (budget) + seq | 92.8 ± 0.1 [70] | 92.2 ± 0.2 [50] | 89.4 ± 0.3 [30] | 3 | 0.383 |
| FPGM + LSQ (uniform) + seq | 92.4 ± 0.1 [70] | 90.9 ± 0.2 [50] | 86.3 ± 0.5 [30] | 3 | 1 |
| FPGM + LSQ (budget) + seq | 92.9 ± 0.1 [70] | 92.4 ± 0.2 [50] | 90.3 ± 0.2 [30] | 3 | 0.383 |
| Act-variance + LSQ (uniform) + seq | 92.5 ± 0.2 [70] | 90.9 ± 0.2 [50] | 86.6 ± 0.7 [30] | 3 | 1 |
| Act-variance + LSQ (budget) + seq | 92.9 ± 0.1 [70] | 92.4 ± 0.2 [50] | 90.1 ± 0.2 [30] | 3 | 0.383 |
| Act-energy + LSQ (uniform) + seq | 92.3 ± 0.1 [70] | 90.7 ± 0.3 [50] | 86.4 ± 0.4 [30] | 3 | 1 |
| Act-energy + LSQ (budget) + seq | 92.8 ± 0.1 [70] | 92.3 ± 0.3 [50] | 89.9 ± 0.2 [30] | 3 | 0.383 |
| Random + LSQ (uniform) + seq | 92.1 ± 0.1 [70] | 90.3 ± 0.2 [50] | 85.9 ± 0.2 [30] | 3 | 1 |
| Random + LSQ (budget) + seq | 92.7 ± 0.3 [70] | 91.7 ± 0.4 [50] | 88.6 ± 0.2 [30] | 3 | 0.383 |
| ID (QR) + LSQ (uniform) + seq | 92.6 ± 0.1 [70] | 91.1 ± 0.1 [50] | 87.9 ± 0.4 [30] | 3 | 0.383 |
| ID (QR) + LSQ (budget) + seq | 92.9 ± 0.2 [70] | 92.5 ± 0.1 [50] | 90.3 ± 0.5 [30] | 3 | 0.383 |
| ThiNet + LSQ (uniform) + seq | 92.4 ± 0.0 [70] | 91.2 ± 0.3 [50] | 87.8 ± 0.1 [30] | 3 | 0.383 |
| ThiNet + LSQ (budget) + seq | 92.9 ± 0.0 [70] | 92.6 ± 0.2 [50] | 90.4 ± 0.1 [30] | 3 | 0.383 |
| Top-score + LSQ (budget) + seq | 92.9 ± 0.0 [70] | 92.5 ± 0.2 [50] | 90.5 ± 0.2 [30] | 3 | 0.383 |
| k-means + LSQ (uniform) + seq | 92.3 ± 0.2 [70] | 90.6 ± 0.2 [50] | 85.7 ± 0.3 [30] | 3 | 1 |
| k-means + LSQ (budget) + seq | 92.7 ± 0.1 [70] | 92.3 ± 0.2 [50] | 89.8 ± 0.2 [30] | 3 | 0.383 |
| DeepAbstract + LSQ (uniform) + seq | 92.3 ± 0.3 [70] | 90.5 ± 0.3 [50] | 86.2 ± 0.3 [30] | 3 | 1 |
| DeepAbstract + LSQ (budget) + seq | 92.8 ± 0.1 [70] | 92.2 ± 0.3 [50] | 89.8 ± 0.3 [30] | 3 | 0.383 |
| L1-norm + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.1 [70] | 92.4 ± 0.1 [50] | 90.0 ± 0.2 [30] | 3 |  |
| BN-|gamma| + LSQ (budget) + seq [floor+min0.3] | 92.9 ± 0.2 [70] | 92.3 ± 0.2 [50] | 89.7 ± 0.4 [30] | 3 |  |
| Taylor-FO + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.2 [70] | 92.4 ± 0.1 [50] | 90.1 ± 0.2 [30] | 3 |  |
| HRank + LSQ (budget) + seq [floor+min0.3] | 92.8 ± 0.2 [70] | 91.6 ± 0.4 [50] | 87.7 ± 0.2 [30] | 3 |  |
| CHIP + LSQ (budget) + seq [floor+min0.3] | 92.9 ± 0.1 [70] | 92.1 ± 0.3 [50] | 89.1 ± 0.3 [30] | 3 |  |
| FPGM + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.1 [70] | 92.3 ± 0.1 [50] | 89.9 ± 0.3 [30] | 3 |  |
| Act-variance + LSQ (budget) + seq [floor+min0.3] | 92.9 ± 0.1 [70] | 92.3 ± 0.3 [50] | 89.7 ± 0.3 [30] | 3 |  |
| Act-energy + LSQ (budget) + seq [floor+min0.3] | 92.9 ± 0.1 [70] | 92.2 ± 0.3 [50] | 89.8 ± 0.2 [30] | 3 |  |
| Random + LSQ (budget) + seq [floor+min0.3] | 92.7 ± 0.3 [70] | 91.6 ± 0.4 [50] | 88.4 ± 0.2 [30] | 3 |  |
| ID (QR) + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.2 [70] | 92.4 ± 0.1 [50] | 90.2 ± 0.4 [30] | 3 |  |
| ThiNet + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.1 [70] | 92.4 ± 0.2 [50] | 90.2 ± 0.1 [30] | 3 |  |
| Top-score + LSQ (budget) + seq [floor+min0.3] | 93.0 ± 0.1 [70] | 92.5 ± 0.1 [50] | 90.1 ± 0.2 [30] | 3 |  |
| k-means + LSQ (budget) + seq [floor+min0.3] | 92.8 ± 0.3 [70] | 92.2 ± 0.1 [50] | 89.5 ± 0.3 [30] | 3 |  |
| DeepAbstract + LSQ (budget) + seq [floor+min0.3] | 92.9 ± 0.2 [70] | 92.1 ± 0.1 [50] | 89.5 ± 0.2 [30] | 3 |  |
| Causal + LSQ + budget (s=1) + KD20 | 91.6 ± 0.4 [70] → ft 93.1 ± 0.1 | 90.9 ± 0.2 [50] → ft 92.9 ± 0.2 | 87.0 ± 0.3 [30] → ft 92.3 ± 0.2 | 3 | 1 |
| Taylor-FO + LSQ (budget) + KD20 | 91.5 ± 0.4 [70] → ft 93.0 ± 0.2 | 90.7 ± 0.3 [50] → ft 92.8 ± 0.1 | 86.8 ± 0.6 [30] → ft 92.2 ± 0.2 | 3 | 1 |
| CHIP + LSQ (budget) + KD20 | 91.6 ± 0.4 [70] → ft 92.8 ± 0.2 | 90.4 ± 0.3 [50] → ft 92.8 ± 0.2 | 86.1 ± 0.5 [30] → ft 92.1 ± 0.2 | 3 | 0.527 |
| L1-norm + LSQ (budget) + KD20 | 91.8 ± 0.5 [70] → ft 93.1 ± 0.1 | 91.2 ± 0.2 [50] → ft 92.9 ± 0.2 | 87.4 ± 0.6 [30] → ft 92.1 ± 0.2 | 3 | 0.527 |
| ID (QR) + LSQ (budget) + KD20 | 91.7 ± 0.5 [70] → ft 93.1 ± 0.2 | 90.8 ± 0.3 [50] → ft 92.7 ± 0.2 | 86.8 ± 0.2 [30] → ft 92.1 ± 0.2 | 3 | 1 |

### Ablations (VGG-16-BN / CIFAR-10 — FLOPs reduction (%))

| Ablation | 30 | 50 | 70 |
|---|---|---|---|
| causal_weight=0.0 | 91.3 ± 0.1 | 89.6 ± 0.4 | 84.5 ± 0.7 |
| causal_weight=0.25 | 91.4 ± 0.1 | 89.6 ± 0.9 | 84.6 ± 0.1 |
| causal_weight=0.5 | 91.1 ± 0.2 | 88.9 ± 1.3 | 83.8 ± 1.6 |
| causal_weight=0.75 | 90.9 ± 0.6 | 89.7 ± 0.5 | 85.0 ± 0.5 |
| causal_weight=1.0 | 91.1 ± 0.5 | 89.2 ± 0.3 | 83.7 ± 1.1 |
| reserve_share=0.0 | 91.2 ± 0.4 | 89.4 ± 0.7 | 81.3 ± 0.7 |
| reserve_share=0.3 | 91.1 ± 0.2 | 88.9 ± 1.3 | 83.8 ± 1.6 |
| reserve_share=0.5 | 91.3 ± 0.4 | 89.9 ± 0.1 | 85.0 ± 0.4 |
| reserve_share=0.7 | 91.6 ± 0.4 | 90.2 ± 0.9 | 85.8 ± 0.7 |
| reserve_share=1.0 | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| profile_samples=64 | 91.8 ± 0.5 | 90.4 ± 0.8 | 85.3 ± 0.6 |
| profile_samples=256 | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| profile_samples=1024 | 91.7 ± 0.5 | 90.4 ± 0.5 | 86.2 ± 1.2 |
| profile_samples=4096 | 91.4 ± 0.4 | 90.1 ± 0.4 | 86.9 ± 0.7 |
| calib_samples=256 | 91.7 ± 0.3 | 90.8 ± 0.4 | 86.8 ± 0.4 |
| calib_samples=2048 | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| calib_samples=8192 | 91.7 ± 0.5 | 89.8 ± 0.7 | 86.3 ± 0.9 |
| ridge=0.0001 | 91.5 ± 0.5 | 90.1 ± 1.0 | 86.3 ± 0.5 |
| ridge=0.001 | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| ridge=0.01 | 91.8 ± 0.1 | 90.6 ± 0.2 | 86.9 ± 0.4 |
| bn_recal=full | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| bn_recal=mean | 92.4 ± 0.1 | 91.3 ± 0.1 | 84.9 ± 1.0 |
| bn_recal=none | 93.2 ± 0.2 | 91.7 ± 0.2 | 84.9 ± 1.5 |
| fold=lsq | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| fold=sqrt | 91.6 ± 0.2 | 89.5 ± 0.6 | 77.9 ± 2.2 |
| fold=none | 90.6 ± 0.8 | 88.7 ± 0.6 | 77.1 ± 2.4 |
| objective=kl | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| objective=acc | 89.0 ± 2.1 | 86.8 ± 2.4 | 83.7 ± 1.0 |
| allocator=greedy | 91.3 ± 0.4 | 90.5 ± 0.3 | 86.6 ± 0.3 |
| allocator=dp | 92.0 ± 0.2 | 90.8 ± 0.4 | 87.2 ± 0.4 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=0.3) | 9 | +1.57 | 0.00388 | 0.244 | 0.00781 | 0.383 |
| Causal + LSQ | 9 | +3.90 | 0.00277 | 0.183 | 0.00391 | 0.383 |
| Causal + budget | 9 | +9.53 | 0.0122 | 0.563 | 0.00391 | 0.383 |
| Causal (fold) | 9 | +17.88 | 0.00408 | 0.25 | 0.00391 | 0.383 |
| Top-score + LSQ (uniform) | 9 | +2.54 | 0.00138 | 0.107 | 0.00391 | 0.383 |
| k-means + LSQ | 9 | +3.96 | 0.00205 | 0.147 | 0.00391 | 0.383 |
| Random + LSQ | 9 | +4.68 | 0.00185 | 0.137 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=1) + seq | 9 | -2.11 | 0.000484 | 0.0414 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=0.3) + seq | 9 | -1.66 | 0.000855 | 0.0692 | 0.00391 | 0.383 |
| Causal + LSQ + seq | 9 | -0.06 | 0.819 | 1 | 1 | 1 |
| Causal + budget + seq | 9 | -1.78 | 0.000155 | 0.0151 | 0.00391 | 0.383 |
| Causal (fold) + seq | 9 | +0.01 | 0.971 | 1 | 1 | 1 |
| Top-score + LSQ (uniform) + seq | 9 | -0.16 | 0.519 | 1 | 0.652 | 1 |
| k-means + LSQ + seq | 9 | +0.31 | 0.344 | 1 | 0.359 | 1 |
| Random + LSQ + seq | 9 | +0.46 | 0.112 | 1 | 0.129 | 1 |
| L1-norm + LSQ (uniform) | 9 | +2.06 | 0.00231 | 0.162 | 0.00391 | 0.383 |
| L1-norm + mask (uniform) | 9 | +12.22 | 0.00748 | 0.374 | 0.00391 | 0.383 |
| L1-norm + LSQ (budget) | 9 | -0.27 | 0.0325 | 0.844 | 0.0195 | 0.527 |
| L1-norm + mask (budget) | 9 | +6.21 | 0.0214 | 0.683 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (uniform) | 9 | +2.89 | 0.00257 | 0.177 | 0.00391 | 0.383 |
| BN-|gamma| + mask (uniform) | 9 | +13.47 | 0.00566 | 0.306 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (budget) | 9 | +0.66 | 0.0137 | 0.573 | 0.0117 | 0.383 |
| BN-|gamma| + mask (budget) | 9 | +6.99 | 0.0223 | 0.691 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (uniform) | 9 | +2.53 | 0.00126 | 0.101 | 0.00391 | 0.383 |
| Taylor-FO + mask (uniform) | 9 | +10.14 | 0.00659 | 0.343 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (budget) | 9 | +0.17 | 0.232 | 1 | 0.195 | 1 |
| Taylor-FO + mask (budget) | 9 | +4.92 | 0.0233 | 0.7 | 0.00391 | 0.383 |
| HRank + LSQ (uniform) | 9 | +5.16 | 0.00126 | 0.101 | 0.00391 | 0.383 |
| HRank + mask (uniform) | 9 | +16.48 | 0.00409 | 0.25 | 0.00391 | 0.383 |
| HRank + LSQ (budget) | 9 | +1.97 | 0.00426 | 0.25 | 0.00391 | 0.383 |
| HRank + mask (budget) | 9 | +11.38 | 0.0151 | 0.573 | 0.00391 | 0.383 |
| CHIP + LSQ (uniform) | 9 | +3.25 | 0.00334 | 0.217 | 0.00391 | 0.383 |
| CHIP + mask (uniform) | 9 | +11.98 | 0.00508 | 0.284 | 0.00391 | 0.383 |
| CHIP + LSQ (budget) | 9 | +0.48 | 0.0332 | 0.844 | 0.0195 | 0.527 |
| CHIP + mask (budget) | 9 | +5.46 | 0.0137 | 0.573 | 0.00391 | 0.383 |
| FPGM + LSQ (uniform) | 9 | +2.16 | 0.0106 | 0.506 | 0.00781 | 0.383 |
| FPGM + mask (uniform) | 9 | +13.24 | 0.0115 | 0.539 | 0.00391 | 0.383 |
| FPGM + LSQ (budget) | 9 | -0.26 | 0.0294 | 0.793 | 0.00781 | 0.383 |
| FPGM + mask (budget) | 9 | +6.67 | 0.024 | 0.7 | 0.00391 | 0.383 |
| Act-variance + LSQ (uniform) | 9 | +3.06 | 0.0016 | 0.12 | 0.00391 | 0.383 |
| Act-variance + mask (uniform) | 9 | +11.24 | 0.00404 | 0.25 | 0.00391 | 0.383 |
| Act-variance + LSQ (budget) | 9 | +0.55 | 0.0164 | 0.592 | 0.00391 | 0.383 |
| Act-variance + mask (budget) | 9 | +6.82 | 0.0143 | 0.573 | 0.00391 | 0.383 |
| Act-energy + LSQ (uniform) | 9 | +3.36 | 0.00149 | 0.113 | 0.00391 | 0.383 |
| Act-energy + mask (uniform) | 9 | +11.87 | 0.00367 | 0.235 | 0.00391 | 0.383 |
| Act-energy + LSQ (budget) | 9 | +0.74 | 0.0132 | 0.573 | 0.00391 | 0.383 |
| Act-energy + mask (budget) | 9 | +7.11 | 0.0157 | 0.58 | 0.00391 | 0.383 |
| Random + LSQ (uniform) | 9 | +4.68 | 0.00185 | 0.137 | 0.00391 | 0.383 |
| Random + mask (uniform) | 9 | +16.18 | 0.00482 | 0.275 | 0.00391 | 0.383 |
| Random + LSQ (budget) | 9 | +3.27 | 0.0062 | 0.329 | 0.00781 | 0.383 |
| Random + mask (budget) | 9 | +13.84 | 0.013 | 0.573 | 0.00391 | 0.383 |
| ID (QR) + LSQ (uniform) | 9 | +2.33 | 0.00128 | 0.101 | 0.00391 | 0.383 |
| ID (QR) + mask (uniform) | 9 | +10.96 | 0.00411 | 0.25 | 0.00391 | 0.383 |
| ID (QR) + LSQ (budget) | 9 | +0.09 | 0.305 | 1 | 0.359 | 1 |
| ID (QR) + mask (budget) | 9 | +5.60 | 0.0166 | 0.592 | 0.00391 | 0.383 |
| ThiNet + LSQ (uniform) | 9 | +2.22 | 0.000806 | 0.0661 | 0.00391 | 0.383 |
| ThiNet + mask (uniform) | 9 | +7.58 | 0.00263 | 0.177 | 0.00391 | 0.383 |
| ThiNet + LSQ (budget) | 9 | +0.01 | 0.889 | 1 | 1 | 1 |
| ThiNet + mask (budget) | 9 | +4.19 | 0.0124 | 0.563 | 0.00391 | 0.383 |
| Top-score + mask (uniform) | 9 | +9.19 | 0.00683 | 0.348 | 0.00391 | 0.383 |
| Top-score + LSQ (budget) | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Top-score + mask (budget) | 9 | +3.61 | 0.017 | 0.592 | 0.00391 | 0.383 |
| k-means + LSQ (uniform) | 9 | +3.96 | 0.00205 | 0.147 | 0.00391 | 0.383 |
| k-means + mask (uniform) | 9 | +12.76 | 0.00257 | 0.177 | 0.00391 | 0.383 |
| k-means + LSQ (budget) | 9 | +1.03 | 0.0142 | 0.573 | 0.0117 | 0.383 |
| k-means + mask (budget) | 9 | +7.91 | 0.0237 | 0.7 | 0.00391 | 0.383 |
| L1-norm + LSQ (uniform) + seq | 9 | -0.31 | 0.162 | 1 | 0.152 | 1 |
| L1-norm + LSQ (budget) + seq | 9 | -2.03 | 0.000376 | 0.0338 | 0.00391 | 0.383 |
| BN-|gamma| + LSQ (uniform) + seq | 9 | -0.26 | 0.15 | 1 | 0.164 | 1 |
| BN-|gamma| + LSQ (budget) + seq | 9 | -1.83 | 0.000293 | 0.0276 | 0.00391 | 0.383 |
| Taylor-FO + LSQ (uniform) + seq | 9 | -0.22 | 0.359 | 1 | 0.375 | 1 |
| Taylor-FO + LSQ (budget) + seq | 9 | -2.14 | 0.000482 | 0.0414 | 0.00391 | 0.383 |
| HRank + LSQ (uniform) + seq | 9 | +1.92 | 0.0181 | 0.596 | 0.0273 | 0.629 |
| HRank + LSQ (budget) + seq | 9 | -0.88 | 0.00015 | 0.0147 | 0.00391 | 0.383 |
| CHIP + LSQ (uniform) + seq | 9 | +0.73 | 0.111 | 1 | 0.129 | 1 |
| CHIP + LSQ (budget) + seq | 9 | -1.63 | 0.000156 | 0.0151 | 0.00391 | 0.383 |
| FPGM + LSQ (uniform) + seq | 9 | -0.01 | 0.957 | 1 | 1 | 1 |
| FPGM + LSQ (budget) + seq | 9 | -1.99 | 0.000388 | 0.0345 | 0.00391 | 0.383 |
| Act-variance + LSQ (uniform) + seq | 9 | -0.14 | 0.618 | 1 | 0.734 | 1 |
| Act-variance + LSQ (budget) + seq | 9 | -1.92 | 0.000297 | 0.0276 | 0.00391 | 0.383 |
| Act-energy + LSQ (uniform) + seq | 9 | +0.06 | 0.806 | 1 | 0.91 | 1 |
| Act-energy + LSQ (budget) + seq | 9 | -1.82 | 0.000245 | 0.0233 | 0.00391 | 0.383 |
| Random + LSQ (uniform) + seq | 9 | +0.46 | 0.112 | 1 | 0.129 | 1 |
| Random + LSQ (budget) + seq | 9 | -1.15 | 0.000447 | 0.0389 | 0.00391 | 0.383 |
| ID (QR) + LSQ (uniform) + seq | 9 | -0.68 | 0.00903 | 0.443 | 0.00781 | 0.383 |
| ID (QR) + LSQ (budget) + seq | 9 | -2.05 | 0.000505 | 0.0419 | 0.00391 | 0.383 |
| ThiNet + LSQ (uniform) + seq | 9 | -0.62 | 0.00526 | 0.289 | 0.0117 | 0.383 |
| ThiNet + LSQ (budget) + seq | 9 | -2.11 | 0.000306 | 0.0281 | 0.00391 | 0.383 |
| Top-score + LSQ (budget) + seq | 9 | -2.11 | 0.000484 | 0.0414 | 0.00391 | 0.383 |
| k-means + LSQ (uniform) + seq | 9 | +0.31 | 0.344 | 1 | 0.359 | 1 |
| k-means + LSQ (budget) + seq | 9 | -1.75 | 0.000319 | 0.0291 | 0.00391 | 0.383 |
| DeepAbstract + LSQ (uniform) + seq | 9 | +0.18 | 0.54 | 1 | 0.496 | 1 |
| DeepAbstract + LSQ (budget) + seq | 9 | -1.75 | 0.000425 | 0.0374 | 0.00391 | 0.383 |
| Causal + LSQ + budget (s=1) + KD20 | 9 | +0.00 | 1 | 1 | 1 | 1 |
| Taylor-FO + LSQ (budget) + KD20 | 9 | +0.17 | 0.232 | 1 | 0.195 | 1 |
| CHIP + LSQ (budget) + KD20 | 9 | +0.48 | 0.0332 | 0.844 | 0.0195 | 0.527 |
| L1-norm + LSQ (budget) + KD20 | 9 | -0.27 | 0.0325 | 0.844 | 0.0195 | 0.527 |
| ID (QR) + LSQ (budget) + KD20 | 9 | +0.09 | 0.305 | 1 | 0.359 | 1 |

## VGG-16-BN / CIFAR-10 — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 10 | 20 | 30 | 50 | 80 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| DeepAbstract | 9.9 ± 0.4 [1] | 13.5 ± 1.5 [4] | 20.0 ± 1.6 [9] | 55.0 ± 2.3 [25] | 86.7 ± 0.3 [64] | 3 | 0.000488 |
| Causal (fold) | 10.6 ± 0.7 [1] | 13.4 ± 0.9 [4] | 20.8 ± 1.6 [9] | 45.2 ± 2.1 [25] | 83.8 ± 2.4 [64] | 3 | 0.000488 |
| Causal + budget | 9.8 ± 0.6 [5] | 15.8 ± 4.4 [17] | 39.7 ± 7.5 [31] | 86.1 ± 2.0 [57] | 91.9 ± 0.3 [81] | 3 | 0.000488 |
| Causal + LSQ | 10.9 ± 2.2 [1] | 24.0 ± 1.8 [4] | 41.3 ± 2.1 [9] | 75.6 ± 1.2 [25] | 89.7 ± 0.1 [64] | 3 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 19.9 ± 1.4 [4] | 69.1 ± 2.0 [18] | 86.4 ± 0.9 [40] | 91.3 ± 0.2 [62] | 92.2 ± 0.2 [84] | 3 | 0.000488 |
| Causal + LSQ + budget (s=1) | 26.0 ± 0.8 [3] | 73.9 ± 2.4 [18] | 87.6 ± 0.8 [35] | 91.7 ± 0.2 [64] | 92.2 ± 0.1 [88] | 3 | ours |
| Top-score + LSQ (uniform) | 16.1 ± 1.0 [1] | 33.6 ± 2.3 [4] | 54.8 ± 0.8 [9] | 79.4 ± 0.4 [25] | 90.3 ± 0.0 [64] | 3 | 0.000488 |
| k-means + LSQ | 14.4 ± 0.6 [1] | 26.8 ± 1.8 [4] | 46.9 ± 1.9 [9] | 75.5 ± 1.4 [25] | 89.7 ± 0.2 [64] | 3 | 0.000488 |
| Random + LSQ | 12.1 ± 1.0 [1] | 22.9 ± 1.6 [4] | 40.3 ± 4.1 [9] | 75.4 ± 2.7 [25] | 89.6 ± 0.4 [64] | 3 | 0.000488 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| DeepAbstract | 15 | +37.25 | 4.97e-05 | 0.000348 | 6.1e-05 | 0.000488 |
| Causal (fold) | 15 | +39.52 | 2.11e-05 | 0.000169 | 6.1e-05 | 0.000488 |
| Causal + budget | 15 | +25.63 | 0.00108 | 0.00216 | 6.1e-05 | 0.000488 |
| Causal + LSQ | 15 | +25.96 | 0.000144 | 0.000867 | 6.1e-05 | 0.000488 |
| Causal + LSQ + budget (s=0.3) | 15 | +2.51 | 0.00425 | 0.00425 | 0.000427 | 0.000488 |
| Top-score + LSQ (uniform) | 15 | +19.43 | 0.000214 | 0.000867 | 6.1e-05 | 0.000488 |
| k-means + LSQ | 15 | +23.62 | 0.000162 | 0.000867 | 6.1e-05 | 0.000488 |
| Random + LSQ | 15 | +26.20 | 0.000183 | 0.000867 | 6.1e-05 | 0.000488 |

## vit_b_16 / ImageNet — FLOPs reduction (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | n | p (Holm) |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 ± 0.1 [80] | 75.9 ± 0.1 [70] | 60.3 ± 2.4 [60] | 3 | ours |
| Causal + LSQ (global) | 79.5 ± 0.1 [80] | 75.7 ± 0.3 [70] | 65.0 ± 0.5 [60] | 3 | 1 |
| Top-score + LSQ (uniform) | 77.7 ± 0.1 [80] | 73.8 ± 0.2 [70] | 67.7 ± 0.2 [60] | 3 | 1 |
| Causal + mask + budget | 69.5 ± 1.2 [80] | 27.9 ± 2.4 [70] | 2.8 ± 1.0 [60] | 3 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 73.5 ± 0.0 [80] | 60.3 ± 0.3 [70] | 42.8 ± 0.1 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 77.7 ± 0.1 [80] | 74.6 ± 0.0 [70] | 69.8 ± 0.1 [60] | 3 | 1 |
| Act-variance + LSQ (global) | 77.6 ± 0.0 [80] | 74.5 ± 0.0 [70] | 65.8 ± 0.0 [60] | 3 | 1 |
| Act-variance + LSQ (budget) | 79.3 ± 0.1 [80] | 74.5 ± 0.2 [70] | 52.2 ± 2.1 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) | 79.3 ± 0.1 [80] | 74.6 ± 0.2 [70] | 52.5 ± 1.7 [60] | 3 | 0.105 |
| Causal + mean-shift + budget | 76.4 ± 0.2 [80] | 61.6 ± 0.8 [70] | 25.0 ± 3.4 [60] | 3 | 0.105 |
| L1-norm + mask (global) | 0.3 ± 0.0 [80] | 0.2 ± 0.0 [70] | 0.2 ± 0.0 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) | 73.4 ± 0.0 [80] | 64.7 ± 0.0 [70] | 43.6 ± 0.1 [60] | 3 | 0.105 |
| Taylor-FO + mask (global) | 74.7 ± 0.4 [80] | 62.0 ± 2.5 [70] | 34.9 ± 7.3 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) | 77.8 ± 0.3 [80] | 73.9 ± 0.2 [70] | 68.4 ± 0.1 [60] | 3 | 1 |
| Random + LSQ (uniform) | 76.6 ± 0.1 [80] | 72.3 ± 0.1 [70] | 58.5 ± 2.9 [60] | 3 | 0.594 |
| ID (QR) + LSQ (uniform) | 78.1 ± 0.1 [80] | 74.8 ± 0.1 [70] | 69.7 ± 0.1 [60] | 3 | 1 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 79.9 ± 0.1 [80] | 76.0 ± 0.1 [70] | 66.7 ± 1.2 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 79.3 ± 0.1 [80] | 74.5 ± 0.3 [70] | 66.9 ± 0.7 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 79.3 ± 0.1 [80] | 74.6 ± 0.2 [70] | 67.3 ± 0.6 [60] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 79.9 ± 0.1 [80] | 75.9 ± 0.1 [70] | 60.3 ± 2.4 [60] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 79.3 ± 0.1 [80] | 74.5 ± 0.2 [70] | 52.2 ± 2.1 [60] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 79.3 ± 0.1 [80] | 74.6 ± 0.2 [70] | 52.5 ± 1.7 [60] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 79.6 ± 0.1 [80] | 73.5 ± 0.0 [70] | 44.9 ± 2.2 [60] | 3 | 0.105 |
| Causal + LSQ (global) + seq | 79.1 ± 0.1 [80] | 73.2 ± 0.3 [70] | 52.1 ± 0.8 [60] | 3 | 0.105 |
| Top-score + LSQ (uniform) + seq | 76.8 ± 0.1 [80] | 70.9 ± 0.2 [70] | 59.1 ± 0.5 [60] | 3 | 0.105 |
| VBP (Act-variance + mean-shift, global) + seq | 74.1 ± 0.0 [80] | 67.1 ± 0.2 [70] | 54.2 ± 0.2 [60] | 3 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 73.9 ± 0.2 [80] | 67.3 ± 0.2 [70] | 57.1 ± 0.3 [60] | 3 | 0.105 |
| Act-variance + LSQ (global) + seq | 74.1 ± 0.0 [80] | 67.1 ± 0.2 [70] | 54.2 ± 0.2 [60] | 3 | 0.105 |
| Act-variance + LSQ (budget) + seq | 79.1 ± 0.1 [80] | 72.6 ± 0.3 [70] | 43.0 ± 2.1 [60] | 3 | 0.105 |
| DVBP score + LSQ (budget) + seq | 79.1 ± 0.1 [80] | 72.7 ± 0.3 [70] | 44.3 ± 2.1 [60] | 3 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 70.7 ± 0.3 [80] | 55.1 ± 0.2 [70] | 29.3 ± 0.2 [60] | 3 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 76.6 ± 0.2 [80] | 69.7 ± 0.5 [70] | 57.3 ± 0.6 [60] | 3 | 0.105 |
| Random + LSQ (uniform) + seq | 74.5 ± 0.2 [80] | 66.4 ± 0.3 [70] | 47.7 ± 1.0 [60] | 3 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 77.1 ± 0.1 [80] | 71.3 ± 0.4 [70] | 62.1 ± 0.3 [60] | 3 | 0.684 |

### Ablations (vit_b_16 / ImageNet — FLOPs reduction (%))

| Ablation | 20 | 30 | 40 |
|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 79.9 ± 0.1 | 75.9 ± 0.1 | 63.3 ± 1.9 |
| seq[samples=8192] Act-variance + LSQ (global) | 76.2 ± 0.1 | 72.0 ± 0.1 | 63.9 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 79.6 ± 0.1 | 75.2 ± 0.3 | 65.2 ± 1.5 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 79.6 ± 0.0 | 75.2 ± 0.2 | 65.9 ± 1.4 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 79.9 ± 0.0 | 76.1 ± 0.1 | 65.4 ± 1.2 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 77.3 ± 0.0 | 74.8 ± 0.1 | 69.2 ± 0.1 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 79.7 ± 0.1 | 75.4 ± 0.3 | 67.3 ± 0.7 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 79.7 ± 0.1 | 75.4 ± 0.3 | 67.8 ± 0.8 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 9 | -1.38 | 0.164 | 0.985 | 0.82 | 1 |
| Top-score + LSQ (uniform) | 9 | -1.04 | 0.542 | 1 | 0.91 | 1 |
| Causal + mask + budget | 9 | +38.65 | 0.000677 | 0.0122 | 0.00391 | 0.105 |
| VBP (Act-variance + mean-shift, global) | 9 | +13.18 | 6.88e-05 | 0.00158 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) | 9 | -1.99 | 0.33 | 1 | 0.91 | 1 |
| Act-variance + LSQ (global) | 9 | -0.63 | 0.641 | 1 | 0.91 | 1 |
| Act-variance + LSQ (budget) | 9 | +3.36 | 0.0219 | 0.263 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) | 9 | +3.26 | 0.0225 | 0.263 | 0.00391 | 0.105 |
| Causal + mean-shift + budget | 9 | +17.68 | 0.00536 | 0.0804 | 0.00391 | 0.105 |
| L1-norm + mask (global) | 9 | +71.80 | 1e-08 | 2.71e-07 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) | 9 | +11.50 | 6.86e-05 | 0.00158 | 0.00391 | 0.105 |
| Taylor-FO + mask (global) | 9 | +14.86 | 0.00194 | 0.0311 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) | 9 | -1.35 | 0.461 | 1 | 0.91 | 1 |
| Random + LSQ (uniform) | 9 | +2.89 | 0.00981 | 0.137 | 0.0742 | 0.594 |
| ID (QR) + LSQ (uniform) | 9 | -2.17 | 0.275 | 1 | 0.91 | 1 |
| Causal + LSQ + budget (s=1) + seq | 9 | +6.04 | 0.0339 | 0.271 | 0.00391 | 0.105 |
| Causal + LSQ (global) + seq | 9 | +3.91 | 0.01 | 0.137 | 0.00391 | 0.105 |
| Top-score + LSQ (uniform) + seq | 9 | +3.11 | 0.00161 | 0.0274 | 0.00781 | 0.105 |
| VBP (Act-variance + mean-shift, global) + seq | 9 | +6.91 | 3.15e-06 | 8.2e-05 | 0.00391 | 0.105 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 9 | +5.92 | 0.000125 | 0.00263 | 0.00391 | 0.105 |
| Act-variance + LSQ (global) + seq | 9 | +6.91 | 3.15e-06 | 8.2e-05 | 0.00391 | 0.105 |
| Act-variance + LSQ (budget) + seq | 9 | +7.12 | 0.0242 | 0.263 | 0.00391 | 0.105 |
| DVBP score + LSQ (budget) + seq | 9 | +6.65 | 0.0226 | 0.263 | 0.00391 | 0.105 |
| L1-norm + LSQ (uniform) + seq | 9 | +20.32 | 0.000211 | 0.00421 | 0.00391 | 0.105 |
| Taylor-FO + LSQ (global) + seq | 9 | +4.16 | 0.000433 | 0.00822 | 0.00781 | 0.105 |
| Random + LSQ (uniform) + seq | 9 | +9.20 | 3.29e-05 | 0.00079 | 0.00391 | 0.105 |
| ID (QR) + LSQ (uniform) + seq | 9 | +1.86 | 0.105 | 0.737 | 0.0977 | 0.684 |

## vit_b_16 / ImageNet — units kept (%)

Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. p: paired Wilcoxon vs ours, Holm-corrected.

| Config | 20 | 30 | 40 | 50 | 60 | n | p (Holm) |
|---|---|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.8 ± 0.0 [87] | 80.0 ± 0.1 [81] | 78.3 ± 0.0 [75] | 74.4 ± 0.1 [68] | 64.7 ± 1.2 [62] | 3 | ours |
| Causal + LSQ (global) | 80.7 ± 0.0 [87] | 79.7 ± 0.1 [81] | 77.9 ± 0.1 [75] | 74.5 ± 0.3 [68] | 68.0 ± 0.6 [62] | 3 | 1 |
| Top-score + LSQ (uniform) | 79.6 ± 0.1 [87] | 78.0 ± 0.1 [81] | 75.9 ± 0.1 [75] | 73.0 ± 0.3 [68] | 69.2 ± 0.2 [62] | 3 | 1 |
| Causal + mask + budget | 79.1 ± 0.1 [87] | 71.7 ± 0.1 [81] | 48.6 ± 1.4 [75] | 19.0 ± 3.5 [68] | 3.6 ± 1.0 [62] | 3 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 78.5 ± 0.0 [87] | 74.3 ± 0.0 [81] | 65.5 ± 0.1 [75] | 58.6 ± 0.3 [68] | 46.0 ± 0.1 [62] | 3 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 79.2 ± 0.0 [87] | 77.7 ± 0.0 [81] | 76.0 ± 0.0 [75] | 73.9 ± 0.1 [68] | 71.1 ± 0.0 [62] | 3 | 1 |
| Act-variance + LSQ (global) | 79.2 ± 0.0 [87] | 77.9 ± 0.0 [81] | 76.3 ± 0.0 [75] | 73.9 ± 0.1 [68] | 67.9 ± 0.0 [62] | 3 | 0.933 |
| Act-variance + LSQ (budget) | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 72.9 ± 0.1 [68] | 55.8 ± 1.0 [62] | 3 | 0.00165 |
| DVBP score + LSQ (budget) | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 72.9 ± 0.2 [68] | 56.2 ± 1.2 [62] | 3 | 0.00165 |
| Causal + mean-shift + budget | 79.7 ± 0.1 [87] | 76.9 ± 0.1 [81] | 70.7 ± 0.4 [75] | 56.4 ± 0.2 [68] | 30.9 ± 1.0 [62] | 3 | 0.00165 |
| L1-norm + mask (global) | 4.6 ± 0.0 [87] | 0.3 ± 0.0 [81] | 0.3 ± 0.0 [75] | 0.2 ± 0.0 [68] | 0.2 ± 0.0 [62] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) | 77.2 ± 0.0 [87] | 73.9 ± 0.0 [81] | 69.7 ± 0.1 [75] | 62.0 ± 0.0 [68] | 48.2 ± 0.0 [62] | 3 | 0.00165 |
| Taylor-FO + mask (global) | 79.1 ± 0.0 [87] | 75.4 ± 0.3 [81] | 68.9 ± 0.9 [75] | 58.9 ± 4.2 [68] | 41.0 ± 8.1 [62] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) | 80.1 ± 0.1 [87] | 78.1 ± 0.2 [81] | 75.8 ± 0.2 [75] | 73.2 ± 0.1 [68] | 69.8 ± 0.1 [62] | 3 | 1 |
| Random + LSQ (uniform) | 78.7 ± 0.0 [87] | 76.8 ± 0.1 [81] | 74.3 ± 0.4 [75] | 71.1 ± 0.3 [68] | 65.4 ± 0.6 [62] | 3 | 0.00488 |
| ID (QR) + LSQ (uniform) | 79.8 ± 0.0 [87] | 78.3 ± 0.1 [81] | 76.5 ± 0.0 [75] | 74.2 ± 0.1 [68] | 71.0 ± 0.1 [62] | 3 | 1 |
| Causal + LSQ + budget (s=1) [floor+min0.3] | 80.8 ± 0.0 [87] | 80.0 ± 0.1 [81] | 78.3 ± 0.0 [75] | 74.5 ± 0.1 [68] | 68.7 ± 0.2 [62] | 3 |  |
| Act-variance + LSQ (budget) [floor+min0.3] | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 73.1 ± 0.2 [68] | 68.4 ± 0.2 [62] | 3 |  |
| DVBP score + LSQ (budget) [floor+min0.3] | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 73.0 ± 0.2 [68] | 68.6 ± 0.1 [62] | 3 |  |
| Causal + LSQ + budget (s=1) [floor] | 80.8 ± 0.0 [87] | 80.0 ± 0.1 [81] | 78.3 ± 0.0 [75] | 74.4 ± 0.1 [68] | 64.7 ± 1.2 [62] | 3 |  |
| Act-variance + LSQ (budget) [floor] | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 72.9 ± 0.1 [68] | 55.8 ± 1.0 [62] | 3 |  |
| DVBP score + LSQ (budget) [floor] | 80.6 ± 0.0 [87] | 79.6 ± 0.0 [81] | 77.3 ± 0.1 [75] | 72.9 ± 0.2 [68] | 56.2 ± 1.2 [62] | 3 |  |
| Causal + LSQ + budget (s=1) + seq | 80.7 ± 0.0 [87] | 79.8 ± 0.0 [81] | 77.5 ± 0.1 [75] | 70.8 ± 0.2 [68] | 52.4 ± 3.1 [62] | 3 | 0.00165 |
| Causal + LSQ (global) + seq | 80.6 ± 0.0 [87] | 79.4 ± 0.1 [81] | 76.8 ± 0.2 [75] | 71.1 ± 0.3 [68] | 58.2 ± 1.1 [62] | 3 | 0.00165 |
| Top-score + LSQ (uniform) + seq | 79.3 ± 0.1 [87] | 77.1 ± 0.1 [81] | 74.2 ± 0.1 [75] | 69.4 ± 0.2 [68] | 61.9 ± 0.5 [62] | 3 | 0.00165 |
| VBP (Act-variance + mean-shift, global) + seq | 79.0 ± 0.1 [87] | 74.6 ± 0.0 [81] | 71.1 ± 0.1 [75] | 65.5 ± 0.3 [68] | 56.9 ± 0.3 [62] | 3 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 79.1 ± 0.1 [87] | 74.3 ± 0.0 [81] | 70.8 ± 0.2 [75] | 65.7 ± 0.3 [68] | 59.6 ± 0.2 [62] | 3 | 0.00165 |
| Act-variance + LSQ (global) + seq | 79.0 ± 0.1 [87] | 74.6 ± 0.0 [81] | 71.1 ± 0.1 [75] | 65.5 ± 0.3 [68] | 56.9 ± 0.3 [62] | 3 | 0.00165 |
| Act-variance + LSQ (budget) + seq | 80.4 ± 0.0 [87] | 79.4 ± 0.1 [81] | 76.8 ± 0.3 [75] | 70.0 ± 0.1 [68] | 48.8 ± 2.6 [62] | 3 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 80.4 ± 0.0 [87] | 79.4 ± 0.1 [81] | 76.7 ± 0.2 [75] | 70.2 ± 0.2 [68] | 50.0 ± 3.0 [62] | 3 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 76.2 ± 0.1 [87] | 71.5 ± 0.3 [81] | 64.0 ± 0.3 [75] | 51.2 ± 0.1 [68] | 34.0 ± 0.3 [62] | 3 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 79.8 ± 0.0 [87] | 77.1 ± 0.2 [81] | 73.2 ± 0.5 [75] | 67.8 ± 0.5 [68] | 60.4 ± 0.3 [62] | 3 | 0.00488 |
| Random + LSQ (uniform) + seq | 77.8 ± 0.1 [87] | 74.9 ± 0.2 [81] | 70.6 ± 0.1 [75] | 63.5 ± 0.6 [68] | 51.5 ± 0.7 [62] | 3 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 79.4 ± 0.1 [87] | 77.3 ± 0.1 [81] | 74.2 ± 0.1 [75] | 70.0 ± 0.3 [68] | 64.5 ± 0.2 [62] | 3 | 0.00275 |

### Ablations (vit_b_16 / ImageNet — units kept (%))

| Ablation | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| seq[samples=8192] Causal + LSQ + budget (s=1) [floor+min0.3] | 80.8 ± 0.0 | 80.1 ± 0.1 | 78.4 ± 0.1 | 74.1 ± 0.1 | 65.4 ± 0.2 |
| seq[samples=8192] Act-variance + LSQ (global) | 79.2 ± 0.0 | 76.4 ± 0.2 | 74.6 ± 0.1 | 71.1 ± 0.2 | 65.7 ± 0.1 |
| seq[samples=8192] Act-variance + LSQ (budget) [floor+min0.3] | 80.7 ± 0.0 | 79.8 ± 0.0 | 77.8 ± 0.1 | 73.5 ± 0.1 | 67.1 ± 0.2 |
| seq[samples=8192] DVBP score + LSQ (budget) [floor+min0.3] | 80.7 ± 0.0 | 79.8 ± 0.0 | 77.8 ± 0.1 | 73.6 ± 0.1 | 67.8 ± 0.2 |
| seq[samples=8192,head=keep] Causal + LSQ + budget (s=1) [floor+min0.3] | 80.8 ± 0.0 | 80.1 ± 0.0 | 78.6 ± 0.1 | 74.4 ± 0.1 | 66.9 ± 0.2 |
| seq[samples=8192,head=keep] Act-variance + LSQ (global) | 79.2 ± 0.0 | 77.5 ± 0.1 | 76.3 ± 0.0 | 74.2 ± 0.1 | 70.5 ± 0.1 |
| seq[samples=8192,head=keep] Act-variance + LSQ (budget) [floor+min0.3] | 80.7 ± 0.0 | 79.9 ± 0.0 | 78.0 ± 0.1 | 73.8 ± 0.2 | 68.4 ± 0.1 |
| seq[samples=8192,head=keep] DVBP score + LSQ (budget) [floor+min0.3] | 80.6 ± 0.0 | 79.9 ± 0.0 | 78.0 ± 0.1 | 74.0 ± 0.1 | 69.1 ± 0.2 |

Paired tests vs **Causal + LSQ + budget (s=1)** (pairs = seeds × targets):

| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| Causal + LSQ (global) | 15 | -0.51 | 0.2 | 1 | 0.639 | 1 |
| Top-score + LSQ (uniform) | 15 | +0.51 | 0.469 | 1 | 0.33 | 1 |
| Causal + mask + budget | 15 | +31.25 | 0.00025 | 0.00374 | 6.1e-05 | 0.00165 |
| VBP (Act-variance + mean-shift, global) | 15 | +11.06 | 9.92e-06 | 0.000189 | 6.1e-05 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) | 15 | +0.06 | 0.947 | 1 | 0.33 | 1 |
| Act-variance + LSQ (global) | 15 | +0.66 | 0.247 | 1 | 0.156 | 0.933 |
| Act-variance + LSQ (budget) | 15 | +2.41 | 0.0157 | 0.132 | 6.1e-05 | 0.00165 |
| DVBP score + LSQ (budget) | 15 | +2.32 | 0.0147 | 0.132 | 6.1e-05 | 0.00165 |
| Causal + mean-shift + budget | 15 | +12.71 | 0.00148 | 0.0193 | 6.1e-05 | 0.00165 |
| L1-norm + mask (global) | 15 | +74.57 | 1.91e-17 | 5.17e-16 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) | 15 | +9.45 | 2.18e-06 | 4.59e-05 | 6.1e-05 | 0.00165 |
| Taylor-FO + mask (global) | 15 | +11.00 | 0.000329 | 0.0046 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) | 15 | +0.26 | 0.731 | 1 | 0.33 | 1 |
| Random + LSQ (uniform) | 15 | +2.41 | 0.000138 | 0.0022 | 0.00061 | 0.00488 |
| ID (QR) + LSQ (uniform) | 15 | -0.31 | 0.712 | 1 | 0.33 | 1 |
| Causal + LSQ + budget (s=1) + seq | 15 | +3.41 | 0.0169 | 0.132 | 6.1e-05 | 0.00165 |
| Causal + LSQ (global) + seq | 15 | +2.44 | 0.0015 | 0.0193 | 6.1e-05 | 0.00165 |
| Top-score + LSQ (uniform) + seq | 15 | +3.27 | 2.61e-07 | 6.27e-06 | 6.1e-05 | 0.00165 |
| VBP (Act-variance + mean-shift, global) + seq | 15 | +6.22 | 2.33e-07 | 6.06e-06 | 6.1e-05 | 0.00165 |
| DVBP + OB2C (denoised var + LSQ, global) + seq | 15 | +5.74 | 3.83e-07 | 8.81e-06 | 6.1e-05 | 0.00165 |
| Act-variance + LSQ (global) + seq | 15 | +6.22 | 2.33e-07 | 6.06e-06 | 6.1e-05 | 0.00165 |
| Act-variance + LSQ (budget) + seq | 15 | +4.57 | 0.0114 | 0.115 | 6.1e-05 | 0.00165 |
| DVBP score + LSQ (budget) + seq | 15 | +4.30 | 0.0104 | 0.115 | 6.1e-05 | 0.00165 |
| L1-norm + LSQ (uniform) + seq | 15 | +16.27 | 1.73e-05 | 0.000311 | 6.1e-05 | 0.00165 |
| Taylor-FO + LSQ (global) + seq | 15 | +3.99 | 2.54e-06 | 5.09e-05 | 0.000653 | 0.00488 |
| Random + LSQ (uniform) + seq | 15 | +7.95 | 1.6e-06 | 3.52e-05 | 6.1e-05 | 0.00165 |
| ID (QR) + LSQ (uniform) + seq | 15 | +2.58 | 3.92e-05 | 0.000666 | 0.000305 | 0.00275 |

## Cost (wall-clock seconds, mean ± std over runs)

### deit_b|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c8192 | 42.32 ± 12.84 | 60 |
| actvar+seq:budget | 0.00 ± 0.00 | 72 |
| actvar+seq:eval | 94.38 ± 10.44 | 168 |
| actvar+seq:recal | 0.00 ± 0.00 | 168 |
| actvar+seq:repair | 135.09 ± 83.53 | 168 |
| actvar+seq:select | 0.06 ± 0.06 | 168 |
| actvar:budget | 0.00 ± 0.00 | 72 |
| actvar:eval | 94.53 ± 10.42 | 120 |
| actvar:recal | 0.00 ± 0.00 | 120 |
| actvar:repair | 0.14 ± 0.08 | 120 |
| actvar:select | 0.06 ± 0.06 | 120 |
| causal+seq:budget | 12.74 ± 48.27 | 132 |
| causal+seq:eval | 85.18 ± 24.49 | 180 |
| causal+seq:recal | 0.00 ± 0.00 | 180 |
| causal+seq:repair | 76.77 ± 91.19 | 180 |
| causal+seq:select | 0.12 ± 0.19 | 180 |
| causal+seq:seq | 26.47 ± 12.58 | 60 |
| causal:budget | 91.93 ± 442.98 | 180 |
| causal:eval | 87.34 ± 22.71 | 228 |
| causal:recal | 0.00 ± 0.00 | 228 |
| causal:repair | 2.77 ± 10.99 | 228 |
| causal:select | 0.09 ± 0.15 | 228 |
| dvbp+seq:budget | 0.00 ± 0.00 | 72 |
| dvbp+seq:eval | 94.38 ± 10.39 | 96 |
| dvbp+seq:recal | 0.00 ± 0.00 | 96 |
| dvbp+seq:repair | 123.12 ± 84.56 | 96 |
| dvbp+seq:select | 0.25 ± 0.50 | 96 |
| dvbp:budget | 0.00 ± 0.00 | 72 |
| dvbp:eval | 94.37 ± 10.42 | 96 |
| dvbp:recal | 0.00 ± 0.00 | 96 |
| dvbp:repair | 0.16 ± 0.07 | 96 |
| dvbp:select | 0.24 ± 0.48 | 96 |
| fingerprints | 4.78 ± 0.57 | 60 |
| id+seq:eval | 94.77 ± 10.99 | 24 |
| id+seq:recal | 0.00 ± 0.00 | 24 |
| id+seq:repair | 39.16 ± 0.39 | 24 |
| id+seq:select | 0.06 ± 0.06 | 24 |
| id:eval | 94.80 ± 10.99 | 24 |
| id:recal | 0.00 ± 0.00 | 24 |
| id:repair | 0.23 ± 0.08 | 24 |
| id:select | 4.47 ± 12.08 | 24 |
| l1+seq:eval | 94.68 ± 10.87 | 24 |
| l1+seq:recal | 0.00 ± 0.00 | 24 |
| l1+seq:repair | 39.12 ± 0.39 | 24 |
| l1+seq:select | 0.07 ± 0.07 | 24 |
| l1:eval | 94.87 ± 10.73 | 48 |
| l1:recal | 0.00 ± 0.00 | 48 |
| l1:repair | 0.12 ± 0.11 | 48 |
| l1:select | 0.06 ± 0.06 | 48 |
| random+seq:eval | 94.74 ± 11.03 | 24 |
| random+seq:recal | 0.00 ± 0.00 | 24 |
| random+seq:repair | 39.15 ± 0.39 | 24 |
| random+seq:select | 0.06 ± 0.06 | 24 |
| random:eval | 94.89 ± 11.15 | 24 |
| random:recal | 0.00 ± 0.00 | 24 |
| random:repair | 0.22 ± 0.07 | 24 |
| random:select | 0.06 ± 0.06 | 24 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_dvbp | 1.48 ± 0.02 | 36 |
| score_id | 35.18 ± 7.17 | 3 |
| score_l1 | 0.00 ± 0.00 | 3 |
| score_taylor | 7.98 ± 0.15 | 3 |
| scores_causal | 2247.83 ± 22.25 | 60 |
| sensitivity_profile | 139.00 ± 49.10 | 27 |
| taylor+seq:eval | 95.01 ± 10.70 | 24 |
| taylor+seq:recal | 0.00 ± 0.00 | 24 |
| taylor+seq:repair | 39.14 ± 0.39 | 24 |
| taylor+seq:select | 0.06 ± 0.06 | 24 |
| taylor:eval | 95.12 ± 10.56 | 48 |
| taylor:recal | 0.00 ± 0.00 | 48 |
| taylor:repair | 0.13 ± 0.13 | 48 |
| taylor:select | 0.06 ± 0.06 | 48 |

### deit_s|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c8192 | 14.63 ± 3.94 | 60 |
| actvar+seq:budget | 0.00 ± 0.00 | 72 |
| actvar+seq:eval | 42.91 ± 1.25 | 168 |
| actvar+seq:recal | 0.00 ± 0.00 | 168 |
| actvar+seq:repair | 44.94 ± 28.64 | 168 |
| actvar+seq:select | 0.03 ± 0.05 | 168 |
| actvar:budget | 0.00 ± 0.00 | 72 |
| actvar:eval | 42.48 ± 0.86 | 120 |
| actvar:recal | 0.00 ± 0.00 | 120 |
| actvar:repair | 0.07 ± 0.04 | 120 |
| actvar:select | 0.03 ± 0.05 | 120 |
| causal+seq:budget | 3.65 ± 15.16 | 132 |
| causal+seq:eval | 40.85 ± 6.60 | 180 |
| causal+seq:recal | 0.00 ± 0.00 | 180 |
| causal+seq:repair | 26.42 ± 32.54 | 180 |
| causal+seq:select | 0.08 ± 0.13 | 180 |
| causal+seq:seq | 8.39 ± 3.50 | 60 |
| causal:budget | 17.53 ± 86.22 | 180 |
| causal:eval | 40.66 ± 5.65 | 228 |
| causal:recal | 0.00 ± 0.00 | 228 |
| causal:repair | 1.33 ± 5.10 | 228 |
| causal:select | 0.06 ± 0.10 | 228 |
| dvbp+seq:budget | 0.00 ± 0.00 | 72 |
| dvbp+seq:eval | 42.90 ± 1.08 | 96 |
| dvbp+seq:recal | 0.00 ± 0.00 | 96 |
| dvbp+seq:repair | 40.77 ± 28.94 | 96 |
| dvbp+seq:select | 0.11 ± 0.44 | 96 |
| dvbp:budget | 0.00 ± 0.00 | 72 |
| dvbp:eval | 42.41 ± 0.77 | 96 |
| dvbp:recal | 0.00 ± 0.00 | 96 |
| dvbp:repair | 0.08 ± 0.04 | 96 |
| dvbp:select | 0.12 ± 0.34 | 96 |
| fingerprints | 4.52 ± 0.67 | 60 |
| id+seq:eval | 43.13 ± 0.76 | 24 |
| id+seq:recal | 0.00 ± 0.00 | 24 |
| id+seq:repair | 12.02 ± 0.15 | 24 |
| id+seq:select | 0.04 ± 0.06 | 24 |
| id:eval | 42.82 ± 0.82 | 24 |
| id:recal | 0.00 ± 0.00 | 24 |
| id:repair | 0.10 ± 0.03 | 24 |
| id:select | 1.08 ± 3.22 | 24 |
| l1+seq:eval | 43.39 ± 1.17 | 24 |
| l1+seq:recal | 0.00 ± 0.00 | 24 |
| l1+seq:repair | 12.01 ± 0.15 | 24 |
| l1+seq:select | 0.04 ± 0.06 | 24 |
| l1:eval | 42.93 ± 0.87 | 48 |
| l1:recal | 0.00 ± 0.00 | 48 |
| l1:repair | 0.06 ± 0.04 | 48 |
| l1:select | 0.02 ± 0.05 | 48 |
| random+seq:eval | 43.07 ± 0.84 | 24 |
| random+seq:recal | 0.00 ± 0.00 | 24 |
| random+seq:repair | 12.01 ± 0.14 | 24 |
| random+seq:select | 0.01 ± 0.03 | 24 |
| random:eval | 42.91 ± 0.82 | 24 |
| random:recal | 0.00 ± 0.00 | 24 |
| random:repair | 0.10 ± 0.02 | 24 |
| random:select | 0.02 ± 0.04 | 24 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_dvbp | 0.62 ± 0.75 | 36 |
| score_id | 8.30 ± 5.17 | 3 |
| score_l1 | 0.00 ± 0.00 | 3 |
| score_taylor | 4.06 ± 0.10 | 3 |
| scores_causal | 446.61 ± 1.03 | 60 |
| sensitivity_profile | 50.09 ± 13.25 | 22 |
| taylor+seq:eval | 43.35 ± 1.14 | 24 |
| taylor+seq:recal | 0.00 ± 0.00 | 24 |
| taylor+seq:repair | 12.02 ± 0.15 | 24 |
| taylor+seq:select | 0.02 ± 0.05 | 24 |
| taylor:eval | 42.95 ± 0.93 | 48 |
| taylor:recal | 0.00 ± 0.00 | 48 |
| taylor:repair | 0.06 ± 0.05 | 48 |
| taylor:select | 0.03 ± 0.06 | 48 |

### deit_t|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c8192 | 9.96 ± 0.75 | 36 |
| actvar+seq:budget | 0.00 ± 0.00 | 72 |
| actvar+seq:eval | 42.38 ± 1.44 | 168 |
| actvar+seq:recal | 0.00 ± 0.00 | 168 |
| actvar+seq:repair | 20.24 ± 13.42 | 168 |
| actvar+seq:select | 0.01 ± 0.04 | 168 |
| actvar:budget | 0.00 ± 0.00 | 72 |
| actvar:eval | 42.89 ± 1.65 | 120 |
| actvar:recal | 0.00 ± 0.00 | 120 |
| actvar:repair | 0.06 ± 0.03 | 120 |
| actvar:select | 0.01 ± 0.03 | 120 |
| causal+seq:budget | 0.00 ± 0.00 | 72 |
| causal+seq:eval | 42.89 ± 1.53 | 120 |
| causal+seq:recal | 0.00 ± 0.00 | 120 |
| causal+seq:repair | 18.70 ± 17.07 | 120 |
| causal+seq:select | 0.04 ± 0.09 | 120 |
| causal:budget | 7.45 ± 32.60 | 120 |
| causal:eval | 43.02 ± 1.61 | 168 |
| causal:recal | 0.00 ± 0.00 | 168 |
| causal:repair | 0.87 ± 3.13 | 168 |
| causal:select | 0.03 ± 0.07 | 168 |
| dvbp+seq:budget | 0.00 ± 0.00 | 72 |
| dvbp+seq:eval | 42.43 ± 1.37 | 96 |
| dvbp+seq:recal | 0.00 ± 0.00 | 96 |
| dvbp+seq:repair | 18.21 ± 13.44 | 96 |
| dvbp+seq:select | 0.12 ± 0.53 | 96 |
| dvbp:budget | 0.00 ± 0.00 | 72 |
| dvbp:eval | 42.71 ± 1.73 | 96 |
| dvbp:recal | 0.00 ± 0.00 | 96 |
| dvbp:repair | 0.07 ± 0.03 | 96 |
| dvbp:select | 0.15 ± 0.63 | 96 |
| fingerprints | 3.74 ± 0.45 | 36 |
| id+seq:eval | 43.61 ± 0.71 | 24 |
| id+seq:recal | 0.00 ± 0.00 | 24 |
| id+seq:repair | 4.82 ± 0.03 | 24 |
| id+seq:select | 0.00 ± 0.00 | 24 |
| id:eval | 43.61 ± 1.16 | 24 |
| id:recal | 0.00 ± 0.00 | 24 |
| id:repair | 0.07 ± 0.03 | 24 |
| id:select | 0.81 ± 2.23 | 24 |
| l1+seq:eval | 43.61 ± 0.58 | 24 |
| l1+seq:recal | 0.00 ± 0.00 | 24 |
| l1+seq:repair | 4.82 ± 0.03 | 24 |
| l1+seq:select | 0.00 ± 0.00 | 24 |
| l1:eval | 43.28 ± 1.29 | 48 |
| l1:recal | 0.00 ± 0.00 | 48 |
| l1:repair | 0.04 ± 0.02 | 48 |
| l1:select | 0.01 ± 0.04 | 48 |
| random+seq:eval | 43.70 ± 0.55 | 24 |
| random+seq:recal | 0.00 ± 0.00 | 24 |
| random+seq:repair | 4.83 ± 0.06 | 24 |
| random+seq:select | 0.02 ± 0.05 | 24 |
| random:eval | 43.66 ± 2.05 | 24 |
| random:recal | 0.00 ± 0.00 | 24 |
| random:repair | 0.08 ± 0.05 | 24 |
| random:select | 0.01 ± 0.04 | 24 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_dvbp | 0.74 ± 1.13 | 36 |
| score_id | 6.37 ± 2.00 | 3 |
| score_l1 | 0.00 ± 0.00 | 3 |
| score_taylor | 3.98 ± 0.04 | 3 |
| scores_causal | 112.04 ± 1.07 | 36 |
| sensitivity_profile | 27.54 ± 0.35 | 6 |
| taylor+seq:eval | 43.80 ± 0.71 | 24 |
| taylor+seq:recal | 0.00 ± 0.00 | 24 |
| taylor+seq:repair | 4.82 ± 0.03 | 24 |
| taylor+seq:select | 0.02 ± 0.05 | 24 |
| taylor:eval | 43.07 ± 1.34 | 48 |
| taylor:recal | 0.00 ± 0.00 | 48 |
| taylor:repair | 0.05 ± 0.04 | 48 |
| taylor:select | 0.00 ± 0.02 | 48 |

### mlp3|uci_digits

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 0.05 ± 0.02 | 20 |
| actenergy:budget | 0.00 ± 0.00 | 90 |
| actenergy:eval | 0.01 ± 0.00 | 180 |
| actenergy:recal | 0.00 ± 0.00 | 180 |
| actenergy:repair | 0.00 ± 0.00 | 180 |
| actenergy:select | 0.00 ± 0.00 | 180 |
| actvar:budget | 0.00 ± 0.00 | 90 |
| actvar:eval | 0.01 ± 0.00 | 180 |
| actvar:recal | 0.00 ± 0.00 | 180 |
| actvar:repair | 0.00 ± 0.00 | 180 |
| actvar:select | 0.00 ± 0.00 | 180 |
| causal:budget | 0.04 ± 0.12 | 135 |
| causal:eval | 0.01 ± 0.01 | 450 |
| causal:recal | 0.00 ± 0.00 | 450 |
| causal:repair | 0.01 ± 0.01 | 300 |
| causal:select | 0.00 ± 0.00 | 300 |
| causal:select_repair | 0.03 ± 0.06 | 150 |
| deepabstract:total | 0.20 ± 0.24 | 30 |
| fingerprints | 0.01 ± 0.00 | 10 |
| fpgm:budget | 0.00 ± 0.00 | 90 |
| fpgm:eval | 0.01 ± 0.00 | 180 |
| fpgm:recal | 0.00 ± 0.00 | 180 |
| fpgm:repair | 0.00 ± 0.00 | 180 |
| fpgm:select | 0.00 ± 0.00 | 180 |
| id:budget | 0.00 ± 0.00 | 90 |
| id:eval | 0.01 ± 0.00 | 180 |
| id:recal | 0.00 ± 0.00 | 180 |
| id:repair | 0.00 ± 0.00 | 180 |
| id:select | 0.00 ± 0.01 | 180 |
| kmeans:budget | 0.00 ± 0.00 | 90 |
| kmeans:eval | 0.01 ± 0.00 | 225 |
| kmeans:recal | 0.00 ± 0.00 | 225 |
| kmeans:repair | 0.01 ± 0.00 | 225 |
| kmeans:select | 0.13 ± 0.07 | 225 |
| l1:budget | 0.02 ± 0.04 | 90 |
| l1:eval | 0.01 ± 0.00 | 180 |
| l1:recal | 0.00 ± 0.00 | 180 |
| l1:repair | 0.01 ± 0.01 | 180 |
| l1:select | 0.00 ± 0.00 | 180 |
| random:budget | 0.00 ± 0.00 | 90 |
| random:eval | 0.01 ± 0.00 | 225 |
| random:recal | 0.00 ± 0.00 | 225 |
| random:repair | 0.00 ± 0.00 | 225 |
| random:select | 0.00 ± 0.00 | 225 |
| score_actenergy | 0.00 ± 0.00 | 10 |
| score_actvar | 0.00 ± 0.00 | 10 |
| score_fpgm | 0.00 ± 0.00 | 10 |
| score_id | 0.01 ± 0.04 | 10 |
| score_l1 | 0.00 ± 0.00 | 10 |
| score_taylor | 0.05 ± 0.07 | 10 |
| score_thinet | 0.01 ± 0.01 | 10 |
| scores_causal | 0.32 ± 0.18 | 20 |
| sensitivity_profile | 0.23 ± 0.14 | 40 |
| taylor:budget | 0.00 ± 0.00 | 90 |
| taylor:eval | 0.01 ± 0.00 | 180 |
| taylor:recal | 0.00 ± 0.00 | 180 |
| taylor:repair | 0.00 ± 0.00 | 180 |
| taylor:select | 0.00 ± 0.02 | 180 |
| thinet:budget | 0.00 ± 0.00 | 90 |
| thinet:eval | 0.01 ± 0.00 | 180 |
| thinet:recal | 0.00 ± 0.00 | 180 |
| thinet:repair | 0.00 ± 0.00 | 180 |
| thinet:select | 0.00 ± 0.00 | 180 |

### mlp5|uci_digits

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 0.07 ± 0.01 | 20 |
| actenergy:budget | 0.00 ± 0.00 | 90 |
| actenergy:eval | 0.02 ± 0.00 | 180 |
| actenergy:recal | 0.00 ± 0.00 | 180 |
| actenergy:repair | 0.01 ± 0.01 | 180 |
| actenergy:select | 0.00 ± 0.00 | 180 |
| actvar:budget | 0.00 ± 0.00 | 90 |
| actvar:eval | 0.02 ± 0.01 | 180 |
| actvar:recal | 0.00 ± 0.00 | 180 |
| actvar:repair | 0.01 ± 0.01 | 180 |
| actvar:select | 0.00 ± 0.00 | 180 |
| causal:budget | 0.10 ± 0.32 | 135 |
| causal:eval | 0.02 ± 0.00 | 450 |
| causal:recal | 0.00 ± 0.00 | 450 |
| causal:repair | 0.02 ± 0.02 | 300 |
| causal:select | 0.00 ± 0.01 | 300 |
| causal:select_repair | 0.05 ± 0.04 | 150 |
| deepabstract:total | 0.43 ± 0.26 | 30 |
| fingerprints | 0.01 ± 0.00 | 10 |
| fpgm:budget | 0.00 ± 0.00 | 90 |
| fpgm:eval | 0.02 ± 0.00 | 180 |
| fpgm:recal | 0.00 ± 0.00 | 180 |
| fpgm:repair | 0.01 ± 0.01 | 180 |
| fpgm:select | 0.00 ± 0.00 | 180 |
| id:budget | 0.00 ± 0.00 | 90 |
| id:eval | 0.02 ± 0.00 | 180 |
| id:recal | 0.00 ± 0.00 | 180 |
| id:repair | 0.01 ± 0.01 | 180 |
| id:select | 0.02 ± 0.07 | 180 |
| kmeans:budget | 0.00 ± 0.00 | 90 |
| kmeans:eval | 0.02 ± 0.00 | 225 |
| kmeans:recal | 0.00 ± 0.00 | 225 |
| kmeans:repair | 0.01 ± 0.01 | 225 |
| kmeans:select | 0.40 ± 0.24 | 225 |
| l1:budget | 0.03 ± 0.09 | 90 |
| l1:eval | 0.02 ± 0.00 | 180 |
| l1:recal | 0.00 ± 0.00 | 180 |
| l1:repair | 0.01 ± 0.02 | 180 |
| l1:select | 0.00 ± 0.00 | 180 |
| random:budget | 0.00 ± 0.00 | 90 |
| random:eval | 0.02 ± 0.00 | 225 |
| random:recal | 0.00 ± 0.00 | 225 |
| random:repair | 0.01 ± 0.01 | 225 |
| random:select | 0.00 ± 0.00 | 225 |
| score_actenergy | 0.00 ± 0.00 | 10 |
| score_actvar | 0.00 ± 0.00 | 10 |
| score_fpgm | 0.00 ± 0.00 | 10 |
| score_id | 0.29 ± 0.13 | 10 |
| score_l1 | 0.00 ± 0.00 | 10 |
| score_taylor | 0.03 ± 0.01 | 10 |
| score_thinet | 0.03 ± 0.03 | 10 |
| scores_causal | 0.94 ± 0.02 | 20 |
| sensitivity_profile | 0.51 ± 0.32 | 40 |
| taylor:budget | 0.00 ± 0.00 | 90 |
| taylor:eval | 0.02 ± 0.00 | 180 |
| taylor:recal | 0.00 ± 0.00 | 180 |
| taylor:repair | 0.01 ± 0.01 | 180 |
| taylor:select | 0.00 ± 0.01 | 180 |
| thinet:budget | 0.00 ± 0.00 | 90 |
| thinet:eval | 0.02 ± 0.00 | 180 |
| thinet:recal | 0.00 ± 0.00 | 180 |
| thinet:repair | 0.01 ± 0.01 | 180 |
| thinet:select | 0.00 ± 0.01 | 180 |

### resnet18|cifar10

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 1.09 ± 0.09 | 75 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 1.01 ± 0.05 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 4.04 ± 0.08 | 27 |
| actenergy+seq:select | 0.00 ± 0.00 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 36 |
| actenergy:eval | 1.07 ± 0.07 | 54 |
| actenergy:recal | 0.87 ± 0.05 | 54 |
| actenergy:repair | 0.02 ± 0.01 | 54 |
| actenergy:select | 0.00 ± 0.00 | 54 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 1.02 ± 0.05 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 4.04 ± 0.08 | 27 |
| actvar+seq:select | 0.00 ± 0.00 | 27 |
| actvar:budget | 0.00 ± 0.00 | 36 |
| actvar:eval | 1.08 ± 0.07 | 54 |
| actvar:recal | 0.88 ± 0.05 | 54 |
| actvar:repair | 0.03 ± 0.02 | 54 |
| actvar:select | 0.00 ± 0.00 | 54 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 1.02 ± 0.05 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 3.99 ± 0.07 | 27 |
| bn+seq:select | 0.00 ± 0.00 | 27 |
| bn:budget | 0.00 ± 0.00 | 36 |
| bn:eval | 1.03 ± 0.05 | 54 |
| bn:recal | 0.83 ± 0.03 | 54 |
| bn:repair | 0.02 ± 0.01 | 54 |
| bn:select | 0.00 ± 0.00 | 54 |
| causal+seq:budget | 0.22 ± 1.42 | 171 |
| causal+seq:eval | 1.09 ± 0.08 | 207 |
| causal+seq:recal | 0.00 ± 0.00 | 207 |
| causal+seq:repair | 2.35 ± 1.97 | 207 |
| causal+seq:select | 0.04 ± 0.04 | 207 |
| causal+seq:seq | 3.79 ± 0.16 | 99 |
| causal:budget | 5.85 ± 16.42 | 171 |
| causal:eval | 1.09 ± 0.08 | 306 |
| causal:recal | 0.88 ± 0.05 | 306 |
| causal:repair | 0.10 ± 0.21 | 231 |
| causal:select | 0.03 ± 0.03 | 231 |
| causal:select_repair | 0.21 ± 0.12 | 75 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 1.02 ± 0.05 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 4.03 ± 0.08 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 36 |
| chip:eval | 1.05 ± 0.07 | 54 |
| chip:recal | 0.85 ± 0.05 | 54 |
| chip:repair | 0.02 ± 0.01 | 54 |
| chip:select | 11.28 ± 46.93 | 54 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 1.03 ± 0.04 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 4.04 ± 0.07 | 27 |
| deepabstract+seq:select | 25.99 ± 41.78 | 27 |
| deepabstract:total | 65.83 ± 37.31 | 15 |
| fingerprints | 0.51 ± 0.05 | 63 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 1.02 ± 0.05 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 4.05 ± 0.08 | 27 |
| fpgm+seq:select | 0.00 ± 0.00 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 36 |
| fpgm:eval | 1.07 ± 0.06 | 54 |
| fpgm:recal | 0.87 ± 0.05 | 54 |
| fpgm:repair | 0.02 ± 0.01 | 54 |
| fpgm:select | 0.00 ± 0.00 | 54 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 1.02 ± 0.07 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 4.03 ± 0.08 | 27 |
| hrank+seq:select | 0.01 ± 0.03 | 27 |
| hrank:budget | 0.00 ± 0.00 | 36 |
| hrank:eval | 1.09 ± 0.12 | 54 |
| hrank:recal | 0.87 ± 0.06 | 54 |
| hrank:repair | 0.02 ± 0.01 | 54 |
| hrank:select | 0.05 ± 0.22 | 54 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 1.01 ± 0.05 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 4.05 ± 0.08 | 27 |
| id+seq:select | 0.00 ± 0.00 | 27 |
| id:budget | 0.00 ± 0.00 | 36 |
| id:eval | 1.09 ± 0.08 | 54 |
| id:recal | 0.88 ± 0.05 | 54 |
| id:repair | 0.03 ± 0.02 | 54 |
| id:select | 0.04 ± 0.18 | 54 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 1.03 ± 0.05 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 4.05 ± 0.09 | 36 |
| kmeans+seq:select | 1.69 ± 0.43 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 36 |
| kmeans:eval | 1.10 ± 0.06 | 78 |
| kmeans:recal | 0.91 ± 0.04 | 78 |
| kmeans:repair | 0.03 ± 0.01 | 78 |
| kmeans:select | 1.82 ± 0.89 | 78 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 1.04 ± 0.06 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 4.44 ± 0.93 | 27 |
| l1+seq:select | 0.00 ± 0.00 | 27 |
| l1:budget | 6.22 ± 20.93 | 36 |
| l1:eval | 1.04 ± 0.06 | 54 |
| l1:recal | 0.83 ± 0.03 | 54 |
| l1:repair | 0.16 ± 0.39 | 54 |
| l1:select | 0.00 ± 0.00 | 54 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 1.03 ± 0.06 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 4.03 ± 0.07 | 36 |
| random+seq:select | 0.00 ± 0.00 | 36 |
| random:budget | 0.00 ± 0.00 | 36 |
| random:eval | 1.07 ± 0.07 | 78 |
| random:recal | 0.87 ± 0.05 | 78 |
| random:repair | 0.03 ± 0.01 | 78 |
| random:select | 0.00 ± 0.00 | 78 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 202.96 ± 0.47 | 3 |
| score_deepabstract | 1.56 ± 0.03 | 6 |
| score_fpgm | 0.01 ± 0.00 | 3 |
| score_hrank | 0.93 ± 0.01 | 3 |
| score_id | 0.75 ± 0.06 | 3 |
| score_l1 | 0.02 ± 0.00 | 3 |
| score_taylor | 1.14 ± 0.15 | 3 |
| score_thinet | 0.19 ± 0.11 | 3 |
| scores_causal | 17.05 ± 3.19 | 75 |
| sensitivity_profile | 53.81 ± 43.19 | 43 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 1.02 ± 0.06 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 4.02 ± 0.09 | 27 |
| taylor+seq:select | 0.00 ± 0.00 | 27 |
| taylor:budget | 0.00 ± 0.00 | 36 |
| taylor:eval | 1.07 ± 0.08 | 54 |
| taylor:recal | 0.86 ± 0.05 | 54 |
| taylor:repair | 0.02 ± 0.01 | 54 |
| taylor:select | 0.07 ± 0.27 | 54 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 1.01 ± 0.05 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 4.05 ± 0.08 | 27 |
| thinet+seq:select | 0.00 ± 0.00 | 27 |
| thinet:budget | 0.00 ± 0.00 | 36 |
| thinet:eval | 1.08 ± 0.09 | 54 |
| thinet:recal | 0.88 ± 0.08 | 54 |
| thinet:repair | 0.02 ± 0.02 | 54 |
| thinet:select | 0.01 ± 0.05 | 54 |

### resnet56|cifar10

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 1.96 ± 0.28 | 96 |
| act_stats_c256 | 0.84 ± 0.01 | 3 |
| act_stats_c8192 | 5.98 ± 0.08 | 3 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 1.07 ± 0.03 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 9.60 ± 0.13 | 27 |
| actenergy+seq:select | 0.00 ± 0.00 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 36 |
| actenergy:eval | 1.14 ± 0.09 | 54 |
| actenergy:recal | 1.22 ± 0.06 | 54 |
| actenergy:repair | 0.06 ± 0.03 | 54 |
| actenergy:select | 0.00 ± 0.00 | 54 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 1.09 ± 0.03 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 9.58 ± 0.12 | 27 |
| actvar+seq:select | 0.00 ± 0.00 | 27 |
| actvar:budget | 0.00 ± 0.00 | 36 |
| actvar:eval | 1.14 ± 0.06 | 54 |
| actvar:recal | 1.22 ± 0.06 | 54 |
| actvar:repair | 0.06 ± 0.03 | 54 |
| actvar:select | 0.00 ± 0.00 | 54 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 1.08 ± 0.02 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 9.58 ± 0.11 | 27 |
| bn+seq:select | 0.00 ± 0.00 | 27 |
| bn:budget | 0.00 ± 0.00 | 36 |
| bn:eval | 1.11 ± 0.04 | 54 |
| bn:recal | 1.20 ± 0.07 | 54 |
| bn:repair | 0.05 ± 0.02 | 54 |
| bn:select | 0.00 ± 0.00 | 54 |
| causal+seq:budget | 1.88 ± 9.89 | 171 |
| causal+seq:eval | 1.17 ± 0.11 | 207 |
| causal+seq:recal | 0.00 ± 0.00 | 207 |
| causal+seq:repair | 5.44 ± 4.77 | 207 |
| causal+seq:select | 0.02 ± 0.03 | 207 |
| causal+seq:seq | 9.56 ± 0.44 | 99 |
| causal:budget | 48.20 ± 93.91 | 666 |
| causal:eval | 1.17 ± 0.08 | 801 |
| causal:finetune | 1647.87 ± 30.28 | 9 |
| causal:recal | 1.23 ± 0.15 | 801 |
| causal:repair | 0.10 ± 0.20 | 726 |
| causal:select | 0.01 ± 0.02 | 726 |
| causal:select_repair | 0.15 ± 0.05 | 75 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 1.08 ± 0.04 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 9.56 ± 0.10 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 45 |
| chip:eval | 1.11 ± 0.04 | 63 |
| chip:finetune | 1652.65 ± 47.41 | 9 |
| chip:recal | 1.20 ± 0.06 | 63 |
| chip:repair | 0.06 ± 0.02 | 63 |
| chip:select | 3.92 ± 17.69 | 63 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 1.09 ± 0.03 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 9.63 ± 0.10 | 27 |
| deepabstract+seq:select | 3.66 ± 0.81 | 27 |
| deepabstract:total | 14.72 ± 3.29 | 15 |
| fingerprints | 0.54 ± 0.05 | 69 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 1.08 ± 0.03 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 9.59 ± 0.08 | 27 |
| fpgm+seq:select | 0.00 ± 0.00 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 36 |
| fpgm:eval | 1.14 ± 0.06 | 54 |
| fpgm:recal | 1.23 ± 0.09 | 54 |
| fpgm:repair | 0.06 ± 0.04 | 54 |
| fpgm:select | 0.00 ± 0.01 | 54 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 1.08 ± 0.03 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 9.56 ± 0.09 | 27 |
| hrank+seq:select | 0.00 ± 0.00 | 27 |
| hrank:budget | 0.00 ± 0.00 | 36 |
| hrank:eval | 1.13 ± 0.07 | 54 |
| hrank:recal | 1.21 ± 0.06 | 54 |
| hrank:repair | 0.06 ± 0.04 | 54 |
| hrank:select | 0.05 ± 0.22 | 54 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 1.07 ± 0.03 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 9.54 ± 0.11 | 27 |
| id+seq:select | 0.00 ± 0.00 | 27 |
| id:budget | 0.00 ± 0.00 | 45 |
| id:eval | 1.13 ± 0.05 | 63 |
| id:finetune | 1649.72 ± 47.81 | 9 |
| id:recal | 1.21 ± 0.05 | 63 |
| id:repair | 0.06 ± 0.03 | 63 |
| id:select | 0.00 ± 0.00 | 63 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 1.10 ± 0.04 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 9.58 ± 0.11 | 36 |
| kmeans+seq:select | 0.51 ± 0.13 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 36 |
| kmeans:eval | 1.15 ± 0.06 | 78 |
| kmeans:recal | 1.25 ± 0.07 | 78 |
| kmeans:repair | 0.07 ± 0.04 | 78 |
| kmeans:select | 0.58 ± 0.23 | 78 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 1.11 ± 0.03 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 10.23 ± 1.21 | 27 |
| l1+seq:select | 0.00 ± 0.00 | 27 |
| l1:budget | 14.14 ± 53.49 | 45 |
| l1:eval | 1.11 ± 0.06 | 63 |
| l1:finetune | 1644.99 ± 42.69 | 9 |
| l1:recal | 1.19 ± 0.04 | 63 |
| l1:repair | 0.27 ± 0.66 | 63 |
| l1:select | 0.00 ± 0.01 | 63 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 1.10 ± 0.10 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 9.62 ± 0.16 | 36 |
| random+seq:select | 0.00 ± 0.00 | 36 |
| random:budget | 0.00 ± 0.00 | 36 |
| random:eval | 1.15 ± 0.06 | 78 |
| random:recal | 1.24 ± 0.06 | 78 |
| random:repair | 0.07 ± 0.04 | 78 |
| random:select | 0.00 ± 0.00 | 78 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 82.40 ± 0.62 | 3 |
| score_deepabstract | 0.81 ± 0.01 | 6 |
| score_fpgm | 0.02 ± 0.01 | 3 |
| score_hrank | 0.95 ± 0.02 | 3 |
| score_id | 0.01 ± 0.00 | 3 |
| score_l1 | 0.03 ± 0.01 | 3 |
| score_taylor | 1.62 ± 0.07 | 3 |
| score_thinet | 0.09 ± 0.07 | 3 |
| scores_causal | 3.24 ± 4.59 | 105 |
| sensitivity_profile | 216.76 ± 91.87 | 171 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 1.08 ± 0.02 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 9.60 ± 0.18 | 27 |
| taylor+seq:select | 0.00 ± 0.00 | 27 |
| taylor:budget | 0.00 ± 0.00 | 45 |
| taylor:eval | 1.13 ± 0.08 | 63 |
| taylor:finetune | 1655.83 ± 36.02 | 9 |
| taylor:recal | 1.22 ± 0.05 | 63 |
| taylor:repair | 0.06 ± 0.02 | 63 |
| taylor:select | 0.08 ± 0.35 | 63 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 1.07 ± 0.03 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 9.59 ± 0.14 | 27 |
| thinet+seq:select | 0.00 ± 0.00 | 27 |
| thinet:budget | 0.00 ± 0.00 | 36 |
| thinet:eval | 1.14 ± 0.06 | 54 |
| thinet:recal | 1.24 ± 0.09 | 54 |
| thinet:repair | 0.05 ± 0.02 | 54 |
| thinet:select | 0.01 ± 0.03 | 54 |

### resnet56|cifar100

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 1.92 ± 0.20 | 72 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 1.13 ± 0.05 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 9.73 ± 0.15 | 27 |
| actenergy+seq:select | 0.00 ± 0.00 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 36 |
| actenergy:eval | 1.12 ± 0.03 | 54 |
| actenergy:recal | 1.22 ± 0.07 | 54 |
| actenergy:repair | 0.05 ± 0.02 | 54 |
| actenergy:select | 0.00 ± 0.00 | 54 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 1.12 ± 0.05 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 9.68 ± 0.10 | 27 |
| actvar+seq:select | 0.00 ± 0.00 | 27 |
| actvar:budget | 0.00 ± 0.00 | 36 |
| actvar:eval | 1.15 ± 0.08 | 54 |
| actvar:recal | 1.21 ± 0.03 | 54 |
| actvar:repair | 0.06 ± 0.05 | 54 |
| actvar:select | 0.00 ± 0.00 | 54 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 1.12 ± 0.05 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 9.74 ± 0.15 | 27 |
| bn+seq:select | 0.00 ± 0.00 | 27 |
| bn:budget | 0.00 ± 0.00 | 36 |
| bn:eval | 1.09 ± 0.04 | 54 |
| bn:recal | 1.17 ± 0.03 | 54 |
| bn:repair | 0.05 ± 0.03 | 54 |
| bn:select | 0.00 ± 0.02 | 54 |
| causal+seq:budget | 1.81 ± 9.54 | 171 |
| causal+seq:eval | 1.18 ± 0.13 | 207 |
| causal+seq:recal | 0.00 ± 0.00 | 207 |
| causal+seq:repair | 5.43 ± 4.76 | 207 |
| causal+seq:select | 0.01 ± 0.01 | 207 |
| causal+seq:seq | 9.55 ± 0.48 | 99 |
| causal:budget | 31.05 ± 90.97 | 171 |
| causal:eval | 1.16 ± 0.10 | 216 |
| causal:recal | 1.22 ± 0.05 | 216 |
| causal:repair | 0.14 ± 0.34 | 216 |
| causal:select | 0.01 ± 0.02 | 216 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 1.13 ± 0.05 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 9.74 ± 0.12 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 36 |
| chip:eval | 1.12 ± 0.03 | 54 |
| chip:recal | 1.21 ± 0.03 | 54 |
| chip:repair | 0.05 ± 0.02 | 54 |
| chip:select | 4.59 ± 19.08 | 54 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 1.16 ± 0.06 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 9.77 ± 0.13 | 27 |
| deepabstract+seq:select | 4.37 ± 2.83 | 27 |
| fingerprints | 0.54 ± 0.05 | 60 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 1.13 ± 0.06 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 9.78 ± 0.21 | 27 |
| fpgm+seq:select | 0.00 ± 0.00 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 36 |
| fpgm:eval | 1.14 ± 0.08 | 54 |
| fpgm:recal | 1.21 ± 0.03 | 54 |
| fpgm:repair | 0.06 ± 0.04 | 54 |
| fpgm:select | 0.00 ± 0.00 | 54 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 1.13 ± 0.05 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 9.75 ± 0.14 | 27 |
| hrank+seq:select | 0.00 ± 0.00 | 27 |
| hrank:budget | 0.00 ± 0.00 | 36 |
| hrank:eval | 1.11 ± 0.07 | 54 |
| hrank:recal | 1.18 ± 0.02 | 54 |
| hrank:repair | 0.06 ± 0.03 | 54 |
| hrank:select | 0.05 ± 0.21 | 54 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 1.13 ± 0.05 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 9.70 ± 0.11 | 27 |
| id+seq:select | 0.00 ± 0.00 | 27 |
| id:budget | 0.00 ± 0.00 | 36 |
| id:eval | 1.13 ± 0.04 | 54 |
| id:recal | 1.21 ± 0.03 | 54 |
| id:repair | 0.06 ± 0.04 | 54 |
| id:select | 0.00 ± 0.00 | 54 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 1.16 ± 0.12 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 9.69 ± 0.10 | 36 |
| kmeans+seq:select | 0.66 ± 0.42 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 36 |
| kmeans:eval | 1.13 ± 0.06 | 63 |
| kmeans:recal | 1.21 ± 0.03 | 63 |
| kmeans:repair | 0.06 ± 0.03 | 63 |
| kmeans:select | 0.48 ± 0.15 | 63 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 1.14 ± 0.05 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 10.37 ± 1.28 | 27 |
| l1+seq:select | 0.00 ± 0.00 | 27 |
| l1:budget | 16.87 ± 56.75 | 36 |
| l1:eval | 1.09 ± 0.04 | 54 |
| l1:recal | 1.17 ± 0.04 | 54 |
| l1:repair | 0.28 ± 0.66 | 54 |
| l1:select | 0.00 ± 0.01 | 54 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 1.13 ± 0.08 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 9.71 ± 0.15 | 36 |
| random+seq:select | 0.00 ± 0.00 | 36 |
| random:budget | 0.00 ± 0.00 | 36 |
| random:eval | 1.14 ± 0.08 | 63 |
| random:recal | 1.22 ± 0.03 | 63 |
| random:repair | 0.06 ± 0.03 | 63 |
| random:select | 0.00 ± 0.02 | 63 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 82.52 ± 0.71 | 3 |
| score_deepabstract | 2.98 ± 2.37 | 6 |
| score_fpgm | 0.01 ± 0.00 | 3 |
| score_hrank | 0.90 ± 0.04 | 3 |
| score_id | 0.01 ± 0.00 | 3 |
| score_l1 | 0.02 ± 0.00 | 3 |
| score_taylor | 1.51 ± 0.05 | 3 |
| score_thinet | 0.03 ± 0.02 | 3 |
| scores_causal | 2.27 ± 0.03 | 72 |
| sensitivity_profile | 171.28 ± 134.69 | 36 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 1.13 ± 0.05 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 9.74 ± 0.16 | 27 |
| taylor+seq:select | 0.00 ± 0.01 | 27 |
| taylor:budget | 0.00 ± 0.00 | 36 |
| taylor:eval | 1.09 ± 0.03 | 54 |
| taylor:recal | 1.18 ± 0.02 | 54 |
| taylor:repair | 0.05 ± 0.02 | 54 |
| taylor:select | 0.08 ± 0.35 | 54 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 1.13 ± 0.06 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 9.75 ± 0.15 | 27 |
| thinet+seq:select | 0.00 ± 0.00 | 27 |
| thinet:budget | 0.00 ± 0.00 | 36 |
| thinet:eval | 1.13 ± 0.08 | 54 |
| thinet:recal | 1.21 ± 0.03 | 54 |
| thinet:repair | 0.06 ± 0.04 | 54 |
| thinet:select | 0.00 ± 0.01 | 54 |

### tv_resnet18|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 4.47 ± 0.47 | 4 |
| causal+seq:budget | 0.00 ± 0.00 | 18 |
| causal+seq:eval | 34.46 ± 1.19 | 27 |
| causal+seq:recal | 0.00 ± 0.00 | 27 |
| causal+seq:repair | 14.82 ± 2.55 | 27 |
| causal+seq:select | 0.05 ± 0.04 | 27 |
| causal:budget | 58.15 ± 133.80 | 18 |
| causal:eval | 36.58 ± 1.20 | 27 |
| causal:recal | 3.57 ± 0.56 | 27 |
| causal:repair | 0.29 ± 1.03 | 27 |
| causal:select | 0.05 ± 0.03 | 27 |
| fingerprints | 2.47 ± 0.29 | 4 |
| kmeans+seq:eval | 34.25 ± 0.52 | 3 |
| kmeans+seq:recal | 0.00 ± 0.00 | 3 |
| kmeans+seq:repair | 14.13 ± 0.09 | 3 |
| kmeans+seq:select | 1.94 ± 0.95 | 3 |
| kmeans:eval | 36.88 ± 0.36 | 3 |
| kmeans:recal | 3.39 ± 0.03 | 3 |
| kmeans:repair | 0.09 ± 0.10 | 3 |
| kmeans:select | 1.65 ± 0.74 | 3 |
| random+seq:eval | 34.15 ± 1.02 | 3 |
| random+seq:recal | 0.00 ± 0.00 | 3 |
| random+seq:repair | 14.10 ± 0.05 | 3 |
| random+seq:select | 0.00 ± 0.00 | 3 |
| random:eval | 36.88 ± 0.10 | 3 |
| random:recal | 3.44 ± 0.04 | 3 |
| random:repair | 0.03 ± 0.00 | 3 |
| random:select | 0.00 ± 0.00 | 3 |
| scores_causal | 10.17 ± 0.00 | 4 |
| sensitivity_profile | 344.23 ± 6.42 | 3 |

### tv_resnet50|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 5.85 ± 1.00 | 48 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 35.15 ± 0.95 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 72.63 ± 0.58 | 27 |
| actenergy+seq:select | 0.00 ± 0.00 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 18 |
| actenergy:eval | 35.54 ± 0.75 | 27 |
| actenergy:recal | 3.64 ± 0.10 | 27 |
| actenergy:repair | 0.10 ± 0.04 | 27 |
| actenergy:select | 0.00 ± 0.00 | 27 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 35.18 ± 0.99 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 72.63 ± 0.59 | 27 |
| actvar+seq:select | 0.01 ± 0.02 | 27 |
| actvar:budget | 0.00 ± 0.00 | 18 |
| actvar:eval | 35.33 ± 0.51 | 27 |
| actvar:recal | 3.62 ± 0.09 | 27 |
| actvar:repair | 0.09 ± 0.02 | 27 |
| actvar:select | 0.01 ± 0.04 | 27 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 35.32 ± 0.83 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 72.59 ± 0.61 | 27 |
| bn+seq:select | 0.02 ± 0.06 | 27 |
| bn:budget | 0.00 ± 0.00 | 18 |
| bn:eval | 36.86 ± 1.43 | 27 |
| bn:recal | 3.78 ± 0.19 | 27 |
| bn:repair | 0.11 ± 0.07 | 27 |
| bn:select | 0.01 ± 0.03 | 27 |
| causal+seq:budget | 10.97 ± 55.49 | 144 |
| causal+seq:eval | 35.21 ± 3.09 | 180 |
| causal+seq:recal | 0.00 ± 0.00 | 180 |
| causal+seq:repair | 66.48 ± 22.35 | 180 |
| causal+seq:select | 0.19 ± 0.18 | 180 |
| causal+seq:seq | 51.18 ± 22.55 | 18 |
| causal:budget | 91.59 ± 315.68 | 144 |
| causal:eval | 35.32 ± 3.06 | 180 |
| causal:recal | 3.65 ± 0.40 | 180 |
| causal:repair | 0.61 ± 1.45 | 180 |
| causal:select | 0.18 ± 0.17 | 180 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 34.97 ± 0.56 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 72.64 ± 0.60 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 18 |
| chip:eval | 35.65 ± 0.93 | 27 |
| chip:recal | 3.66 ± 0.12 | 27 |
| chip:repair | 0.09 ± 0.02 | 27 |
| chip:select | 292.07 ± 841.80 | 27 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 34.86 ± 0.89 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 72.46 ± 0.54 | 27 |
| deepabstract+seq:select | 46.34 ± 49.68 | 27 |
| fingerprints | 3.95 ± 0.42 | 36 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 35.08 ± 0.92 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 72.63 ± 0.59 | 27 |
| fpgm+seq:select | 0.01 ± 0.02 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 18 |
| fpgm:eval | 35.31 ± 0.45 | 27 |
| fpgm:recal | 3.61 ± 0.07 | 27 |
| fpgm:repair | 0.09 ± 0.02 | 27 |
| fpgm:select | 0.02 ± 0.04 | 27 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 35.19 ± 0.93 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 72.66 ± 0.60 | 27 |
| hrank+seq:select | 0.00 ± 0.00 | 27 |
| hrank:budget | 0.00 ± 0.00 | 18 |
| hrank:eval | 35.42 ± 0.60 | 27 |
| hrank:recal | 3.60 ± 0.07 | 27 |
| hrank:repair | 0.09 ± 0.03 | 27 |
| hrank:select | 20.40 ± 58.79 | 27 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 35.17 ± 1.09 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 72.61 ± 0.59 | 27 |
| id+seq:select | 0.01 ± 0.03 | 27 |
| id:budget | 0.00 ± 0.00 | 18 |
| id:eval | 35.58 ± 0.72 | 27 |
| id:recal | 3.65 ± 0.14 | 27 |
| id:repair | 0.10 ± 0.03 | 27 |
| id:select | 0.33 ± 0.93 | 27 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 35.54 ± 1.05 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 72.68 ± 0.58 | 36 |
| kmeans+seq:select | 5.82 ± 2.35 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 18 |
| kmeans:eval | 35.72 ± 1.01 | 36 |
| kmeans:recal | 3.65 ± 0.12 | 36 |
| kmeans:repair | 0.11 ± 0.04 | 36 |
| kmeans:select | 5.58 ± 2.28 | 36 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 35.76 ± 1.09 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 74.77 ± 4.22 | 27 |
| l1+seq:select | 0.10 ± 0.41 | 27 |
| l1:budget | 227.56 ± 523.62 | 18 |
| l1:eval | 36.93 ± 1.56 | 27 |
| l1:recal | 4.20 ± 0.77 | 27 |
| l1:repair | 1.59 ± 2.84 | 27 |
| l1:select | 0.01 ± 0.01 | 27 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 35.15 ± 0.90 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 72.68 ± 0.59 | 36 |
| random+seq:select | 0.01 ± 0.02 | 36 |
| random:budget | 0.00 ± 0.00 | 18 |
| random:eval | 35.60 ± 0.64 | 36 |
| random:recal | 3.63 ± 0.13 | 36 |
| random:repair | 0.10 ± 0.03 | 36 |
| random:select | 0.00 ± 0.00 | 36 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 2628.50 ± 15.52 | 3 |
| score_deepabstract | 8.43 ± 5.05 | 6 |
| score_fpgm | 0.02 ± 0.01 | 3 |
| score_hrank | 183.56 ± 1.89 | 3 |
| score_id | 2.81 ± 0.45 | 3 |
| score_l1 | 0.02 ± 0.01 | 3 |
| score_taylor | 4.43 ± 0.17 | 3 |
| score_thinet | 0.64 ± 0.30 | 3 |
| scores_causal | 105.50 ± 0.39 | 48 |
| sensitivity_profile | 769.51 ± 527.31 | 24 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 35.71 ± 0.94 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 72.65 ± 0.61 | 27 |
| taylor+seq:select | 0.01 ± 0.03 | 27 |
| taylor:budget | 0.00 ± 0.00 | 18 |
| taylor:eval | 36.49 ± 1.36 | 27 |
| taylor:recal | 3.72 ± 0.16 | 27 |
| taylor:repair | 0.09 ± 0.02 | 27 |
| taylor:select | 0.50 ± 1.42 | 27 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 35.41 ± 0.91 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 72.63 ± 0.58 | 27 |
| thinet+seq:select | 0.00 ± 0.00 | 27 |
| thinet:budget | 0.00 ± 0.00 | 18 |
| thinet:eval | 35.41 ± 0.57 | 27 |
| thinet:recal | 3.60 ± 0.07 | 27 |
| thinet:repair | 0.09 ± 0.02 | 27 |
| thinet:select | 0.08 ± 0.22 | 27 |

### vgg16|cifar10

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 0.98 ± 0.07 | 90 |
| act_stats_c256 | 0.67 ± 0.02 | 3 |
| act_stats_c8192 | 2.37 ± 0.04 | 3 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 0.85 ± 0.03 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 2.08 ± 0.02 | 27 |
| actenergy+seq:select | 0.00 ± 0.00 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 36 |
| actenergy:eval | 0.93 ± 0.05 | 54 |
| actenergy:recal | 0.79 ± 0.04 | 54 |
| actenergy:repair | 0.03 ± 0.02 | 54 |
| actenergy:select | 0.00 ± 0.02 | 54 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 0.86 ± 0.03 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 2.07 ± 0.02 | 27 |
| actvar+seq:select | 0.00 ± 0.00 | 27 |
| actvar:budget | 0.00 ± 0.00 | 36 |
| actvar:eval | 0.93 ± 0.08 | 54 |
| actvar:recal | 0.80 ± 0.05 | 54 |
| actvar:repair | 0.02 ± 0.02 | 54 |
| actvar:select | 0.00 ± 0.00 | 54 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 0.86 ± 0.03 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 2.06 ± 0.04 | 27 |
| bn+seq:select | 0.01 ± 0.03 | 27 |
| bn:budget | 0.00 ± 0.00 | 36 |
| bn:eval | 0.91 ± 0.08 | 54 |
| bn:recal | 0.78 ± 0.06 | 54 |
| bn:repair | 0.03 ± 0.03 | 54 |
| bn:select | 0.00 ± 0.02 | 54 |
| causal+seq:budget | 0.35 ± 1.90 | 153 |
| causal+seq:eval | 0.94 ± 0.08 | 189 |
| causal+seq:recal | 0.00 ± 0.00 | 189 |
| causal+seq:repair | 1.45 ± 1.09 | 189 |
| causal+seq:select | 0.06 ± 0.07 | 189 |
| causal+seq:seq | 2.00 ± 0.06 | 81 |
| causal:budget | 19.42 ± 37.85 | 666 |
| causal:eval | 0.97 ± 0.08 | 801 |
| causal:finetune | 535.87 ± 4.49 | 9 |
| causal:recal | 0.81 ± 0.10 | 801 |
| causal:repair | 0.06 ± 0.14 | 726 |
| causal:select | 0.05 ± 0.06 | 726 |
| causal:select_repair | 0.31 ± 0.23 | 75 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 0.86 ± 0.03 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 2.08 ± 0.03 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 45 |
| chip:eval | 0.92 ± 0.08 | 63 |
| chip:finetune | 535.96 ± 4.07 | 9 |
| chip:recal | 0.79 ± 0.08 | 63 |
| chip:repair | 0.03 ± 0.02 | 63 |
| chip:select | 10.80 ± 48.68 | 63 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 0.89 ± 0.03 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 2.13 ± 0.02 | 27 |
| deepabstract+seq:select | 25.13 ± 8.18 | 27 |
| deepabstract:total | 81.31 ± 47.29 | 15 |
| fingerprints | 0.48 ± 0.05 | 63 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 0.85 ± 0.03 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 2.07 ± 0.02 | 27 |
| fpgm+seq:select | 0.00 ± 0.00 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 36 |
| fpgm:eval | 0.92 ± 0.05 | 54 |
| fpgm:recal | 0.80 ± 0.08 | 54 |
| fpgm:repair | 0.02 ± 0.02 | 54 |
| fpgm:select | 0.00 ± 0.02 | 54 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 0.86 ± 0.08 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 2.07 ± 0.02 | 27 |
| hrank+seq:select | 0.00 ± 0.00 | 27 |
| hrank:budget | 0.00 ± 0.00 | 36 |
| hrank:eval | 0.93 ± 0.09 | 54 |
| hrank:recal | 0.79 ± 0.05 | 54 |
| hrank:repair | 0.02 ± 0.02 | 54 |
| hrank:select | 0.06 ± 0.26 | 54 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 0.85 ± 0.03 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 2.08 ± 0.03 | 27 |
| id+seq:select | 0.00 ± 0.00 | 27 |
| id:budget | 0.00 ± 0.00 | 45 |
| id:eval | 0.93 ± 0.09 | 63 |
| id:finetune | 535.04 ± 6.47 | 9 |
| id:recal | 0.80 ± 0.07 | 63 |
| id:repair | 0.03 ± 0.02 | 63 |
| id:select | 0.10 ± 0.42 | 63 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 0.89 ± 0.09 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 2.15 ± 0.02 | 36 |
| kmeans+seq:select | 4.80 ± 1.71 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 36 |
| kmeans:eval | 0.97 ± 0.08 | 78 |
| kmeans:recal | 0.83 ± 0.04 | 78 |
| kmeans:repair | 0.03 ± 0.02 | 78 |
| kmeans:select | 4.34 ± 1.68 | 78 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 0.87 ± 0.04 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 2.47 ± 0.81 | 27 |
| l1+seq:select | 0.00 ± 0.00 | 27 |
| l1:budget | 5.91 ± 22.37 | 45 |
| l1:eval | 0.89 ± 0.05 | 63 |
| l1:finetune | 533.48 ± 5.47 | 9 |
| l1:recal | 0.76 ± 0.04 | 63 |
| l1:repair | 0.14 ± 0.37 | 63 |
| l1:select | 0.00 ± 0.02 | 63 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 0.87 ± 0.05 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 2.08 ± 0.03 | 36 |
| random+seq:select | 0.01 ± 0.03 | 36 |
| random:budget | 0.00 ± 0.00 | 36 |
| random:eval | 0.94 ± 0.05 | 78 |
| random:recal | 0.83 ± 0.12 | 78 |
| random:repair | 0.03 ± 0.03 | 78 |
| random:select | 0.00 ± 0.02 | 78 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 226.72 ± 1.77 | 3 |
| score_deepabstract | 1.56 ± 0.02 | 6 |
| score_fpgm | 0.01 ± 0.00 | 3 |
| score_hrank | 1.10 ± 0.11 | 3 |
| score_id | 1.92 ± 0.04 | 3 |
| score_l1 | 0.02 ± 0.01 | 3 |
| score_taylor | 1.04 ± 0.05 | 3 |
| score_thinet | 0.21 ± 0.04 | 3 |
| scores_causal | 6.51 ± 9.94 | 99 |
| sensitivity_profile | 81.31 ± 27.18 | 170 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 0.87 ± 0.06 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 2.06 ± 0.01 | 27 |
| taylor+seq:select | 0.01 ± 0.03 | 27 |
| taylor:budget | 0.00 ± 0.00 | 45 |
| taylor:eval | 0.93 ± 0.06 | 63 |
| taylor:finetune | 535.75 ± 5.89 | 9 |
| taylor:recal | 0.81 ± 0.13 | 63 |
| taylor:repair | 0.03 ± 0.02 | 63 |
| taylor:select | 0.05 ± 0.22 | 63 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 0.88 ± 0.08 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 2.08 ± 0.01 | 27 |
| thinet+seq:select | 0.00 ± 0.00 | 27 |
| thinet:budget | 0.00 ± 0.00 | 36 |
| thinet:eval | 0.93 ± 0.07 | 54 |
| thinet:recal | 0.80 ± 0.07 | 54 |
| thinet:repair | 0.02 ± 0.02 | 54 |
| thinet:select | 0.02 ± 0.06 | 54 |

### vgg16|cifar100

| Stage | seconds | n |
|---|---|---|
| act_stats_c2048 | 0.98 ± 0.08 | 66 |
| actenergy+seq:budget | 0.00 ± 0.00 | 18 |
| actenergy+seq:eval | 0.88 ± 0.08 | 27 |
| actenergy+seq:recal | 0.00 ± 0.00 | 27 |
| actenergy+seq:repair | 2.08 ± 0.01 | 27 |
| actenergy+seq:select | 0.01 ± 0.03 | 27 |
| actenergy:budget | 0.00 ± 0.00 | 36 |
| actenergy:eval | 0.93 ± 0.08 | 54 |
| actenergy:recal | 0.79 ± 0.04 | 54 |
| actenergy:repair | 0.03 ± 0.03 | 54 |
| actenergy:select | 0.01 ± 0.03 | 54 |
| actvar+seq:budget | 0.00 ± 0.00 | 18 |
| actvar+seq:eval | 0.88 ± 0.08 | 27 |
| actvar+seq:recal | 0.00 ± 0.00 | 27 |
| actvar+seq:repair | 2.08 ± 0.03 | 27 |
| actvar+seq:select | 0.00 ± 0.00 | 27 |
| actvar:budget | 0.00 ± 0.00 | 36 |
| actvar:eval | 0.93 ± 0.04 | 54 |
| actvar:recal | 0.79 ± 0.03 | 54 |
| actvar:repair | 0.03 ± 0.02 | 54 |
| actvar:select | 0.01 ± 0.03 | 54 |
| bn+seq:budget | 0.00 ± 0.00 | 18 |
| bn+seq:eval | 0.89 ± 0.10 | 27 |
| bn+seq:recal | 0.00 ± 0.00 | 27 |
| bn+seq:repair | 2.06 ± 0.02 | 27 |
| bn+seq:select | 0.01 ± 0.03 | 27 |
| bn:budget | 0.00 ± 0.00 | 36 |
| bn:eval | 0.90 ± 0.03 | 54 |
| bn:recal | 0.77 ± 0.02 | 54 |
| bn:repair | 0.03 ± 0.03 | 54 |
| bn:select | 0.00 ± 0.02 | 54 |
| causal+seq:budget | 0.34 ± 1.83 | 153 |
| causal+seq:eval | 0.93 ± 0.08 | 189 |
| causal+seq:recal | 0.00 ± 0.00 | 189 |
| causal+seq:repair | 1.49 ± 1.09 | 189 |
| causal+seq:select | 0.07 ± 0.07 | 189 |
| causal+seq:seq | 2.00 ± 0.05 | 81 |
| causal:budget | 7.92 ± 23.17 | 171 |
| causal:eval | 0.97 ± 0.11 | 216 |
| causal:recal | 0.80 ± 0.07 | 216 |
| causal:repair | 0.17 ± 0.28 | 216 |
| causal:select | 0.05 ± 0.07 | 216 |
| chip+seq:budget | 0.00 ± 0.00 | 18 |
| chip+seq:eval | 0.87 ± 0.04 | 27 |
| chip+seq:recal | 0.00 ± 0.00 | 27 |
| chip+seq:repair | 2.07 ± 0.01 | 27 |
| chip+seq:select | 0.00 ± 0.00 | 27 |
| chip:budget | 0.00 ± 0.00 | 36 |
| chip:eval | 0.92 ± 0.04 | 54 |
| chip:recal | 0.79 ± 0.03 | 54 |
| chip:repair | 0.03 ± 0.04 | 54 |
| chip:select | 12.73 ± 52.96 | 54 |
| deepabstract+seq:budget | 0.00 ± 0.00 | 18 |
| deepabstract+seq:eval | 0.92 ± 0.05 | 27 |
| deepabstract+seq:recal | 0.00 ± 0.00 | 27 |
| deepabstract+seq:repair | 2.13 ± 0.04 | 27 |
| deepabstract+seq:select | 27.22 ± 7.61 | 27 |
| fingerprints | 0.48 ± 0.08 | 54 |
| fpgm+seq:budget | 0.00 ± 0.00 | 18 |
| fpgm+seq:eval | 0.86 ± 0.03 | 27 |
| fpgm+seq:recal | 0.00 ± 0.00 | 27 |
| fpgm+seq:repair | 2.08 ± 0.01 | 27 |
| fpgm+seq:select | 0.00 ± 0.00 | 27 |
| fpgm:budget | 0.00 ± 0.00 | 36 |
| fpgm:eval | 0.93 ± 0.09 | 54 |
| fpgm:recal | 0.79 ± 0.03 | 54 |
| fpgm:repair | 0.03 ± 0.02 | 54 |
| fpgm:select | 0.00 ± 0.00 | 54 |
| hrank+seq:budget | 0.00 ± 0.00 | 18 |
| hrank+seq:eval | 0.88 ± 0.07 | 27 |
| hrank+seq:recal | 0.00 ± 0.00 | 27 |
| hrank+seq:repair | 2.08 ± 0.03 | 27 |
| hrank+seq:select | 0.01 ± 0.03 | 27 |
| hrank:budget | 0.00 ± 0.00 | 36 |
| hrank:eval | 0.96 ± 0.11 | 54 |
| hrank:recal | 0.79 ± 0.04 | 54 |
| hrank:repair | 0.03 ± 0.02 | 54 |
| hrank:select | 0.06 ± 0.23 | 54 |
| id+seq:budget | 0.00 ± 0.00 | 18 |
| id+seq:eval | 0.86 ± 0.04 | 27 |
| id+seq:recal | 0.00 ± 0.00 | 27 |
| id+seq:repair | 2.08 ± 0.02 | 27 |
| id+seq:select | 0.01 ± 0.03 | 27 |
| id:budget | 0.00 ± 0.00 | 36 |
| id:eval | 0.94 ± 0.06 | 54 |
| id:recal | 0.80 ± 0.04 | 54 |
| id:repair | 0.03 ± 0.03 | 54 |
| id:select | 0.12 ± 0.48 | 54 |
| kmeans+seq:budget | 0.00 ± 0.00 | 18 |
| kmeans+seq:eval | 0.88 ± 0.03 | 36 |
| kmeans+seq:recal | 0.00 ± 0.00 | 36 |
| kmeans+seq:repair | 2.15 ± 0.02 | 36 |
| kmeans+seq:select | 5.05 ± 1.31 | 36 |
| kmeans:budget | 0.00 ± 0.00 | 36 |
| kmeans:eval | 0.98 ± 0.09 | 63 |
| kmeans:recal | 0.82 ± 0.02 | 63 |
| kmeans:repair | 0.03 ± 0.02 | 63 |
| kmeans:select | 4.91 ± 1.29 | 63 |
| l1+seq:budget | 0.00 ± 0.00 | 18 |
| l1+seq:eval | 0.91 ± 0.12 | 27 |
| l1+seq:recal | 0.00 ± 0.00 | 27 |
| l1+seq:repair | 2.47 ± 0.80 | 27 |
| l1+seq:select | 0.00 ± 0.00 | 27 |
| l1:budget | 7.57 ± 25.45 | 36 |
| l1:eval | 0.92 ± 0.10 | 54 |
| l1:recal | 0.75 ± 0.03 | 54 |
| l1:repair | 0.16 ± 0.38 | 54 |
| l1:select | 0.01 ± 0.03 | 54 |
| random+seq:budget | 0.00 ± 0.00 | 18 |
| random+seq:eval | 0.88 ± 0.06 | 36 |
| random+seq:recal | 0.00 ± 0.00 | 36 |
| random+seq:repair | 2.08 ± 0.02 | 36 |
| random+seq:select | 0.01 ± 0.02 | 36 |
| random:budget | 0.00 ± 0.00 | 36 |
| random:eval | 0.93 ± 0.06 | 63 |
| random:recal | 0.79 ± 0.04 | 63 |
| random:repair | 0.03 ± 0.02 | 63 |
| random:select | 0.01 ± 0.02 | 63 |
| score_actenergy | 0.00 ± 0.00 | 3 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_bn | 0.00 ± 0.00 | 3 |
| score_chip | 229.04 ± 1.13 | 3 |
| score_deepabstract | 2.64 ± 1.30 | 6 |
| score_fpgm | 0.01 ± 0.00 | 3 |
| score_hrank | 0.99 ± 0.04 | 3 |
| score_id | 2.08 ± 0.06 | 3 |
| score_l1 | 0.02 ± 0.01 | 3 |
| score_taylor | 0.89 ± 0.02 | 3 |
| score_thinet | 0.21 ± 0.02 | 3 |
| scores_causal | 4.62 ± 0.00 | 66 |
| sensitivity_profile | 46.74 ± 37.00 | 35 |
| taylor+seq:budget | 0.00 ± 0.00 | 18 |
| taylor+seq:eval | 0.87 ± 0.03 | 27 |
| taylor+seq:recal | 0.00 ± 0.00 | 27 |
| taylor+seq:repair | 2.07 ± 0.01 | 27 |
| taylor+seq:select | 0.01 ± 0.03 | 27 |
| taylor:budget | 0.00 ± 0.00 | 36 |
| taylor:eval | 0.93 ± 0.04 | 54 |
| taylor:recal | 0.79 ± 0.03 | 54 |
| taylor:repair | 0.03 ± 0.03 | 54 |
| taylor:select | 0.05 ± 0.21 | 54 |
| thinet+seq:budget | 0.00 ± 0.00 | 18 |
| thinet+seq:eval | 0.88 ± 0.07 | 27 |
| thinet+seq:recal | 0.00 ± 0.00 | 27 |
| thinet+seq:repair | 2.08 ± 0.02 | 27 |
| thinet+seq:select | 0.01 ± 0.04 | 27 |
| thinet:budget | 0.00 ± 0.00 | 36 |
| thinet:eval | 0.94 ± 0.06 | 54 |
| thinet:recal | 0.81 ± 0.09 | 54 |
| thinet:repair | 0.03 ± 0.02 | 54 |
| thinet:select | 0.02 ± 0.05 | 54 |

### vit_b_16|imagenet

| Stage | seconds | n |
|---|---|---|
| act_stats_c8192 | 48.77 ± 0.66 | 36 |
| actvar+seq:budget | 0.00 ± 0.00 | 72 |
| actvar+seq:eval | 94.45 ± 10.32 | 168 |
| actvar+seq:recal | 0.00 ± 0.00 | 168 |
| actvar+seq:repair | 135.70 ± 83.64 | 168 |
| actvar+seq:select | 0.06 ± 0.06 | 168 |
| actvar:budget | 0.00 ± 0.00 | 72 |
| actvar:eval | 94.54 ± 10.59 | 120 |
| actvar:recal | 0.00 ± 0.00 | 120 |
| actvar:repair | 0.15 ± 0.08 | 120 |
| actvar:select | 0.06 ± 0.06 | 120 |
| causal+seq:budget | 0.00 ± 0.00 | 72 |
| causal+seq:eval | 94.96 ± 10.83 | 120 |
| causal+seq:recal | 0.00 ± 0.00 | 120 |
| causal+seq:repair | 115.34 ± 90.16 | 120 |
| causal+seq:select | 0.14 ± 0.22 | 120 |
| causal:budget | 123.59 ± 541.00 | 120 |
| causal:eval | 94.89 ± 10.98 | 168 |
| causal:recal | 0.00 ± 0.00 | 168 |
| causal:repair | 3.63 ± 12.66 | 168 |
| causal:select | 0.10 ± 0.16 | 168 |
| dvbp+seq:budget | 0.00 ± 0.00 | 72 |
| dvbp+seq:eval | 94.52 ± 10.30 | 96 |
| dvbp+seq:recal | 0.00 ± 0.00 | 96 |
| dvbp+seq:repair | 124.11 ± 85.09 | 96 |
| dvbp+seq:select | 0.25 ± 0.50 | 96 |
| dvbp:budget | 0.00 ± 0.00 | 72 |
| dvbp:eval | 94.46 ± 10.55 | 96 |
| dvbp:recal | 0.00 ± 0.00 | 96 |
| dvbp:repair | 0.18 ± 0.06 | 96 |
| dvbp:select | 0.24 ± 0.48 | 96 |
| fingerprints | 4.81 ± 0.39 | 36 |
| id+seq:eval | 94.97 ± 10.81 | 24 |
| id+seq:recal | 0.00 ± 0.00 | 24 |
| id+seq:repair | 39.57 ± 0.47 | 24 |
| id+seq:select | 0.06 ± 0.06 | 24 |
| id:eval | 94.88 ± 11.32 | 24 |
| id:recal | 0.00 ± 0.00 | 24 |
| id:repair | 0.23 ± 0.10 | 24 |
| id:select | 5.60 ± 15.30 | 24 |
| l1+seq:eval | 94.80 ± 10.85 | 24 |
| l1+seq:recal | 0.00 ± 0.00 | 24 |
| l1+seq:repair | 39.59 ± 0.48 | 24 |
| l1+seq:select | 0.07 ± 0.06 | 24 |
| l1:eval | 94.91 ± 11.00 | 48 |
| l1:recal | 0.00 ± 0.00 | 48 |
| l1:repair | 0.12 ± 0.11 | 48 |
| l1:select | 0.06 ± 0.06 | 48 |
| random+seq:eval | 95.00 ± 10.90 | 24 |
| random+seq:recal | 0.00 ± 0.00 | 24 |
| random+seq:repair | 39.59 ± 0.48 | 24 |
| random+seq:select | 0.06 ± 0.06 | 24 |
| random:eval | 95.06 ± 11.29 | 24 |
| random:recal | 0.00 ± 0.00 | 24 |
| random:repair | 0.22 ± 0.07 | 24 |
| random:select | 0.06 ± 0.06 | 24 |
| score_actvar | 0.00 ± 0.00 | 3 |
| score_dvbp | 1.49 ± 0.02 | 36 |
| score_id | 44.33 ± 10.35 | 3 |
| score_l1 | 0.00 ± 0.00 | 3 |
| score_taylor | 7.65 ± 0.06 | 3 |
| scores_causal | 2240.42 ± 10.73 | 36 |
| sensitivity_profile | 171.45 ± 1.58 | 6 |
| taylor+seq:eval | 95.29 ± 10.56 | 24 |
| taylor+seq:recal | 0.00 ± 0.00 | 24 |
| taylor+seq:repair | 39.56 ± 0.48 | 24 |
| taylor+seq:select | 0.06 ± 0.06 | 24 |
| taylor:eval | 95.11 ± 10.89 | 48 |
| taylor:recal | 0.00 ± 0.00 | 48 |
| taylor:repair | 0.13 ± 0.12 | 48 |
| taylor:select | 0.06 ± 0.06 | 48 |

