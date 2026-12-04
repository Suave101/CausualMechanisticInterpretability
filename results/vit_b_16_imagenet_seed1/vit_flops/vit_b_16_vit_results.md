# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 80.0 / 94.0 [80] | 75.9 / 85.6 [70] | 57.8 / 62.4 [60] |
| Causal + LSQ (global) | 79.6 / 93.1 [80] | 75.4 / 85.2 [70] | 64.5 / 70.5 [60] |
| Top-score + LSQ (uniform) | 77.7 / 89.2 [80] | 73.6 / 82.6 [70] | 67.5 / 74.3 [60] |
| Causal + mask + budget | 68.6 / 75.0 [80] | 29.9 / 31.7 [70] | 1.9 / 2.0 [60] |
| VBP (Act-variance + mean-shift, global) | 73.5 / 80.9 [80] | 60.6 / 65.1 [70] | 42.8 / 45.3 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.6 / 87.4 [80] | 74.6 / 82.5 [70] | 69.7 / 76.3 [60] |
| Act-variance + LSQ (global) | 77.6 / 87.4 [80] | 74.6 / 82.4 [70] | 65.8 / 71.4 [60] |
| Act-variance + LSQ (budget) | 79.4 / 91.6 [80] | 74.4 / 82.7 [70] | 50.0 / 53.5 [60] |
| DVBP score + LSQ (budget) | 79.4 / 91.6 [80] | 74.6 / 82.8 [70] | 50.6 / 54.2 [60] |
| Causal + mean-shift + budget | 76.4 / 85.9 [80] | 61.4 / 66.5 [70] | 21.8 / 23.0 [60] |
| L1-norm + mask (global) | 0.3 / 0.3 [80] | 0.2 / 0.2 [70] | 0.2 / 0.2 [60] |
| L1-norm + LSQ (uniform) | 73.4 / 81.4 [80] | 64.6 / 69.9 [70] | 43.6 / 46.3 [60] |
| Taylor-FO + mask (global) | 75.1 / 84.4 [80] | 64.4 / 70.8 [70] | 40.7 / 43.6 [60] |
| Taylor-FO + LSQ (global) | 77.7 / 89.5 [80] | 74.0 / 83.2 [70] | 68.3 / 75.3 [60] |
| Random + LSQ (uniform) | 76.6 / 86.6 [80] | 72.2 / 80.0 [70] | 61.6 / 66.3 [60] |
| ID (QR) + LSQ (uniform) | 78.0 / 89.2 [80] | 74.8 / 83.4 [70] | 69.8 / 76.1 [60] |
