# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.9 / 94.0 [80] | 76.0 / 85.9 [70] | 62.4 / 68.1 [60] |
| Causal + LSQ (global) | 79.4 / 93.1 [80] | 75.7 / 85.8 [70] | 65.3 / 71.7 [60] |
| Top-score + LSQ (uniform) | 77.8 / 89.3 [80] | 74.0 / 83.1 [70] | 67.9 / 74.8 [60] |
| Causal + mask + budget | 69.0 / 75.4 [80] | 28.6 / 30.1 [70] | 3.8 / 4.0 [60] |
| VBP (Act-variance + mean-shift, global) | 73.4 / 80.8 [80] | 60.0 / 64.4 [70] | 42.7 / 45.2 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.7 / 87.3 [80] | 74.6 / 82.4 [70] | 69.9 / 76.4 [60] |
| Act-variance + LSQ (global) | 77.6 / 87.5 [80] | 74.5 / 82.3 [70] | 65.8 / 71.4 [60] |
| Act-variance + LSQ (budget) | 79.2 / 91.6 [80] | 74.7 / 83.3 [70] | 54.3 / 58.3 [60] |
| DVBP score + LSQ (budget) | 79.2 / 91.5 [80] | 74.7 / 83.3 [70] | 54.1 / 58.1 [60] |
| Causal + mean-shift + budget | 76.2 / 85.6 [80] | 61.1 / 66.1 [70] | 28.5 / 30.1 [60] |
| L1-norm + mask (global) | 0.3 / 0.3 [80] | 0.2 / 0.2 [70] | 0.2 / 0.2 [60] |
| L1-norm + LSQ (uniform) | 73.4 / 81.3 [80] | 64.7 / 70.0 [70] | 43.5 / 46.2 [60] |
| Taylor-FO + mask (global) | 74.4 / 83.4 [80] | 62.1 / 68.1 [70] | 37.3 / 40.0 [60] |
| Taylor-FO + LSQ (global) | 77.5 / 89.0 [80] | 73.7 / 82.7 [70] | 68.5 / 75.5 [60] |
| Random + LSQ (uniform) | 76.4 / 86.5 [80] | 72.5 / 80.2 [70] | 58.0 / 62.3 [60] |
| ID (QR) + LSQ (uniform) | 78.2 / 89.3 [80] | 74.8 / 83.3 [70] | 69.6 / 76.0 [60] |
