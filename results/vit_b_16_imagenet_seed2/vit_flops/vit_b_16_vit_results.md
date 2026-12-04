# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.8 / 94.0 [80] | 75.9 / 85.8 [70] | 60.8 / 66.0 [60] |
| Causal + LSQ (global) | 79.6 / 93.3 [80] | 75.9 / 85.9 [70] | 65.3 / 71.5 [60] |
| Top-score + LSQ (uniform) | 77.6 / 89.2 [80] | 73.9 / 83.0 [70] | 67.7 / 74.6 [60] |
| Causal + mask + budget | 70.9 / 77.8 [80] | 25.2 / 26.6 [70] | 2.7 / 2.8 [60] |
| VBP (Act-variance + mean-shift, global) | 73.4 / 80.9 [80] | 60.3 / 64.7 [70] | 42.9 / 45.4 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 77.7 / 87.4 [80] | 74.6 / 82.4 [70] | 69.8 / 76.4 [60] |
| Act-variance + LSQ (global) | 77.6 / 87.5 [80] | 74.6 / 82.4 [70] | 65.9 / 71.5 [60] |
| Act-variance + LSQ (budget) | 79.3 / 91.6 [80] | 74.3 / 82.7 [70] | 52.5 / 56.3 [60] |
| DVBP score + LSQ (budget) | 79.3 / 91.6 [80] | 74.4 / 83.0 [70] | 52.7 / 56.5 [60] |
| Causal + mean-shift + budget | 76.5 / 86.1 [80] | 62.5 / 67.6 [70] | 24.9 / 26.2 [60] |
| L1-norm + mask (global) | 0.3 / 0.3 [80] | 0.2 / 0.2 [70] | 0.2 / 0.2 [60] |
| L1-norm + LSQ (uniform) | 73.4 / 81.3 [80] | 64.7 / 70.0 [70] | 43.6 / 46.3 [60] |
| Taylor-FO + mask (global) | 74.5 / 83.7 [80] | 59.5 / 65.4 [70] | 26.6 / 28.4 [60] |
| Taylor-FO + LSQ (global) | 78.0 / 90.0 [80] | 74.1 / 83.8 [70] | 68.5 / 75.9 [60] |
| Random + LSQ (uniform) | 76.7 / 87.1 [80] | 72.3 / 80.3 [70] | 55.9 / 60.0 [60] |
| ID (QR) + LSQ (uniform) | 78.1 / 89.2 [80] | 74.9 / 83.5 [70] | 69.7 / 76.1 [60] |
