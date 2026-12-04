# DeiT-S / ImageNet-1k, seed 1 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 74.9 / 84.9 [80] | 57.7 / 62.5 [70] | 46.8 / 50.2 [60] |
| Causal + LSQ (global) | 72.0 / 81.3 [80] | 66.8 / 73.8 [70] | 56.6 / 61.8 [60] |
| Top-score + LSQ (uniform) | 72.9 / 82.7 [80] | 67.6 / 75.0 [70] | 56.1 / 61.1 [60] |
| Causal + mask + budget | 47.8 / 51.4 [80] | 11.7 / 12.4 [70] | 7.0 / 7.4 [60] |
| VBP (Act-variance + mean-shift, global) | 74.5 / 83.9 [80] | 66.5 / 73.0 [70] | 43.7 / 47.0 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.6 / 85.9 [80] | 71.3 / 79.1 [70] | 62.1 / 67.7 [60] |
| Act-variance + LSQ (global) | 75.9 / 86.4 [80] | 71.9 / 80.1 [70] | 62.2 / 67.8 [60] |
| Act-variance + LSQ (budget) | 74.6 / 83.9 [80] | 57.5 / 62.2 [70] | 46.8 / 50.1 [60] |
| DVBP score + LSQ (budget) | 74.5 / 83.9 [80] | 57.5 / 62.3 [70] | 46.8 / 50.1 [60] |
| Causal + mean-shift + budget | 67.0 / 73.9 [80] | 43.4 / 46.7 [70] | 31.6 / 33.7 [60] |
| L1-norm + mask (global) | 36.6 / 39.0 [80] | 4.4 / 4.7 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 72.8 / 81.0 [80] | 63.6 / 69.3 [70] | 45.4 / 48.6 [60] |
| Taylor-FO + mask (global) | 63.5 / 70.5 [80] | 46.4 / 50.4 [70] | 29.3 / 31.6 [60] |
| Taylor-FO + LSQ (global) | 72.5 / 81.8 [80] | 68.0 / 75.5 [70] | 60.5 / 66.0 [60] |
| Random + LSQ (uniform) | 72.4 / 80.8 [80] | 63.4 / 69.2 [70] | 47.5 / 50.9 [60] |
| ID (QR) + LSQ (uniform) | 74.3 / 84.0 [80] | 69.3 / 76.7 [70] | 57.0 / 61.9 [60] |
