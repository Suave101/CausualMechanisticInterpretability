# DeiT-S / ImageNet-1k, seed 2 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 74.7 / 84.4 [80] | 58.8 / 64.1 [70] | 42.4 / 45.7 [60] |
| Causal + LSQ (global) | 72.1 / 81.8 [80] | 66.8 / 74.2 [70] | 57.3 / 62.5 [60] |
| Top-score + LSQ (uniform) | 73.5 / 83.5 [80] | 67.1 / 74.7 [70] | 55.2 / 60.1 [60] |
| Causal + mask + budget | 50.4 / 54.5 [80] | 21.4 / 22.8 [70] | 10.8 / 11.5 [60] |
| VBP (Act-variance + mean-shift, global) | 74.4 / 83.8 [80] | 66.4 / 72.9 [70] | 43.0 / 46.2 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.8 / 86.1 [80] | 71.3 / 79.1 [70] | 62.1 / 67.7 [60] |
| Act-variance + LSQ (global) | 75.9 / 86.4 [80] | 72.0 / 80.1 [70] | 62.4 / 68.0 [60] |
| Act-variance + LSQ (budget) | 74.7 / 84.0 [80] | 59.0 / 64.1 [70] | 42.7 / 45.8 [60] |
| DVBP score + LSQ (budget) | 74.7 / 84.0 [80] | 59.1 / 64.2 [70] | 42.7 / 45.8 [60] |
| Causal + mean-shift + budget | 67.4 / 74.5 [80] | 44.8 / 48.1 [70] | 26.7 / 28.6 [60] |
| L1-norm + mask (global) | 36.6 / 39.0 [80] | 4.4 / 4.7 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 72.8 / 81.0 [80] | 63.7 / 69.3 [70] | 45.3 / 48.4 [60] |
| Taylor-FO + mask (global) | 62.5 / 69.5 [80] | 49.0 / 53.7 [70] | 27.0 / 29.3 [60] |
| Taylor-FO + LSQ (global) | 72.8 / 82.5 [80] | 68.3 / 76.1 [70] | 61.1 / 67.0 [60] |
| Random + LSQ (uniform) | 72.2 / 80.8 [80] | 64.6 / 70.6 [70] | 44.2 / 47.3 [60] |
| ID (QR) + LSQ (uniform) | 74.3 / 83.9 [80] | 69.1 / 76.3 [70] | 57.2 / 62.1 [60] |
