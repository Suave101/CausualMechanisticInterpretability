# DeiT-S / ImageNet-1k, seed 1 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 71.4 / 79.0 [80] | 29.0 / 30.9 [70] | 18.7 / 19.9 [60] |
| Causal + LSQ (global) | 70.8 / 79.2 [80] | 62.5 / 68.2 [70] | 44.7 / 47.9 [60] |
| Top-score + LSQ (uniform) | 72.3 / 81.1 [80] | 63.4 / 69.2 [70] | 46.2 / 49.6 [60] |
| VBP (Act-variance + mean-shift, global) | 75.6 / 86.1 [80] | 70.6 / 78.3 [70] | 58.5 / 63.3 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.5 / 85.7 [80] | 69.9 / 77.3 [70] | 57.3 / 62.1 [60] |
| Act-variance + LSQ (global) | 75.6 / 86.1 [80] | 70.6 / 78.3 [70] | 58.5 / 63.3 [60] |
| Act-variance + LSQ (budget) | 72.2 / 80.0 [80] | 34.9 / 37.1 [70] | 23.3 / 24.7 [60] |
| DVBP score + LSQ (budget) | 72.1 / 79.9 [80] | 34.7 / 37.1 [70] | 23.2 / 24.7 [60] |
| L1-norm + LSQ (uniform) | 68.6 / 75.2 [80] | 51.1 / 55.1 [70] | 27.4 / 29.1 [60] |
| Taylor-FO + LSQ (global) | 70.9 / 79.1 [80] | 63.9 / 70.0 [70] | 51.4 / 55.6 [60] |
| Random + LSQ (uniform) | 68.3 / 75.3 [80] | 52.2 / 56.3 [70] | 28.9 / 30.7 [60] |
| ID (QR) + LSQ (uniform) | 74.2 / 83.5 [80] | 67.4 / 74.2 [70] | 52.5 / 56.7 [60] |
