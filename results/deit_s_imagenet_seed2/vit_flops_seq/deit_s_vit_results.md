# DeiT-S / ImageNet-1k, seed 2 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 71.0 / 78.9 [80] | 33.6 / 35.8 [70] | 16.4 / 17.3 [60] |
| Causal + LSQ (global) | 70.8 / 79.5 [80] | 62.3 / 68.4 [70] | 44.6 / 48.1 [60] |
| Top-score + LSQ (uniform) | 72.4 / 81.6 [80] | 63.1 / 69.4 [70] | 45.6 / 49.0 [60] |
| VBP (Act-variance + mean-shift, global) | 75.8 / 86.1 [80] | 70.3 / 78.0 [70] | 58.1 / 63.1 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.5 / 85.7 [80] | 69.5 / 77.1 [70] | 57.3 / 62.3 [60] |
| Act-variance + LSQ (global) | 75.8 / 86.1 [80] | 70.3 / 78.0 [70] | 58.1 / 63.1 [60] |
| Act-variance + LSQ (budget) | 72.3 / 80.4 [80] | 40.3 / 43.2 [70] | 22.3 / 23.7 [60] |
| DVBP score + LSQ (budget) | 72.3 / 80.4 [80] | 40.5 / 43.4 [70] | 22.4 / 23.7 [60] |
| L1-norm + LSQ (uniform) | 68.7 / 75.4 [80] | 51.0 / 54.8 [70] | 26.2 / 27.9 [60] |
| Taylor-FO + LSQ (global) | 70.8 / 79.3 [80] | 63.7 / 69.9 [70] | 51.0 / 55.2 [60] |
| Random + LSQ (uniform) | 69.0 / 76.1 [80] | 52.6 / 56.9 [70] | 27.0 / 28.7 [60] |
| ID (QR) + LSQ (uniform) | 74.1 / 83.6 [80] | 66.9 / 73.7 [70] | 52.6 / 56.9 [60] |
