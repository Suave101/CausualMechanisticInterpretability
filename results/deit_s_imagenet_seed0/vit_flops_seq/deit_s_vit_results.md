# DeiT-S / ImageNet-1k, seed 0 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 70.7 / 78.2 [80] | 41.1 / 44.0 [70] | 30.5 / 32.7 [60] |
| Causal + LSQ (global) | 70.7 / 79.4 [80] | 62.0 / 68.1 [70] | 44.1 / 47.4 [60] |
| Top-score + LSQ (uniform) | 72.1 / 81.3 [80] | 62.9 / 68.9 [70] | 45.7 / 49.2 [60] |
| VBP (Act-variance + mean-shift, global) | 75.5 / 85.9 [80] | 70.5 / 78.4 [70] | 58.0 / 63.2 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.3 / 85.6 [80] | 69.5 / 77.0 [70] | 57.4 / 62.4 [60] |
| Act-variance + LSQ (global) | 75.5 / 85.9 [80] | 70.5 / 78.4 [70] | 58.0 / 63.2 [60] |
| Act-variance + LSQ (budget) | 71.4 / 79.1 [80] | 45.4 / 48.8 [70] | 37.9 / 40.4 [60] |
| DVBP score + LSQ (budget) | 71.4 / 79.2 [80] | 45.5 / 48.9 [70] | 37.9 / 40.5 [60] |
| L1-norm + LSQ (uniform) | 68.6 / 75.2 [80] | 51.1 / 55.2 [70] | 26.9 / 28.6 [60] |
| Taylor-FO + LSQ (global) | 70.9 / 79.4 [80] | 64.2 / 70.6 [70] | 51.8 / 56.2 [60] |
| Random + LSQ (uniform) | 68.9 / 76.0 [80] | 52.1 / 56.2 [70] | 28.8 / 30.5 [60] |
| ID (QR) + LSQ (uniform) | 74.2 / 83.7 [80] | 67.0 / 73.8 [70] | 52.5 / 56.7 [60] |
