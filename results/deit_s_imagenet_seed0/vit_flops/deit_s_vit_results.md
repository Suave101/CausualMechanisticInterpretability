# DeiT-S / ImageNet-1k, seed 0 (teacher acc 79.83%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 74.9 / 84.4 [80] | 62.4 / 68.2 [70] | 52.6 / 56.8 [60] |
| Causal + LSQ (global) | 72.0 / 81.4 [80] | 66.8 / 74.1 [70] | 56.8 / 61.8 [60] |
| Top-score + LSQ (uniform) | 73.0 / 83.0 [80] | 67.1 / 74.5 [70] | 56.0 / 61.0 [60] |
| Causal + mask + budget | 40.8 / 43.6 [80] | 24.4 / 26.1 [70] | 17.6 / 18.6 [60] |
| VBP (Act-variance + mean-shift, global) | 74.5 / 83.9 [80] | 66.4 / 73.1 [70] | 43.2 / 46.4 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 75.7 / 86.1 [80] | 71.1 / 78.9 [70] | 62.3 / 68.0 [60] |
| Act-variance + LSQ (global) | 75.8 / 86.4 [80] | 72.0 / 80.2 [70] | 62.3 / 67.9 [60] |
| Act-variance + LSQ (budget) | 74.5 / 83.7 [80] | 61.2 / 66.6 [70] | 53.4 / 57.5 [60] |
| DVBP score + LSQ (budget) | 74.4 / 83.7 [80] | 61.4 / 66.9 [70] | 53.5 / 57.8 [60] |
| Causal + mean-shift + budget | 67.4 / 74.3 [80] | 48.3 / 52.0 [70] | 37.9 / 40.6 [60] |
| L1-norm + mask (global) | 36.6 / 39.0 [80] | 4.4 / 4.7 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 72.8 / 81.0 [80] | 63.6 / 69.4 [70] | 45.5 / 48.7 [60] |
| Taylor-FO + mask (global) | 65.2 / 72.4 [80] | 48.1 / 52.5 [70] | 30.0 / 32.5 [60] |
| Taylor-FO + LSQ (global) | 72.6 / 82.0 [80] | 68.4 / 76.0 [70] | 61.0 / 66.7 [60] |
| Random + LSQ (uniform) | 72.5 / 80.8 [80] | 62.6 / 68.1 [70] | 46.5 / 49.6 [60] |
| ID (QR) + LSQ (uniform) | 74.5 / 84.1 [80] | 69.3 / 76.7 [70] | 57.4 / 62.4 [60] |
