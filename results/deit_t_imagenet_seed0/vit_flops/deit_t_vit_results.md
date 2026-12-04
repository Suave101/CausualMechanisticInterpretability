# DeiT-T / ImageNet-1k, seed 0 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.5 / 75.1 [80] | 53.4 / 61.1 [70] | 28.4 / 31.1 [60] |
| Causal + LSQ (global) | 64.7 / 77.8 [80] | 56.5 / 65.2 [70] | 37.5 / 41.9 [60] |
| Top-score + LSQ (uniform) | 64.5 / 76.8 [80] | 53.3 / 60.6 [70] | 26.7 / 29.2 [60] |
| Causal + mask + budget | 35.2 / 39.0 [80] | 14.5 / 15.7 [70] | 3.2 / 3.4 [60] |
| VBP (Act-variance + mean-shift, global) | 61.5 / 71.9 [80] | 37.6 / 41.6 [70] | 13.3 / 14.1 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 65.0 / 77.5 [80] | 54.1 / 61.8 [70] | 33.5 / 36.9 [60] |
| Act-variance + LSQ (global) | 65.3 / 78.2 [80] | 55.1 / 63.1 [70] | 32.3 / 35.8 [60] |
| Act-variance + LSQ (budget) | 61.1 / 71.2 [80] | 50.1 / 56.9 [70] | 22.8 / 25.0 [60] |
| DVBP score + LSQ (budget) | 60.9 / 71.1 [80] | 50.2 / 57.0 [70] | 23.1 / 25.2 [60] |
| Causal + mean-shift + budget | 54.6 / 62.5 [80] | 39.8 / 44.5 [70] | 18.3 / 19.7 [60] |
| L1-norm + mask (global) | 20.7 / 22.9 [80] | 1.6 / 1.8 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 56.2 / 64.7 [80] | 29.6 / 32.8 [70] | 6.1 / 6.5 [60] |
| Taylor-FO + mask (global) | 59.1 / 69.2 [80] | 33.1 / 36.7 [70] | 7.5 / 8.3 [60] |
| Taylor-FO + LSQ (global) | 65.1 / 78.4 [80] | 57.5 / 66.5 [70] | 39.2 / 43.8 [60] |
| Random + LSQ (uniform) | 58.4 / 67.8 [80] | 43.3 / 48.5 [70] | 14.9 / 16.3 [60] |
| ID (QR) + LSQ (uniform) | 63.8 / 75.5 [80] | 51.2 / 58.0 [70] | 24.8 / 27.1 [60] |
