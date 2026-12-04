# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.6 / 75.2 [80] | 50.6 / 57.5 [70] | 32.6 / 36.0 [60] |
| Causal + LSQ (global) | 64.5 / 77.4 [80] | 56.0 / 64.7 [70] | 37.7 / 42.1 [60] |
| Top-score + LSQ (uniform) | 64.4 / 76.9 [80] | 52.7 / 60.2 [70] | 26.4 / 28.8 [60] |
| Causal + mask + budget | 27.0 / 29.9 [80] | 13.1 / 14.1 [70] | 5.7 / 6.0 [60] |
| VBP (Act-variance + mean-shift, global) | 61.4 / 71.4 [80] | 37.6 / 41.7 [70] | 13.4 / 14.4 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 64.8 / 77.2 [80] | 54.0 / 61.8 [70] | 33.0 / 36.5 [60] |
| Act-variance + LSQ (global) | 65.2 / 78.0 [80] | 54.9 / 62.9 [70] | 32.8 / 36.3 [60] |
| Act-variance + LSQ (budget) | 61.2 / 71.2 [80] | 46.5 / 52.3 [70] | 26.6 / 29.1 [60] |
| DVBP score + LSQ (budget) | 61.1 / 71.1 [80] | 46.1 / 51.8 [70] | 26.3 / 28.8 [60] |
| Causal + mean-shift + budget | 54.5 / 62.4 [80] | 40.0 / 44.6 [70] | 21.3 / 23.2 [60] |
| L1-norm + mask (global) | 20.7 / 22.9 [80] | 1.6 / 1.8 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 56.1 / 64.6 [80] | 29.2 / 32.4 [70] | 6.0 / 6.5 [60] |
| Taylor-FO + mask (global) | 59.2 / 69.2 [80] | 35.5 / 39.5 [70] | 6.2 / 6.7 [60] |
| Taylor-FO + LSQ (global) | 64.9 / 78.2 [80] | 57.7 / 66.9 [70] | 38.9 / 43.5 [60] |
| Random + LSQ (uniform) | 58.6 / 67.5 [80] | 41.7 / 46.4 [70] | 16.0 / 17.3 [60] |
| ID (QR) + LSQ (uniform) | 63.6 / 75.4 [80] | 51.0 / 57.7 [70] | 25.2 / 27.7 [60] |
