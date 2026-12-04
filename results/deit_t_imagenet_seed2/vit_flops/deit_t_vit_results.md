# DeiT-T / ImageNet-1k, seed 2 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 63.6 / 75.4 [80] | 53.5 / 61.4 [70] | 29.0 / 32.0 [60] |
| Causal + LSQ (global) | 64.6 / 77.3 [80] | 56.7 / 65.6 [70] | 38.9 / 43.4 [60] |
| Top-score + LSQ (uniform) | 64.4 / 76.9 [80] | 53.3 / 60.9 [70] | 26.8 / 29.2 [60] |
| Causal + mask + budget | 34.1 / 38.0 [80] | 17.7 / 19.2 [70] | 3.4 / 3.6 [60] |
| VBP (Act-variance + mean-shift, global) | 61.3 / 71.4 [80] | 37.0 / 40.9 [70] | 13.4 / 14.4 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 64.7 / 77.3 [80] | 53.9 / 61.7 [70] | 33.2 / 36.6 [60] |
| Act-variance + LSQ (global) | 65.3 / 78.1 [80] | 54.6 / 62.6 [70] | 32.2 / 35.6 [60] |
| Act-variance + LSQ (budget) | 61.3 / 71.3 [80] | 48.3 / 54.5 [70] | 22.5 / 24.6 [60] |
| DVBP score + LSQ (budget) | 61.1 / 71.1 [80] | 48.0 / 54.3 [70] | 22.2 / 24.2 [60] |
| Causal + mean-shift + budget | 56.0 / 64.4 [80] | 41.9 / 46.9 [70] | 19.5 / 21.1 [60] |
| L1-norm + mask (global) | 20.7 / 22.9 [80] | 1.6 / 1.8 [70] | 0.4 / 0.4 [60] |
| L1-norm + LSQ (uniform) | 56.1 / 64.6 [80] | 29.6 / 32.8 [70] | 6.0 / 6.5 [60] |
| Taylor-FO + mask (global) | 59.6 / 70.1 [80] | 38.2 / 43.0 [70] | 7.4 / 7.9 [60] |
| Taylor-FO + LSQ (global) | 64.7 / 78.1 [80] | 57.3 / 66.7 [70] | 39.3 / 44.1 [60] |
| Random + LSQ (uniform) | 58.6 / 67.8 [80] | 43.5 / 48.6 [70] | 16.8 / 18.3 [60] |
| ID (QR) + LSQ (uniform) | 63.8 / 75.6 [80] | 51.0 / 57.8 [70] | 25.3 / 27.8 [60] |
