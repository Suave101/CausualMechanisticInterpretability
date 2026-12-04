# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.4 / 72.2 [80] | 39.1 / 43.9 [70] | 21.8 / 24.3 [60] |
| Causal + LSQ (global) | 64.4 / 77.3 [80] | 55.1 / 63.6 [70] | 34.3 / 38.4 [60] |
| Top-score + LSQ (uniform) | 64.3 / 76.8 [80] | 51.9 / 59.3 [70] | 28.6 / 31.7 [60] |
| VBP (Act-variance + mean-shift, global) | 65.8 / 78.7 [80] | 57.2 / 65.9 [70] | 36.4 / 40.6 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 65.3 / 78.1 [80] | 56.3 / 64.9 [70] | 37.2 / 41.7 [60] |
| Act-variance + LSQ (global) | 65.8 / 78.7 [80] | 57.2 / 65.9 [70] | 36.4 / 40.6 [60] |
| Act-variance + LSQ (budget) | 61.2 / 71.5 [80] | 41.5 / 46.8 [70] | 24.1 / 26.6 [60] |
| DVBP score + LSQ (budget) | 61.3 / 71.6 [80] | 41.7 / 46.8 [70] | 24.1 / 26.6 [60] |
| L1-norm + LSQ (uniform) | 55.3 / 63.9 [80] | 31.2 / 34.8 [70] | 12.6 / 13.8 [60] |
| Taylor-FO + LSQ (global) | 64.3 / 77.0 [80] | 56.5 / 65.5 [70] | 37.0 / 41.6 [60] |
| Random + LSQ (uniform) | 57.8 / 67.0 [80] | 40.1 / 45.0 [70] | 18.8 / 20.6 [60] |
| ID (QR) + LSQ (uniform) | 64.4 / 76.7 [80] | 53.6 / 61.3 [70] | 33.4 / 37.3 [60] |
