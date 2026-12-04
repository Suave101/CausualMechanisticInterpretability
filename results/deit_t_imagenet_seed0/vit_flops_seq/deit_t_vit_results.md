# DeiT-T / ImageNet-1k, seed 0 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.1 / 71.8 [80] | 48.6 / 55.2 [70] | 18.0 / 19.8 [60] |
| Causal + LSQ (global) | 64.7 / 77.8 [80] | 55.7 / 64.0 [70] | 34.4 / 38.5 [60] |
| Top-score + LSQ (uniform) | 64.0 / 76.4 [80] | 51.9 / 59.6 [70] | 28.0 / 31.1 [60] |
| VBP (Act-variance + mean-shift, global) | 65.6 / 78.8 [80] | 56.9 / 66.0 [70] | 36.4 / 40.6 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 65.3 / 78.2 [80] | 56.1 / 64.7 [70] | 37.3 / 41.5 [60] |
| Act-variance + LSQ (global) | 65.6 / 78.8 [80] | 56.9 / 66.0 [70] | 36.4 / 40.6 [60] |
| Act-variance + LSQ (budget) | 60.5 / 70.9 [80] | 48.8 / 55.3 [70] | 20.3 / 22.3 [60] |
| DVBP score + LSQ (budget) | 60.6 / 70.9 [80] | 48.7 / 55.1 [70] | 20.1 / 22.1 [60] |
| L1-norm + LSQ (uniform) | 55.2 / 63.7 [80] | 31.7 / 35.5 [70] | 12.7 / 13.9 [60] |
| Taylor-FO + LSQ (global) | 64.9 / 77.9 [80] | 56.7 / 65.6 [70] | 37.6 / 42.0 [60] |
| Random + LSQ (uniform) | 57.7 / 67.2 [80] | 42.0 / 47.1 [70] | 17.3 / 19.1 [60] |
| ID (QR) + LSQ (uniform) | 64.2 / 76.5 [80] | 53.5 / 61.4 [70] | 33.1 / 37.0 [60] |
