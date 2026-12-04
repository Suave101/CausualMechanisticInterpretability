# DeiT-T / ImageNet-1k, seed 2 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.6 / 72.7 [80] | 45.5 / 51.6 [70] | 16.5 / 18.2 [60] |
| Causal + LSQ (global) | 64.7 / 77.6 [80] | 55.4 / 64.0 [70] | 33.9 / 37.9 [60] |
| Top-score + LSQ (uniform) | 64.4 / 77.1 [80] | 51.7 / 59.4 [70] | 28.1 / 31.3 [60] |
| VBP (Act-variance + mean-shift, global) | 65.6 / 78.7 [80] | 56.9 / 65.9 [70] | 36.0 / 40.2 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 65.0 / 77.9 [80] | 56.2 / 64.9 [70] | 37.1 / 41.5 [60] |
| Act-variance + LSQ (global) | 65.6 / 78.7 [80] | 56.9 / 65.9 [70] | 36.0 / 40.2 [60] |
| Act-variance + LSQ (budget) | 61.1 / 71.6 [80] | 46.0 / 52.1 [70] | 19.8 / 22.0 [60] |
| DVBP score + LSQ (budget) | 61.1 / 71.6 [80] | 45.9 / 52.1 [70] | 19.6 / 21.7 [60] |
| L1-norm + LSQ (uniform) | 55.0 / 63.5 [80] | 30.5 / 33.9 [70] | 12.0 / 13.2 [60] |
| Taylor-FO + LSQ (global) | 64.3 / 77.0 [80] | 56.1 / 65.2 [70] | 36.8 / 41.4 [60] |
| Random + LSQ (uniform) | 57.1 / 66.3 [80] | 40.7 / 45.8 [70] | 18.5 / 20.6 [60] |
| ID (QR) + LSQ (uniform) | 64.3 / 76.7 [80] | 53.4 / 61.4 [70] | 32.6 / 36.5 [60] |
