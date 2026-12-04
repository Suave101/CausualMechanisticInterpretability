# DeiT-B / ImageNet-1k, seed 0 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.3 / 95.2 [80] | 77.8 / 87.3 [70] | 57.0 / 61.3 [60] |
| Causal + LSQ (global) | 76.4 / 86.5 [80] | 73.3 / 81.6 [70] | 67.6 / 73.9 [60] |
| Top-score + LSQ (uniform) | 76.3 / 86.3 [80] | 72.0 / 79.9 [70] | 66.2 / 72.1 [60] |
| Causal + mask + budget | 73.9 / 80.8 [80] | 33.6 / 35.5 [70] | 2.3 / 2.4 [60] |
| VBP (Act-variance + mean-shift, global) | 79.3 / 88.7 [80] | 71.8 / 78.3 [70] | 43.0 / 45.6 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 80.9 / 93.7 [80] | 77.3 / 86.9 [70] | 67.8 / 74.0 [60] |
| Act-variance + LSQ (global) | 80.9 / 93.6 [80] | 77.3 / 86.5 [70] | 61.0 / 65.8 [60] |
| Act-variance + LSQ (budget) | 81.5 / 95.0 [80] | 77.7 / 87.3 [70] | 58.7 / 63.0 [60] |
| DVBP score + LSQ (budget) | 81.4 / 95.0 [80] | 77.7 / 87.3 [70] | 58.8 / 63.1 [60] |
| Causal + mean-shift + budget | 79.9 / 90.2 [80] | 72.1 / 78.8 [70] | 44.7 / 47.3 [60] |
| L1-norm + mask (global) | 20.5 / 21.3 [80] | 0.5 / 0.5 [70] | 0.1 / 0.1 [60] |
| L1-norm + LSQ (uniform) | 78.4 / 86.8 [80] | 74.1 / 80.6 [70] | 65.4 / 70.1 [60] |
| Taylor-FO + mask (global) | 71.7 / 79.2 [80] | 61.7 / 67.0 [70] | 33.8 / 36.0 [60] |
| Taylor-FO + LSQ (global) | 77.1 / 87.5 [80] | 74.1 / 82.2 [70] | 69.4 / 75.8 [60] |
| Random + LSQ (uniform) | 76.9 / 85.6 [80] | 71.9 / 78.5 [70] | 61.5 / 66.1 [60] |
| ID (QR) + LSQ (uniform) | 76.9 / 87.0 [80] | 72.8 / 80.5 [70] | 65.5 / 71.3 [60] |
