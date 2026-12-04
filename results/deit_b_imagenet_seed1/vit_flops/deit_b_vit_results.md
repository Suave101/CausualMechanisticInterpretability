# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.4 / 95.2 [80] | 77.8 / 87.4 [70] | 54.7 / 58.6 [60] |
| Causal + LSQ (global) | 76.6 / 86.9 [80] | 73.6 / 82.0 [70] | 68.2 / 74.7 [60] |
| Top-score + LSQ (uniform) | 76.3 / 86.2 [80] | 72.2 / 80.3 [70] | 66.5 / 72.5 [60] |
| Causal + mask + budget | 74.7 / 81.9 [80] | 25.3 / 26.7 [70] | 0.9 / 0.9 [60] |
| VBP (Act-variance + mean-shift, global) | 79.1 / 88.5 [80] | 71.8 / 78.4 [70] | 42.4 / 44.9 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 80.9 / 93.8 [80] | 77.4 / 86.9 [70] | 67.6 / 73.8 [60] |
| Act-variance + LSQ (global) | 80.9 / 93.6 [80] | 77.3 / 86.5 [70] | 60.7 / 65.6 [60] |
| Act-variance + LSQ (budget) | 81.5 / 94.9 [80] | 78.0 / 87.5 [70] | 55.7 / 59.6 [60] |
| DVBP score + LSQ (budget) | 81.5 / 94.9 [80] | 78.0 / 87.5 [70] | 56.0 / 60.0 [60] |
| Causal + mean-shift + budget | 79.8 / 90.1 [80] | 72.0 / 78.8 [70] | 41.6 / 44.1 [60] |
| L1-norm + mask (global) | 20.5 / 21.3 [80] | 0.5 / 0.5 [70] | 0.1 / 0.1 [60] |
| L1-norm + LSQ (uniform) | 78.5 / 86.9 [80] | 74.1 / 80.5 [70] | 65.5 / 70.1 [60] |
| Taylor-FO + mask (global) | 71.3 / 78.7 [80] | 62.3 / 67.6 [70] | 34.2 / 36.7 [60] |
| Taylor-FO + LSQ (global) | 76.8 / 87.1 [80] | 73.6 / 81.9 [70] | 69.2 / 75.8 [60] |
| Random + LSQ (uniform) | 76.9 / 85.5 [80] | 71.9 / 78.5 [70] | 62.9 / 67.4 [60] |
| ID (QR) + LSQ (uniform) | 77.0 / 86.9 [80] | 72.4 / 80.1 [70] | 65.7 / 71.4 [60] |
