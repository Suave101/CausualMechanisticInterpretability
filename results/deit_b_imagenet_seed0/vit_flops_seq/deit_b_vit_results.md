# DeiT-B / ImageNet-1k, seed 0 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.5 / 95.0 [80] | 78.0 / 87.1 [70] | 54.3 / 58.1 [60] |
| Causal + LSQ (global) | 75.9 / 85.2 [80] | 72.4 / 79.9 [70] | 65.8 / 71.2 [60] |
| Top-score + LSQ (uniform) | 75.9 / 85.1 [80] | 70.8 / 77.6 [70] | 63.2 / 68.2 [60] |
| VBP (Act-variance + mean-shift, global) | 81.4 / 94.6 [80] | 78.4 / 88.1 [70] | 67.5 / 73.3 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 81.3 / 94.5 [80] | 78.3 / 87.8 [70] | 70.3 / 76.6 [60] |
| Act-variance + LSQ (global) | 81.4 / 94.6 [80] | 78.4 / 88.1 [70] | 67.5 / 73.3 [60] |
| Act-variance + LSQ (budget) | 81.6 / 95.1 [80] | 78.4 / 87.9 [70] | 58.8 / 63.1 [60] |
| DVBP score + LSQ (budget) | 81.6 / 95.1 [80] | 78.4 / 87.9 [70] | 58.9 / 63.2 [60] |
| L1-norm + LSQ (uniform) | 77.8 / 85.8 [80] | 71.5 / 77.4 [70] | 58.0 / 61.9 [60] |
| Taylor-FO + LSQ (global) | 76.5 / 86.0 [80] | 72.9 / 80.4 [70] | 66.8 / 72.3 [60] |
| Random + LSQ (uniform) | 76.0 / 83.8 [80] | 69.1 / 74.8 [70] | 57.6 / 61.4 [60] |
| ID (QR) + LSQ (uniform) | 77.1 / 87.1 [80] | 72.8 / 80.3 [70] | 65.5 / 70.9 [60] |
