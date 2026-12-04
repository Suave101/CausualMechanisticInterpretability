# DeiT-B / ImageNet-1k, seed 2 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.5 / 95.2 [80] | 78.0 / 87.2 [70] | 53.5 / 57.3 [60] |
| Causal + LSQ (global) | 76.1 / 85.6 [80] | 72.6 / 80.1 [70] | 66.1 / 71.5 [60] |
| Top-score + LSQ (uniform) | 75.7 / 85.0 [80] | 70.7 / 77.8 [70] | 63.1 / 68.3 [60] |
| VBP (Act-variance + mean-shift, global) | 81.4 / 94.6 [80] | 78.8 / 88.3 [70] | 67.4 / 73.1 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 81.3 / 94.7 [80] | 78.4 / 88.0 [70] | 70.2 / 76.7 [60] |
| Act-variance + LSQ (global) | 81.4 / 94.6 [80] | 78.8 / 88.3 [70] | 67.4 / 73.1 [60] |
| Act-variance + LSQ (budget) | 81.6 / 95.1 [80] | 78.3 / 87.6 [70] | 57.9 / 62.2 [60] |
| DVBP score + LSQ (budget) | 81.6 / 95.1 [80] | 78.3 / 87.5 [70] | 57.8 / 62.0 [60] |
| L1-norm + LSQ (uniform) | 77.8 / 85.7 [80] | 71.5 / 77.3 [70] | 57.4 / 61.3 [60] |
| Taylor-FO + LSQ (global) | 76.5 / 86.4 [80] | 72.7 / 80.2 [70] | 66.3 / 72.0 [60] |
| Random + LSQ (uniform) | 76.0 / 83.5 [80] | 69.9 / 75.5 [70] | 57.3 / 61.3 [60] |
| ID (QR) + LSQ (uniform) | 77.0 / 87.0 [80] | 72.5 / 79.9 [70] | 65.1 / 70.2 [60] |
