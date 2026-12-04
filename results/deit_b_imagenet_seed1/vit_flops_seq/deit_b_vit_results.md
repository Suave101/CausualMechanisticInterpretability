# DeiT-B / ImageNet-1k, seed 1 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.6 / 95.0 [80] | 78.2 / 87.4 [70] | 53.5 / 57.3 [60] |
| Causal + LSQ (global) | 76.0 / 85.2 [80] | 72.3 / 79.5 [70] | 65.8 / 71.3 [60] |
| Top-score + LSQ (uniform) | 75.5 / 84.6 [80] | 70.7 / 77.6 [70] | 63.1 / 67.9 [60] |
| VBP (Act-variance + mean-shift, global) | 81.4 / 94.5 [80] | 78.5 / 88.0 [70] | 67.4 / 73.1 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 81.3 / 94.5 [80] | 78.3 / 87.9 [70] | 70.1 / 76.4 [60] |
| Act-variance + LSQ (global) | 81.4 / 94.5 [80] | 78.5 / 88.0 [70] | 67.4 / 73.1 [60] |
| Act-variance + LSQ (budget) | 81.6 / 95.0 [80] | 78.7 / 88.1 [70] | 57.4 / 61.4 [60] |
| DVBP score + LSQ (budget) | 81.6 / 95.1 [80] | 78.7 / 88.1 [70] | 57.4 / 61.6 [60] |
| L1-norm + LSQ (uniform) | 77.7 / 85.8 [80] | 70.8 / 76.5 [70] | 57.6 / 61.4 [60] |
| Taylor-FO + LSQ (global) | 76.4 / 86.0 [80] | 72.3 / 79.7 [70] | 66.3 / 71.8 [60] |
| Random + LSQ (uniform) | 75.9 / 83.6 [80] | 69.5 / 75.3 [70] | 57.2 / 61.1 [60] |
| ID (QR) + LSQ (uniform) | 77.1 / 86.7 [80] | 72.5 / 79.7 [70] | 65.3 / 70.7 [60] |
