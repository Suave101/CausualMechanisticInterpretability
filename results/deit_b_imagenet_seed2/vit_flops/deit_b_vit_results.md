# DeiT-B / ImageNet-1k, seed 2 (teacher acc 81.80%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 81.3 / 95.3 [80] | 77.7 / 87.5 [70] | 56.7 / 60.9 [60] |
| Causal + LSQ (global) | 76.7 / 86.9 [80] | 73.5 / 81.9 [70] | 67.7 / 74.4 [60] |
| Top-score + LSQ (uniform) | 76.2 / 86.4 [80] | 72.2 / 80.3 [70] | 66.0 / 72.1 [60] |
| Causal + mask + budget | 73.2 / 79.9 [80] | 31.0 / 32.8 [70] | 1.2 / 1.3 [60] |
| VBP (Act-variance + mean-shift, global) | 79.3 / 88.6 [80] | 71.7 / 78.3 [70] | 42.1 / 44.6 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 80.9 / 93.8 [80] | 77.3 / 86.9 [70] | 67.9 / 74.2 [60] |
| Act-variance + LSQ (global) | 81.0 / 93.7 [80] | 77.3 / 86.5 [70] | 60.8 / 65.7 [60] |
| Act-variance + LSQ (budget) | 81.4 / 95.0 [80] | 77.9 / 87.4 [70] | 57.2 / 61.2 [60] |
| DVBP score + LSQ (budget) | 81.4 / 95.0 [80] | 77.9 / 87.4 [70] | 57.4 / 61.4 [60] |
| Causal + mean-shift + budget | 79.9 / 90.4 [80] | 72.2 / 79.0 [70] | 44.4 / 46.9 [60] |
| L1-norm + mask (global) | 20.5 / 21.3 [80] | 0.5 / 0.5 [70] | 0.1 / 0.1 [60] |
| L1-norm + LSQ (uniform) | 78.4 / 86.9 [80] | 74.2 / 80.5 [70] | 65.3 / 70.0 [60] |
| Taylor-FO + mask (global) | 72.1 / 80.0 [80] | 62.3 / 67.8 [70] | 35.7 / 38.2 [60] |
| Taylor-FO + LSQ (global) | 77.1 / 87.9 [80] | 74.1 / 82.5 [70] | 69.4 / 76.0 [60] |
| Random + LSQ (uniform) | 77.0 / 85.5 [80] | 71.8 / 78.3 [70] | 63.1 / 67.6 [60] |
| ID (QR) + LSQ (uniform) | 76.8 / 86.9 [80] | 72.4 / 80.1 [70] | 65.6 / 71.3 [60] |
