# ViT-B/16 / ImageNet-1k, seed 0 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.7 / 92.7 [80] | 73.5 / 81.9 [70] | 46.4 / 49.6 [60] |
| Causal + LSQ (global) | 79.2 / 91.8 [80] | 73.2 / 81.8 [70] | 52.2 / 56.3 [60] |
| Top-score + LSQ (uniform) | 76.8 / 87.7 [80] | 71.1 / 79.0 [70] | 59.5 / 64.7 [60] |
| VBP (Act-variance + mean-shift, global) | 74.1 / 82.4 [80] | 67.0 / 73.1 [70] | 54.4 / 58.6 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 74.1 / 82.1 [80] | 67.3 / 73.3 [70] | 57.4 / 61.9 [60] |
| Act-variance + LSQ (global) | 74.1 / 82.4 [80] | 67.0 / 73.1 [70] | 54.4 / 58.6 [60] |
| Act-variance + LSQ (budget) | 79.2 / 91.2 [80] | 72.9 / 80.9 [70] | 44.2 / 47.2 [60] |
| DVBP score + LSQ (budget) | 79.2 / 91.2 [80] | 73.0 / 81.1 [70] | 45.8 / 48.9 [60] |
| L1-norm + LSQ (uniform) | 70.6 / 77.6 [80] | 55.2 / 59.1 [70] | 29.1 / 30.7 [60] |
| Taylor-FO + LSQ (global) | 76.5 / 86.9 [80] | 69.1 / 76.6 [70] | 56.9 / 62.0 [60] |
| Random + LSQ (uniform) | 74.6 / 83.3 [80] | 66.3 / 72.5 [70] | 47.4 / 50.8 [60] |
| ID (QR) + LSQ (uniform) | 77.1 / 87.5 [80] | 71.6 / 79.0 [70] | 62.3 / 67.7 [60] |
