# ViT-B/16 / ImageNet-1k, seed 2 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.5 / 92.7 [80] | 73.5 / 81.8 [70] | 46.0 / 49.3 [60] |
| Causal + LSQ (global) | 79.0 / 91.8 [80] | 73.5 / 81.9 [70] | 52.8 / 56.8 [60] |
| Top-score + LSQ (uniform) | 76.7 / 87.4 [80] | 70.7 / 78.7 [70] | 58.6 / 63.7 [60] |
| VBP (Act-variance + mean-shift, global) | 74.1 / 82.2 [80] | 67.3 / 73.3 [70] | 54.2 / 58.2 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 74.0 / 82.1 [80] | 67.4 / 73.5 [70] | 57.3 / 61.7 [60] |
| Act-variance + LSQ (global) | 74.1 / 82.2 [80] | 67.3 / 73.3 [70] | 54.2 / 58.2 [60] |
| Act-variance + LSQ (budget) | 79.0 / 90.9 [80] | 72.3 / 79.9 [70] | 44.3 / 47.1 [60] |
| DVBP score + LSQ (budget) | 79.0 / 91.0 [80] | 72.4 / 80.1 [70] | 45.4 / 48.3 [60] |
| L1-norm + LSQ (uniform) | 71.0 / 78.0 [80] | 55.3 / 59.4 [70] | 29.4 / 30.9 [60] |
| Taylor-FO + LSQ (global) | 76.6 / 87.6 [80] | 69.7 / 77.6 [70] | 57.0 / 62.2 [60] |
| Random + LSQ (uniform) | 74.5 / 83.6 [80] | 66.6 / 72.8 [70] | 48.8 / 52.1 [60] |
| ID (QR) + LSQ (uniform) | 77.0 / 87.3 [80] | 71.5 / 79.0 [70] | 62.3 / 67.5 [60] |
