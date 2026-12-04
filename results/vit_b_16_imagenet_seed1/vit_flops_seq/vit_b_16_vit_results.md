# ViT-B/16 / ImageNet-1k, seed 1 (teacher acc 81.07%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 20 | 30 | 40 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 79.6 / 92.6 [80] | 73.5 / 81.5 [70] | 42.3 / 44.9 [60] |
| Causal + LSQ (global) | 79.3 / 91.7 [80] | 72.8 / 81.1 [70] | 51.1 / 54.9 [60] |
| Top-score + LSQ (uniform) | 76.9 / 87.6 [80] | 70.9 / 78.7 [70] | 59.1 / 64.0 [60] |
| VBP (Act-variance + mean-shift, global) | 74.1 / 82.3 [80] | 66.9 / 72.7 [70] | 54.0 / 57.7 [60] |
| DVBP + OB2C (denoised var + LSQ, global) | 73.8 / 81.7 [80] | 67.1 / 72.9 [70] | 56.8 / 61.1 [60] |
| Act-variance + LSQ (global) | 74.1 / 82.3 [80] | 66.9 / 72.7 [70] | 54.0 / 57.7 [60] |
| Act-variance + LSQ (budget) | 79.2 / 91.1 [80] | 72.6 / 80.1 [70] | 40.7 / 43.1 [60] |
| DVBP score + LSQ (budget) | 79.1 / 91.1 [80] | 72.7 / 80.3 [70] | 41.9 / 44.5 [60] |
| L1-norm + LSQ (uniform) | 70.6 / 77.5 [80] | 54.8 / 58.7 [70] | 29.5 / 31.1 [60] |
| Taylor-FO + LSQ (global) | 76.8 / 87.7 [80] | 70.2 / 77.9 [70] | 58.0 / 63.0 [60] |
| Random + LSQ (uniform) | 74.3 / 83.0 [80] | 66.1 / 72.1 [70] | 46.8 / 50.1 [60] |
| ID (QR) + LSQ (uniform) | 77.1 / 87.4 [80] | 70.9 / 78.1 [70] | 61.8 / 66.9 [60] |
