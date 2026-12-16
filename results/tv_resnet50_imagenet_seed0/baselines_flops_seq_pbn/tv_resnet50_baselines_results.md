# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 64.1 / 72.8 [56] | 45.4 / 50.0 [46] | 25.8 / 28.1 [37] |
| BN-|gamma| + LSQ (budget) | 38.1 / 41.6 [56] | 16.9 / 18.2 [46] | 8.1 / 8.8 [37] |
| Taylor-FO + LSQ (budget) | 65.9 / 75.2 [56] | 51.5 / 56.8 [46] | 30.8 / 33.4 [37] |
| HRank + LSQ (budget) | 57.8 / 64.3 [56] | 39.8 / 43.4 [46] | 23.2 / 25.3 [37] |
| CHIP + LSQ (budget) | 62.4 / 70.6 [56] | 45.3 / 49.9 [46] | 25.0 / 27.2 [37] |
| FPGM + LSQ (budget) | 65.8 / 75.0 [56] | 50.0 / 55.2 [46] | 29.0 / 31.5 [37] |
| Act-variance + LSQ (budget) | 63.8 / 72.4 [56] | 47.3 / 52.1 [46] | 27.0 / 29.3 [37] |
| Act-energy + LSQ (budget) | 64.0 / 72.8 [56] | 48.9 / 53.7 [46] | 29.0 / 31.7 [37] |
| Random + LSQ (budget) | 59.1 / 66.1 [56] | 36.9 / 40.2 [46] | 18.3 / 19.8 [37] |
| ID (QR) + LSQ (budget) | 63.4 / 71.6 [56] | 46.6 / 51.1 [46] | 27.2 / 29.5 [37] |
| ThiNet + LSQ (budget) | 66.7 / 76.4 [56] | 53.3 / 59.1 [46] | 33.4 / 36.3 [37] |
| Top-score + LSQ (budget) | 66.3 / 76.0 [56] | 52.4 / 58.0 [46] | 32.3 / 35.3 [37] |
| k-means + LSQ (budget) | 61.0 / 68.8 [56] | 42.0 / 46.1 [46] | 22.7 / 24.6 [37] |
| DeepAbstract + LSQ (budget) | 60.9 / 68.6 [56] | 42.1 / 46.1 [46] | 23.0 / 25.1 [37] |
