# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 64.7 / 73.2 [56] | 44.7 / 48.9 [46] | 24.8 / 26.9 [37] |
| BN-|gamma| + LSQ (budget) | 41.3 / 45.1 [56] | 16.1 / 17.3 [46] | 7.9 / 8.5 [37] |
| Taylor-FO + LSQ (budget) | 65.2 / 74.1 [56] | 48.5 / 53.4 [46] | 29.5 / 32.0 [37] |
| HRank + LSQ (budget) | 58.0 / 64.6 [56] | 39.3 / 42.7 [46] | 22.9 / 24.9 [37] |
| CHIP + LSQ (budget) | 63.0 / 70.9 [56] | 43.8 / 48.1 [46] | 23.6 / 25.5 [37] |
| FPGM + LSQ (budget) | 66.2 / 75.2 [56] | 49.7 / 54.6 [46] | 28.4 / 30.7 [37] |
| Act-variance + LSQ (budget) | 64.5 / 73.1 [56] | 46.4 / 50.9 [46] | 27.2 / 29.3 [37] |
| Act-energy + LSQ (budget) | 64.7 / 73.4 [56] | 48.7 / 53.7 [46] | 28.6 / 31.0 [37] |
| Random + LSQ (budget) | 60.7 / 68.1 [56] | 34.7 / 37.6 [46] | 17.6 / 18.9 [37] |
| ID (QR) + LSQ (budget) | 63.7 / 72.1 [56] | 45.3 / 49.6 [46] | 26.1 / 28.2 [37] |
| ThiNet + LSQ (budget) | 67.1 / 76.7 [56] | 53.2 / 59.0 [46] | 32.3 / 35.1 [37] |
| Top-score + LSQ (budget) | 66.7 / 76.0 [56] | 52.0 / 57.6 [46] | 31.0 / 33.8 [37] |
| k-means + LSQ (budget) | 61.1 / 68.6 [56] | 41.9 / 45.7 [46] | 21.9 / 23.8 [37] |
| DeepAbstract + LSQ (budget) | 61.0 / 68.5 [56] | 42.1 / 46.0 [46] | 21.7 / 23.7 [37] |
