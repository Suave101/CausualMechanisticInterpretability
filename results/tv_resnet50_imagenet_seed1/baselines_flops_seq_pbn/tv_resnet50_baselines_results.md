# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 64.7 / 73.4 [56] | 47.2 / 51.8 [46] | 25.6 / 27.7 [37] |
| BN-|gamma| + LSQ (budget) | 41.6 / 45.2 [56] | 18.3 / 19.6 [46] | 7.8 / 8.4 [37] |
| Taylor-FO + LSQ (budget) | 66.0 / 75.4 [56] | 51.6 / 57.1 [46] | 31.6 / 34.3 [37] |
| HRank + LSQ (budget) | 57.9 / 64.7 [56] | 40.9 / 44.7 [46] | 23.6 / 25.4 [37] |
| CHIP + LSQ (budget) | 62.8 / 70.9 [56] | 44.7 / 49.1 [46] | 24.5 / 26.4 [37] |
| FPGM + LSQ (budget) | 66.2 / 75.8 [56] | 50.4 / 55.6 [46] | 29.6 / 31.9 [37] |
| Act-variance + LSQ (budget) | 64.8 / 74.0 [56] | 48.2 / 53.0 [46] | 27.8 / 30.1 [37] |
| Act-energy + LSQ (budget) | 64.9 / 74.1 [56] | 49.2 / 54.4 [46] | 30.0 / 32.4 [37] |
| Random + LSQ (budget) | 59.6 / 66.9 [56] | 38.2 / 41.6 [46] | 20.1 / 21.6 [37] |
| ID (QR) + LSQ (budget) | 64.2 / 72.9 [56] | 47.6 / 52.3 [46] | 27.6 / 29.9 [37] |
| ThiNet + LSQ (budget) | 67.0 / 76.9 [56] | 54.0 / 59.9 [46] | 34.3 / 37.4 [37] |
| Top-score + LSQ (budget) | 66.6 / 76.2 [56] | 52.1 / 57.5 [46] | 31.6 / 34.3 [37] |
| k-means + LSQ (budget) | 61.5 / 69.2 [56] | 42.5 / 46.4 [46] | 23.0 / 24.6 [37] |
| DeepAbstract + LSQ (budget) | 61.5 / 69.3 [56] | 42.2 / 46.3 [46] | 22.8 / 24.7 [37] |
