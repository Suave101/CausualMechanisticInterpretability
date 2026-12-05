# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.1 / 71.1 [56] | 48.3 / 53.1 [46] | 25.7 / 28.0 [37] |
| BN-|gamma| + LSQ (budget) | 41.5 / 45.4 [56] | 19.0 / 20.6 [46] | 8.0 / 8.7 [37] |
| Taylor-FO + LSQ (budget) | 64.5 / 73.2 [56] | 51.3 / 57.0 [46] | 29.6 / 32.1 [37] |
| HRank + LSQ (budget) | 58.0 / 64.9 [56] | 40.0 / 43.8 [46] | 22.0 / 23.8 [37] |
| CHIP + LSQ (budget) | 60.8 / 68.3 [56] | 44.3 / 48.5 [46] | 23.7 / 25.8 [37] |
| FPGM + LSQ (budget) | 64.4 / 73.2 [56] | 50.4 / 55.5 [46] | 28.4 / 30.9 [37] |
| Act-variance + LSQ (budget) | 62.8 / 71.1 [56] | 47.8 / 52.7 [46] | 26.8 / 29.1 [37] |
| Act-energy + LSQ (budget) | 63.4 / 72.1 [56] | 49.4 / 54.6 [46] | 27.9 / 30.4 [37] |
| Random + LSQ (budget) | 57.6 / 64.2 [56] | 38.1 / 41.5 [46] | 19.1 / 20.6 [37] |
| ID (QR) + LSQ (budget) | 62.4 / 70.4 [56] | 48.1 / 53.0 [46] | 26.2 / 28.3 [37] |
| ThiNet + LSQ (budget) | 66.1 / 75.6 [56] | 53.3 / 59.1 [46] | 31.4 / 34.2 [37] |
| Top-score + LSQ (budget) | 64.8 / 73.8 [56] | 51.8 / 57.5 [46] | 30.7 / 33.5 [37] |
| k-means + LSQ (budget) | 60.5 / 68.0 [56] | 42.4 / 46.5 [46] | 21.9 / 23.6 [37] |
| DeepAbstract + LSQ (budget) | 61.0 / 68.7 [56] | 42.4 / 46.4 [46] | 22.0 / 23.8 [37] |
