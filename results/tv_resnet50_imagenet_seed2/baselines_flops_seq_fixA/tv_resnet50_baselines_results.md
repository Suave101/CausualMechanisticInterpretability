# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 62.7 / 70.8 [56] | 46.4 / 51.0 [46] | 26.2 / 28.2 [37] |
| BN-|gamma| + LSQ (budget) | 38.6 / 42.1 [56] | 17.2 / 18.5 [46] | 8.4 / 8.9 [37] |
| Taylor-FO + LSQ (budget) | 63.9 / 72.2 [56] | 47.8 / 52.7 [46] | 28.9 / 31.2 [37] |
| HRank + LSQ (budget) | 56.9 / 63.4 [56] | 39.7 / 43.2 [46] | 21.8 / 23.4 [37] |
| CHIP + LSQ (budget) | 60.8 / 68.0 [56] | 42.3 / 46.2 [46] | 23.9 / 25.7 [37] |
| FPGM + LSQ (budget) | 64.6 / 73.4 [56] | 49.6 / 54.6 [46] | 28.6 / 30.7 [37] |
| Act-variance + LSQ (budget) | 62.2 / 70.2 [56] | 45.9 / 50.3 [46] | 27.1 / 29.2 [37] |
| Act-energy + LSQ (budget) | 63.8 / 72.0 [56] | 48.3 / 52.9 [46] | 27.9 / 30.2 [37] |
| Random + LSQ (budget) | 59.3 / 66.2 [56] | 34.4 / 37.6 [46] | 18.0 / 19.3 [37] |
| ID (QR) + LSQ (budget) | 62.1 / 70.0 [56] | 44.8 / 48.8 [46] | 26.3 / 28.4 [37] |
| ThiNet + LSQ (budget) | 65.7 / 74.9 [56] | 52.1 / 57.5 [46] | 31.6 / 34.3 [37] |
| Top-score + LSQ (budget) | 65.1 / 74.0 [56] | 50.7 / 56.0 [46] | 30.6 / 33.1 [37] |
| k-means + LSQ (budget) | 60.1 / 67.4 [56] | 41.3 / 45.0 [46] | 21.9 / 23.6 [37] |
| DeepAbstract + LSQ (budget) | 59.5 / 66.2 [56] | 40.6 / 44.0 [46] | 21.6 / 23.2 [37] |
