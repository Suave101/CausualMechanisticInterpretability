# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 61.3 / 69.1 [56] | 45.4 / 49.6 [46] | 26.0 / 28.1 [37] |
| BN-|gamma| + LSQ (budget) | 36.2 / 39.4 [56] | 21.3 / 22.9 [46] | 8.6 / 9.2 [37] |
| Taylor-FO + LSQ (budget) | 62.7 / 70.7 [56] | 48.6 / 53.5 [46] | 29.5 / 31.9 [37] |
| HRank + LSQ (budget) | 55.5 / 61.7 [56] | 39.0 / 42.5 [46] | 22.4 / 24.2 [37] |
| CHIP + LSQ (budget) | 59.3 / 66.4 [56] | 44.9 / 49.0 [46] | 25.0 / 27.1 [37] |
| FPGM + LSQ (budget) | 62.9 / 71.2 [56] | 47.9 / 52.7 [46] | 28.6 / 30.9 [37] |
| Act-variance + LSQ (budget) | 60.7 / 67.8 [56] | 45.4 / 49.6 [46] | 27.8 / 29.9 [37] |
| Act-energy + LSQ (budget) | 62.2 / 70.0 [56] | 47.5 / 52.1 [46] | 28.4 / 30.8 [37] |
| Random + LSQ (budget) | 55.2 / 61.1 [56] | 38.9 / 42.3 [46] | 19.4 / 20.9 [37] |
| ID (QR) + LSQ (budget) | 59.9 / 66.9 [56] | 45.2 / 49.3 [46] | 27.4 / 29.5 [37] |
| ThiNet + LSQ (budget) | 64.3 / 72.9 [56] | 51.5 / 56.8 [46] | 32.3 / 35.1 [37] |
| Top-score + LSQ (budget) | 63.5 / 71.6 [56] | 50.7 / 55.7 [46] | 32.0 / 34.8 [37] |
| k-means + LSQ (budget) | 57.8 / 64.4 [56] | 41.5 / 45.1 [46] | 22.4 / 24.5 [37] |
| DeepAbstract + LSQ (budget) | 58.3 / 65.2 [56] | 42.0 / 45.8 [46] | 23.1 / 25.1 [37] |
