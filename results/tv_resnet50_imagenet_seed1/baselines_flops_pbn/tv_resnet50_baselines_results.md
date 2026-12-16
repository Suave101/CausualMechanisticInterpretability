# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.9 / 72.2 [56] | 49.0 / 53.8 [46] | 26.2 / 28.2 [37] |
| BN-|gamma| + LSQ (budget) | 50.6 / 55.6 [56] | 22.7 / 24.4 [46] | 6.2 / 6.6 [37] |
| Taylor-FO + LSQ (budget) | 66.1 / 75.1 [56] | 53.1 / 58.7 [46] | 31.5 / 34.2 [37] |
| HRank + LSQ (budget) | 57.2 / 63.5 [56] | 41.7 / 45.5 [46] | 21.5 / 22.9 [37] |
| CHIP + LSQ (budget) | 64.0 / 72.0 [56] | 48.1 / 52.6 [46] | 23.8 / 25.7 [37] |
| FPGM + LSQ (budget) | 66.2 / 75.2 [56] | 52.0 / 57.2 [46] | 28.9 / 31.1 [37] |
| Act-variance + LSQ (budget) | 64.5 / 73.0 [56] | 48.3 / 53.2 [46] | 25.3 / 27.3 [37] |
| Act-energy + LSQ (budget) | 63.3 / 71.5 [56] | 49.1 / 54.2 [46] | 29.2 / 31.4 [37] |
| Random + LSQ (budget) | 59.8 / 66.6 [56] | 44.7 / 48.6 [46] | 22.5 / 24.1 [37] |
| ID (QR) + LSQ (budget) | 64.9 / 73.6 [56] | 50.4 / 55.4 [46] | 28.0 / 30.2 [37] |
| ThiNet + LSQ (budget) | 65.7 / 74.3 [56] | 53.5 / 58.9 [46] | 33.2 / 36.0 [37] |
| Top-score + LSQ (budget) | 66.2 / 75.2 [56] | 53.1 / 58.4 [46] | 31.8 / 34.5 [37] |
| k-means + LSQ (budget) | 58.3 / 64.7 [56] | 40.6 / 44.2 [46] | 19.0 / 20.6 [37] |
