# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 64.0 / 72.4 [56] | 47.4 / 51.9 [46] | 25.8 / 27.8 [37] |
| BN-|gamma| + LSQ (budget) | 50.6 / 55.6 [56] | 23.3 / 24.9 [46] | 6.7 / 7.0 [37] |
| Taylor-FO + LSQ (budget) | 65.5 / 74.4 [56] | 51.7 / 57.2 [46] | 31.7 / 34.3 [37] |
| HRank + LSQ (budget) | 57.5 / 63.6 [56] | 41.0 / 44.6 [46] | 19.4 / 20.8 [37] |
| CHIP + LSQ (budget) | 63.8 / 71.8 [56] | 47.9 / 52.6 [46] | 22.6 / 24.3 [37] |
| FPGM + LSQ (budget) | 66.1 / 75.2 [56] | 53.2 / 58.7 [46] | 28.9 / 31.3 [37] |
| Act-variance + LSQ (budget) | 64.3 / 72.4 [56] | 47.8 / 52.2 [46] | 26.0 / 27.9 [37] |
| Act-energy + LSQ (budget) | 62.5 / 70.4 [56] | 48.1 / 52.8 [46] | 28.6 / 31.0 [37] |
| Random + LSQ (budget) | 60.6 / 67.4 [56] | 42.7 / 46.2 [46] | 20.9 / 22.4 [37] |
| ID (QR) + LSQ (budget) | 64.9 / 73.2 [56] | 49.1 / 53.9 [46] | 25.8 / 27.8 [37] |
| ThiNet + LSQ (budget) | 65.2 / 73.8 [56] | 52.8 / 58.2 [46] | 31.9 / 34.5 [37] |
| Top-score + LSQ (budget) | 65.9 / 74.7 [56] | 52.9 / 58.3 [46] | 32.2 / 35.0 [37] |
| k-means + LSQ (budget) | 58.1 / 64.4 [56] | 40.8 / 44.3 [46] | 22.5 / 24.0 [37] |
