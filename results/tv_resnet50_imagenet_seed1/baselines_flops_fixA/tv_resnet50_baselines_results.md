# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 62.9 / 70.9 [56] | 50.9 / 56.0 [46] | 29.1 / 31.4 [37] |
| BN-|gamma| + LSQ (budget) | 50.4 / 55.3 [56] | 25.4 / 27.3 [46] | 9.0 / 9.6 [37] |
| Taylor-FO + LSQ (budget) | 64.6 / 73.0 [56] | 53.6 / 59.2 [46] | 32.3 / 35.0 [37] |
| HRank + LSQ (budget) | 56.8 / 63.0 [56] | 41.8 / 45.6 [46] | 20.6 / 22.2 [37] |
| CHIP + LSQ (budget) | 62.1 / 69.3 [56] | 47.5 / 51.8 [46] | 24.0 / 25.9 [37] |
| FPGM + LSQ (budget) | 65.0 / 73.8 [56] | 52.2 / 57.6 [46] | 30.6 / 33.0 [37] |
| Act-variance + LSQ (budget) | 62.3 / 69.9 [56] | 49.7 / 54.6 [46] | 28.1 / 30.1 [37] |
| Act-energy + LSQ (budget) | 61.9 / 69.4 [56] | 48.7 / 53.5 [46] | 27.8 / 29.9 [37] |
| Random + LSQ (budget) | 59.6 / 66.2 [56] | 45.1 / 49.1 [46] | 22.8 / 24.5 [37] |
| ID (QR) + LSQ (budget) | 63.7 / 71.7 [56] | 51.0 / 55.8 [46] | 27.3 / 29.3 [37] |
| ThiNet + LSQ (budget) | 64.1 / 72.2 [56] | 52.5 / 58.0 [46] | 32.6 / 35.4 [37] |
| Top-score + LSQ (budget) | 64.9 / 73.5 [56] | 53.0 / 58.5 [46] | 33.0 / 35.9 [37] |
| k-means + LSQ (budget) | 58.1 / 64.6 [56] | 41.2 / 44.8 [46] | 20.7 / 22.3 [37] |
