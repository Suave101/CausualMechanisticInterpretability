# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 62.9 / 71.1 [56] | 49.0 / 53.8 [46] | 28.1 / 30.4 [37] |
| BN-|gamma| + LSQ (budget) | 47.0 / 51.3 [56] | 24.6 / 26.5 [46] | 8.2 / 8.7 [37] |
| Taylor-FO + LSQ (budget) | 64.5 / 73.0 [56] | 49.6 / 54.7 [46] | 31.1 / 33.6 [37] |
| HRank + LSQ (budget) | 56.6 / 62.6 [56] | 38.8 / 42.1 [46] | 19.7 / 21.3 [37] |
| CHIP + LSQ (budget) | 62.0 / 69.6 [56] | 45.5 / 49.7 [46] | 23.5 / 25.5 [37] |
| FPGM + LSQ (budget) | 65.1 / 73.6 [56] | 52.5 / 57.8 [46] | 30.0 / 32.3 [37] |
| Act-variance + LSQ (budget) | 62.8 / 70.7 [56] | 47.7 / 52.4 [46] | 27.6 / 29.7 [37] |
| Act-energy + LSQ (budget) | 62.4 / 70.1 [56] | 46.8 / 51.3 [46] | 26.8 / 28.9 [37] |
| Random + LSQ (budget) | 59.2 / 65.8 [56] | 42.3 / 46.0 [46] | 23.4 / 25.0 [37] |
| ID (QR) + LSQ (budget) | 63.0 / 70.9 [56] | 47.1 / 51.5 [46] | 26.5 / 28.5 [37] |
| ThiNet + LSQ (budget) | 64.6 / 72.9 [56] | 51.1 / 56.3 [46] | 32.7 / 35.5 [37] |
| Top-score + LSQ (budget) | 64.5 / 72.8 [56] | 50.7 / 56.0 [46] | 31.6 / 34.5 [37] |
| k-means + LSQ (budget) | 56.8 / 63.0 [56] | 39.3 / 42.6 [46] | 21.1 / 22.7 [37] |
