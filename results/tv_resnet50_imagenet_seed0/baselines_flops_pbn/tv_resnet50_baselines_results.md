# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.8 / 72.1 [56] | 48.7 / 53.3 [46] | 26.6 / 28.6 [37] |
| BN-|gamma| + LSQ (budget) | 46.9 / 51.1 [56] | 22.0 / 23.5 [46] | 8.0 / 8.5 [37] |
| Taylor-FO + LSQ (budget) | 66.2 / 75.2 [56] | 53.4 / 59.1 [46] | 32.3 / 34.9 [37] |
| HRank + LSQ (budget) | 57.4 / 63.6 [56] | 40.9 / 44.4 [46] | 19.9 / 21.5 [37] |
| CHIP + LSQ (budget) | 63.7 / 71.7 [56] | 48.1 / 52.6 [46] | 24.3 / 26.3 [37] |
| FPGM + LSQ (budget) | 64.5 / 72.9 [56] | 51.8 / 57.0 [46] | 30.4 / 32.8 [37] |
| Act-variance + LSQ (budget) | 64.4 / 72.6 [56] | 47.4 / 51.8 [46] | 24.8 / 26.7 [37] |
| Act-energy + LSQ (budget) | 62.6 / 70.6 [56] | 48.5 / 53.2 [46] | 28.1 / 30.3 [37] |
| Random + LSQ (budget) | 60.1 / 67.0 [56] | 45.3 / 49.2 [46] | 20.0 / 21.4 [37] |
| ID (QR) + LSQ (budget) | 64.6 / 73.1 [56] | 49.6 / 54.5 [46] | 27.1 / 29.2 [37] |
| ThiNet + LSQ (budget) | 65.5 / 74.3 [56] | 53.0 / 58.6 [46] | 32.6 / 35.3 [37] |
| Top-score + LSQ (budget) | 66.5 / 75.6 [56] | 53.8 / 59.4 [46] | 32.4 / 35.1 [37] |
| k-means + LSQ (budget) | 58.5 / 65.1 [56] | 42.0 / 45.9 [46] | 20.3 / 21.6 [37] |
