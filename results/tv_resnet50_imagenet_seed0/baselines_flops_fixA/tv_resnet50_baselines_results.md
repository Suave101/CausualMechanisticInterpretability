# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 61.8 / 69.4 [56] | 49.3 / 54.2 [46] | 29.1 / 31.4 [37] |
| BN-|gamma| + LSQ (budget) | 46.4 / 50.7 [56] | 28.9 / 31.0 [46] | 8.8 / 9.3 [37] |
| Taylor-FO + LSQ (budget) | 63.7 / 71.8 [56] | 52.9 / 58.4 [46] | 33.1 / 36.0 [37] |
| HRank + LSQ (budget) | 55.1 / 60.9 [56] | 40.1 / 43.6 [46] | 20.1 / 21.8 [37] |
| CHIP + LSQ (budget) | 61.6 / 69.2 [56] | 48.8 / 53.5 [46] | 25.6 / 27.7 [37] |
| FPGM + LSQ (budget) | 64.2 / 72.6 [56] | 51.6 / 56.9 [46] | 31.3 / 33.8 [37] |
| Act-variance + LSQ (budget) | 61.3 / 68.8 [56] | 47.9 / 52.4 [46] | 28.7 / 30.9 [37] |
| Act-energy + LSQ (budget) | 60.7 / 68.0 [56] | 47.4 / 51.9 [46] | 27.3 / 29.5 [37] |
| Random + LSQ (budget) | 58.5 / 64.9 [56] | 47.0 / 51.2 [46] | 23.4 / 25.1 [37] |
| ID (QR) + LSQ (budget) | 62.5 / 70.4 [56] | 49.9 / 54.8 [46] | 28.1 / 30.4 [37] |
| ThiNet + LSQ (budget) | 63.1 / 71.1 [56] | 52.2 / 57.4 [46] | 33.4 / 36.2 [37] |
| Top-score + LSQ (budget) | 64.3 / 72.6 [56] | 53.1 / 58.7 [46] | 32.7 / 35.5 [37] |
| k-means + LSQ (budget) | 56.6 / 62.8 [56] | 42.6 / 46.5 [46] | 20.5 / 22.2 [37] |
