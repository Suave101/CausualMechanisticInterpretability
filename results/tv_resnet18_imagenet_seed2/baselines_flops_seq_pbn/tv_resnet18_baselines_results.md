# ResNet-18 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.0 / 76.7 [70] | 43.8 / 50.1 [50] | 10.2 / 11.2 [30] |
| BN-|gamma| + LSQ (budget) | 57.0 / 67.3 [70] | 25.2 / 28.1 [50] | 3.6 / 4.0 [30] |
| Taylor-FO + LSQ (budget) | 64.2 / 78.7 [70] | 47.1 / 54.1 [50] | 14.7 / 16.3 [30] |
| HRank + LSQ (budget) | 61.0 / 73.5 [70] | 40.7 / 46.7 [50] | 14.4 / 16.2 [30] |
| CHIP + LSQ (budget) | 62.8 / 76.2 [70] | 42.0 / 47.9 [50] | 10.6 / 11.7 [30] |
| FPGM + LSQ (budget) | 63.3 / 77.3 [70] | 44.8 / 51.1 [50] | 11.8 / 12.9 [30] |
| Act-variance + LSQ (budget) | 63.2 / 77.0 [70] | 43.1 / 49.4 [50] | 11.6 / 12.8 [30] |
| Act-energy + LSQ (budget) | 62.8 / 76.5 [70] | 45.2 / 52.0 [50] | 15.4 / 17.1 [30] |
| Random + LSQ (budget) | 63.1 / 76.5 [70] | 40.7 / 46.3 [50] | 10.5 / 11.6 [30] |
| ID (QR) + LSQ (budget) | 62.8 / 76.3 [70] | 44.0 / 50.2 [50] | 11.6 / 12.8 [30] |
| ThiNet + LSQ (budget) | 64.0 / 78.4 [70] | 47.6 / 55.0 [50] | 15.4 / 17.0 [30] |
| Top-score + LSQ (budget) | 64.2 / 78.9 [70] | 47.8 / 55.2 [50] | 16.4 / 18.1 [30] |
| k-means + LSQ (budget) | 62.5 / 76.2 [70] | 42.1 / 47.9 [50] | 11.9 / 13.2 [30] |
| DeepAbstract + LSQ (budget) | 62.6 / 75.8 [70] | 41.6 / 47.5 [50] | 13.2 / 14.9 [30] |
