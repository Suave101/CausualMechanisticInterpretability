# ResNet-18 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.3 / 76.8 [70] | 46.0 / 52.5 [50] | 11.0 / 12.1 [30] |
| BN-|gamma| + LSQ (budget) | 57.4 / 67.7 [70] | 28.3 / 31.7 [50] | 4.2 / 4.6 [30] |
| Taylor-FO + LSQ (budget) | 64.3 / 78.9 [70] | 49.3 / 57.0 [50] | 17.2 / 18.9 [30] |
| HRank + LSQ (budget) | 60.8 / 73.2 [70] | 42.2 / 48.1 [50] | 14.8 / 16.4 [30] |
| CHIP + LSQ (budget) | 62.6 / 75.7 [70] | 43.6 / 49.9 [50] | 12.0 / 13.5 [30] |
| FPGM + LSQ (budget) | 63.5 / 77.5 [70] | 45.8 / 52.3 [50] | 12.5 / 13.7 [30] |
| Act-variance + LSQ (budget) | 63.3 / 77.1 [70] | 45.3 / 52.0 [50] | 12.6 / 13.7 [30] |
| Act-energy + LSQ (budget) | 63.1 / 76.8 [70] | 46.3 / 53.4 [50] | 15.7 / 17.5 [30] |
| Random + LSQ (budget) | 62.1 / 75.0 [70] | 44.4 / 50.6 [50] | 10.5 / 11.6 [30] |
| ID (QR) + LSQ (budget) | 63.1 / 76.7 [70] | 45.4 / 51.8 [50] | 12.5 / 13.7 [30] |
| ThiNet + LSQ (budget) | 64.2 / 78.7 [70] | 48.4 / 55.8 [50] | 16.4 / 18.3 [30] |
| Top-score + LSQ (budget) | 64.2 / 79.0 [70] | 48.3 / 55.6 [50] | 16.9 / 18.8 [30] |
| k-means + LSQ (budget) | 62.6 / 76.2 [70] | 44.5 / 51.2 [50] | 14.1 / 15.7 [30] |
| DeepAbstract + LSQ (budget) | 62.5 / 75.9 [70] | 43.8 / 50.2 [50] | 14.5 / 15.8 [30] |
