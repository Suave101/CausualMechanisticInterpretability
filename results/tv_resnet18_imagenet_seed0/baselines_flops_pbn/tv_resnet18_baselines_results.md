# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 58.6 / 68.0 [70] | 34.8 / 38.4 [50] | 4.5 / 4.9 [30] |
| BN-|gamma| + LSQ (budget) | 45.5 / 51.3 [70] | 18.5 / 20.1 [50] | 1.4 / 1.4 [30] |
| Taylor-FO + LSQ (budget) | 59.8 / 70.2 [70] | 36.2 / 40.6 [50] | 5.6 / 6.2 [30] |
| HRank + LSQ (budget) | 54.5 / 62.7 [70] | 31.8 / 35.3 [50] | 6.6 / 7.2 [30] |
| CHIP + LSQ (budget) | 57.7 / 66.9 [70] | 34.4 / 38.1 [50] | 4.1 / 4.5 [30] |
| FPGM + LSQ (budget) | 58.8 / 68.4 [70] | 37.1 / 41.0 [50] | 5.3 / 5.8 [30] |
| Act-variance + LSQ (budget) | 57.2 / 66.5 [70] | 32.9 / 36.5 [50] | 4.4 / 4.8 [30] |
| Act-energy + LSQ (budget) | 58.1 / 67.3 [70] | 34.4 / 38.4 [50] | 5.4 / 6.0 [30] |
| Random + LSQ (budget) | 57.0 / 65.9 [70] | 33.5 / 37.1 [50] | 4.0 / 4.4 [30] |
| ID (QR) + LSQ (budget) | 58.1 / 67.6 [70] | 34.9 / 38.5 [50] | 4.2 / 4.5 [30] |
| ThiNet + LSQ (budget) | 59.8 / 70.2 [70] | 39.2 / 44.0 [50] | 7.2 / 8.0 [30] |
| Top-score + LSQ (budget) | 60.6 / 71.2 [70] | 38.4 / 43.5 [50] | 7.1 / 7.8 [30] |
| k-means + LSQ (budget) | 55.8 / 64.7 [70] | 25.4 / 28.2 [50] | 4.7 / 5.0 [30] |
