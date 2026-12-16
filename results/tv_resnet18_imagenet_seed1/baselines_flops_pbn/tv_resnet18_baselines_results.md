# ResNet-18 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 59.0 / 68.7 [70] | 35.0 / 38.8 [50] | 3.8 / 4.1 [30] |
| BN-|gamma| + LSQ (budget) | 46.3 / 52.4 [70] | 18.1 / 19.9 [50] | 1.1 / 1.1 [30] |
| Taylor-FO + LSQ (budget) | 60.7 / 71.7 [70] | 38.4 / 42.9 [50] | 7.0 / 7.7 [30] |
| HRank + LSQ (budget) | 55.6 / 64.0 [70] | 32.6 / 36.4 [50] | 5.9 / 6.6 [30] |
| CHIP + LSQ (budget) | 57.7 / 67.0 [70] | 32.0 / 35.5 [50] | 4.6 / 5.0 [30] |
| FPGM + LSQ (budget) | 59.4 / 69.4 [70] | 36.7 / 40.6 [50] | 5.3 / 5.7 [30] |
| Act-variance + LSQ (budget) | 58.6 / 68.2 [70] | 33.1 / 36.6 [50] | 3.3 / 3.6 [30] |
| Act-energy + LSQ (budget) | 58.5 / 68.1 [70] | 34.3 / 38.1 [50] | 5.8 / 6.4 [30] |
| Random + LSQ (budget) | 56.1 / 65.1 [70] | 32.5 / 35.9 [50] | 4.2 / 4.6 [30] |
| ID (QR) + LSQ (budget) | 58.8 / 68.6 [70] | 35.3 / 39.0 [50] | 4.6 / 5.0 [30] |
| ThiNet + LSQ (budget) | 60.4 / 70.9 [70] | 39.5 / 44.2 [50] | 7.6 / 8.4 [30] |
| Top-score + LSQ (budget) | 60.6 / 71.7 [70] | 37.5 / 41.9 [50] | 6.0 / 6.6 [30] |
| k-means + LSQ (budget) | 54.8 / 62.9 [70] | 28.1 / 31.1 [50] | 3.8 / 4.2 [30] |
