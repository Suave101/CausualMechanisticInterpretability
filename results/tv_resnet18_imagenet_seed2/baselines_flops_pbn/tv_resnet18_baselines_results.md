# ResNet-18 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 58.9 / 68.5 [70] | 33.9 / 37.6 [50] | 4.1 / 4.4 [30] |
| BN-|gamma| + LSQ (budget) | 46.5 / 52.5 [70] | 18.7 / 20.4 [50] | 1.1 / 1.1 [30] |
| Taylor-FO + LSQ (budget) | 60.5 / 71.3 [70] | 37.0 / 41.4 [50] | 5.2 / 5.7 [30] |
| HRank + LSQ (budget) | 56.2 / 64.7 [70] | 32.1 / 35.7 [50] | 6.4 / 7.1 [30] |
| CHIP + LSQ (budget) | 58.3 / 67.5 [70] | 32.6 / 36.0 [50] | 3.9 / 4.2 [30] |
| FPGM + LSQ (budget) | 59.5 / 69.4 [70] | 35.9 / 39.7 [50] | 5.3 / 5.7 [30] |
| Act-variance + LSQ (budget) | 58.9 / 68.7 [70] | 31.5 / 34.7 [50] | 4.0 / 4.3 [30] |
| Act-energy + LSQ (budget) | 58.3 / 67.8 [70] | 33.7 / 37.7 [50] | 5.4 / 6.0 [30] |
| Random + LSQ (budget) | 59.0 / 68.6 [70] | 32.0 / 35.1 [50] | 3.8 / 4.1 [30] |
| ID (QR) + LSQ (budget) | 58.9 / 68.5 [70] | 34.3 / 37.9 [50] | 4.0 / 4.3 [30] |
| ThiNet + LSQ (budget) | 60.3 / 70.9 [70] | 38.6 / 43.3 [50] | 7.3 / 8.2 [30] |
| Top-score + LSQ (budget) | 60.8 / 71.7 [70] | 37.8 / 42.5 [50] | 6.0 / 6.5 [30] |
| k-means + LSQ (budget) | 55.6 / 64.6 [70] | 26.4 / 29.3 [50] | 3.6 / 3.9 [30] |
