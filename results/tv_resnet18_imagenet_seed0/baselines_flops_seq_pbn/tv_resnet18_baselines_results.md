# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| L1-norm + LSQ (budget) | 63.3 / 77.0 [70] | 45.0 / 51.3 [50] | 10.5 / 11.5 [30] |
| BN-|gamma| + LSQ (budget) | 57.8 / 68.5 [70] | 28.6 / 32.0 [50] | 4.0 / 4.4 [30] |
| Taylor-FO + LSQ (budget) | 64.4 / 79.0 [70] | 47.5 / 54.8 [50] | 15.1 / 16.9 [30] |
| HRank + LSQ (budget) | 61.1 / 73.4 [70] | 40.9 / 46.7 [50] | 14.4 / 16.0 [30] |
| CHIP + LSQ (budget) | 62.8 / 76.0 [70] | 43.4 / 49.5 [50] | 10.9 / 12.0 [30] |
| FPGM + LSQ (budget) | 63.5 / 77.4 [70] | 46.0 / 52.5 [50] | 12.2 / 13.7 [30] |
| Act-variance + LSQ (budget) | 63.2 / 77.0 [70] | 44.3 / 50.5 [50] | 11.6 / 12.9 [30] |
| Act-energy + LSQ (budget) | 63.2 / 76.8 [70] | 46.0 / 52.9 [50] | 15.1 / 16.9 [30] |
| Random + LSQ (budget) | 62.8 / 76.3 [70] | 44.8 / 51.1 [50] | 10.6 / 11.8 [30] |
| ID (QR) + LSQ (budget) | 63.1 / 76.7 [70] | 44.3 / 50.6 [50] | 11.6 / 12.9 [30] |
| ThiNet + LSQ (budget) | 64.5 / 78.9 [70] | 48.4 / 56.1 [50] | 14.8 / 16.6 [30] |
| Top-score + LSQ (budget) | 64.5 / 79.3 [70] | 48.2 / 55.5 [50] | 16.4 / 18.4 [30] |
| k-means + LSQ (budget) | 63.1 / 77.0 [70] | 43.0 / 49.3 [50] | 14.3 / 15.9 [30] |
| DeepAbstract + LSQ (budget) | 62.8 / 76.4 [70] | 43.6 / 50.1 [50] | 13.2 / 14.8 [30] |
