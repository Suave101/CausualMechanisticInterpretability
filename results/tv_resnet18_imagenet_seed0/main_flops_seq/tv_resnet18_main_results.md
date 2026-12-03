# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 64.5 / 79.3 [70] | 47.7 / 54.7 [50] | 16.3 / 18.1 [30] |
| Causal + LSQ + budget (s=0.3) | 62.9 / 76.8 [70] | 41.8 / 47.7 [50] | 10.2 / 11.2 [30] |
| Causal + LSQ | 59.3 / 70.9 [70] | 36.6 / 41.5 [50] | 7.6 / 8.4 [30] |
| Causal + budget | 62.4 / 75.7 [70] | 40.1 / 45.5 [50] | 10.9 / 12.0 [30] |
| Causal (fold) | 59.2 / 70.7 [70] | 35.2 / 39.8 [50] | 6.9 / 7.7 [30] |
| Top-score + LSQ (uniform) | 59.4 / 70.9 [70] | 41.2 / 47.4 [50] | 12.1 / 13.7 [30] |
| k-means + LSQ | 57.9 / 68.8 [70] | 37.4 / 42.8 [50] | 8.9 / 10.0 [30] |
| Random + LSQ | 58.7 / 69.5 [70] | 38.4 / 43.4 [50] | 7.2 / 7.8 [30] |
