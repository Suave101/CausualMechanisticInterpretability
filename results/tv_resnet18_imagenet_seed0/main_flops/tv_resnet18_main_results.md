# ResNet-18 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 69.76%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 59.7 / 70.2 [70] | 35.6 / 39.7 [50] | 6.4 / 7.0 [30] |
| Causal + LSQ + budget (s=0.3) | 53.3 / 61.0 [70] | 23.3 / 25.9 [50] | 2.5 / 2.7 [30] |
| Causal + LSQ | 53.7 / 62.1 [70] | 24.5 / 27.1 [50] | 1.9 / 2.1 [30] |
| Causal + budget | 25.5 / 28.0 [70] | 2.3 / 2.5 [50] | 0.4 / 0.4 [30] |
| Causal (fold) | 26.0 / 28.6 [70] | 1.8 / 2.0 [50] | 0.3 / 0.3 [30] |
| Top-score + LSQ (uniform) | 56.7 / 66.4 [70] | 34.5 / 38.8 [50] | 5.7 / 6.4 [30] |
| k-means + LSQ | 53.4 / 61.7 [70] | 26.7 / 29.8 [50] | 3.7 / 4.0 [30] |
| Random + LSQ | 55.0 / 63.8 [70] | 31.1 / 34.5 [50] | 3.6 / 3.8 [30] |
