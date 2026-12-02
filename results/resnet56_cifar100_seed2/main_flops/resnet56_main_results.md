# ResNet-56 / CIFAR-100, seed 2 (teacher acc 71.01%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 53.6 / 59.4 [70] | 33.9 / 37.0 [50] | 13.5 / 14.0 [30] |
| Causal + LSQ + budget (s=0.3) | 46.9 / 50.9 [70] | 30.4 / 31.9 [50] | 9.0 / 9.8 [30] |
| Causal + LSQ | 44.1 / 48.3 [70] | 20.7 / 21.9 [50] | 6.3 / 6.4 [30] |
| Causal + budget | 49.0 / 53.9 [70] | 21.3 / 22.8 [50] | 6.0 / 6.4 [30] |
| Causal (fold) | 33.5 / 36.1 [70] | 10.1 / 10.6 [50] | 3.4 / 3.4 [30] |
| Top-score + LSQ (uniform) | 51.2 / 56.6 [70] | 32.4 / 34.8 [50] | 11.3 / 12.0 [30] |
| k-means + LSQ | 45.1 / 49.5 [70] | 24.1 / 25.3 [50] | 8.3 / 8.5 [30] |
| Random + LSQ | 44.0 / 48.5 [70] | 20.8 / 21.6 [50] | 5.7 / 5.8 [30] |
