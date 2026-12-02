# ResNet-56 / CIFAR-100, seed 1 (teacher acc 70.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 59.4 / 67.2 [70] | 44.4 / 47.5 [50] | 13.5 / 14.1 [30] |
| Causal + LSQ + budget (s=0.3) | 46.7 / 51.2 [70] | 30.8 / 32.5 [50] | 10.2 / 10.7 [30] |
| Causal + LSQ | 44.6 / 47.6 [70] | 21.1 / 22.0 [50] | 6.4 / 6.4 [30] |
| Causal + budget | 50.6 / 56.2 [70] | 21.3 / 22.6 [50] | 5.2 / 5.6 [30] |
| Causal (fold) | 31.9 / 34.0 [70] | 9.6 / 10.3 [50] | 3.0 / 3.3 [30] |
| Top-score + LSQ (uniform) | 53.5 / 59.8 [70] | 33.9 / 36.8 [50] | 12.7 / 13.5 [30] |
| k-means + LSQ | 43.7 / 47.2 [70] | 21.8 / 22.8 [50] | 6.0 / 5.9 [30] |
| Random + LSQ | 41.9 / 45.7 [70] | 19.6 / 20.5 [50] | 6.2 / 6.4 [30] |
