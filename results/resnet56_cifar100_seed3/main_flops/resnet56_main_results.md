# ResNet-56 / CIFAR-100, seed 3 (teacher acc 70.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 59.7 / 66.9 [70] | 43.0 / 45.9 [50] | 17.5 / 18.2 [30] |
| Causal + LSQ + budget (s=0.3) | 54.3 / 60.1 [70] | 37.2 / 40.0 [50] | 13.8 / 14.5 [30] |
| Causal + LSQ | 44.4 / 47.9 [70] | 22.1 / 23.2 [50] | 7.2 / 7.3 [30] |
| Causal + budget | 50.8 / 55.5 [70] | 25.6 / 26.9 [50] | 7.0 / 7.2 [30] |
| Causal (fold) | 30.4 / 32.6 [70] | 10.7 / 11.3 [50] | 3.3 / 3.4 [30] |
| Top-score + LSQ (uniform) | 54.1 / 59.7 [70] | 32.9 / 35.0 [50] | 11.1 / 11.7 [30] |
| k-means + LSQ | 45.0 / 48.9 [70] | 24.0 / 25.4 [50] | 6.5 / 6.7 [30] |
| Random + LSQ | 45.3 / 49.1 [70] | 22.5 / 23.5 [50] | 6.2 / 6.6 [30] |
