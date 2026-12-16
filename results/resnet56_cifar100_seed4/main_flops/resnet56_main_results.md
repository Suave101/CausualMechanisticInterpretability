# ResNet-56 / CIFAR-100, seed 4 (teacher acc 70.40%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 56.7 / 64.0 [70] | 39.8 / 43.0 [50] | 12.0 / 12.5 [30] |
| Causal + LSQ + budget (s=0.3) | 54.0 / 60.6 [70] | 33.5 / 35.9 [50] | 9.0 / 9.3 [30] |
| Causal + LSQ | 44.6 / 48.7 [70] | 19.3 / 20.5 [50] | 6.7 / 7.1 [30] |
| Causal + budget | 48.0 / 53.6 [70] | 20.9 / 22.4 [50] | 5.1 / 5.6 [30] |
| Causal (fold) | 30.5 / 32.6 [70] | 9.8 / 10.5 [50] | 3.9 / 4.1 [30] |
| Top-score + LSQ (uniform) | 52.2 / 57.3 [70] | 32.3 / 34.9 [50] | 11.2 / 11.3 [30] |
| k-means + LSQ | 42.7 / 47.1 [70] | 22.9 / 24.2 [50] | 8.1 / 8.4 [30] |
| Random + LSQ | 42.3 / 45.8 [70] | 23.9 / 25.1 [50] | 7.1 / 7.3 [30] |
