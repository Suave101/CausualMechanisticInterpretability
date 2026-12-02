# ResNet-56 / CIFAR-100, seed 0 (teacher acc 71.05%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 60.6 / 67.5 [70] | 43.6 / 46.7 [50] | 15.8 / 16.6 [30] |
| Causal + LSQ + budget (s=0.3) | 56.9 / 63.7 [70] | 40.0 / 43.0 [50] | 10.7 / 11.2 [30] |
| Causal + LSQ | 43.9 / 48.0 [70] | 20.2 / 21.8 [50] | 7.7 / 7.7 [30] |
| Causal + budget | 49.9 / 54.3 [70] | 26.8 / 28.2 [50] | 6.8 / 7.3 [30] |
| Causal (fold) | 31.2 / 33.2 [70] | 9.3 / 9.8 [50] | 2.7 / 2.6 [30] |
| Top-score + LSQ (uniform) | 52.4 / 58.0 [70] | 33.4 / 35.5 [50] | 10.1 / 10.6 [30] |
| k-means + LSQ | 43.3 / 47.2 [70] | 20.9 / 22.0 [50] | 7.8 / 8.3 [30] |
| Random + LSQ | 46.2 / 50.4 [70] | 22.1 / 23.5 [50] | 6.0 / 6.2 [30] |
