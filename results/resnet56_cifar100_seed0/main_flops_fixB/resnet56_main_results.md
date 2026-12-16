# ResNet-56 / CIFAR-100, seed 0 (teacher acc 71.05%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 60.5 / 67.8 [70] | 43.9 / 47.1 [50] | 16.0 / 16.9 [30] |
| Causal + LSQ + budget (s=0.3) | 56.6 / 63.5 [70] | 39.2 / 42.2 [50] | 10.7 / 11.2 [30] |
| Causal + budget | 51.3 / 56.7 [70] | 24.7 / 26.1 [50] | 6.8 / 7.3 [30] |
