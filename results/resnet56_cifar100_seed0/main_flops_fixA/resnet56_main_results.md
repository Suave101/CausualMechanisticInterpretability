# ResNet-56 / CIFAR-100, seed 0 (teacher acc 71.05%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 60.6 / 68.3 [70] | 46.1 / 49.9 [50] | 10.3 / 10.8 [30] |
| Causal + LSQ + budget (s=0.3) | 55.7 / 62.1 [70] | 34.0 / 36.0 [50] | 7.6 / 7.5 [30] |
| Causal + budget | 50.0 / 55.4 [70] | 20.2 / 21.2 [50] | 2.9 / 3.0 [30] |
