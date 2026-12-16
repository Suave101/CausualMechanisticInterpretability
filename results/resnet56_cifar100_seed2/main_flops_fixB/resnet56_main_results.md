# ResNet-56 / CIFAR-100, seed 2 (teacher acc 71.01%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 57.9 / 65.9 [70] | 36.3 / 39.5 [50] | 14.2 / 14.7 [30] |
| Causal + LSQ + budget (s=0.3) | 52.4 / 58.4 [70] | 29.3 / 31.0 [50] | 9.0 / 9.8 [30] |
| Causal + budget | 50.1 / 55.0 [70] | 20.2 / 21.4 [50] | 6.0 / 6.4 [30] |
