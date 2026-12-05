# ResNet-56 / CIFAR-100, seed 2 (teacher acc 71.01%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 58.6 / 66.1 [70] | 40.7 / 44.5 [50] | 11.3 / 11.8 [30] |
| Causal + LSQ + budget (s=0.3) | 53.0 / 59.3 [70] | 31.9 / 34.0 [50] | 5.9 / 6.1 [30] |
| Causal + budget | 49.0 / 53.8 [70] | 18.6 / 19.8 [50] | 3.0 / 3.0 [30] |
