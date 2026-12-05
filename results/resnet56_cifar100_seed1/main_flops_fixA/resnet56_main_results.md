# ResNet-56 / CIFAR-100, seed 1 (teacher acc 70.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.9 / 70.0 [70] | 47.5 / 52.0 [50] | 12.5 / 13.3 [30] |
| Causal + LSQ + budget (s=0.3) | 51.5 / 56.8 [70] | 28.5 / 30.1 [50] | 6.4 / 6.5 [30] |
| Causal + budget | 47.2 / 51.3 [70] | 14.9 / 15.7 [50] | 2.8 / 3.0 [30] |
