# ResNet-18 / CIFAR-10, seed 1 (teacher acc 94.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 94.7 / 98.8 [70] | 93.0 / 95.6 [50] | 91.2 / 93.3 [30] |
| Causal + LSQ + budget (s=0.3) | 94.6 / 98.3 [70] | 93.6 / 96.6 [50] | 91.0 / 93.0 [30] |
| Causal + budget | 94.4 / 98.1 [70] | 93.6 / 96.3 [50] | 90.3 / 92.0 [30] |
