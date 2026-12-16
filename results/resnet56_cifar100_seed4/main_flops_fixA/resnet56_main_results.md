# ResNet-56 / CIFAR-100, seed 4 (teacher acc 70.40%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 59.2 / 67.5 [70] | 42.3 / 45.5 [50] | 10.7 / 10.9 [30] |
| Causal + LSQ + budget (s=0.3) | 54.8 / 61.9 [70] | 28.6 / 31.2 [50] | 6.8 / 7.2 [30] |
| Causal + budget | 48.5 / 53.8 [70] | 15.8 / 16.8 [50] | 3.9 / 4.1 [30] |
