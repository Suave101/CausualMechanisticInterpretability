# ResNet-56 / CIFAR-100, seed 4 (teacher acc 70.40%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 58.9 / 66.8 [70] | 39.8 / 43.1 [50] | 11.0 / 11.5 [30] |
| Causal + LSQ + budget (s=0.3) | 54.9 / 61.9 [70] | 32.0 / 34.0 [50] | 9.0 / 9.3 [30] |
| Causal + budget | 50.5 / 56.3 [70] | 21.1 / 22.6 [50] | 5.4 / 5.7 [30] |
