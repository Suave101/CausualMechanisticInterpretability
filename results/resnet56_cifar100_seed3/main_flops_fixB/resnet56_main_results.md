# ResNet-56 / CIFAR-100, seed 3 (teacher acc 70.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 60.5 / 68.4 [70] | 45.5 / 48.6 [50] | 17.5 / 18.2 [30] |
| Causal + LSQ + budget (s=0.3) | 55.4 / 61.5 [70] | 38.0 / 40.6 [50] | 13.8 / 14.5 [30] |
| Causal + budget | 50.5 / 55.9 [70] | 20.4 / 21.7 [50] | 7.0 / 7.2 [30] |
