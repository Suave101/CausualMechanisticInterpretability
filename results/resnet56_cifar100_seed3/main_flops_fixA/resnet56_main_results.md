# ResNet-56 / CIFAR-100, seed 3 (teacher acc 70.79%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 60.8 / 68.9 [70] | 46.8 / 50.6 [50] | 11.4 / 11.8 [30] |
| Causal + LSQ + budget (s=0.3) | 54.4 / 60.7 [70] | 34.0 / 36.2 [50] | 6.5 / 6.9 [30] |
| Causal + budget | 48.3 / 52.4 [70] | 17.3 / 18.4 [50] | 3.6 / 3.6 [30] |
