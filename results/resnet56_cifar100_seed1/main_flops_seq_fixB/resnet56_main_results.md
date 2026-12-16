# ResNet-56 / CIFAR-100, seed 1 (teacher acc 70.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 68.0 / 82.4 [70] | 63.3 / 72.0 [50] | 42.4 / 45.8 [30] |
| Causal + LSQ + budget (s=0.3) | 67.8 / 81.4 [70] | 60.3 / 67.6 [50] | 40.9 / 44.1 [30] |
| Causal + budget | 68.2 / 81.6 [70] | 60.8 / 67.6 [50] | 40.9 / 43.6 [30] |
