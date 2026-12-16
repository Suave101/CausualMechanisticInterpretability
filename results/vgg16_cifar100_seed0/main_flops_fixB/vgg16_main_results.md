# VGG-16-BN / CIFAR-100, seed 0 (teacher acc 73.19%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 66.7 / 78.8 [70] | 62.9 / 72.1 [50] | 50.9 / 56.9 [30] |
| Causal + LSQ + budget (s=0.3) | 65.5 / 77.0 [70] | 58.8 / 66.2 [50] | 46.0 / 50.1 [30] |
| Causal + budget | 59.2 / 66.8 [70] | 40.7 / 44.2 [50] | 11.6 / 12.4 [30] |
