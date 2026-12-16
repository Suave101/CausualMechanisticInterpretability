# ResNet-56 / CIFAR-100, seed 1 (teacher acc 70.93%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 61.6 / 70.1 [70] | 44.6 / 48.5 [50] | 13.3 / 13.8 [30] |
| Causal + LSQ + budget (s=0.3) | 53.9 / 60.1 [70] | 28.3 / 30.0 [50] | 10.2 / 10.7 [30] |
| Causal + budget | 48.3 / 52.8 [70] | 18.7 / 20.0 [50] | 5.2 / 5.6 [30] |
