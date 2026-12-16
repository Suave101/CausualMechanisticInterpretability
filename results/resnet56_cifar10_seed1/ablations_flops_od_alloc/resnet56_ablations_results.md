# ResNet-56 / CIFAR-10, seed 1 (teacher acc 93.82%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| abl:allocator=greedy | 88.0 / 90.2 [70] | 82.7 / 84.1 [50] | 60.5 / 61.4 [30] |
| abl:allocator=dp | 88.1 / 90.0 [70] | 82.6 / 84.0 [50] | 60.6 / 61.4 [30] |
