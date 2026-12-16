# ResNet-56 / CIFAR-10, seed 2 (teacher acc 93.58%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| abl:allocator=greedy | 89.9 / 92.4 [70] | 83.0 / 84.6 [50] | 65.3 / 66.0 [30] |
| abl:allocator=dp | 90.0 / 92.9 [70] | 83.3 / 84.8 [50] | 64.5 / 65.3 [30] |
