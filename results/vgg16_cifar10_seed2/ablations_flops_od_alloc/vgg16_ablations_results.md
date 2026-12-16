# VGG-16-BN / CIFAR-10, seed 2 (teacher acc 93.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| abl:allocator=greedy | 92.0 / 95.8 [70] | 90.8 / 94.5 [50] | 86.9 / 89.6 [30] |
| abl:allocator=dp | 92.3 / 96.4 [70] | 91.5 / 95.0 [50] | 86.8 / 89.5 [30] |
