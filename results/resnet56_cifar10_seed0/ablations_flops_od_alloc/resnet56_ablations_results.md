# ResNet-56 / CIFAR-10, seed 0 (teacher acc 93.48%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| abl:allocator=greedy | 89.0 / 91.6 [70] | 81.7 / 83.3 [50] | 63.9 / 64.8 [30] |
| abl:allocator=dp | 90.0 / 92.4 [70] | 83.8 / 85.5 [50] | 62.6 / 63.9 [30] |
