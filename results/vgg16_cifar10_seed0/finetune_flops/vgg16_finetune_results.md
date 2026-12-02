# VGG-16-BN / CIFAR-10, seed 0 (teacher acc 93.29%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 91.8 / 95.3 [70] ft 93.1 | 91.2 / 94.2 [50] ft 92.7 | 87.3 / 89.8 [30] ft 92.2 |
| Taylor-FO + LSQ (budget) + KD20 | 91.6 / 94.9 [70] ft 92.8 | 90.9 / 93.8 [50] ft 92.9 | 86.8 / 89.1 [30] ft 92.4 |
| CHIP + LSQ (budget) + KD20 | 91.9 / 95.3 [70] ft 92.8 | 90.8 / 93.8 [50] ft 92.6 | 85.6 / 87.7 [30] ft 92.0 |
| L1-norm + LSQ (budget) + KD20 | 91.9 / 95.1 [70] ft 93.0 | 91.4 / 94.4 [50] ft 92.8 | 87.9 / 90.1 [30] ft 92.0 |
| ID (QR) + LSQ (budget) + KD20 | 92.0 / 95.2 [70] ft 93.2 | 91.0 / 94.1 [50] ft 92.6 | 86.8 / 89.2 [30] ft 92.1 |
