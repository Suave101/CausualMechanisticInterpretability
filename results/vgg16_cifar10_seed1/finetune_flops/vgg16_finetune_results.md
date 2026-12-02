# VGG-16-BN / CIFAR-10, seed 1 (teacher acc 93.41%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 91.1 / 94.6 [70] ft 93.2 | 90.8 / 94.1 [50] ft 92.8 | 86.7 / 89.0 [30] ft 92.1 |
| Taylor-FO + LSQ (budget) + KD20 | 91.1 / 94.3 [70] ft 93.0 | 90.4 / 93.6 [50] ft 92.8 | 87.4 / 89.8 [30] ft 92.0 |
| CHIP + LSQ (budget) + KD20 | 91.2 / 94.8 [70] ft 92.7 | 90.3 / 93.5 [50] ft 92.7 | 86.5 / 88.8 [30] ft 92.0 |
| L1-norm + LSQ (budget) + KD20 | 91.2 / 94.9 [70] ft 93.2 | 91.0 / 94.0 [50] ft 92.8 | 87.7 / 90.0 [30] ft 92.1 |
| ID (QR) + LSQ (budget) + KD20 | 91.1 / 94.8 [70] ft 92.9 | 90.5 / 94.0 [50] ft 92.6 | 86.5 / 89.1 [30] ft 92.3 |
