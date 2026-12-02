# VGG-16-BN / CIFAR-10, seed 2 (teacher acc 93.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 30 | 50 | 70 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) + KD20 | 92.0 / 95.8 [70] ft 92.9 | 90.8 / 94.5 [50] ft 93.1 | 86.9 / 89.6 [30] ft 92.5 |
| Taylor-FO + LSQ (budget) + KD20 | 91.9 / 95.8 [70] ft 93.2 | 90.9 / 94.6 [50] ft 92.7 | 86.2 / 88.6 [30] ft 92.1 |
| CHIP + LSQ (budget) + KD20 | 91.8 / 95.5 [70] ft 93.0 | 90.2 / 93.2 [50] ft 92.9 | 86.2 / 88.6 [30] ft 92.4 |
| L1-norm + LSQ (budget) + KD20 | 92.2 / 95.9 [70] ft 93.0 | 91.1 / 94.3 [50] ft 93.1 | 86.8 / 89.3 [30] ft 92.4 |
| ID (QR) + LSQ (budget) + KD20 | 91.9 / 95.6 [70] ft 93.2 | 91.1 / 94.3 [50] ft 92.9 | 87.0 / 89.4 [30] ft 92.0 |
